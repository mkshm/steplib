"""Recover an EXPRESS schema from STEP Tools' EXPRESS-to-HTML documentation.

The documentation at `steptools.com/stds/stp_aim/html/` renders each entity and
defined type on its own `t_<name>.html` page, with the original EXPRESS source
preserved inside a `<PRE>` block (wrapped in presentation tags and
hyperlinks). Stripping those tags and decoding the HTML entities yields the
exact EXPRESS text, which `step21.schema` can then parse.

Use `schema_from_html_dir` to turn a local mirror of that site into a `Schema`
for validation.
"""

from __future__ import annotations

import glob
import html
import os
import re

from ._typing import StrPath
from .schema import Schema

__all__ = [
    "express_from_html_dir",
    "extract_express_from_html",
    "schema_from_html_dir",
]

_PRE = re.compile(r"<PRE\b[^>]*>(.*?)</PRE>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
# Keep only <PRE> blocks that carry a *complete* declaration. This skips the
# "(* SCHEMA ... ; *)" banner blocks, the schema index page's outline of
# body-less "TYPE name;" stubs (not valid EXPRESS), and stray preformatted
# text, while keeping CONSTANT, PROCEDURE and SUBTYPE_CONSTRAINT pages too.
_HAS_DECL = re.compile(
    r"\bEND_(ENTITY|TYPE|FUNCTION|PROCEDURE|RULE|CONSTANT|SUBTYPE_CONSTRAINT)\b",
    re.IGNORECASE,
)


def extract_express_from_html(html_text: str) -> str:
    """Return the EXPRESS source contained in one documentation page.

    Args:
        html_text: The page's HTML.

    Returns:
        The declaration-bearing `<PRE>` blocks with tags stripped and entities
        decoded, joined by newlines; `""` if the page has none.
    """
    blocks = []
    for m in _PRE.finditer(html_text):
        text = html.unescape(_TAG.sub("", m.group(1)))
        if _HAS_DECL.search(text):
            blocks.append(text)
    return "\n".join(blocks)


def express_from_html_dir(directory: StrPath, *, pattern: str = "*.html") -> str:
    """Concatenate the EXPRESS recovered from every page under `directory`.

    Pages are processed in sorted order so the output is deterministic. Files
    that cannot be read or contain no declaration contribute nothing.

    Args:
        directory: Root of the documentation mirror (searched recursively).
        pattern: Glob for the page files.

    Returns:
        The combined EXPRESS text, each page prefixed by a `-- source:` comment.
    """
    parts: list[str] = []
    for path in sorted(
        glob.glob(os.path.join(os.fspath(directory), "**", pattern), recursive=True)
    ):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        express = extract_express_from_html(text)
        if express.strip():
            parts.append(f"-- source: {os.path.basename(path)}\n{express}")
    return "\n\n".join(parts)


def schema_from_html_dir(directory: StrPath, *, pattern: str = "*.html") -> Schema:
    """Build a `Schema` from a mirror of the STEP Tools EXPRESS-to-HTML docs.

    Args:
        directory: Root of the documentation mirror.
        pattern: Glob for the page files.

    Returns:
        The schema parsed from all recovered EXPRESS.
    """
    return Schema.from_express(express_from_html_dir(directory, pattern=pattern))
