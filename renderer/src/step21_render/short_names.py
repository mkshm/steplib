"""Entity short names (ISO 10303-21:2016 12.2.11).

A file may write `MNSLBR` for `MANIFOLD_SOLID_BREP`. The names are in ISO's
`short-names.txt` (two columns: long name, short name), which AP242 Annex B
points to:
<http://standards.iso.org/iso/10303/tech/short_names/short-names.txt>.
It is not part of this package; the repository's copy is `docs/short-names.txt`.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Mapping
from os import PathLike
from pathlib import Path

from step21 import DataSection, EntityInstance, SimpleRecord, StepModel


def default_file() -> Path:
    """Where ISO's file is looked for (it may not be there).

    In the repository; for the packaged Windows app, in the user's
    `%LOCALAPPDATA%/step21-render` folder.
    """
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return base / "step21-render" / "short-names.txt"
    return Path(__file__).resolve().parents[3] / "docs" / "short-names.txt"


#: The default copy of ISO's file.
DEFAULT_FILE = default_file()


def read_short_names(path: str | PathLike[str] | None = None) -> dict[str, str]:
    """Read ISO's table of short names.

    Args:
        path: The file; by default the repository's copy, if there is one.

    Returns:
        The long name of each short name. Short names that are another
        entity's long name, or stand for several, are left out.

    Raises:
        OSError: If the given file cannot be read.
    """
    if path is None and not DEFAULT_FILE.is_file():
        return {}
    text = Path(path or DEFAULT_FILE).read_text(encoding="utf-8")
    rows = [r for line in text.splitlines() if len(r := line.upper().split()) == 2]
    long_names = {long for long, _ in rows}
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for long, short in rows:
        if out.setdefault(short, long) != long:
            ambiguous.add(short)
    return {
        short: long
        for short, long in out.items()
        if short not in long_names and short not in ambiguous
    }


def expand_short_names(model: StepModel, names: Mapping[str, str]) -> StepModel:
    """Replace short entity names by the long ones.

    Args:
        model: The model (it is not changed).
        names: The long name of each short name.

    Returns:
        `model` itself if it uses no short name, else a copy.
    """
    if not any(k in names for inst in model for k in inst.keywords):
        return model
    sections = [
        DataSection(
            {
                inst.id: EntityInstance(
                    inst.id,
                    [
                        SimpleRecord(names.get(r.keyword, r.keyword), r.parameters)
                        for r in inst.records
                    ],
                )
                for inst in section
            },
            section.parameters,
        )
        for section in model.exchange.data_sections
    ]
    return StepModel(dataclasses.replace(model.exchange, data_sections=sections))
