r"""Encoding and decoding of ISO 10303-21 string values.

A STEP string literal is written between apostrophes. Inside it, characters
outside the basic printable set are represented with *control directives* that
all begin with a reverse solidus (`\`). This module turns the raw literal
(apostrophes already stripped) into a Python `str` and back again.

Control directives handled (ISO 10303-21:2016, clause 7.3.5):

- `''`: a literal apostrophe.
- `\\`: a literal reverse solidus.
- `\S\x`: *shift*; character `x` with the high bit set in the current
  8-bit code page (code point of `x` + 128).
- `\P<c>\`: set the code page used by following `\S\` directives. `c` is a
  single letter `A`..`I` selecting ISO-8859-1 .. ISO-8859-9.
- `\X\HH`: one octet given by the two hex digits `HH` (ISO-8859-1).
- `\X2\HHHH…\X0\`: a run of UCS-2 (BMP) code points, 4 hex digits each.
- `\X4\HHHHHHHH…\X0\`: a run of UCS-4 code points, 8 hex digits each.
"""

from __future__ import annotations

import re

from .exceptions import StepDecodeError

__all__ = ["decode_string", "encode_string"]

# ISO-8859 code pages addressable through the \P_\ directive.  The letter that
# follows \P selects the part: A -> ISO-8859-1, B -> -2, ... I -> -9.
_CODE_PAGES = {
    "A": "latin_1",
    "B": "iso8859_2",
    "C": "iso8859_3",
    "D": "iso8859_4",
    "E": "iso8859_5",
    "F": "iso8859_6",
    "G": "iso8859_7",
    "H": "iso8859_8",
    "I": "iso8859_9",
}

# One regex that finds the next interesting sequence.  Everything the regex
# does not match is an ordinary character copied straight through.
_DIRECTIVE = re.compile(
    r"''"  # escaped apostrophe
    r"|\\\\"  # escaped reverse solidus
    r"|\\S\\(.)"  # \S\x  -> group 1
    r"|\\P([A-Za-z])\\"  # \Pc\  -> group 2
    r"|\\X\\([0-9A-Fa-f]{2})"  # \X\HH -> group 3
    r"|\\X2\\((?:[0-9A-Fa-f]{4})*)\\X0\\"  # \X2\..\X0\ -> group 4
    r"|\\X4\\((?:[0-9A-Fa-f]{8})*)\\X0\\"  # \X4\..\X0\ -> group 5
    r"|\\([NF])\\"  # \N\ / \F\ print directives -> group 6
    r"|\\",  # a lone backslash (tolerated)
    re.DOTALL,
)

#: Characters produced by the \N\ (newline) and \F\ (formfeed) print
#: directives.  The standard treats these as presentation-only, but callers
#: almost always want the control character, so that is the default.
_PRINT = {"N": "\n", "F": "\f"}


def decode_string(raw: str, *, print_directives: bool = True) -> str:
    r"""Decode the body of a STEP string literal into a Python `str`.

    Args:
        raw: The text *between* the surrounding apostrophes.
        print_directives: If true (the default) the `\N\` and `\F\` print
            directives become newline and formfeed characters; if false they
            are dropped, matching the standard's statement that they do not
            contribute to a string's effective contents.

    Returns:
        The decoded Unicode string.

    Raises:
        StepDecodeError: A `\S\` byte is invalid in the active code page, a
            `\P\` directive names an unknown code page, or a `\X4\` code
            point is beyond U+10FFFF.
    """
    # Fast path: no control characters at all.
    if "\\" not in raw and "''" not in raw:
        return raw

    out: list[str] = []
    pos = 0
    code_page = "latin_1"
    for m in _DIRECTIVE.finditer(raw):
        start = m.start()
        if start > pos:
            out.append(raw[pos:start])
        pos = m.end()
        seq = m.group(0)

        if seq == "''":
            out.append("'")
        elif seq == "\\\\":
            out.append("\\")
        elif m.group(1) is not None:  # \S\x
            base = ord(m.group(1))
            try:
                out.append(bytes([base + 128]).decode(code_page))
            except (ValueError, UnicodeDecodeError) as exc:
                raise StepDecodeError(
                    f"invalid \\S\\ directive for code page {code_page!r}"
                ) from exc
        elif m.group(2) is not None:  # \Pc\
            letter = m.group(2).upper()
            if letter not in _CODE_PAGES:
                raise StepDecodeError(f"unknown code page directive \\P{letter}\\")
            code_page = _CODE_PAGES[letter]
        elif m.group(3) is not None:  # \X\HH
            out.append(bytes([int(m.group(3), 16)]).decode("latin_1"))
        elif m.group(4) is not None:  # \X2\ .. \X0\
            hexrun = m.group(4)
            out.append(
                "".join(
                    chr(int(hexrun[i : i + 4], 16)) for i in range(0, len(hexrun), 4)
                )
            )
        elif m.group(5) is not None:  # \X4\ .. \X0\
            hexrun = m.group(5)
            for i in range(0, len(hexrun), 8):
                cp = int(hexrun[i : i + 8], 16)
                if cp > 0x10FFFF:
                    raise StepDecodeError(f"code point U+{cp:X} is out of range")
                out.append(chr(cp))
        elif m.group(6) is not None:  # \N\ or \F\
            if print_directives:
                out.append(_PRINT[m.group(6)])
        else:  # a lone "\" (malformed)
            out.append("\\")

    if pos < len(raw):
        out.append(raw[pos:])
    return "".join(out)


def _needs_escape(ch: str) -> bool:
    o = ord(ch)
    return o < 0x20 or o > 0x7E or ch in ("'", "\\")


def encode_string(value: str) -> str:
    r"""Encode a Python `str` into the body of a STEP string literal.

    Characters in the printable ASCII range are emitted verbatim; everything
    else uses `\X\`, `\X2\` or `\X4\` directives.

    Args:
        value: The string to encode.

    Returns:
        The literal body, *without* the surrounding apostrophes.
    """
    if not any(_needs_escape(c) for c in value):
        return value

    out: list[str] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        o = ord(ch)
        if ch == "'":
            out.append("''")
            i += 1
        elif ch == "\\":
            out.append("\\\\")
            i += 1
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
            i += 1
        elif o <= 0xFF:
            out.append(f"\\X\\{o:02X}")
            i += 1
        else:
            # Gather a maximal run of non-ASCII characters into one \X2\/\X4\.
            run: list[str] = []
            if o <= 0xFFFF:
                while i < n and 0xFF < ord(value[i]) <= 0xFFFF:
                    run.append(f"{ord(value[i]):04X}")
                    i += 1
                out.append("\\X2\\" + "".join(run) + "\\X0\\")
            else:
                while i < n and ord(value[i]) > 0xFFFF:
                    run.append(f"{ord(value[i]):08X}")
                    i += 1
                out.append("\\X4\\" + "".join(run) + "\\X0\\")
    return "".join(out)
