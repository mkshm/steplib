"""Serialize the object model back to the ISO 10303-21 clear-text encoding.

The writer is the inverse of `step21.parser`: it turns an `ExchangeStructure`
(or a `StepModel`) into conforming Part 21 text. Parsing a file and serialising
it again reproduces an equivalent exchange structure (a *semantic* round trip —
exact whitespace and real-number spelling are not preserved).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

from ._typing import StrPath, TextWriter
from .model import (
    Anchor,
    Binary,
    ConstantRef,
    DataSection,
    Derived,
    EntityInstance,
    EntityRef,
    Enumeration,
    ExchangeStructure,
    HeaderSection,
    Omitted,
    Reference,
    Resource,
    SimpleRecord,
    StepModel,
    TypedParameter,
    ValueRef,
)
from .strings import encode_string

__all__ = ["dump", "dumps", "format_binary", "format_real", "format_value"]


def format_real(x: float) -> str:
    """Format a float as a conforming STEP REAL.

    Args:
        x: A finite float.

    Returns:
        The shortest round-tripping spelling, always containing a `.` and
        using an upper-case `E` exponent.

    Raises:
        ValueError: `x` is infinite or NaN, which Part 21 cannot represent.
    """
    if not math.isfinite(x):
        raise ValueError(f"cannot encode non-finite real {x!r} in a STEP file")
    s = repr(float(x))
    if "e" in s or "E" in s:
        mantissa, _, exponent = s.partition("e") if "e" in s else s.partition("E")
        if "." not in mantissa:
            mantissa += "."
        return f"{mantissa}E{exponent}"
    if "." not in s:
        s += "."
    return s


def format_binary(b: Binary) -> str:
    """Format a `Binary` as `"<unused><hex>"`.

    Args:
        b: The binary value.

    Returns:
        The quoted Part 21 binary literal.
    """
    if b.nbits <= 0:
        return '"0"'
    hexdigits = (b.nbits + 3) // 4
    unused = hexdigits * 4 - b.nbits
    return f'"{unused}{b.value:0{hexdigits}X}"'


def format_value(value: object) -> str:
    """Format a single parameter value as Part 21 text.

    Besides every `Parameter` type this accepts a few Python conveniences for
    hand-built models: `bool` (written as `.T.`/`.F.`), `None` (written as
    `$`), tuples (written as lists), `Resource` and `SimpleRecord`.

    Args:
        value: The value to format.

    Returns:
        The Part 21 spelling of `value`.

    Raises:
        TypeError: `value` has no Part 21 representation.
        ValueError: `value` is a non-finite float.
    """
    # bool must be tested before int (bool is an int subclass).  STEP has no
    # bare boolean literal; booleans map to the LOGICAL enumeration.
    if isinstance(value, bool):
        return ".T." if value else ".F."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format_real(value)
    if isinstance(value, str):
        return f"'{encode_string(value)}'"
    if isinstance(value, Enumeration):
        return f".{value.name}."
    if isinstance(value, EntityRef):
        return f"#{value.id}"
    if isinstance(value, ValueRef):
        return f"@{value.id}"
    if isinstance(value, ConstantRef):
        return f"{'@' if value.value_instance else '#'}{value.name}"
    if isinstance(value, Resource):
        return f"<{value.uri}>"
    if isinstance(value, Binary):
        return format_binary(value)
    if isinstance(value, Omitted):
        return "$"
    if isinstance(value, Derived):
        return "*"
    if isinstance(value, TypedParameter | SimpleRecord):
        return f"{value.keyword}({_params(value.parameters)})"
    if isinstance(value, list | tuple):
        return f"({_params(value)})"
    if value is None:
        return "$"
    raise TypeError(f"cannot serialise value of type {type(value).__name__}: {value!r}")


def _params(params: Iterable[object]) -> str:
    return ",".join(format_value(p) for p in params)


def _record(rec: SimpleRecord) -> str:
    return f"{rec.keyword}({_params(rec.parameters)})"


def _instance(inst: EntityInstance) -> str:
    if inst.is_complex:
        body = "".join(_record(r) for r in inst.records)
        return f"#{inst.id}=({body});"
    return f"#{inst.id}={_record(inst.record)};"


def _anchor_item(item: object) -> str:
    if isinstance(item, list):
        return "(" + ",".join(_anchor_item(x) for x in item) + ")"
    return format_value(item)


def _write_header(out: list[str], header: HeaderSection) -> None:
    out.append("HEADER;\n")
    out.extend(_record(rec) + ";\n" for rec in header.records)
    out.append("ENDSEC;\n")


def _write_anchors(out: list[str], anchors: Iterable[Anchor]) -> None:
    out.append("ANCHOR;\n")
    for a in anchors:
        tags = "".join(
            f"{{{name}:{_anchor_item(val)}}}" for name, val in a.tags.items()
        )
        out.append(f"<{a.name}>={_anchor_item(a.item)}{tags};\n")
    out.append("ENDSEC;\n")


def _write_references(out: list[str], references: Iterable[Reference]) -> None:
    out.append("REFERENCE;\n")
    out.extend(f"{r.name}=<{r.resource}>;\n" for r in references)
    out.append("ENDSEC;\n")


def _write_data(out: list[str], section: DataSection) -> None:
    if section.parameters:
        out.append(f"DATA({_params(section.parameters)});\n")
    else:
        out.append("DATA;\n")
    out.extend(_instance(inst) + "\n" for inst in section.instances.values())
    out.append("ENDSEC;\n")


def dumps(obj: StepModel | ExchangeStructure) -> str:
    """Serialise a model or exchange structure to Part 21 text.

    Args:
        obj: A `StepModel` (its underlying exchange structure is written) or
            an `ExchangeStructure`.

    Returns:
        The complete `ISO-10303-21; … END-ISO-10303-21;` text.

    Raises:
        TypeError: `obj` is neither supported type, or contains a value with
            no Part 21 representation.
    """
    if isinstance(obj, StepModel):
        exchange = obj.exchange
    elif isinstance(obj, ExchangeStructure):
        exchange = obj
    else:
        raise TypeError(
            f"dumps expects a StepModel or ExchangeStructure, got {type(obj).__name__}"
        )

    out: list[str] = ["ISO-10303-21;\n"]
    _write_header(out, exchange.header)
    if exchange.anchors:
        _write_anchors(out, exchange.anchors)
    if exchange.references:
        _write_references(out, exchange.references)
    for section in exchange.data_sections:
        _write_data(out, section)
    out.append("END-ISO-10303-21;\n")
    out.extend(f"SIGNATURE\n{sig.content}\nENDSEC;\n" for sig in exchange.signatures)
    return "".join(out)


def dump(
    obj: StepModel | ExchangeStructure,
    dest: StrPath | TextWriter,
    *,
    encoding: str = "utf-8",
) -> None:
    """Serialise `obj` to a path or writable text file object.

    Args:
        obj: The model or exchange structure to write.
        dest: A filesystem path, or an object with a `write(str)` method.
        encoding: Text encoding used when `dest` is a path.

    Raises:
        TypeError: See `dumps`.
    """
    text = dumps(obj)
    if isinstance(dest, str | os.PathLike):
        with open(os.fspath(dest), "w", encoding=encoding, newline="") as fh:
            fh.write(text)
        return
    dest.write(text)
