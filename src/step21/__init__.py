"""step21 — a reader for ISO 10303-21:2016 (edition 3) STEP exchange files.

The package parses the *clear-text encoding* of a STEP physical file — the
`ISO-10303-21; … END-ISO-10303-21;` structure — into a plain Python object
model. It implements the full edition-3 grammar: complex (combined) entity
instances, typed parameters, the string control directives, and the edition-3
additions of the anchor, reference and signature sections and multiple /
parameterised data sections.

It is schema-agnostic: Part 21 records carry positional parameters only, so the
library does not require the AP242 EXPRESS schema to read a file. It exposes
every instance by id and by keyword and resolves `#` references on demand,
which is enough to walk an AP242 `MANAGED_MODEL_BASED_3D_ENGINEERING` model.

Typical use:

    import step21

    model = step21.load("part.stp")
    print(model.schemas)                       # ['AP242_...']
    for pt in model.by_type("CARTESIAN_POINT"):
        name, coords = pt[0], pt[1]
    shape = model.one("ADVANCED_BREP_SHAPE_REPRESENTATION")
    items = shape.deref(shape[1])              # resolve the #refs in a list
"""

from __future__ import annotations

import os
from typing import Literal, overload

from ._typing import BinaryOrTextReader, StrPath
from .exceptions import (
    StepDecodeError,
    StepError,
    StepReferenceError,
    StepSyntaxError,
)
from .express import (
    ExpressFile,
    ExpressIssue,
    ExpressSyntaxError,
    Remark,
    check_references,
    parse_express,
    parse_expression,
)
from .express_check import (
    check_legality,
    check_semantics,
    check_types,
    check_values,
)
from .express_longform import long_form
from .express_writer import write_express
from .interpreter import EvalError, Interpreter
from .model import (
    DERIVED,
    OMITTED,
    Anchor,
    AnchorItem,
    Binary,
    ConstantRef,
    DataSection,
    Derived,
    Duplicates,
    EntityInstance,
    EntityRef,
    Enumeration,
    ExchangeStructure,
    HeaderSection,
    Omitted,
    Parameter,
    Reference,
    Resource,
    Signature,
    SimpleRecord,
    StepModel,
    TypedParameter,
    ValueRef,
    same_instance,
)
from .parser import parse
from .schema import (
    AttributeDef,
    DerivedAttribute,
    EntityDef,
    InverseAttribute,
    Schema,
    TypeDef,
    TypeRef,
    UniqueConstraint,
    load_express,
)
from .serializer import dump, dumps
from .strings import decode_string, encode_string
from .tokenizer import tokenize
from .validate import Issue, ValidationResult, validate
from .where import WhereStats, build_inverse_index, check_where_rules

__version__ = "2.12.1"

__all__ = [
    "DERIVED",
    "OMITTED",
    "Anchor",
    "AnchorItem",
    "AttributeDef",
    "Binary",
    "ConstantRef",
    "DataSection",
    "Derived",
    "DerivedAttribute",
    "Duplicates",
    "EntityDef",
    "EntityInstance",
    "EntityRef",
    "Enumeration",
    "EvalError",
    "ExchangeStructure",
    "ExpressFile",
    "ExpressIssue",
    "ExpressSyntaxError",
    "HeaderSection",
    "Interpreter",
    "InverseAttribute",
    "Issue",
    "Omitted",
    "Parameter",
    "Reference",
    "Remark",
    "Resource",
    "Schema",
    "Signature",
    "SimpleRecord",
    "StepDecodeError",
    "StepError",
    "StepModel",
    "StepReferenceError",
    "StepSyntaxError",
    "TypeDef",
    "TypeRef",
    "TypedParameter",
    "UniqueConstraint",
    "ValidationResult",
    "ValueRef",
    "WhereStats",
    "__version__",
    "build_inverse_index",
    "check_legality",
    "check_references",
    "check_semantics",
    "check_types",
    "check_values",
    "check_where_rules",
    "decode_string",
    "dump",
    "dumps",
    "encode_string",
    "load",
    "load_express",
    "loads",
    "long_form",
    "parse",
    "parse_express",
    "parse_expression",
    "same_instance",
    "tokenize",
    "validate",
    "write_express",
]


@overload
def loads(
    text: str,
    *,
    print_directives: bool = ...,
    raw: Literal[False] = ...,
    duplicates: Duplicates = ...,
) -> StepModel: ...
@overload
def loads(
    text: str,
    *,
    print_directives: bool = ...,
    raw: Literal[True],
    duplicates: Duplicates = ...,
) -> ExchangeStructure: ...
@overload
def loads(
    text: str,
    *,
    print_directives: bool = ...,
    raw: bool,
    duplicates: Duplicates = ...,
) -> StepModel | ExchangeStructure: ...
def loads(
    text: str,
    *,
    print_directives: bool = True,
    raw: bool = False,
    duplicates: Duplicates = "error",
) -> StepModel | ExchangeStructure:
    r"""Parse a STEP file held in a string.

    Args:
        text: The complete exchange-structure source.
        print_directives: Whether `\N\`/`\F\` in strings become newline and
            formfeed (see `decode_string`).
        raw: Return the underlying `ExchangeStructure`, sections unmerged,
            instead of a `StepModel`.
        duplicates: An entity id defined more than once, which ISO 10303-21
            clause 11 forbids: `"error"` raises; `"merge"` keeps the first
            definition when each repeat is identical to it (no reference
            can then be ambiguous), records the id in `duplicates` of the
            result, and still raises when a repeat differs. With `raw`,
            only repeats within one DATA section are merged.

    Returns:
        A `StepModel` (the id-indexed, reference-resolving view), or an
        `ExchangeStructure` when `raw` is true.

    Raises:
        StepSyntaxError: The text violates the Part 21 grammar.
        StepDecodeError: A string literal holds an invalid control directive.
        StepSyntaxError: An instance id is defined twice in one data section
            (with `"merge"`: differently).
        StepReferenceError: An instance id is defined in two data sections
            (only when `raw` is false; with `"merge"`: differently).
    """
    exchange = parse(text, print_directives=print_directives, duplicates=duplicates)
    return exchange if raw else StepModel(exchange, duplicates=duplicates)


@overload
def load(
    source: StrPath | BinaryOrTextReader,
    *,
    encoding: str = ...,
    print_directives: bool = ...,
    raw: Literal[False] = ...,
    duplicates: Duplicates = ...,
) -> StepModel: ...
@overload
def load(
    source: StrPath | BinaryOrTextReader,
    *,
    encoding: str = ...,
    print_directives: bool = ...,
    raw: Literal[True],
    duplicates: Duplicates = ...,
) -> ExchangeStructure: ...
@overload
def load(
    source: StrPath | BinaryOrTextReader,
    *,
    encoding: str = ...,
    print_directives: bool = ...,
    raw: bool,
    duplicates: Duplicates = ...,
) -> StepModel | ExchangeStructure: ...
def load(
    source: StrPath | BinaryOrTextReader,
    *,
    encoding: str = "utf-8",
    print_directives: bool = True,
    raw: bool = False,
    duplicates: Duplicates = "error",
) -> StepModel | ExchangeStructure:
    """Parse a STEP file from a path or an open text/binary file object.

    STEP files are ISO-8859-1 / ASCII with non-ASCII characters carried in
    control directives, so the default `utf-8` decoding is safe; pass another
    `encoding` only for files that embed raw high bytes.

    Args:
        source: A filesystem path, or an object whose `read()` returns text
            or bytes.
        encoding: Used to decode a path's contents or a reader's bytes;
            undecodable bytes are replaced.
        print_directives: See `loads`.
        raw: See `loads`.
        duplicates: See `loads`.

    Returns:
        See `loads`.

    Raises:
        OSError: `source` is a path that cannot be read.
        StepError: See `loads`.
    """
    if isinstance(source, str | os.PathLike):
        with open(
            os.fspath(source), encoding=encoding, errors="replace", newline=""
        ) as fh:
            text = fh.read()
    else:
        data = source.read()
        text = (
            data.decode(encoding, errors="replace") if isinstance(data, bytes) else data
        )
    return loads(
        text, print_directives=print_directives, raw=raw, duplicates=duplicates
    )
