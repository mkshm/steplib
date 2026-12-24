"""An ISO 10303-11:2004 (EXPRESS) parser and reference checker.

`parse_express` reads EXPRESS source into a typed syntax tree covering the
whole Annex A grammar: schemas with `USE`/`REFERENCE FROM` interfaces,
constants, entities (supertype expressions, explicit, `DERIVE`, `INVERSE`,
`UNIQUE` and `WHERE` clauses, redeclarations and renames), defined types
(including the 2004 `EXTENSIBLE`/`GENERIC_ENTITY` selects, `BASED_ON ... WITH`
and extensible enumerations), functions, procedures, global rules and
`SUBTYPE_CONSTRAINT`s, with the full expression and statement language.

`check_references` then performs Part 11's *reference checking*: every name a
declaration, type, expression or statement uses must resolve in its scope.

The parser recovers at declaration level: a syntax error is recorded as an
`ExpressIssue` and parsing resumes at the next declaration, so one bad
declaration does not hide the rest (pass `strict=True` to raise instead).
Declarations outside any `SCHEMA` block are accepted as an unnamed schema, which
lets fragments (e.g. recovered from HTML documentation) be read.

The tree is plain data; evaluating expressions is out of scope here
(`step21.where` evaluates a subset of WHERE rules).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, NamedTuple, cast

from .exceptions import StepError

__all__ = [
    "BUILTIN_CONSTANTS",
    "BUILTIN_FUNCTIONS",
    "BUILTIN_PROCEDURES",
    "AggregateInit",
    "AggregationType",
    "Alias",
    "AndExpr",
    "AndOrExpr",
    "Assignment",
    "AttrRef",
    "AttributeQualifier",
    "BinaryOp",
    "Call",
    "Case",
    "Compound",
    "ConstantDecl",
    "DerivedAttr",
    "DomainRule",
    "EntityDecl",
    "EnumerationType",
    "Escape",
    "ExplicitAttr",
    "Expr",
    "ExpressFile",
    "ExpressIssue",
    "ExpressSyntaxError",
    "FunctionDecl",
    "GenericType",
    "GroupQualifier",
    "If",
    "IndexQualifier",
    "InterfaceSpec",
    "Interval",
    "InverseAttr",
    "Literal_",
    "LocalVar",
    "Name",
    "NamedType",
    "NullStmt",
    "OneOf",
    "Param",
    "ProcedureCall",
    "ProcedureDecl",
    "Query",
    "Repeat",
    "Return",
    "RuleDecl",
    "SchemaDecl",
    "SelectType",
    "SimpleType",
    "Skip",
    "Stmt",
    "SubtypeConstraintDecl",
    "SupertypeExpr",
    "SupertypeRef",
    "TypeDecl",
    "TypeNode",
    "UnaryOp",
    "UniqueRule",
    "check_references",
    "parse_express",
    "parse_expression",
    "parse_type",
    "supertype_names",
]

# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExpressIssue:
    """A problem found while reading or checking EXPRESS.

    Attributes:
        severity: `"error"` or `"warning"`.
        code: `"syntax"`, `"unresolved"` or `"duplicate"` (errors);
            `"reserved"` (a reserved word used as a name) or `"grammar"` (a
            construct accepted although ISO 10303-11 Annex A does not allow
            it; the message cites the rule) (warnings).
        message: Human-readable description.
        line: 1-based line of the offending token (0 if unknown).
        column: 1-based column (0 if unknown).
        scope: The enclosing declaration, e.g. `"entity point"`.
    """

    severity: Literal["error", "warning"]
    code: str
    message: str
    line: int = 0
    column: int = 0
    scope: str = ""

    def __str__(self) -> str:
        where = f"line {self.line}:{self.column}: " if self.line else ""
        scope = f" (in {self.scope})" if self.scope else ""
        return f"{where}[{self.severity}] {self.message}{scope} ({self.code})"


class ExpressSyntaxError(StepError):
    """Raised by `parse_express(..., strict=True)` on the first syntax error.

    Attributes:
        line: 1-based line of the error.
        column: 1-based column of the error.
    """

    def __init__(self, message: str, line: int, column: int) -> None:
        self.line = line
        self.column = column
        super().__init__(f"{message} (line {line}, column {column})")


# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------

type TokKind = Literal["id", "int", "real", "str", "bin", "sym", "eof"]


class _Tok(NamedTuple):
    kind: TokKind
    text: str  # identifiers as written; strings decoded; symbols literally
    up: str  # upper-cased text (identifiers and symbols)
    pos: int
    end: int


_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NUMBER = re.compile(r"\d+(\.\d*)?([eE][+-]?\d+)?")
_BINARY = re.compile(r"%[01]+")
_SYMBOLS = (
    ":<>:", ":=:", "<*", "<=", ">=", "<>", ":=", "||", "**",
    "(", ")", "[", "]", "{", "}", ",", ";", ":", ".", "=", "<", ">",
    "+", "-", "*", "/", "\\", "|", "?", "@",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Remark:
    """A remark: `(* ... *)` or `-- ...` (Part 11 7.1.6).

    Attributes:
        text: The remark's text, without delimiters and tag.
        tag: The remark tag's names (`(*"entity.attr" ...*)`, 7.1.6.3), or
            empty for an untagged remark.
        pos: Source offset of the remark.
        embedded: True for `(* *)`, False for a tail remark `--`.
    """

    text: str
    tag: tuple[str, ...] = ()
    pos: int = 0
    embedded: bool = True


_REMARK_TAG = re.compile(
    r'\s*"\s*([A-Za-z][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z][A-Za-z0-9_]*)*)\s*"'
)


def _remark(body: str, pos: int, embedded: bool) -> Remark:
    """A remark from the text between its delimiters (tag split off)."""
    m = _REMARK_TAG.match(body)
    if m is None:
        return Remark(body, (), pos, embedded)
    tag = tuple(part.strip() for part in m.group(1).split("."))
    return Remark(body[m.end() :], tag, pos, embedded)


class _Lexed(NamedTuple):
    tokens: list[_Tok]
    blanked: str  # source with comments replaced by spaces (offsets kept)
    issues: list[tuple[int, str]]  # (pos, message)
    remarks: list[Remark]
    grammar: list[tuple[int, str]]  # (pos, message): Annex A deviations


def _annex_a(rule: int, message: str) -> str:
    """A `grammar` warning's message, citing the Annex A syntax rule."""
    return f"{message} (ISO 10303-11 Annex A rule {rule})"


# The EXPRESS character set (7.1): what a remark may hold (rules 145, 149).
_EXPRESS_CHARS = frozenset(map(chr, range(0x20, 0x7F))) | {"\t", "\n", "\r"}
# Characters a simple string literal may hold (rule 144): `not_quote`, the
# space and tab; the quote itself only doubled. Rule 144 also lists line feed
# and carriage return, but a string literal never spans a line (7.5.4): a
# newline ends it abnormally (7.1.5.2).
_STRING_CHARS = _EXPRESS_CHARS - {"\n", "\r"}
_SPANS_LINES = "unterminated string: a string literal cannot span lines (7.5.4)"


def _remark_chars(body: str, pos: int, rule: int) -> list[tuple[int, str]]:
    """A `grammar` warning if a remark holds a character outside 7.1's set."""
    bad = next((ch for ch in body if ch not in _EXPRESS_CHARS), None)
    if bad is None:
        return []
    message = f"character {bad!r} in a remark is outside the EXPRESS character set"
    return [(pos, _annex_a(rule, message))]


def _lex(text: str) -> _Lexed:
    tokens: list[_Tok] = []
    issues: list[tuple[int, str]] = []
    grammar: list[tuple[int, str]] = []
    remarks: list[Remark] = []
    out = list(text)
    i, n = 0, len(text)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] not in "\r\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if text.startswith("(*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("(*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*)", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                # Remarks nest (Part 11 7.1.6.1), so one stray `(*` swallows
                # the rest of the file. Recover by reading it unnested: up to
                # the first `*)` (seen in SMRL v12's AP209 concatenated MIM,
                # which starts with `(*$id$)`).
                first_close = text.find("*)", i + 2)
                issues.append(
                    (i, "unterminated comment (read up to its first '*)')")
                    if first_close >= 0
                    else (i, "unterminated comment")
                )
                if first_close >= 0:
                    j = first_close + 2
            closed = text.startswith("*)", j - 2) and j - 2 >= i + 2
            body = text[i + 2 : j - 2 if closed else j]
            remarks.append(_remark(body, i, True))
            grammar += _remark_chars(body, i, 145)
            blank(i, j)
            i = j
            continue
        if text.startswith("--", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            body = text[i + 2 : j].rstrip("\r")
            remarks.append(_remark(body, i, False))
            grammar += _remark_chars(body, i, 149)
            blank(i, j)
            i = j
            continue
        m = _IDENT.match(text, i)
        if m:
            word = m.group(0)
            tokens.append(_Tok("id", word, word.upper(), i, m.end()))
            i = m.end()
            continue
        m = _NUMBER.match(text, i)
        if m:
            kind: TokKind = "real" if (m.group(1) or m.group(2)) else "int"
            if m.group(2) and not m.group(1):
                grammar.append(
                    (i, _annex_a(142, f"real literal {m.group(0)!r} lacks a '.'"))
                )
            tokens.append(_Tok(kind, m.group(0), m.group(0), i, m.end()))
            i = m.end()
            continue
        if c == "'":
            j, buf = i + 1, []
            while j < n:
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    break
                if text[j] in "\r\n":
                    break  # a newline ends a string literal abnormally (7.1.5.2)
                buf.append(text[j])
                j += 1
            closed = j < n and text[j] == "'"
            if j >= n:
                issues.append((i, "unterminated string"))
            elif not closed:
                issues.append((i, _SPANS_LINES))
            value = "".join(buf)
            bad = next((ch for ch in value if ch not in _STRING_CHARS), None)
            if bad is not None:
                grammar.append(
                    (
                        i,
                        _annex_a(
                            144,
                            f"character {bad!r} is not allowed in a simple string "
                            "literal (use an encoded string literal)",
                        ),
                    )
                )
            tokens.append(_Tok("str", value, value, i, j + 1 if closed else j))
            i = j + 1 if closed else j
            continue
        if c == '"':
            j = text.find('"', i + 1)
            if j < 0:
                issues.append((i, "unterminated encoded string"))
                j = n
            raw = text[i + 1 : j]
            hexes = re.sub(r"\s", "", raw)
            if hexes != raw:
                grammar.append(
                    (i, _annex_a(140, "white space inside an encoded string literal"))
                )
            if not hexes or len(hexes) % 8:
                grammar.append(
                    (
                        i,
                        _annex_a(
                            140,
                            "an encoded string literal holds one or more groups "
                            "of 8 hexadecimal digits",
                        ),
                    )
                )
            try:
                value = "".join(
                    chr(int(hexes[k : k + 8], 16)) for k in range(0, len(hexes), 8)
                )
            except ValueError:
                issues.append((i, "malformed encoded string"))
                value = ""
            tokens.append(_Tok("str", value, value, i, j + 1))
            i = j + 1
            continue
        m = _BINARY.match(text, i)
        if m:
            tokens.append(_Tok("bin", m.group(0), m.group(0), i, m.end()))
            i = m.end()
            continue
        for sym in _SYMBOLS:
            if text.startswith(sym, i):
                tokens.append(_Tok("sym", sym, sym, i, i + len(sym)))
                i += len(sym)
                break
        else:
            issues.append((i, f"unexpected character {c!r}"))
            i += 1
    tokens.append(_Tok("eof", "", "", n, n))
    return _Lexed(tokens, "".join(out), issues, remarks, grammar)


# --------------------------------------------------------------------------
# Syntax tree: expressions
# --------------------------------------------------------------------------

#: Built-in functions (Part 11 clause 15).
BUILTIN_FUNCTIONS = frozenset(
    [
        "ABS",
        "ACOS",
        "ASIN",
        "ATAN",
        "BLENGTH",
        "COS",
        "EXISTS",
        "EXP",
        "FORMAT",
        "HIBOUND",
        "HIINDEX",
        "LENGTH",
        "LOBOUND",
        "LOG",
        "LOG2",
        "LOG10",
        "LOINDEX",
        "NVL",
        "ODD",
        "ROLESOF",
        "SIN",
        "SIZEOF",
        "SQRT",
        "TAN",
        "TYPEOF",
        "USEDIN",
        "VALUE",
        "VALUE_IN",
        "VALUE_UNIQUE",
    ]
)
#: Built-in procedures (clause 16).
BUILTIN_PROCEDURES = frozenset({"INSERT", "REMOVE"})
#: Built-in constants (clause 14) and logical literals.
BUILTIN_CONSTANTS = frozenset({"CONST_E", "PI", "SELF", "TRUE", "FALSE", "UNKNOWN"})

_RESERVED = (
    frozenset(
        [
            "ABSTRACT",
            "AGGREGATE",
            "ALIAS",
            "AND",
            "ANDOR",
            "ARRAY",
            "AS",
            "BAG",
            "BASED_ON",
            "BEGIN",
            "BINARY",
            "BOOLEAN",
            "BY",
            "CASE",
            "CONSTANT",
            "DERIVE",
            "DIV",
            "ELSE",
            "END",
            "END_ALIAS",
            "END_CASE",
            "END_CONSTANT",
            "END_ENTITY",
            "END_FUNCTION",
            "END_IF",
            "END_LOCAL",
            "END_PROCEDURE",
            "END_REPEAT",
            "END_RULE",
            "END_SCHEMA",
            "END_SUBTYPE_CONSTRAINT",
            "END_TYPE",
            "ENTITY",
            "ENUMERATION",
            "ESCAPE",
            "EXTENSIBLE",
            "FIXED",
            "FOR",
            "FROM",
            "FUNCTION",
            "GENERIC",
            "GENERIC_ENTITY",
            "IF",
            "IN",
            "INTEGER",
            "INVERSE",
            "LIKE",
            "LIST",
            "LOCAL",
            "LOGICAL",
            "MOD",
            "NOT",
            "NUMBER",
            "OF",
            "ONEOF",
            "OPTIONAL",
            "OR",
            "OTHERWISE",
            "PROCEDURE",
            "QUERY",
            "REAL",
            "REFERENCE",
            "RENAMED",
            "REPEAT",
            "RETURN",
            "RULE",
            "SCHEMA",
            "SELECT",
            "SET",
            "SKIP",
            "STRING",
            "SUBTYPE",
            "SUBTYPE_CONSTRAINT",
            "SUPERTYPE",
            "THEN",
            "TO",
            "TOTAL_OVER",
            "TYPE",
            "UNIQUE",
            "UNTIL",
            "USE",
            "VAR",
            "WHERE",
            "WHILE",
            "WITH",
            "XOR",
        ]
    )
    | BUILTIN_FUNCTIONS
    | BUILTIN_PROCEDURES
    | BUILTIN_CONSTANTS
)
_BUILTIN_NAMES = BUILTIN_FUNCTIONS | BUILTIN_PROCEDURES


@dataclass(frozen=True, slots=True)
class Literal_:
    """A literal: integer, real, string, binary, logical or `?`.

    Attributes:
        kind: `"int"`, `"real"`, `"str"`, `"bin"`, `"logical"` or `"indeterminate"`.
        value: The Python value (`bool | None` for logicals, `None` for `?`).
        pos: Source offset.
    """

    kind: Literal["int", "real", "str", "bin", "logical", "indeterminate"]
    value: int | float | str | bool | None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Name:
    """A simple reference: attribute, variable, parameter, constant, `SELF`...

    Attributes:
        name: The identifier as written.
        pos: Source offset.
    """

    name: str
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Call:
    """A function call or entity constructor `name(args)`.

    Attributes:
        name: The function or entity name.
        args: The actual parameters.
        pos: Source offset.
    """

    name: str
    args: tuple[Expr, ...]
    pos: int = 0


@dataclass(frozen=True, slots=True)
class AttributeQualifier:
    """`base.attribute` (also `type.enumeration_item`)."""

    base: Expr
    attribute: str
    pos: int = 0


@dataclass(frozen=True, slots=True)
class GroupQualifier:
    r"""`base\\entity` - the partial value of a supertype."""

    base: Expr
    entity: str
    pos: int = 0


@dataclass(frozen=True, slots=True)
class IndexQualifier:
    """`base[low]` or `base[low:high]`."""

    base: Expr
    low: Expr
    high: Expr | None = None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class UnaryOp:
    """`+x`, `-x`, `NOT x`."""

    op: str
    operand: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class BinaryOp:
    """Infix operators, `op` upper-cased (`AND`, `<=`, `:=:`, `||`, `IN`...)."""

    op: str
    left: Expr
    right: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Interval:
    """`{low op1 item op2 high}` with `op1`/`op2` in `<`, `<=`."""

    low: Expr
    op1: str
    item: Expr
    op2: str
    high: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Query:
    """`QUERY(variable <* aggregate | condition)`."""

    variable: str
    aggregate: Expr
    condition: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class AggregateInit:
    """`[e1, e2 : repeat, ...]`; each element is `(value, repetition or None)`."""

    elements: tuple[tuple[Expr, Expr | None], ...]
    pos: int = 0


type Expr = (
    Literal_
    | Name
    | Call
    | AttributeQualifier
    | GroupQualifier
    | IndexQualifier
    | UnaryOp
    | BinaryOp
    | Interval
    | Query
    | AggregateInit
)

# --------------------------------------------------------------------------
# Syntax tree: types
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SimpleType:
    """A built-in simple type.

    Attributes:
        name: `INTEGER`, `REAL`, `NUMBER`, `STRING`, `BINARY`, `BOOLEAN`,
            `LOGICAL`.
        width: `STRING(w)` / `BINARY(w)` width, or `REAL(p)` precision.
        fixed: Whether the width is `FIXED`.
        text: Normalised source text.
    """

    name: str
    width: Expr | None = None
    fixed: bool = False
    text: str = ""


@dataclass(frozen=True, slots=True)
class NamedType:
    """A reference to an entity or defined type (or a generic label)."""

    name: str
    text: str = ""
    pos: int = 0


@dataclass(frozen=True, slots=True)
class AggregationType:
    """`ARRAY|LIST|SET|BAG|AGGREGATE [lo:hi] OF [OPTIONAL] [UNIQUE] element`.

    Attributes:
        kind: The aggregation keyword.
        low: Lower bound expression (None when omitted).
        high: Upper bound expression (`?` is a `Literal_` of kind
            `"indeterminate"`; None when omitted).
        optional: `OF OPTIONAL` (ARRAY only).
        unique: `OF UNIQUE`.
        element: The element type.
        label: The type label of a generic `AGGREGATE:label`.
        text: Normalised source text.
    """

    kind: Literal["ARRAY", "LIST", "SET", "BAG", "AGGREGATE"]
    low: Expr | None
    high: Expr | None
    optional: bool
    unique: bool
    element: TypeNode
    label: str | None = None
    text: str = ""


@dataclass(frozen=True, slots=True)
class SelectType:
    """`[EXTENSIBLE [GENERIC_ENTITY]] SELECT [(items) | BASED_ON t [WITH (items)]]`."""

    items: tuple[str, ...]
    extensible: bool = False
    generic_entity: bool = False
    based_on: str | None = None
    text: str = ""


@dataclass(frozen=True, slots=True)
class EnumerationType:
    """`[EXTENSIBLE] ENUMERATION [OF (items) | BASED_ON t [WITH (items)]]`."""

    items: tuple[str, ...]
    extensible: bool = False
    based_on: str | None = None
    text: str = ""


@dataclass(frozen=True, slots=True)
class GenericType:
    """`GENERIC[:label]` or `GENERIC_ENTITY[:label]` (formal parameters)."""

    entity: bool
    label: str | None = None
    text: str = ""


type TypeNode = (
    SimpleType
    | NamedType
    | AggregationType
    | SelectType
    | EnumerationType
    | GenericType
)

# --------------------------------------------------------------------------
# Syntax tree: statements
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NullStmt:
    """`;`."""

    pos: int = 0


@dataclass(frozen=True, slots=True)
class Assignment:
    """`target := value;`."""

    target: Expr
    value: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class ProcedureCall:
    """`name(args);` - a user or built-in (`INSERT`, `REMOVE`) procedure."""

    name: str
    args: tuple[Expr, ...]
    pos: int = 0


@dataclass(frozen=True, slots=True)
class If:
    """`IF cond THEN ... [ELSE ...] END_IF;`."""

    condition: Expr
    then: tuple[Stmt, ...]
    otherwise: tuple[Stmt, ...] = ()
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Case:
    """`CASE selector OF labels : stmt; ... [OTHERWISE : stmt;] END_CASE;`."""

    selector: Expr
    actions: tuple[tuple[tuple[Expr, ...], Stmt], ...]
    otherwise: Stmt | None = None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Compound:
    """`BEGIN ... END;`."""

    body: tuple[Stmt, ...]
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Repeat:
    """`REPEAT [v := a TO b [BY c]] [WHILE w] [UNTIL u]; ... END_REPEAT;`."""

    body: tuple[Stmt, ...]
    variable: str | None = None
    start: Expr | None = None
    stop: Expr | None = None
    step: Expr | None = None
    while_: Expr | None = None
    until: Expr | None = None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Alias:
    """`ALIAS name FOR ref; ... END_ALIAS;`."""

    name: str
    target: Expr
    body: tuple[Stmt, ...]
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Return:
    """`RETURN [(value)];`."""

    value: Expr | None = None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Escape:
    """`ESCAPE;`."""

    pos: int = 0


@dataclass(frozen=True, slots=True)
class Skip:
    """`SKIP;`."""

    pos: int = 0


type Stmt = (
    NullStmt
    | Assignment
    | ProcedureCall
    | If
    | Case
    | Compound
    | Repeat
    | Alias
    | Return
    | Escape
    | Skip
)

# --------------------------------------------------------------------------
# Syntax tree: declarations
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SupertypeRef:
    """An entity named in a supertype expression."""

    name: str
    pos: int = 0


@dataclass(frozen=True, slots=True)
class OneOf:
    """`ONEOF(a, b, ...)`."""

    operands: tuple[SupertypeExpr, ...]


@dataclass(frozen=True, slots=True)
class AndExpr:
    """`a AND b`."""

    left: SupertypeExpr
    right: SupertypeExpr


@dataclass(frozen=True, slots=True)
class AndOrExpr:
    """`a ANDOR b`."""

    left: SupertypeExpr
    right: SupertypeExpr


type SupertypeExpr = SupertypeRef | OneOf | AndExpr | AndOrExpr


def supertype_names(expr: SupertypeExpr) -> Iterator[SupertypeRef]:
    """Yield every entity reference in a supertype expression.

    Args:
        expr: The expression.

    Yields:
        The `SupertypeRef` leaves, left to right.
    """
    match expr:
        case SupertypeRef():
            yield expr
        case OneOf(operands):
            for op in operands:
                yield from supertype_names(op)
        case AndExpr(left, right) | AndOrExpr(left, right):
            yield from supertype_names(left)
            yield from supertype_names(right)


@dataclass(frozen=True, slots=True)
class AttrRef:
    r"""An attribute name, possibly a redeclaration `SELF\\entity.attr [RENAMED new]`.

    Attributes:
        name: The attribute name (the base name for redeclarations).
        entity: The supertype named in `SELF\\entity.attr`, or None.
        renamed: The new name given with `RENAMED`, or None.
        pos: Source offset.
    """

    name: str
    entity: str | None = None
    renamed: str | None = None
    pos: int = 0

    @property
    def visible_name(self) -> str:
        """The name the attribute is referred to by in this entity."""
        return self.renamed or self.name


@dataclass(frozen=True, slots=True)
class DomainRule:
    """A labelled WHERE rule (or UNIQUE label carrier).

    Attributes:
        label: The rule label (synthesised as `WR<n>` if omitted).
        expr: The expression.
        text: Normalised source text of the expression.
        pos: Source offset.
    """

    label: str
    expr: Expr
    text: str
    pos: int = 0


@dataclass(frozen=True, slots=True)
class ExplicitAttr:
    """`a, b : [OPTIONAL] type;`."""

    names: tuple[AttrRef, ...]
    type: TypeNode
    optional: bool = False


@dataclass(frozen=True, slots=True)
class DerivedAttr:
    """`name : type := expr;` in a `DERIVE` clause."""

    target: AttrRef
    type: TypeNode
    expr: Expr
    text: str = ""


@dataclass(frozen=True, slots=True)
class InverseAttr:
    """`name : [SET|BAG [lo:hi] OF] entity FOR [entity.]attribute;`.

    Attributes:
        target: The inverse attribute's name (or redeclaration).
        aggregate: `"SET"`, `"BAG"` or None for a single instance.
        low: Lower bound (None when omitted).
        high: Upper bound (None when omitted or `?`).
        entity: The referencing entity.
        attribute: The referencing entity's attribute.
        attribute_entity: The entity qualifying the attribute (2004), or None.
    """

    target: AttrRef
    aggregate: Literal["SET", "BAG"] | None
    low: Expr | None
    high: Expr | None
    entity: str
    attribute: str
    attribute_entity: str | None = None


@dataclass(frozen=True, slots=True)
class UniqueRule:
    r"""`[label :] attr, SELF\\entity.attr, ...;` in a `UNIQUE` clause."""

    label: str
    attributes: tuple[AttrRef, ...]
    pos: int = 0


@dataclass(frozen=True, slots=True)
class EntityDecl:
    """An `ENTITY` declaration.

    Attributes:
        name: The entity name as written.
        abstract: `ABSTRACT` or `ABSTRACT SUPERTYPE`: not instantiable on
            its own.
        supertype_of: The `SUPERTYPE OF (...)` expression, or None.
        subtype_of: The `SUBTYPE OF (...)` names.
        explicit: Explicit attribute declarations.
        derived: `DERIVE` clause entries.
        inverse: `INVERSE` clause entries.
        unique: `UNIQUE` clause rules.
        where: `WHERE` rules.
        pos: Source offset.
        abstract_entity: `ABSTRACT` without `SUPERTYPE`: an abstract entity
            data type (Part 11 9.2.4, rule 164), whose attributes may be of
            generalized types; `abstract` is then True too. False for an
            abstract supertype (9.2.5.1). It has no `supertype_of`: rule 319
            makes the two forms exclusive.
    """

    name: str
    abstract: bool = False
    supertype_of: SupertypeExpr | None = None
    subtype_of: tuple[str, ...] = ()
    explicit: tuple[ExplicitAttr, ...] = ()
    derived: tuple[DerivedAttr, ...] = ()
    inverse: tuple[InverseAttr, ...] = ()
    unique: tuple[UniqueRule, ...] = ()
    where: tuple[DomainRule, ...] = ()
    pos: int = 0
    abstract_entity: bool = False


@dataclass(frozen=True, slots=True)
class TypeDecl:
    """A `TYPE` declaration with its domain rules."""

    name: str
    underlying: TypeNode
    where: tuple[DomainRule, ...] = ()
    pos: int = 0


@dataclass(frozen=True, slots=True)
class ConstantDecl:
    """One constant of a `CONSTANT` block."""

    name: str
    type: TypeNode
    value: Expr
    pos: int = 0


@dataclass(frozen=True, slots=True)
class Param:
    """A formal parameter group `[VAR] a, b : type`."""

    names: tuple[str, ...]
    type: TypeNode
    var: bool = False


@dataclass(frozen=True, slots=True)
class LocalVar:
    """A local variable group `a, b : type [:= init];`."""

    names: tuple[str, ...]
    type: TypeNode
    init: Expr | None = None


type Declaration = (
    EntityDecl | TypeDecl | FunctionDecl | ProcedureDecl | (SubtypeConstraintDecl)
)


@dataclass(frozen=True, slots=True)
class FunctionDecl:
    """A `FUNCTION`: parameters, return type, local declarations and body."""

    name: str
    params: tuple[Param, ...]
    return_type: TypeNode
    declarations: tuple[Declaration, ...] = ()
    constants: tuple[ConstantDecl, ...] = ()
    locals: tuple[LocalVar, ...] = ()
    body: tuple[Stmt, ...] = ()
    pos: int = 0


@dataclass(frozen=True, slots=True)
class ProcedureDecl:
    """A `PROCEDURE` (like a function, `VAR` parameters, no return type)."""

    name: str
    params: tuple[Param, ...]
    declarations: tuple[Declaration, ...] = ()
    constants: tuple[ConstantDecl, ...] = ()
    locals: tuple[LocalVar, ...] = ()
    body: tuple[Stmt, ...] = ()
    pos: int = 0


@dataclass(frozen=True, slots=True)
class RuleDecl:
    """A global `RULE name FOR (entities); ... WHERE ...; END_RULE;`."""

    name: str
    entities: tuple[str, ...]
    declarations: tuple[Declaration, ...] = ()
    constants: tuple[ConstantDecl, ...] = ()
    locals: tuple[LocalVar, ...] = ()
    body: tuple[Stmt, ...] = ()
    where: tuple[DomainRule, ...] = ()
    pos: int = 0


@dataclass(frozen=True, slots=True)
class SubtypeConstraintDecl:
    """A 2004 `SUBTYPE_CONSTRAINT name FOR entity; ...`."""

    name: str
    entity: str
    abstract: bool = False
    total_over: tuple[str, ...] = ()
    expr: SupertypeExpr | None = None
    pos: int = 0


@dataclass(frozen=True, slots=True)
class InterfaceSpec:
    """`USE FROM s (a, b AS c);` or `REFERENCE FROM s;`.

    Attributes:
        kind: `"USE"` or `"REFERENCE"`.
        schema: The source schema name.
        items: `(name, alias or None)` pairs; empty for the whole schema.
        pos: Source offset.
    """

    kind: Literal["USE", "REFERENCE"]
    schema: str
    items: tuple[tuple[str, str | None], ...] = ()
    pos: int = 0


@dataclass(slots=True)
class SchemaDecl:
    """A `SCHEMA` block (or the unnamed collection of bare declarations).

    Attributes:
        name: The schema name ("" for bare declarations).
        version: The schema version id string, if given.
        interfaces: `USE`/`REFERENCE FROM` specifications.
        constants: Constant declarations.
        entities: Entity declarations by upper-cased name.
        types: Type declarations by upper-cased name.
        functions: Function declarations by upper-cased name.
        procedures: Procedure declarations by upper-cased name.
        rules: Global rules by upper-cased name.
        subtype_constraints: `SUBTYPE_CONSTRAINT`s by upper-cased name.
        pos: Source offset.
    """

    name: str
    version: str | None = None
    interfaces: list[InterfaceSpec] = field(default_factory=list)
    constants: dict[str, ConstantDecl] = field(default_factory=dict)
    entities: dict[str, EntityDecl] = field(default_factory=dict)
    types: dict[str, TypeDecl] = field(default_factory=dict)
    functions: dict[str, FunctionDecl] = field(default_factory=dict)
    procedures: dict[str, ProcedureDecl] = field(default_factory=dict)
    rules: dict[str, RuleDecl] = field(default_factory=dict)
    subtype_constraints: dict[str, SubtypeConstraintDecl] = field(default_factory=dict)
    pos: int = 0

    def declared_names(self) -> dict[str, str]:
        """Map every upper-cased declared name to its kind."""
        names: dict[str, str] = {}
        for kind, table in (
            ("constant", self.constants),
            ("entity", self.entities),
            ("type", self.types),
            ("function", self.functions),
            ("procedure", self.procedures),
            ("rule", self.rules),
            ("subtype_constraint", self.subtype_constraints),
        ):
            for key in table:
                names.setdefault(key, kind)
        return names


@dataclass(slots=True)
class ExpressFile:
    """The result of `parse_express`.

    Attributes:
        schemas: The schemas, in source order.
        issues: Syntax problems (each skipped one declaration).
        text: The source text (for line/column lookup).
        remarks: Every remark, in source order (see `remark_target`).
    """

    schemas: list[SchemaDecl]
    issues: list[ExpressIssue]
    text: str = ""
    remarks: list[Remark] = field(default_factory=list)
    # Per-schema visible names, built once by the checkers (see `_visible`).
    _visible_cache: dict[int, _Visible] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _known_cache: dict[int, _Visible] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Per-schema names other schemas can interface from it (see `_exported`).
    _exported_cache: dict[int, _Visible] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def schema(self, name: str) -> SchemaDecl | None:
        """Find a schema by (case-insensitive) name."""
        return next((s for s in self.schemas if s.name.upper() == name.upper()), None)

    def line_col(self, pos: int) -> tuple[int, int]:
        """1-based line and column of a source offset."""
        line = self.text.count("\n", 0, pos) + 1
        return line, pos - self.text.rfind("\n", 0, pos)

    def remark_target(self, remark: Remark) -> tuple[str, ...] | None:
        """The item a tagged remark is about (Part 11 7.1.6.3).

        The tag is resolved from the scope the remark appears in outwards:
        the declaration before it (`"attr"` inside an entity), its schema
        (`"entity.attr"`), then the file (`"schema.entity.attr"`). Declarations
        record where they start, not where they end, so a remark between
        two declarations is first tried against the one before it.

        Args:
            remark: One of `remarks`.

        Returns:
            The upper-cased path (`("SCHEMA", "ENTITY", "ATTR")`), or None for
            an untagged remark or a tag naming nothing in the file.
        """
        if not remark.tag:
            return None
        tag = tuple(t.upper() for t in remark.tag)
        before = [s for s in self.schemas if s.pos <= remark.pos]
        candidates: list[tuple[str, ...]] = []
        if before:
            schema = before[-1]
            decls = [d for d in _declarations(schema) if d.pos <= remark.pos]
            if decls:
                inner = max(decls, key=lambda d: d.pos)
                candidates.append((schema.name.upper(), inner.name.upper(), *tag))
            candidates.append((schema.name.upper(), *tag))
        candidates.append(tag)
        return next((c for c in candidates if self._names(c)), None)

    def remarks_on(self, *path: str) -> list[Remark]:
        """The tagged remarks about an item, e.g. `remarks_on("s", "e", "a")`."""
        key = tuple(p.upper() for p in path)
        return [r for r in self.remarks if r.tag and self.remark_target(r) == key]

    def _names(self, path: tuple[str, ...]) -> bool:
        """Whether `(schema[, declaration[, item]])` names something."""
        schema = self.schema(path[0])
        if schema is None or len(path) > 3:
            return False
        if len(path) == 1:
            return True
        decl = next(
            (d for d in _declarations(schema) if d.name.upper() == path[1]), None
        )
        if decl is None:
            return False
        return len(path) == 2 or path[2] in _item_names(decl)


def _declarations(
    schema: SchemaDecl,
) -> Iterator[Declaration | ConstantDecl | RuleDecl]:
    yield from schema.constants.values()
    yield from schema.entities.values()
    yield from schema.types.values()
    yield from schema.functions.values()
    yield from schema.procedures.values()
    yield from schema.rules.values()
    yield from schema.subtype_constraints.values()


def _item_names(decl: Declaration | ConstantDecl | RuleDecl) -> set[str]:
    """Upper-cased names a remark tag can reach inside a declaration."""
    names: set[str] = set()
    match decl:
        case EntityDecl():
            for e in decl.explicit:
                names.update((a.renamed or a.name).upper() for a in e.names)
            names.update(
                (d.target.renamed or d.target.name).upper() for d in decl.derived
            )
            names.update(
                (i.target.renamed or i.target.name).upper() for i in decl.inverse
            )
            names.update(u.label.upper() for u in decl.unique)
            names.update(w.label.upper() for w in decl.where)
        case TypeDecl():
            if isinstance(decl.underlying, EnumerationType):
                names.update(i.upper() for i in decl.underlying.items)
            names.update(w.label.upper() for w in decl.where)
        case FunctionDecl() | ProcedureDecl() | RuleDecl():
            if not isinstance(decl, RuleDecl):
                names.update(n.upper() for p in decl.params for n in p.names)
            names.update(n.upper() for v in decl.locals for n in v.names)
            names.update(c.name.upper() for c in decl.constants)
            names.update(d.name.upper() for d in decl.declarations)
            if isinstance(decl, RuleDecl):
                names.update(w.label.upper() for w in decl.where)
        case _:
            pass  # constants and subtype constraints have no named parts
    return names


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


class _Error(Exception):
    def __init__(self, message: str, pos: int) -> None:
        super().__init__(message)
        self.pos = pos


_DECL_END = {
    "ENTITY": "END_ENTITY",
    "TYPE": "END_TYPE",
    "FUNCTION": "END_FUNCTION",
    "PROCEDURE": "END_PROCEDURE",
    "RULE": "END_RULE",
    "CONSTANT": "END_CONSTANT",
    "SUBTYPE_CONSTRAINT": "END_SUBTYPE_CONSTRAINT",
}
# Where a broken declaration item stops being skipped: a clause starts or the
# declaration (or a new one) ends or begins.
_ITEM_STOPS = (
    "DERIVE", "INVERSE", "UNIQUE", "WHERE", "END_LOCAL", "END_SCHEMA",
    *_DECL_END, *_DECL_END.values(),
)  # fmt: skip
_SIMPLE_TYPES = frozenset(
    {"INTEGER", "REAL", "NUMBER", "STRING", "BINARY", "BOOLEAN", "LOGICAL"}
)
_AGGREGATES: dict[str, Literal["ARRAY", "LIST", "SET", "BAG", "AGGREGATE"]] = {
    "ARRAY": "ARRAY",
    "LIST": "LIST",
    "SET": "SET",
    "BAG": "BAG",
    "AGGREGATE": "AGGREGATE",
}
# Simple types without a width or precision, and the rules saying so.
_NO_WIDTH = {"INTEGER": 241, "NUMBER": 261, "BOOLEAN": 182, "LOGICAL": 256}
_REL_OPS = frozenset({"<", ">", "<=", ">=", "<>", "=", ":<>:", ":=:", "IN", "LIKE"})
_ADD_OPS = frozenset({"+", "-", "OR", "XOR"})
_MUL_OPS = frozenset({"*", "/", "DIV", "MOD", "AND", "||"})


class _Parser:
    def __init__(self, lexed: _Lexed, text: str, strict: bool) -> None:
        self.toks = lexed.tokens
        self.blanked = lexed.blanked
        self.text = text
        self.strict = strict
        self.i = 0
        self.issues: list[tuple[int, str]] = list(lexed.issues)
        self.duplicates: list[tuple[int, str]] = []
        self.warnings: list[tuple[int, str]] = []
        self.grammar: list[tuple[int, str]] = list(lexed.grammar)
        # Where each schema body is in rule 295's order: 0 = interfaces,
        # 1 = after the constant block, 2 = after a declaration or rule.
        self.phase: dict[int, int] = {}
        # per schema (by id): every name it declares -> the kind (10.1 b)
        self.names: dict[int, dict[str, str]] = {}

    def deviation(self, pos: int, rule: int, message: str) -> None:
        """Record a construct the parser accepts but Annex A does not."""
        self.grammar.append((pos, _annex_a(rule, message)))

    # -- token helpers ----------------------------------------------------
    @property
    def tok(self) -> _Tok:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> _Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, *words: str) -> bool:
        t = self.tok
        return t.kind in ("id", "sym") and t.up in words

    def accept(self, *words: str) -> bool:
        if self.at(*words):
            self.i += 1
            return True
        return False

    def expect(self, word: str) -> _Tok:
        if not self.at(word):
            raise self.error(f"expected {word!r}")
        t = self.tok
        self.i += 1
        return t

    def error(self, message: str) -> _Error:
        t = self.tok
        found = "end of input" if t.kind == "eof" else repr(t.text)
        return _Error(f"{message}, found {found}", t.pos)

    def ident(self) -> str:
        t = self.tok
        if t.kind == "id" and t.up in _BUILTIN_NAMES:
            # Reserved in Part 11, but harmless to accept (older tools did);
            # flagged as a warning rather than skipping the declaration.
            self.warnings.append((t.pos, f"{t.text!r} is a reserved word"))
        elif t.kind != "id" or t.up in _RESERVED:
            raise self.error("expected an identifier")
        self.i += 1
        return t.text

    def decl_name(self) -> str:
        """A declaration's own name: reserved words are tolerated (warned).

        The position right after `ENTITY`, `TYPE` etc. is unambiguous, so a
        schema naming an entity `fixed` still loads.
        """
        t = self.tok
        if t.kind == "id" and t.up in _RESERVED and t.up not in _BUILTIN_NAMES:
            self.warnings.append((t.pos, f"{t.text!r} is a reserved word"))
            self.i += 1
            return t.text
        return self.ident()

    def any_name(self) -> str:
        """An identifier, reserved words allowed (attribute after '.')."""
        t = self.tok
        if t.kind != "id":
            raise self.error("expected a name")
        self.i += 1
        return t.text

    def text_since(self, start: int) -> str:
        if self.i <= start:
            return ""
        a = self.toks[start].pos
        b = self.toks[self.i - 1].end
        return " ".join(self.blanked[a:b].split())

    # -- top level --------------------------------------------------------
    def parse_file(self) -> list[SchemaDecl]:
        schemas: list[SchemaDecl] = []
        bare: SchemaDecl | None = None
        while self.tok.kind != "eof":
            if self.at("SCHEMA"):
                schema = self.schema()
                if any(s.name.upper() == schema.name.upper() for s in schemas):
                    # 10.3.13: schema identifiers share the universal scope
                    self.duplicates.append(
                        (schema.pos, f"schema {schema.name!r} is declared twice")
                    )
                schemas.append(schema)
                continue
            if bare is None:
                bare = SchemaDecl("", pos=self.tok.pos)
                schemas.append(bare)
            self.schema_item(bare)
        return schemas

    def schema(self) -> SchemaDecl:
        start = self.tok.pos
        self.expect("SCHEMA")
        try:
            name = self.ident()
            version = None
            if self.tok.kind == "str":
                version = self.tok.text
                self.i += 1
            self.expect(";")
        except _Error as exc:
            self.record(exc)
            self.skip_to(";")
            name, version = "", None
        decl = SchemaDecl(name, version, pos=start)
        while not self.at("END_SCHEMA") and self.tok.kind != "eof":
            self.schema_item(decl)
        if self.accept("END_SCHEMA"):
            if not self.accept(";"):
                self.record(self.error("expected ';' after END_SCHEMA"))
        else:
            self.record(self.error("missing END_SCHEMA"))
        return decl

    def record(self, exc: _Error) -> None:
        if self.strict:
            raise exc
        self.issues.append((exc.pos, str(exc)))

    def skip_to(self, sym: str) -> None:
        while self.tok.kind != "eof" and not self.at(sym):
            self.i += 1
        self.accept(sym)

    def item[T](self, parse: Callable[[], T], out: list[T]) -> None:
        """Parse one `;`-terminated item of a declaration into `out`.

        On a syntax error the item alone is skipped (up to its `;`), so one
        bad attribute or rule does not lose its whole declaration. When no
        item boundary can be found, the error goes up to the declaration.
        """
        start, noted = self.i, len(self.grammar)
        try:
            out.append(parse())
        except _Error as exc:
            if self.strict:
                raise
            self.i = start
            del self.grammar[noted:]  # the item is skipped, not read
            self.skip_item()
            if self.i == start or self.tok.kind == "eof" or self.at("END_SCHEMA"):
                raise
            self.record(exc)

    def skip_item(self) -> None:
        """Skip to after the next `;`, or to a clause keyword.

        Brackets are not counted: the items recovered this way (attributes,
        rules, constants, locals) hold no `;` inside brackets, and an
        unbalanced bracket is a likely error in the first place.
        """
        while self.tok.kind != "eof" and not self.at(*_ITEM_STOPS):
            semicolon = self.at(";")
            self.i += 1
            if semicolon:
                return

    def recover(self, keyword: str) -> None:
        """Skip past the END_<keyword> ';' closing the current declaration."""
        end = _DECL_END.get(keyword)
        depth = 1
        while self.tok.kind != "eof":
            if end and self.at(keyword) and keyword != "CONSTANT":
                depth += 1
            elif end and self.at(end):
                depth -= 1
                self.i += 1
                if depth == 0:
                    self.accept(";")
                    return
                continue
            elif not end and self.at(";"):
                self.i += 1
                return
            elif self.at("END_SCHEMA"):
                return
            self.i += 1

    def schema_item(self, schema: SchemaDecl) -> None:
        keyword = self.tok.up if self.tok.kind == "id" else ""
        start = self.i
        self.schema_order(schema, keyword)
        noted = len(self.grammar)
        try:
            match keyword:
                case "USE" | "REFERENCE":
                    schema.interfaces.append(self.interface())
                case "CONSTANT":
                    for c in self.constant_block():
                        self.declare(schema, "a constant", schema.constants, c)
                case "ENTITY":
                    e = self.entity()
                    self.declare(schema, "an entity", schema.entities, e)
                case "TYPE":
                    t = self.type_decl()
                    self.declare(schema, "a type", schema.types, t)
                case "FUNCTION":
                    f = self.function()
                    self.declare(schema, "a function", schema.functions, f)
                case "PROCEDURE":
                    p = self.procedure()
                    self.declare(schema, "a procedure", schema.procedures, p)
                case "RULE":
                    r = self.rule()
                    self.declare(schema, "a rule", schema.rules, r)
                case "SUBTYPE_CONSTRAINT":
                    sc = self.subtype_constraint()
                    self.declare(
                        schema, "a subtype constraint", schema.subtype_constraints, sc
                    )
                case _:
                    raise self.error("expected a declaration")
        except _Error as exc:
            self.record(exc)
            del self.grammar[noted:]  # the declaration is skipped, not read
            # Resume after the broken declaration (or the next ';' for junk).
            self.i = start + 1
            self.recover(keyword if keyword in _DECL_END else "")

    def schema_order(self, schema: SchemaDecl, keyword: str) -> None:
        """Warn about a schema item out of rule 295's order.

        A schema body is interfaces, then at most one constant block, then
        declarations and rules.
        """
        phase = self.phase.get(id(schema), 0)
        match keyword:
            case "USE" | "REFERENCE":
                if phase:
                    self.deviation(
                        self.tok.pos, 295, "interface specifications come first"
                    )
            case "CONSTANT":
                if phase:
                    self.deviation(
                        self.tok.pos,
                        295,
                        "a schema has at most one constant block, before its "
                        "declarations",
                    )
                phase = max(phase, 1)
            case _:
                phase = 2
        self.phase[id(schema)] = phase

    def declare[
        T: (
            ConstantDecl,
            EntityDecl,
            TypeDecl,
            FunctionDecl,
            ProcedureDecl,
            RuleDecl,
            SubtypeConstraintDecl,
        )
    ](self, schema: SchemaDecl, kind: str, table: dict[str, T], decl: T) -> None:
        """Add a schema-level declaration; one name per schema scope (10.1 b).

        A name already used by a declaration of another kind is reported but
        kept, so that references to either still resolve.
        """
        names = self.names.setdefault(id(schema), {})
        other = names.get(decl.name.upper())
        if other is not None and other != kind:
            self.duplicates.append(
                (
                    decl.pos,
                    f"{decl.name!r} is declared as {other} and as {kind} "
                    "in one schema (10.1 b)",
                )
            )
        names.setdefault(decl.name.upper(), kind)
        self.add(table, decl.name, decl, decl.pos)

    def add[T](self, table: dict[str, T], name: str, decl: T, pos: int) -> None:
        key = name.upper()
        if key in table:
            self.duplicates.append((pos, f"{name!r} is declared more than once"))
            return
        table[key] = decl

    # -- interfaces and constants -------------------------------------------
    def interface(self) -> InterfaceSpec:
        pos = self.tok.pos
        kind: Literal["USE", "REFERENCE"] = "USE" if self.accept("USE") else "REFERENCE"
        if kind == "REFERENCE":
            self.expect("REFERENCE")
        self.expect("FROM")
        schema = self.ident()
        items: list[tuple[str, str | None]] = []
        if self.accept("("):
            while True:
                name = self.ident()
                alias = self.ident() if self.accept("AS") else None
                items.append((name, alias))
                if not self.accept(","):
                    break
            self.expect(")")
        self.expect(";")
        return InterfaceSpec(kind, schema, tuple(items), pos)

    def constant_block(self) -> list[ConstantDecl]:
        pos = self.expect("CONSTANT").pos
        out: list[ConstantDecl] = []
        self.nonempty(pos, 195, "CONSTANT")
        while not self.at("END_CONSTANT"):
            self.item(self.constant, out)
        self.expect("END_CONSTANT")
        self.expect(";")
        return out

    def constant(self) -> ConstantDecl:
        pos = self.tok.pos
        name = self.ident()
        self.expect(":")
        type_ = self.type_spec(instantiable=194)
        self.expect(":=")
        value = self.expression()
        self.expect(";")
        return ConstantDecl(name, type_, value, pos)

    def nonempty(self, pos: int, rule: int, clause: str, *ends: str) -> None:
        """Warn when a clause that needs at least one item is empty.

        Args:
            pos: Where the clause starts.
            rule: The Annex A rule requiring an item.
            clause: The clause's name, for the message.
            *ends: What may follow the clause; by default its `END_` keyword.
        """
        if self.at(*(ends or (f"END_{clause}",))):
            self.deviation(pos, rule, f"empty {clause} clause")

    def clause(self, keyword: str, rule: int, *ends: str) -> bool:
        """Accept a clause keyword, warning if the clause is empty.

        Args:
            keyword: The clause keyword (`DERIVE`, `LOCAL`, ...).
            rule: The Annex A rule requiring an item.
            *ends: What may follow the clause (see `nonempty`).

        Returns:
            Whether the clause starts here.
        """
        if not self.at(keyword):
            return False
        pos = self.tok.pos
        self.i += 1
        self.nonempty(pos, rule, keyword, *ends)
        return True

    # -- entities ---------------------------------------------------------
    def entity(self) -> EntityDecl:
        pos = self.tok.pos
        self.expect("ENTITY")
        name = self.decl_name()
        abstract = abstract_entity = False
        supertype_of: SupertypeExpr | None = None
        subtype_of: tuple[str, ...] = ()
        if self.accept("ABSTRACT"):
            abstract = True
            if not self.accept("SUPERTYPE"):
                abstract_entity = True  # rule 164, not 166
            elif self.accept("OF"):
                supertype_of = self.paren_supertype_expr()
        elif self.accept("SUPERTYPE"):
            self.expect("OF")
            supertype_of = self.paren_supertype_expr()
        if self.accept("SUBTYPE"):
            self.expect("OF")
            self.expect("(")
            names = [self.ident()]
            while self.accept(","):
                names.append(self.ident())
            self.expect(")")
            subtype_of = tuple(names)
        self.expect(";")
        explicit: list[ExplicitAttr] = []
        while not self.at("DERIVE", "INVERSE", "UNIQUE", "WHERE", "END_ENTITY"):
            self.item(self.explicit_attr, explicit)
        derived: list[DerivedAttr] = []
        if self.clause("DERIVE", 201, "INVERSE", "UNIQUE", "WHERE", "END_ENTITY"):
            while not self.at("INVERSE", "UNIQUE", "WHERE", "END_ENTITY"):
                self.item(self.derived_attr, derived)
        inverse: list[InverseAttr] = []
        if self.clause("INVERSE", 249, "UNIQUE", "WHERE", "END_ENTITY"):
            while not self.at("UNIQUE", "WHERE", "END_ENTITY"):
                self.item(self.inverse_attr, inverse)
        unique: list[UniqueRule] = []
        if self.clause("UNIQUE", 333, "WHERE", "END_ENTITY"):
            n = 0  # unlabelled rules are numbered by position, failed ones too
            while not self.at("WHERE", "END_ENTITY"):
                n += 1
                self.item(functools.partial(self.unique_rule, n), unique)
        where = self.where_clause() if self.at("WHERE") else []
        self.expect("END_ENTITY")
        self.expect(";")
        return EntityDecl(
            name,
            abstract,
            supertype_of,
            subtype_of,
            tuple(explicit),
            tuple(derived),
            tuple(inverse),
            tuple(unique),
            tuple(where),
            pos,
            abstract_entity,
        )

    def paren_supertype_expr(self) -> SupertypeExpr:
        self.expect("(")
        expr = self.supertype_expr()
        self.expect(")")
        return expr

    def supertype_expr(self) -> SupertypeExpr:
        node = self.supertype_factor()
        while self.accept("ANDOR"):
            node = AndOrExpr(node, self.supertype_factor())
        return node

    def supertype_factor(self) -> SupertypeExpr:
        node = self.supertype_term()
        while self.accept("AND"):
            node = AndExpr(node, self.supertype_term())
        return node

    def supertype_term(self) -> SupertypeExpr:
        if self.accept("ONEOF"):
            self.expect("(")
            ops = [self.supertype_expr()]
            while self.accept(","):
                ops.append(self.supertype_expr())
            self.expect(")")
            return OneOf(tuple(ops))
        if self.accept("("):
            expr = self.supertype_expr()
            self.expect(")")
            return expr
        pos = self.tok.pos
        return SupertypeRef(self.ident(), pos)

    def attr_decl(self) -> AttrRef:
        r"""`name` or `SELF\\entity.attr [RENAMED new]`."""
        pos = self.tok.pos
        if self.at("SELF") and self.peek().up == "\\":
            self.i += 2
            entity = self.ident()
            self.expect(".")
            name = self.any_name()
            renamed = self.ident() if self.accept("RENAMED") else None
            return AttrRef(name, entity, renamed, pos)
        return AttrRef(self.ident(), pos=pos)

    def explicit_attr(self) -> ExplicitAttr:
        names = [self.attr_decl()]
        while self.accept(","):
            names.append(self.attr_decl())
        self.expect(":")
        optional = self.accept("OPTIONAL")
        type_ = self.type_spec()
        self.expect(";")
        return ExplicitAttr(tuple(names), type_, optional)

    def derived_attr(self) -> DerivedAttr:
        target = self.attr_decl()
        self.expect(":")
        type_ = self.type_spec()
        self.expect(":=")
        start = self.i
        expr = self.expression()
        text = self.text_since(start)
        self.expect(";")
        return DerivedAttr(target, type_, expr, text)

    def inverse_attr(self) -> InverseAttr:
        target = self.attr_decl()
        self.expect(":")
        aggregate: Literal["SET", "BAG"] | None = None
        low: Expr | None = None
        high: Expr | None = None
        if self.at("SET", "BAG"):
            aggregate = "SET" if self.tok.up == "SET" else "BAG"
            self.i += 1
            if self.at("["):
                low, high = self.bound_spec()
            self.expect("OF")
        entity = self.ident()
        self.expect("FOR")
        attribute_entity = None
        first = self.ident()
        if self.accept("."):
            attribute_entity, attribute = first, self.any_name()
        else:
            attribute = first
        self.expect(";")
        return InverseAttr(
            target, aggregate, low, high, entity, attribute, attribute_entity
        )

    def unique_rule(self, n: int) -> UniqueRule:
        pos = self.tok.pos
        label = f"UR{n}"
        if self.tok.kind == "id" and self.peek().up == ":":
            label = self.ident()
            self.expect(":")
        attrs = [self.attr_decl()]
        while self.accept(","):
            attrs.append(self.attr_decl())
        for a in attrs:
            if a.renamed is not None:
                self.deviation(a.pos, 334, "RENAMED in a UNIQUE rule")
        self.expect(";")
        return UniqueRule(label, tuple(attrs), pos)

    def where_clause(self) -> list[DomainRule]:
        pos = self.expect("WHERE").pos
        rules: list[DomainRule] = []
        ends = ("END_ENTITY", "END_TYPE", "END_RULE", "END_SUBTYPE_CONSTRAINT")
        self.nonempty(pos, 338, "WHERE", *ends)
        n = 0  # unlabelled rules are numbered by position, failed ones too
        while self.tok.kind != "eof" and not self.at(*ends):
            n += 1
            self.item(functools.partial(self.domain_rule, n), rules)
        return rules

    def domain_rule(self, n: int) -> DomainRule:
        pos = self.tok.pos
        label = f"WR{n}"
        if self.tok.kind == "id" and self.peek().up == ":":
            label = self.ident()
            self.expect(":")
        start = self.i
        expr = self.expression()
        text = self.text_since(start)
        self.expect(";")
        return DomainRule(label, expr, text, pos)

    # -- types ------------------------------------------------------------
    def type_decl(self) -> TypeDecl:
        pos = self.tok.pos
        self.expect("TYPE")
        name = self.decl_name()
        self.expect("=")
        underlying = self.underlying_type()
        self.expect(";")
        where = self.where_clause() if self.at("WHERE") else []
        self.expect("END_TYPE")
        self.expect(";")
        return TypeDecl(name, underlying, tuple(where), pos)

    def underlying_type(self) -> TypeNode:
        start = self.i
        extensible = self.accept("EXTENSIBLE")
        generic_entity = extensible and self.accept("GENERIC_ENTITY")
        if self.accept("SELECT"):
            items: list[str] = []
            based_on = None
            if self.accept("("):
                items = self.id_list_rest()
            elif self.accept("BASED_ON"):
                based_on = self.ident()
                if self.accept("WITH"):
                    self.expect("(")
                    items = self.id_list_rest()
            return SelectType(
                tuple(items),
                extensible,
                generic_entity,
                based_on,
                self.text_since(start),
            )
        if self.at("ENUMERATION"):
            if generic_entity:
                self.deviation(
                    self.tok.pos, 213, "GENERIC_ENTITY applies only to a SELECT"
                )
            self.i += 1
            items = []
            based_on = None
            if self.accept("OF"):
                self.expect("(")
                items = self.id_list_rest()
            elif self.accept("BASED_ON"):
                based_on = self.ident()
                if self.accept("WITH"):
                    self.expect("(")
                    items = self.id_list_rest()
            return EnumerationType(
                tuple(items), extensible, based_on, self.text_since(start)
            )
        if extensible:
            raise self.error("expected SELECT or ENUMERATION after EXTENSIBLE")
        return self.type_spec(instantiable=332)

    def id_list_rest(self) -> list[str]:
        """Identifiers up to and including the closing ')' (after '(')."""
        items = [self.ident()]
        while self.accept(","):
            items.append(self.ident())
        self.expect(")")
        return items

    def bound_spec(self) -> tuple[Expr, Expr]:
        self.expect("[")
        low = self.simple_expression()
        self.expect(":")
        high = self.simple_expression()
        self.expect("]")
        return low, high

    def type_spec(self, instantiable: int | None = None) -> TypeNode:
        """Any instantiable, aggregation or parameter (generalized) type.

        Args:
            instantiable: Where only an instantiable type is allowed (an
                underlying type, a constant's type), the Annex A rule saying
                so: generalized types and unbounded arrays are then accepted
                with a warning citing it.
        """
        start = self.i
        t = self.tok
        if t.kind == "id" and t.up in _SIMPLE_TYPES:
            self.i += 1
            width: Expr | None = None
            fixed = False
            if self.at("("):
                if t.up in _NO_WIDTH:
                    self.deviation(
                        self.tok.pos, _NO_WIDTH[t.up], f"{t.up} takes no width"
                    )
                self.i += 1
                width = self.simple_expression()
                self.expect(")")
                if t.up in ("STRING", "BINARY"):
                    fixed = self.accept("FIXED")
            return SimpleType(t.up, width, fixed, self.text_since(start))
        if t.kind == "id" and t.up in _AGGREGATES:
            self.i += 1
            kind = _AGGREGATES[t.up]
            label = None
            low: Expr | None = None
            high: Expr | None = None
            if kind == "AGGREGATE":
                if instantiable:
                    self.deviation(t.pos, instantiable, "AGGREGATE is not instantiable")
                if self.accept(":"):
                    label = self.ident()
            elif self.at("["):
                low, high = self.bound_spec()
            elif kind == "ARRAY" and instantiable:
                self.deviation(t.pos, 175, "an instantiable ARRAY needs bounds")
            self.expect("OF")
            optional = kind == "ARRAY" and self.accept("OPTIONAL")
            unique = kind in ("ARRAY", "LIST") and self.accept("UNIQUE")
            # rules 175/180/250/303: an instantiable aggregate's elements are
            # instantiable too (rule 240)
            element = self.type_spec(240 if instantiable else None)
            return AggregationType(
                kind,
                low,
                high,
                optional,
                unique,
                element,
                label,
                self.text_since(start),
            )
        if t.kind == "id" and t.up in ("GENERIC", "GENERIC_ENTITY"):
            if instantiable:
                self.deviation(t.pos, instantiable, f"{t.up} is not instantiable")
            self.i += 1
            label = self.ident() if self.accept(":") else None
            return GenericType(t.up == "GENERIC_ENTITY", label, self.text_since(start))
        pos = t.pos
        name = self.ident()
        return NamedType(name, self.text_since(start), pos)

    # -- algorithms ---------------------------------------------------------
    def formal_params(self, function: bool = False) -> list[Param]:
        params: list[Param] = []
        if self.accept("("):
            while True:
                if function and self.at("VAR"):
                    self.deviation(
                        self.tok.pos, 221, "VAR parameters belong to procedures"
                    )
                var = self.accept("VAR")
                names = [self.ident()]
                while self.accept(","):
                    names.append(self.ident())
                self.expect(":")
                params.append(Param(tuple(names), self.type_spec(), var))
                if not self.accept(";"):
                    break
            self.expect(")")
        return params

    def algorithm_head(
        self,
    ) -> tuple[list[Declaration], list[ConstantDecl], list[LocalVar]]:
        decls: list[Declaration] = []
        while self.at("ENTITY", "TYPE", "FUNCTION", "PROCEDURE", "SUBTYPE_CONSTRAINT"):
            match self.tok.up:
                case "ENTITY":
                    decls.append(self.entity())
                case "TYPE":
                    decls.append(self.type_decl())
                case "FUNCTION":
                    decls.append(self.function())
                case "PROCEDURE":
                    decls.append(self.procedure())
                case _:
                    decls.append(self.subtype_constraint())
        constants = self.constant_block() if self.at("CONSTANT") else []
        locals_: list[LocalVar] = []
        if self.clause("LOCAL", 252):
            while not self.at("END_LOCAL"):
                self.item(self.local_var, locals_)
            self.expect("END_LOCAL")
            self.expect(";")
        return decls, constants, locals_

    def local_var(self) -> LocalVar:
        names = [self.ident()]
        while self.accept(","):
            names.append(self.ident())
        self.expect(":")
        type_ = self.type_spec()
        init = self.expression() if self.accept(":=") else None
        self.expect(";")
        return LocalVar(tuple(names), type_, init)

    def function(self) -> FunctionDecl:
        pos = self.tok.pos
        self.expect("FUNCTION")
        name = self.decl_name()
        params = self.formal_params(function=True)
        self.expect(":")
        return_type = self.type_spec()
        self.expect(";")
        decls, constants, locals_ = self.algorithm_head()
        body = self.statements_until("END_FUNCTION")
        if not body:
            self.deviation(pos, 220, "a function needs at least one statement")
        self.expect("END_FUNCTION")
        self.expect(";")
        return FunctionDecl(
            name, tuple(params), return_type, tuple(decls), tuple(constants),
            tuple(locals_), tuple(body), pos,
        )  # fmt: skip

    def procedure(self) -> ProcedureDecl:
        pos = self.tok.pos
        self.expect("PROCEDURE")
        name = self.decl_name()
        params = self.formal_params()
        self.expect(";")
        decls, constants, locals_ = self.algorithm_head()
        body = self.statements_until("END_PROCEDURE")
        self.expect("END_PROCEDURE")
        self.expect(";")
        return ProcedureDecl(
            name, tuple(params), tuple(decls), tuple(constants), tuple(locals_),
            tuple(body), pos,
        )  # fmt: skip

    def rule(self) -> RuleDecl:
        pos = self.tok.pos
        self.expect("RULE")
        name = self.decl_name()
        self.expect("FOR")
        self.expect("(")
        entities = self.id_list_rest()
        self.expect(";")
        decls, constants, locals_ = self.algorithm_head()
        body = self.statements_until("WHERE", "END_RULE")
        if not self.at("WHERE"):
            self.deviation(pos, 291, "a rule needs a WHERE clause")
        where = self.where_clause() if self.at("WHERE") else []
        self.expect("END_RULE")
        self.expect(";")
        return RuleDecl(
            name, tuple(entities), tuple(decls), tuple(constants), tuple(locals_),
            tuple(body), tuple(where), pos,
        )  # fmt: skip

    def subtype_constraint(self) -> SubtypeConstraintDecl:
        pos = self.tok.pos
        self.expect("SUBTYPE_CONSTRAINT")
        name = self.decl_name()
        self.expect("FOR")
        entity = self.ident()
        self.expect(";")
        abstract = False
        total_over: list[str] = []
        expr: SupertypeExpr | None = None
        if self.at("ABSTRACT"):
            at = self.expect("ABSTRACT").pos
            if not self.accept("SUPERTYPE"):  # as in Annex B, example 3
                self.deviation(at, 165, "ABSTRACT without SUPERTYPE")
            self.expect(";")
            abstract = True
        if self.accept("TOTAL_OVER"):
            self.expect("(")
            total_over = self.id_list_rest()
            self.expect(";")
        if not self.at("END_SUBTYPE_CONSTRAINT"):
            expr = self.supertype_expr()
            self.expect(";")
        self.expect("END_SUBTYPE_CONSTRAINT")
        self.expect(";")
        return SubtypeConstraintDecl(
            name, entity, abstract, tuple(total_over), expr, pos
        )

    # -- statements -------------------------------------------------------
    def statements_until(self, *ends: str) -> list[Stmt]:
        out: list[Stmt] = []
        while not self.at(*ends):
            if self.tok.kind == "eof":
                raise self.error(f"expected {' or '.join(ends)}")
            out.append(self.statement())
        return out

    def statement(self) -> Stmt:
        pos = self.tok.pos
        if self.accept(";"):
            return NullStmt(pos)
        match self.tok.up if self.tok.kind == "id" else "":
            case "ALIAS":
                self.i += 1
                name = self.ident()
                self.expect("FOR")
                target = self.qualified_ref()
                self.general_ref(target, 174)
                self.expect(";")
                body = self.statements_until("END_ALIAS")
                self.needs_statement(body, pos, 174, "ALIAS")
                self.expect("END_ALIAS")
                self.expect(";")
                return Alias(name, target, tuple(body), pos)
            case "BEGIN":
                self.i += 1
                body = self.statements_until("END")
                self.needs_statement(body, pos, 192, "BEGIN ... END")
                self.expect("END")
                self.expect(";")
                return Compound(tuple(body), pos)
            case "CASE":
                return self.case_stmt()
            case "ESCAPE":
                self.i += 1
                self.expect(";")
                return Escape(pos)
            case "SKIP":
                self.i += 1
                self.expect(";")
                return Skip(pos)
            case "IF":
                self.i += 1
                cond = self.expression()
                self.expect("THEN")
                then = self.statements_until("ELSE", "END_IF")
                self.needs_statement(then, pos, 233, "THEN")
                other: list[Stmt] = []
                if self.at("ELSE"):
                    else_pos = self.tok.pos
                    self.i += 1
                    other = self.statements_until("END_IF")
                    self.needs_statement(other, else_pos, 233, "ELSE")
                self.expect("END_IF")
                self.expect(";")
                return If(cond, tuple(then), tuple(other), pos)
            case "REPEAT":
                return self.repeat_stmt()
            case "RETURN":
                self.i += 1
                value = None
                if self.accept("("):
                    value = self.expression()
                    self.expect(")")
                self.expect(";")
                return Return(value, pos)
        # assignment or procedure call
        if self.tok.kind == "id" and self.tok.up in BUILTIN_PROCEDURES:
            name = self.tok.text
            self.i += 1
            args = self.actual_params() if self.at("(") else None
            if args == []:
                self.deviation(pos, 167, "a parameter list holds a parameter")
            self.expect(";")
            return ProcedureCall(name, tuple(args or ()), pos)
        t = self.tok
        if t.kind == "id" and t.up in _RESERVED and t.up not in _BUILTIN_NAMES:
            self.warnings.append((t.pos, f"{t.text!r} is a reserved word"))
        target = self.qualified_ref()
        if self.accept(":="):
            self.general_ref(target, 176)
            value = self.expression()
            self.expect(";")
            return Assignment(target, value, pos)
        self.expect(";")
        if isinstance(target, Call):
            if not target.args:
                self.deviation(pos, 167, "a parameter list holds a parameter")
            return ProcedureCall(target.name, target.args, pos)
        if isinstance(target, Name):
            return ProcedureCall(target.name, (), pos)
        raise _Error("expected ':=' or a procedure call", pos)

    def needs_statement(
        self, body: list[Stmt], pos: int, rule: int, construct: str
    ) -> None:
        """Warn when a body that needs `stmt { stmt }` is empty."""
        if not body:
            self.deviation(pos, rule, f"{construct} needs at least one statement")

    def general_ref(self, target: Expr, rule: int) -> None:
        """Warn unless `target` is `general_ref { qualifier }` (a variable)."""
        base = target
        while isinstance(base, AttributeQualifier | GroupQualifier | IndexQualifier):
            base = base.base
        if not isinstance(base, Name):
            self.deviation(
                target.pos, rule, "the target must be a parameter or variable"
            )

    def case_stmt(self) -> Case:
        pos = self.tok.pos
        self.expect("CASE")
        selector = self.expression()
        self.expect("OF")
        actions: list[tuple[tuple[Expr, ...], Stmt]] = []
        otherwise = None
        while not self.at("END_CASE"):
            if otherwise is not None:
                self.deviation(
                    self.tok.pos, 191, "OTHERWISE must be the last case action"
                )
            if self.accept("OTHERWISE"):
                self.expect(":")
                otherwise = self.statement()
                continue
            labels = [self.expression()]
            while self.accept(","):
                labels.append(self.expression())
            self.expect(":")
            actions.append((tuple(labels), self.statement()))
        self.expect("END_CASE")
        self.expect(";")
        return Case(selector, tuple(actions), otherwise, pos)

    def repeat_stmt(self) -> Repeat:
        pos = self.tok.pos
        self.expect("REPEAT")
        variable: str | None = None
        start: Expr | None = None
        stop: Expr | None = None
        step: Expr | None = None
        while_: Expr | None = None
        until: Expr | None = None
        if self.tok.kind == "id" and self.peek().up == ":=":
            variable = self.ident()
            self.expect(":=")
            start = self.simple_expression()
            self.expect("TO")
            stop = self.simple_expression()
            if self.accept("BY"):
                step = self.simple_expression()
        if self.accept("WHILE"):
            while_ = self.expression()
        if self.accept("UNTIL"):
            until = self.expression()
        self.expect(";")
        body = self.statements_until("END_REPEAT")
        self.needs_statement(body, pos, 286, "REPEAT")
        self.expect("END_REPEAT")
        self.expect(";")
        return Repeat(tuple(body), variable, start, stop, step, while_, until, pos)

    def qualified_ref(self) -> Expr:
        pos = self.tok.pos
        t = self.tok
        if t.kind != "id":
            raise self.error("expected a reference")
        self.i += 1
        base: Expr
        if self.at("("):
            base = Call(t.text, tuple(self.actual_params()), pos)
        else:
            base = Name(t.text, pos)
        return self.qualifiers(base)

    # -- expressions ------------------------------------------------------
    def expression(self) -> Expr:
        pos = self.tok.pos
        left = self.simple_expression()
        if self.at(*_REL_OPS):
            op = self.tok.up
            self.i += 1
            return BinaryOp(op, left, self.simple_expression(), pos)
        return left

    def simple_expression(self) -> Expr:
        pos = self.tok.pos
        node = self.term()
        while self.at(*_ADD_OPS):
            op = self.tok.up
            self.i += 1
            node = BinaryOp(op, node, self.term(), pos)
        return node

    def term(self) -> Expr:
        pos = self.tok.pos
        node = self.factor()
        while self.at(*_MUL_OPS):
            op = self.tok.up
            self.i += 1
            node = BinaryOp(op, node, self.factor(), pos)
        return node

    def factor(self) -> Expr:
        pos = self.tok.pos
        node = self.simple_factor()
        if self.accept("**"):
            node = BinaryOp("**", node, self.simple_factor(), pos)
        return node

    def simple_factor(self) -> Expr:
        pos = self.tok.pos
        if self.at("+", "-", "NOT"):
            op = self.tok.up
            self.i += 1
            if self.at("+", "-", "NOT", "[", "{", "QUERY"):
                self.deviation(
                    self.tok.pos,
                    306,
                    f"{op} applies to a parenthesised expression or a primary",
                )
            return UnaryOp(op, self.simple_factor(), pos)
        if self.at("["):
            return self.qualified(self.aggregate_init())
        if self.at("{"):
            return self.interval()
        if self.at("QUERY"):
            return self.qualified(self.query())
        if self.accept("("):
            inner = self.expression()
            self.expect(")")
            return self.qualified(inner)
        return self.primary()

    def qualified(self, base: Expr) -> Expr:
        """`base` with qualifiers, which Annex A allows only after a name."""
        if self.at(".", "\\", "["):
            self.deviation(self.tok.pos, 269, "qualifiers follow only a name or a call")
        return self.qualifiers(base)

    def primary(self) -> Expr:
        t = self.tok
        pos = t.pos
        if t.kind == "int":
            self.i += 1
            return Literal_("int", int(t.text), pos)
        if t.kind == "real":
            self.i += 1
            return Literal_("real", float(t.text), pos)
        if t.kind == "str":
            self.i += 1
            return self.qualified(Literal_("str", t.text, pos))
        if t.kind == "bin":
            self.i += 1
            return Literal_("bin", t.text[1:], pos)
        if self.accept("?"):
            return Literal_("indeterminate", None, pos)
        if t.kind == "id" and t.up in ("TRUE", "FALSE", "UNKNOWN"):
            self.i += 1
            value = {"TRUE": True, "FALSE": False, "UNKNOWN": None}[t.up]
            return Literal_("logical", value, pos)
        if t.kind != "id" or (
            t.up in _RESERVED
            and t.up not in BUILTIN_FUNCTIONS
            and t.up not in BUILTIN_CONSTANTS
        ):
            raise self.error("expected an expression")
        self.i += 1
        base: Expr
        if self.at("("):
            base = Call(t.text, tuple(self.actual_params()), pos)
            # `f()` is legal only for an entity constructor (rule 205); the
            # reference checker judges user names, which need resolution.
            if not base.args and t.up in BUILTIN_FUNCTIONS:
                self.deviation(pos, 167, "a parameter list holds a parameter")
        else:
            base = Name(t.text, pos)
        return self.qualifiers(base)

    def actual_params(self) -> list[Expr]:
        self.expect("(")
        args: list[Expr] = []
        if not self.at(")"):
            args.append(self.expression())
            while self.accept(","):
                args.append(self.expression())
        self.expect(")")
        return args

    def qualifiers(self, base: Expr) -> Expr:
        while True:
            pos = self.tok.pos
            if self.accept("."):
                base = AttributeQualifier(base, self.any_name(), pos)
            elif self.accept("\\"):
                base = GroupQualifier(base, self.ident(), pos)
            elif self.at("["):
                self.i += 1
                low = self.simple_expression()
                high = self.simple_expression() if self.accept(":") else None
                self.expect("]")
                base = IndexQualifier(base, low, high, pos)
            else:
                return base

    def aggregate_init(self) -> AggregateInit:
        pos = self.tok.pos
        self.expect("[")
        elements: list[tuple[Expr, Expr | None]] = []
        if not self.at("]"):
            while True:
                value = self.expression()
                repeat = self.simple_expression() if self.accept(":") else None
                elements.append((value, repeat))
                if not self.accept(","):
                    break
        self.expect("]")
        return AggregateInit(tuple(elements), pos)

    def interval(self) -> Interval:
        pos = self.tok.pos
        self.expect("{")
        low = self.simple_expression()
        if not self.at("<", "<="):
            raise self.error("expected '<' or '<=' in interval")
        op1 = self.tok.up
        self.i += 1
        item = self.simple_expression()
        if not self.at("<", "<="):
            raise self.error("expected '<' or '<=' in interval")
        op2 = self.tok.up
        self.i += 1
        high = self.simple_expression()
        self.expect("}")
        return Interval(low, op1, item, op2, high, pos)

    def query(self) -> Query:
        pos = self.tok.pos
        self.expect("QUERY")
        self.expect("(")
        variable = self.ident()
        self.expect("<*")
        aggregate = self.simple_expression()
        self.expect("|")
        condition = self.expression()
        self.expect(")")
        return Query(variable, aggregate, condition, pos)


def free_names(node: Expr, bound: frozenset[str] = frozenset()) -> Iterator[str]:
    """Upper-cased names an expression refers to (not its QUERY variables).

    Args:
        node: The expression.
        bound: Names bound around it (not yielded).

    Yields:
        Each `Name` occurrence, upper-cased; function and entity names of
        calls are not included.
    """
    match node:
        case Name(name=name):
            if name.upper() not in bound:
                yield name.upper()
        case Call(args=args):
            for a in args:
                yield from free_names(a, bound)
        case AttributeQualifier(base=base) | GroupQualifier(base=base):
            yield from free_names(base, bound)
        case IndexQualifier(base=base, low=low, high=high):
            for sub in (base, low, high):
                if sub is not None:
                    yield from free_names(sub, bound)
        case UnaryOp(operand=operand):
            yield from free_names(operand, bound)
        case BinaryOp(left=left, right=right):
            yield from free_names(left, bound)
            yield from free_names(right, bound)
        case Interval(low=low, item=item, high=high):
            for sub in (low, item, high):
                yield from free_names(sub, bound)
        case Query(variable=variable, aggregate=aggregate, condition=condition):
            yield from free_names(aggregate, bound)
            yield from free_names(condition, bound | {variable.upper()})
        case AggregateInit(elements=elements):
            for value, repeat in elements:
                yield from free_names(value, bound)
                if repeat is not None:
                    yield from free_names(repeat, bound)
        case _:
            pass


def _issue_at(
    text: str, pos: int, code: str, message: str, scope: str = ""
) -> ExpressIssue:
    line = text.count("\n", 0, pos) + 1
    col = pos - text.rfind("\n", 0, pos)
    return ExpressIssue("error", code, message, line, col, scope)


def parse_express(text: str, *, strict: bool = False) -> ExpressFile:
    """Parse EXPRESS source text.

    Args:
        text: The EXPRESS source (one or more schemas, or bare declarations).
        strict: Raise `ExpressSyntaxError` on the first syntax error instead
            of recording it and skipping the offending declaration.

    Returns:
        The schemas and any syntax issues (`code == "syntax"`) and duplicate
        declarations (`code == "duplicate"`).

    Raises:
        ExpressSyntaxError: With `strict=True`, on a syntax error.
    """
    lexed = _lex(text)
    parser = _Parser(lexed, text, strict)
    if strict and lexed.issues:
        pos, message = lexed.issues[0]
        issue = _issue_at(text, pos, "syntax", message)
        raise ExpressSyntaxError(message, issue.line, issue.column)
    try:
        schemas = parser.parse_file()
    except _Error as exc:
        issue = _issue_at(text, exc.pos, "syntax", str(exc))
        raise ExpressSyntaxError(str(exc), issue.line, issue.column) from None
    issues = [_issue_at(text, p, "syntax", m) for p, m in parser.issues]
    issues += [_issue_at(text, p, "duplicate", m) for p, m in parser.duplicates]
    issues += [
        ExpressIssue("warning", code, w.message, w.line, w.column)
        for code, found in (("reserved", parser.warnings), ("grammar", parser.grammar))
        for w in (_issue_at(text, p, code, m) for p, m in found)
    ]
    issues.sort(key=lambda i: (i.line, i.column))
    return ExpressFile(schemas, issues, text, lexed.remarks)


@functools.lru_cache(maxsize=16384)
def parse_expression(text: str) -> Expr | None:
    """Parse a single EXPRESS expression, e.g. the text of a WHERE rule.

    Args:
        text: The expression text.

    Returns:
        The expression tree, or None if `text` is not one valid expression.
    """
    lexed = _lex(text)
    if lexed.issues:
        return None
    parser = _Parser(lexed, text, strict=True)
    try:
        node = parser.expression()
    except _Error:
        return None
    return node if parser.tok.kind == "eof" else None


@functools.lru_cache(maxsize=4096)
def parse_type(text: str) -> TypeNode | None:
    """Parse a type specification such as `LIST [1:?] OF UNIQUE point`.

    Args:
        text: The type text.

    Returns:
        The type node, or None if `text` is not a single valid type.
    """
    lexed = _lex(text)
    if lexed.issues:
        return None
    parser = _Parser(lexed, text, strict=True)
    try:
        node = (
            parser.type_spec()
            if not parser.at("SELECT", "ENUMERATION", "EXTENSIBLE")
            else parser.underlying_type()
        )
    except _Error:
        return None
    return node if parser.tok.kind == "eof" else None


# --------------------------------------------------------------------------
# Reference checking
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Visible:
    """The names one schema makes visible: its own and interfaced ones.

    An interfaced item can be interfaced on in turn (Part 11 11.4), so a
    schema's table is also what other schemas interface *from* it.
    """

    entities: dict[str, EntityDecl] = field(default_factory=dict)
    types: dict[str, TypeDecl] = field(default_factory=dict)
    functions: dict[str, FunctionDecl] = field(default_factory=dict)
    procedures: dict[str, ProcedureDecl] = field(default_factory=dict)
    constants: dict[str, ConstantDecl] = field(default_factory=dict)
    rules: dict[str, RuleDecl] = field(default_factory=dict)
    subtype_constraints: dict[str, SubtypeConstraintDecl] = field(default_factory=dict)

    def tables(self) -> tuple[dict[str, object], ...]:
        """All the name tables, in a fixed order (for copying kind by kind).

        The cast widens the value types: callers only copy entries between
        tables at the same position, i.e. of the same kind.
        """
        return cast(
            "tuple[dict[str, object], ...]",
            (
                self.entities,
                self.types,
                self.functions,
                self.procedures,
                self.constants,
                self.rules,
                self.subtype_constraints,
            ),
        )

    def has(self, name: str) -> bool:
        """Whether `name` is visible (declaration or enumeration item)."""
        key = name.upper()
        if any(key in t for t in self.tables()):
            return True
        return any(
            isinstance(t.underlying, EnumerationType)
            and key in (i.upper() for i in t.underlying.items)
            for t in self.types.values()
        )


def _visible(file: ExpressFile) -> dict[int, _Visible]:
    """Visible-name tables of every schema of `file` (by `id` of the schema).

    Each schema starts with its own declarations, then takes what its
    `USE`/`REFERENCE FROM` sources offer (`_exported`: their declarations and
    their `USE`s, not their `REFERENCE`s, 11.3), of the kinds the interface
    brings (`USE`: entity and defined data types, 11.1; `REFERENCE`: those,
    constants, functions and procedures, 11.2): everything for a whole-schema
    interface, the named items (under their `AS` aliases) otherwise. Sources
    are processed first (depth-first post-order), and the whole is repeated
    until nothing changes, which settles cyclic interfaces. Cost is linear in
    the interface graph: every schema is computed once, however many paths
    reach it (walking paths instead is exponential on modular APs).
    """
    if file._visible_cache is not None:
        return file._visible_cache
    index: dict[str, SchemaDecl] = {}
    for s in file.schemas:
        index.setdefault(s.name.upper(), s)
    order: list[SchemaDecl] = []
    done: set[int] = set()
    for root in file.schemas:  # iterative DFS: interface chains can be deep
        stack: list[tuple[SchemaDecl, int]] = [(root, 0)]
        while stack:
            s, k = stack.pop()
            if k == 0:
                if id(s) in done:
                    continue
                done.add(id(s))
            if k < len(s.interfaces):
                stack.append((s, k + 1))
                source = index.get(s.interfaces[k].schema.upper())
                if source is not None and id(source) not in done:
                    stack.append((source, 0))
            else:
                order.append(s)
    tables: dict[int, _Visible] = {}
    for s in order:
        tables[id(s)] = _Visible(
            dict(s.entities),
            dict(s.types),
            dict(s.functions),
            dict(s.procedures),
            dict(s.constants),
            dict(s.rules),
            dict(s.subtype_constraints),
        )
    # What a schema offers to others: its declarations other than rules and
    # subtype constraints (10.3.11, 10.3.14: visible in it only) and what it
    # USEs - not what it REFERENCEs, which does not chain (11.3).
    exported = {
        id(s): _Visible(
            dict(s.entities),
            dict(s.types),
            dict(s.functions),
            dict(s.procedures),
            dict(s.constants),
        )
        for s in order
    }
    changed = True
    while changed:
        changed = False
        for s in order:
            for spec in s.interfaces:
                source = index.get(spec.schema.upper())
                if source is None or source is s:
                    continue
                sources = exported[id(source)].tables()
                targets = [tables[id(s)].tables()]
                if spec.kind == "USE":
                    targets.append(exported[id(s)].tables())
                for target in targets:
                    for i in _INTERFACEABLE[spec.kind]:
                        src, dst = sources[i], target[i]
                        if spec.items:
                            for n, a in spec.items:
                                key, alias = n.upper(), (a or n).upper()
                                if key in src and alias not in dst:
                                    dst[alias] = src[key]
                                    changed = True
                        elif not src.keys() <= dst.keys():
                            for key, value in src.items():
                                if key not in dst:
                                    dst[key] = value
                                    changed = True
    file._visible_cache = tables
    file._exported_cache = exported
    return tables


#: Positions in `_Visible.tables()` each interface brings: USE named data
#: types only (11.1), REFERENCE constants, entities, functions, procedures and
#: types (11.2) - never rules or subtype constraints.
_INTERFACEABLE: Final[dict[str, tuple[int, ...]]] = {
    "USE": (0, 1),
    "REFERENCE": (0, 1, 2, 3, 4),
}


def _exported(file: ExpressFile) -> dict[int, _Visible]:
    """What each schema offers to interfaces: own items and its `USE`s.

    Declarations other than rules and subtype constraints, plus every named
    data type the schema `USE`s, under the name it gives them (11.1, 11.3).
    """
    _visible(file)
    return cast("dict[int, _Visible]", file._exported_cache)


def _known(file: ExpressFile, schema: SchemaDecl) -> _Visible:
    """Every declaration `schema` can depend on: visible or implicitly interfaced.

    Interfacing an entity brings its supertypes, attribute types and the
    declarations those use along with it (Part 11 11.4.3, implicit
    interfaces): they cannot be *named* in `schema`, but they define its
    structure — inherited attributes, subtype relationships, SELECT domains.
    This is the named table extended, name by name, with the declarations of
    every schema reachable through the interface graph (nearest first).
    """
    if file._known_cache is None:
        file._known_cache = {}
    cached = file._known_cache.get(id(schema))
    if cached is not None:
        return cached
    named = _visible(file)[id(schema)]
    index: dict[str, SchemaDecl] = {}
    for s in file.schemas:
        index.setdefault(s.name.upper(), s)
    reach: list[SchemaDecl] = []
    seen = {id(schema)}
    queue = [schema]
    while queue:  # breadth-first: nearer schemas win name clashes
        s = queue.pop(0)
        for spec in s.interfaces:
            source = index.get(spec.schema.upper())
            if source is not None and id(source) not in seen:
                seen.add(id(source))
                reach.append(source)
                queue.append(source)
    known = _Visible(
        dict(named.entities),
        dict(named.types),
        dict(named.functions),
        dict(named.procedures),
        dict(named.constants),
        dict(named.rules),
        dict(named.subtype_constraints),
    )
    for s in reach:
        own = _Visible(  # a read-only view of the schema's own tables
            s.entities,
            s.types,
            s.functions,
            s.procedures,
            s.constants,
            s.rules,
            s.subtype_constraints,
        )
        for src, dst in zip(own.tables(), known.tables(), strict=True):
            for key, value in src.items():
                if key not in dst:
                    dst[key] = value
    file._known_cache[id(schema)] = known
    return known


def _not_interfaceable(
    file: ExpressFile, spec: InterfaceSpec, source: SchemaDecl, name: str
) -> str | None:
    """Why `name` cannot be interfaced from `source` by `spec`, or None."""
    key = name.upper()
    offered = _exported(file)[id(source)].tables()
    if any(key in offered[i] for i in _INTERFACEABLE[spec.kind]):
        return None
    kind = source.declared_names().get(key)
    if kind is not None:
        if spec.kind == "USE":
            return (
                f"{name!r} is {_ARTICLE[kind]} of {spec.schema}: USE interfaces "
                "only entity and defined data types (11.1)"
            )
        return (
            f"{name!r} is {_ARTICLE[kind]} of {spec.schema}: REFERENCE does not "
            "interface rules or subtype constraints (11.2)"
        )
    if _visible(file)[id(source)].has(name):
        return (
            f"{spec.schema} only REFERENCEs {name!r}, and REFERENCE does not "
            "chain (11.3)"
        )
    return f"{spec.schema} does not declare {name!r}"


class _Scope:
    """Names visible in one schema, with the per-schema lookup tables."""

    def __init__(self, file: ExpressFile, schema: SchemaDecl) -> None:
        self.schema = schema
        v = _visible(file)[id(schema)]
        # Shared with the file's cache: read-only from here on.
        self.entities = v.entities
        self.types = v.types
        self.functions = v.functions
        self.procedures = v.procedures
        self.constants = v.constants
        self.rules = v.rules
        self.subtype_constraints = v.subtype_constraints
        # Structure (inherited attributes, supertypes, the type checker's
        # declarations) also follows implicitly interfaced declarations;
        # names written in the schema must still be visible (the tables above).
        self.known = _known(file, schema)
        self.unknown_schemas: list[InterfaceSpec] = []
        # (interface, why one of its named items cannot be interfaced)
        self.unknown_items: list[tuple[InterfaceSpec, str]] = []
        for spec in schema.interfaces:
            source = file.schema(spec.schema)
            if source is None:
                self.unknown_schemas.append(spec)
                continue
            for n, _ in spec.items:
                problem = _not_interfaceable(file, spec, source, n)
                if problem is not None:
                    self.unknown_items.append((spec, problem))
        self.enum_items: set[str] = set()
        for t in self.types.values():
            if isinstance(t.underlying, EnumerationType):
                self.enum_items.update(i.upper() for i in t.underlying.items)

    def is_entity(self, name: str) -> bool:
        return name.upper() in self.entities

    def is_type_name(self, name: str) -> bool:
        key = name.upper()
        return key in self.entities or key in self.types

    def global_name(self, name: str) -> bool:
        key = name.upper()
        return (
            key in self.entities
            or key in self.types
            or key in self.functions
            or key in self.procedures
            or key in self.constants
            or key in self.rules
            or key in self.enum_items
            or key in BUILTIN_CONSTANTS
        )

    def attributes(self, entity: str, _seen: set[str] | None = None) -> set[str] | None:
        """All attribute names of an entity, inherited included (None if unknown)."""
        decl = self.known.entities.get(entity.upper())
        if decl is None:
            return None
        seen = _seen if _seen is not None else set()
        if decl.name.upper() in seen:
            return set()
        seen.add(decl.name.upper())
        names: set[str] = set()
        for sup in decl.subtype_of:
            inherited = self.attributes(sup, seen)
            if inherited:
                names |= inherited
        for ex in decl.explicit:
            names.update(a.visible_name.upper() for a in ex.names)
        names.update(d.target.visible_name.upper() for d in decl.derived)
        names.update(i.target.visible_name.upper() for i in decl.inverse)
        return names

    def supertypes(self, entity: str) -> set[str]:
        out: set[str] = set()
        stack = [entity.upper()]
        while stack:
            key = stack.pop()
            if key in out:
                continue
            out.add(key)
            decl = self.known.entities.get(key)
            if decl:
                stack.extend(s.upper() for s in decl.subtype_of)
        return out


class _Checker:
    def __init__(self, file: ExpressFile, scope: _Scope) -> None:
        self.file = file
        self.g = scope
        self.issues: list[ExpressIssue] = []
        self.where = ""
        self.pos_hint = 0  # the enclosing declaration, for nodes without a position

    def report(self, pos: int, message: str) -> None:
        self.issues.append(
            _issue_at(
                self.file.text, pos or self.pos_hint, "unresolved", message, self.where
            )
        )

    # -- types ------------------------------------------------------------
    def type_node(
        self,
        node: TypeNode,
        locals_: set[str],
        labels: set[str],
        scopes: list[set[str]] | None = None,
    ) -> None:
        """Check a type; bound/width expressions resolve in `scopes`.

        Bounds may name attributes (`ARRAY [0:upper_index] OF ...`) or
        parameters, so callers pass the enclosing expression scopes.
        """
        exprs = scopes if scopes is not None else [locals_]
        match node:
            case NamedType(name, _, pos):
                key = name.upper()
                if not (self.g.is_type_name(key) or key in locals_ or key in labels):
                    self.report(pos, f"unknown type {name!r}")
            case AggregationType(element=element, low=low, high=high):
                for bound in (low, high):
                    if bound is not None:
                        self.expr(bound, exprs)
                self.type_node(element, locals_, labels, scopes)
            case SimpleType(width=width) if width is not None:
                self.expr(width, exprs)
            case SelectType(items=items, based_on=based_on):
                for item in items:
                    if not (self.g.is_type_name(item) or item.upper() in locals_):
                        self.report(0, f"unknown SELECT item {item!r}")
                if based_on and based_on.upper() not in self.g.types:
                    self.report(0, f"unknown BASED_ON type {based_on!r}")
            case EnumerationType(based_on=based_on) if based_on:
                if based_on.upper() not in self.g.types:
                    self.report(0, f"unknown BASED_ON type {based_on!r}")
            case _:
                pass

    @staticmethod
    def labels(nodes: Iterable[TypeNode]) -> set[str]:
        out: set[str] = set()
        for node in nodes:
            while True:
                match node:
                    case GenericType(label=label) if label:
                        out.add(label.upper())
                    case AggregationType(label=label, element=element):
                        if label:
                            out.add(label.upper())
                        node = element
                        continue
                break
        return out

    # -- expressions ------------------------------------------------------
    def name_ok(self, name: str, scopes: list[set[str]]) -> bool:
        key = name.upper()
        return any(key in s for s in scopes) or self.g.global_name(key)

    def expr(self, node: Expr, scopes: list[set[str]]) -> None:
        match node:
            case Literal_():
                pass
            case Name(name, pos):
                if not self.name_ok(name, scopes):
                    self.report(pos, f"unresolved name {name!r}")
            case Call(name, args, pos):
                key = name.upper()
                if not (
                    key in BUILTIN_FUNCTIONS
                    or key in self.g.functions
                    or self.g.is_entity(key)
                    or any(key in s for s in scopes)
                ):
                    self.report(pos, f"unknown function or entity {name!r}")
                elif not args and key in self.g.functions and not self.g.is_entity(key):
                    # rule 167: only an entity constructor (205) may be empty
                    issue = _issue_at(
                        self.file.text,
                        pos,
                        "grammar",
                        _annex_a(167, f"call of {name!r} without a parameter"),
                        self.where,
                    )
                    self.issues.append(
                        ExpressIssue(
                            "warning",
                            "grammar",
                            issue.message,
                            issue.line,
                            issue.column,
                            issue.scope,
                        )
                    )
                for a in args:
                    self.expr(a, scopes)
            case AttributeQualifier(base=base):
                self.expr(base, scopes)
            case GroupQualifier(base, entity, pos):
                self.expr(base, scopes)
                if not self.g.is_entity(entity):
                    self.report(pos, f"unknown entity {entity!r} in group qualifier")
            case IndexQualifier(base, low, high):
                self.expr(base, scopes)
                self.expr(low, scopes)
                if high is not None:
                    self.expr(high, scopes)
            case UnaryOp(operand=operand):
                self.expr(operand, scopes)
            case BinaryOp(left=left, right=right):
                self.expr(left, scopes)
                self.expr(right, scopes)
            case Interval(low, _, item, _, high):
                for sub in (low, item, high):
                    self.expr(sub, scopes)
            case Query(variable, aggregate, condition):
                self.expr(aggregate, scopes)
                self.expr(condition, [*scopes, {variable.upper()}])
            case AggregateInit(elements):
                for value, repeat in elements:
                    self.expr(value, scopes)
                    if repeat is not None:
                        self.expr(repeat, scopes)

    # -- statements -------------------------------------------------------
    def stmts(self, body: Iterable[Stmt], scopes: list[set[str]]) -> None:
        for s in body:
            self.stmt(s, scopes)

    def stmt(self, node: Stmt, scopes: list[set[str]]) -> None:
        match node:
            case Assignment(target, value):
                self.expr(target, scopes)
                self.expr(value, scopes)
            case ProcedureCall(name, args, pos):
                key = name.upper()
                if not (
                    key in BUILTIN_PROCEDURES
                    or key in self.g.procedures
                    or any(key in s for s in scopes)
                ):
                    self.report(pos, f"unknown procedure {name!r}")
                for a in args:
                    self.expr(a, scopes)
            case If(cond, then, otherwise):
                self.expr(cond, scopes)
                self.stmts(then, scopes)
                self.stmts(otherwise, scopes)
            case Case(selector, actions, otherwise):
                self.expr(selector, scopes)
                for labels, action in actions:
                    for label in labels:
                        self.expr(label, scopes)
                    self.stmt(action, scopes)
                if otherwise is not None:
                    self.stmt(otherwise, scopes)
            case Compound(body):
                self.stmts(body, scopes)
            case Repeat(body, variable, start, stop, step, while_, until):
                for e in (start, stop, step):
                    if e is not None:
                        self.expr(e, scopes)
                inner = [*scopes, {variable.upper()}] if variable else scopes
                for e in (while_, until):
                    if e is not None:
                        self.expr(e, inner)
                self.stmts(body, inner)
            case Alias(name, target, body):
                self.expr(target, scopes)
                self.stmts(body, [*scopes, {name.upper()}])
            case Return(value) if value is not None:
                self.expr(value, scopes)
            case _:
                pass

    # -- declarations -------------------------------------------------------
    def entity(self, e: EntityDecl, outer: list[set[str]]) -> None:
        self.where = f"entity {e.name}"
        self.pos_hint = e.pos
        locals_ = outer[-1] if outer else set()
        for sup in e.subtype_of:
            if not (self.g.is_entity(sup) or sup.upper() in locals_):
                self.report(e.pos, f"unknown supertype {sup!r}")
        if e.supertype_of is not None:
            for ref in supertype_names(e.supertype_of):
                if not (self.g.is_entity(ref.name) or ref.name.upper() in locals_):
                    self.report(ref.pos, f"unknown subtype {ref.name!r}")
        attrs = self.g.attributes(e.name) or set()
        closure = self.g.supertypes(e.name)
        scope = [*outer, attrs | {"SELF"}]
        for ex in e.explicit:
            self.type_node(ex.type, locals_, set(), scope)
            for a in ex.names:
                self.redeclaration(a, closure)
        for d in e.derived:
            self.type_node(d.type, locals_, set(), scope)
            self.redeclaration(d.target, closure)
            self.expr(d.expr, scope)
        for inv in e.inverse:
            self.redeclaration(inv.target, closure)
            for bound in (inv.low, inv.high):
                if bound is not None:
                    self.expr(bound, scope)
            if not self.g.is_entity(inv.entity):
                self.report(inv.target.pos, f"unknown entity {inv.entity!r} in INVERSE")
                continue
            owner = inv.attribute_entity or inv.entity
            owner_attrs = self.g.attributes(owner) or set()
            if inv.attribute.upper() not in owner_attrs:
                self.report(
                    inv.target.pos,
                    f"INVERSE refers to {owner}.{inv.attribute}, which does not exist",
                )
        for u in e.unique:
            for a in u.attributes:
                if a.entity is not None:
                    self.redeclaration(a, closure)
                elif a.name.upper() not in attrs:
                    self.report(a.pos, f"UNIQUE names unknown attribute {a.name!r}")
        for rule in e.where:
            self.expr(rule.expr, scope)

    def redeclaration(self, a: AttrRef, closure: set[str]) -> None:
        if a.entity is None:
            return
        if a.entity.upper() not in closure:
            self.report(a.pos, f"{a.entity!r} is not a supertype here")
            return
        inherited = self.g.attributes(a.entity) or set()
        if a.name.upper() not in inherited:
            self.report(a.pos, f"{a.entity}.{a.name} does not exist")

    def type_decl(self, t: TypeDecl, outer: list[set[str]]) -> None:
        self.where = f"type {t.name}"
        self.pos_hint = t.pos
        locals_ = outer[-1] if outer else set()
        self.type_node(t.underlying, locals_, set())
        for rule in t.where:
            self.expr(rule.expr, [*outer, {"SELF"}])

    def algorithm(
        self,
        name: str,
        params: Iterable[Param],
        extra_types: Iterable[TypeNode],
        decls: Iterable[Declaration],
        constants: Iterable[ConstantDecl],
        locals_: Iterable[LocalVar],
        body: Iterable[Stmt],
        outer: list[set[str]],
        extra_names: Iterable[str] = (),
    ) -> list[set[str]]:
        params = list(params)
        decls = list(decls)
        local_names = {n.upper() for p in params for n in p.names}
        local_names |= {d.name.upper() for d in decls}
        local_names |= {c.name.upper() for c in constants}
        local_names |= {n.upper() for lv in locals_ for n in lv.names}
        local_names |= {n.upper() for n in extra_names}
        type_names = {
            d.name.upper() for d in decls if isinstance(d, EntityDecl | TypeDecl)
        }
        all_type_names = type_names | (outer[-1] if outer else set())
        labels = self.labels([p.type for p in params] + list(extra_types))
        scopes = [*outer, local_names]
        where = f"{name}"
        for p in params:
            self.where = where
            self.type_node(p.type, all_type_names, labels, scopes)
        for t in extra_types:
            self.where = where
            self.type_node(t, all_type_names, labels, scopes)
        for d in decls:
            self.declaration(d, [*outer, local_names | type_names])
        self.where = where
        for c in constants:
            self.type_node(c.type, all_type_names, labels, scopes)
            self.expr(c.value, scopes)
        for lv in locals_:
            self.type_node(lv.type, all_type_names, labels, scopes)
            if lv.init is not None:
                self.expr(lv.init, scopes)
        self.stmts(body, scopes)
        return scopes

    def declaration(self, d: Declaration, outer: list[set[str]]) -> None:
        match d:
            case EntityDecl():
                self.entity(d, outer)
            case TypeDecl():
                self.type_decl(d, outer)
            case FunctionDecl():
                self.where = f"function {d.name}"
                self.pos_hint = d.pos
                self.algorithm(
                    f"function {d.name}", d.params, [d.return_type], d.declarations,
                    d.constants, d.locals, d.body, outer,
                )  # fmt: skip
            case ProcedureDecl():
                self.where = f"procedure {d.name}"
                self.pos_hint = d.pos
                self.algorithm(
                    f"procedure {d.name}", d.params, [], d.declarations,
                    d.constants, d.locals, d.body, outer,
                )  # fmt: skip
            case SubtypeConstraintDecl():
                self.subtype_constraint(d)

    def subtype_constraint(self, sc: SubtypeConstraintDecl) -> None:
        self.where = f"subtype_constraint {sc.name}"
        if not self.g.is_entity(sc.entity):
            self.report(sc.pos, f"unknown entity {sc.entity!r}")
        for name in sc.total_over:
            if not self.g.is_entity(name):
                self.report(sc.pos, f"unknown entity {name!r} in TOTAL_OVER")
        if sc.expr is not None:
            for ref in supertype_names(sc.expr):
                if not self.g.is_entity(ref.name):
                    self.report(ref.pos, f"unknown entity {ref.name!r}")

    def rule(self, r: RuleDecl) -> None:
        self.where = f"rule {r.name}"
        self.pos_hint = r.pos
        for name in r.entities:
            if not self.g.is_entity(name):
                self.report(r.pos, f"unknown entity {name!r} in RULE ... FOR")
        scopes = self.algorithm(
            f"rule {r.name}", [], [], r.declarations, r.constants, r.locals, r.body,
            [], r.entities,
        )  # fmt: skip
        self.where = f"rule {r.name}"
        for rule in r.where:
            self.expr(rule.expr, scopes)

    def schema(self, schema: SchemaDecl) -> None:
        self.where = f"schema {schema.name}" if schema.name else ""
        for spec in self.g.unknown_schemas:
            self.report(spec.pos, f"interfaced schema {spec.schema!r} not found")
        for spec, problem in self.g.unknown_items:
            self.report(spec.pos, problem)
        for c in schema.constants.values():
            self.where = f"constant {c.name}"
            self.type_node(c.type, set(), set())
            self.expr(c.value, [])
        for e in schema.entities.values():
            self.entity(e, [])
        for t in schema.types.values():
            self.type_decl(t, [])
        for f in schema.functions.values():
            self.declaration(f, [])
        for p in schema.procedures.values():
            self.declaration(p, [])
        for r in schema.rules.values():
            self.rule(r)
        for sc in schema.subtype_constraints.values():
            self.subtype_constraint(sc)


def check_references(file: ExpressFile) -> list[ExpressIssue]:
    r"""Check that every name used in `file` resolves (Part 11 reference checking).

    Checked: supertypes and supertype expressions, attribute and parameter
    types, SELECT items and `BASED_ON` types, redeclarations
    (`SELF\\entity.attr`), `INVERSE` targets, `UNIQUE` attributes, rule entity
    lists, `SUBTYPE_CONSTRAINT` entities, interfaced schemas/items, and every
    name, function, procedure and group qualifier in expressions and
    statements (against attributes, locals, parameters, constants,
    enumeration items and built-ins). Attribute qualifiers (`x.attr`) need
    type inference and are not checked.

    Args:
        file: A parsed file.

    Returns:
        `code == "unresolved"` errors, and `code == "grammar"` warnings for a
        call of a function without parameters (Annex A rule 167, which only
        an entity constructor escapes; telling the two apart needs the names
        resolved), in source order.
    """
    issues: list[ExpressIssue] = []
    for schema in file.schemas:
        checker = _Checker(file, _Scope(file, schema))
        checker.schema(schema)
        issues.extend(checker.issues)
        issues.extend(_interface_clashes(file, schema))
    issues.sort(key=lambda i: (i.line, i.column))
    return issues


def _interface_clashes(file: ExpressFile, schema: SchemaDecl) -> list[ExpressIssue]:
    """Names explicitly interfaced into `schema` that are not unique (10.1 b).

    An identifier is declared or explicitly interfaced once per scope: an
    interfaced name may not also be declared in the schema (10.3.13's
    example), and two interfaces may give one name only to the same
    declaration (two routes to one initial declaration count once). Only
    named items are judged: a whole-schema interface brings a set of names
    that depends on chains through other schemas.
    """
    tables = _exported(file)
    own = schema.declared_names()
    seen: dict[str, tuple[object, str]] = {}
    issues: list[ExpressIssue] = []
    for spec in schema.interfaces:
        source = file.schema(spec.schema)
        if source is None or source is schema:
            continue
        v = tables[id(source)]
        kinds: tuple[Mapping[str, object], ...] = (
            (v.entities, v.types)
            if spec.kind == "USE"
            else (v.entities, v.types, v.functions, v.procedures, v.constants)
        )
        for name, alias in spec.items:
            decl = next((t[name.upper()] for t in kinds if name.upper() in t), None)
            if decl is None:
                continue  # unresolved: reported by the reference checker
            shown = alias or name
            key = shown.upper()
            if key in own:
                issues.append(
                    _issue_at(
                        file.text,
                        spec.pos,
                        "duplicate",
                        f"{shown!r} is interfaced from {spec.schema} and also "
                        f"declared as {_ARTICLE[own[key]]} in {schema.name} (10.1 b)",
                        schema.name,
                    )
                )
            elif key in seen and seen[key][0] is not decl:
                issues.append(
                    _issue_at(
                        file.text,
                        spec.pos,
                        "duplicate",
                        f"{shown!r} is interfaced from {seen[key][1]} and from "
                        f"{spec.schema} as two different declarations (10.1 b)",
                        schema.name,
                    )
                )
            else:
                seen.setdefault(key, (decl, spec.schema))
    return issues


_ARTICLE: Final = {
    "constant": "a constant",
    "entity": "an entity",
    "type": "a type",
    "function": "a function",
    "procedure": "a procedure",
    "rule": "a rule",
    "subtype_constraint": "a subtype constraint",
}
