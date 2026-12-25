r"""ISO 10303-11 clause 12 (expressions) across every layer.

Each rule is checked where it can be broken:

- in a schema (`check_semantics`): operand kinds of every operator class
  (12.1-12.6), comparison compatibility (12.2, 12.11), aggregate operand
  tables 16-19, the interval's ordered operands (12.2.4), aggregate indexing
  (12.6.1 a), attribute and group references (12.7.3, 12.7.4), `||` (12.10)
  and SELECT operands (12.12);
- at run time (`Interpreter`): the value every operator gives, indeterminate
  operands included, on the standard's examples and on Hypothesis oracles
  (precedence, DIV/MOD, real rounding, Tables 12-15, orderings, LIKE,
  aggregate equality, union/difference/subset, QUERY);
- in instance data (`validate`): rules using these operators on a model.

As in `test_declarations.py`, rules come in pairs - a violation and the
nearest legal text. The clause's examples run as written where they are
complete; the errors in them are pinned in
`test_errors_in_the_standards_examples`.

Deliberate departures, each tolerant (nothing is flagged that 12 allows):

- `TYPEOF(x\e)` is accepted although 12.7.4 allows a bare group reference
  only beside `=` and `||`: TYPEOF takes "a value of any type" (15.25) and
  ISO's modules test `TYPEOF(SELF\e) <> TYPEOF(SELF)` throughout.
- Element compatibility in `+ - * <= >=` is not judged when both element
  types are entities: ISO's MIMs union the populations of unrelated entities
  into one `SET OF GENERIC` (rule validate_dependently_instantiable_entity_
  data_types), which 12.6.3 a/b read literally forbid.
- Entity compatibility (12.11) is Annex B's: two entity types are
  incompatible only when no instance can be both.
- `x DIV y` / `x MOD y` with `y < 0` and a remainder raise `EvalError`:
  12.1's identity for a negative divisor (`c = -1`) gives neither floor nor
  truncation (`-7 DIV -2 = 4`), which looks like an error in the text.
- SELF in a constructor's arguments (14.5) is, in an algorithm, the instance
  being constructed - the innermost one (12.2.1.7 Example 2); inside an
  entity or type declaration it stays that declaration's SELF.
- An attribute name found twice on an instance is resolved by the
  expression's declared type where that decides it, as before, rather than
  being indeterminate (12.7.3, last sentence).
"""

from __future__ import annotations

import re
from collections import Counter

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import (
    UNKNOWN,
    Agg,
    Bits,
    EnumValue,
    EvalError,
    Interpreter,
    NameSet,
)

from support import model_of

# -- schema (static) ---------------------------------------------------------------

#: Declarations the static cases refer to (parameters of `t` below).
HEAD = r"""
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
TYPE shade = ENUMERATION OF (light, dark); END_TYPE;
TYPE ext = EXTENSIBLE ENUMERATION OF (x1, x2); END_TYPE;
TYPE ext_more = ENUMERATION BASED_ON ext WITH (x3); END_TYPE;
TYPE label = STRING; END_TYPE;
TYPE ival = INTEGER; END_TYPE;
TYPE sel = SELECT (point, label); END_TYPE;
TYPE nsel = SELECT (label, ival); END_TYPE;
ENTITY point; x : REAL; END_ENTITY;
ENTITY cpoint SUBTYPE OF (point); c : colour; END_ENTITY;
ENTITY other; y : REAL; END_ENTITY;
"""

#: The parameters every static case may use.
PARAMS = (
    "p : point; o : other; s : SET OF INTEGER; b : BAG OF INTEGER;"
    " l : LIST OF INTEGER; a : ARRAY [1:2] OF INTEGER; st : STRING; bn : BINARY;"
    " e : ext; em : ext_more; c : colour; sh : shade; sl : sel; ns : nsel;"
    " ls : LIST OF STRING; sp : SET OF point; so : SET OF other"
)


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _expr(expr: str) -> list[tuple[str, str]]:
    """Findings of `expr`, passed to a function taking any value."""
    text = (
        f"SCHEMA s;{HEAD}FUNCTION keep (x : GENERIC:g) : BOOLEAN; RETURN (TRUE);"
        f" END_FUNCTION; FUNCTION t ({PARAMS}) : BOOLEAN; RETURN (keep({expr}));"
        " END_FUNCTION; END_SCHEMA;"
    )
    return _findings(text)


@pytest.mark.parametrize(
    ("expr", "code", "fragment"),
    [
        # 12.1: numeric operands only
        ("'a' + 1", "type", "operator + cannot combine STRING and INTEGER"),
        ("-'a'", "type", "unary - needs NUMBER, not STRING"),
        ("+TRUE", "type", "unary + needs NUMBER, not LOGICAL"),
        ("1 DIV 'a'", "type", "operator DIV cannot combine INTEGER and STRING"),
        ("st * 2", "type", "operator * cannot combine STRING and INTEGER"),
        # 12.2.1: value comparison of like operands, 12.11 compatibility
        ("1 = 'a'", "type", "operator = cannot combine INTEGER and STRING"),
        ("1 = TRUE", "type", "operator = cannot combine INTEGER and LOGICAL"),
        ("p = 1", "type", "operator = cannot combine point and INTEGER"),
        ("p = o", "type", "operator = compares point and other, which are not"),
        ("s = l", "type", "compares SET OF INTEGER and LIST OF INTEGER, which"),
        ("a = l", "type", "compares ARRAY [1:2] OF INTEGER and LIST OF INTEGER"),
        ("ls = l", "type", "compares LIST OF STRING and LIST OF INTEGER, which"),
        ("c = sh", "type", "compares the unrelated enumerations colour and shade"),
        # ... ordering: not entities, aggregates, extensible enumerations
        ("p < p", "type", "operator < cannot combine point and point"),
        ("s < s", "type", "operator < cannot combine SET OF INTEGER and SET OF"),
        ("bn < st", "type", "operator < cannot combine BINARY and STRING"),
        ("e < e", "type", "orders ext, an extensible enumeration, whose items"),
        ("em > em", "type", "orders ext_more, an extensible enumeration, whose"),
        # 12.2.2: instance comparison of compatible operands
        ("1 :=: 'a'", "type", "operator :=: cannot combine INTEGER and STRING"),
        ("p :<>: o", "type", "operator :<>: compares point and other, which"),
        ("s :=: l", "type", "compares SET OF INTEGER and LIST OF INTEGER, which"),
        # 12.2.3: IN, an element compatible with the aggregate's base type
        ("1 IN 2", "type", "operator IN cannot combine INTEGER and INTEGER"),
        ("'a' IN s", "type", "IN: STRING is not compatible with the elements of"),
        ("p IN s", "type", "IN: point is not compatible with the elements of SET"),
        # 12.2.4: three ordered, compatible operands; each relation its own op
        ("{1 < 'a' < 3}", "type", "operator < cannot combine INTEGER and STRING"),
        ("{1 <= 2 < 'x'}", "type", "operator < cannot combine INTEGER and STRING"),
        ("{s < s < s}", "type", "operator < cannot combine SET OF INTEGER and SET"),
        ("{p < p < p}", "type", "operator < cannot combine point and point"),
        ("{x1 < e < x2}", "type", "orders EXT, an extensible enumeration"),
        # 12.2.5: LIKE on strings
        ("st LIKE 1", "type", "operator LIKE cannot combine STRING and INTEGER"),
        ("1 LIKE 'a'", "type", "operator LIKE cannot combine INTEGER and STRING"),
        # 12.3: BINARY has comparison, indexing and + only
        ("bn - %1", "type", "operator - cannot combine BINARY and BINARY"),
        # 12.4: logical operands
        ("NOT 1", "type", "NOT needs LOGICAL, not INTEGER"),
        ("1 AND TRUE", "type", "operator AND cannot combine INTEGER and LOGICAL"),
        ("st XOR TRUE", "type", "operator XOR cannot combine STRING and LOGICAL"),
        # 12.6.1 a: one index on an aggregate; b: a numeric index
        ("s[1:2]", "illegal", "is indexed by a range: an aggregate index selects"),
        ("l[1:2]", "illegal", "is indexed by a range: an aggregate index selects"),
        ("st['a']", "type", "an index needs NUMBER, not STRING"),
        ("p[1]", "type", "indexing needs AGGREGATE or BINARY or STRING, not"),
        ("l[1.5]", "value", "index 1.5 is not an integer (12.6.1 b)"),
        # 12.3.1 a/c and 12.5.1 a/c: a positive integer (or ?) index
        ("bn[0]", "value", "index 0 is not a positive integer (12.3.1 a/c)"),
        ("bn[-1:2]", "value", "index -1 is not a positive integer (12.3.1 a/c)"),
        ("bn[1:0]", "value", "index 0 is not a positive integer (12.3.1 a/c)"),
        ("bn[2.5]", "value", "index 2.5 is not a positive integer (12.3.1 a/c)"),
        ("st[0]", "value", "index 0 is not a positive integer (12.5.1 a/c)"),
        ("st[1:-3]", "value", "index -3 is not a positive integer (12.5.1 a/c)"),
        # 12.6.2, Table 16: intersection of bags and sets
        ("s * 2", "type", "operator * cannot combine SET OF INTEGER and INTEGER"),
        ("l * l", "type", "intersection (12.6.2, Table 16) takes BAG and SET"),
        ("a * a", "type", "intersection (12.6.2, Table 16) takes BAG and SET"),
        ("s * ls", "type", "intersection (12.6.2, Table 16) takes BAG and SET"),
        ("s * [st]", "type", "intersection (12.6.2, Table 16) needs compatible"),
        # 12.6.3, Table 17: union
        ("l + s", "type", "union (12.6.3, Table 17) has no such operands"),
        ("a + a", "type", "union (12.6.3, Table 17) has no such operands"),
        ("ls + 1", "type", "union (12.6.3, Table 17): not an element of the"),
        ("s + 'a'", "type", "union (12.6.3, Table 17): not an element of the"),
        ("'a' + s", "type", "STRING + SET OF INTEGER: union (12.6.3, Table 17)"),
        ("s + ls", "type", "union (12.6.3, Table 17) needs compatible elements"),
        # 12.6.4, Table 18: difference from a bag or set
        ("l - 2", "type", "difference (12.6.4, Table 18) takes BAG and SET"),
        ("b - l", "type", "difference (12.6.4, Table 18) takes BAG and SET"),
        ("s - 'a'", "type", "difference (12.6.4, Table 18): not an element of"),
        # 12.6.5/12.6.6, Table 19: subset and superset of bags and sets
        ("s <= l", "type", "subset (12.6.5, Table 19) takes BAG and SET"),
        ("l >= s", "type", "superset (12.6.6, Table 19) takes BAG and SET"),
        ("s >= 1", "type", "operator >= cannot combine SET OF INTEGER and INTEGER"),
        # 12.6.7: QUERY over an aggregate, with a LOGICAL condition
        ("QUERY(i <* 3 | TRUE)", "type", "QUERY needs AGGREGATE, not INTEGER"),
        ("QUERY(i <* s | i)", "type", "QUERY condition needs LOGICAL, not INTEGER"),
        # 12.7.3: an attribute of the type, a supertype or a subtype ...
        ("o.x", "type", "OTHER has no attribute 'x'"),
        ("ns.x", "type", "attribute 'x' of nsel"),
        # ... of a partial value, of that entity (or its supertypes) only
        (r"p\point.c", "type", r"\point.c: point neither declares nor inherits"),
        # 12.7.4: a group reference within the entity's graph ...
        (r"p\other.y", "type", "POINT can never be a other"),
        # ... not qualified by an attribute: only beside = and ||
        (r"p\point", "illegal", r"a group reference (\point) not qualified by an"),
        (r"[p\point]", "illegal", r"a group reference (\point) not qualified by"),
        (r"EXISTS(p\cpoint)", "illegal", r"a group reference (\cpoint) not"),
        (r"p\point :=: p", "illegal", r"a group reference (\point) not qualified"),
        # 12.8: as many arguments as parameters, assignment compatible
        ("point(1.0, 2.0)", "illegal", "entity constructor point takes 1 argument"),
        ("point('a')", "type", "argument 1 of entity constructor point is STRING"),
        # 12.9: a numeric repetition, not negative
        ("[1:'a']", "type", "repetition needs NUMBER, not STRING"),
        ("[1:-1]", "value", "repetition count -1 is negative"),
        # 12.10: a partial entity once per level of ||
        ("point(1.0) || point(2.0)", "illegal", "point occurs twice in one"),
        (
            "(point(1.0) || cpoint(red)) || point(2.0)",
            "illegal",
            "point occurs twice in one complex entity instance construction",
        ),
        (r"p\point || point(2.0)", "illegal", "point occurs twice in one complex"),
        ("p || 1", "type", "operator || cannot combine point and INTEGER"),
        # 12.12.1 c / 12.12.2 c: no member of the SELECT is valid
        ("NOT ns", "type", "NOT needs LOGICAL, not nsel"),
        ("sl + 1", "type", "operator + cannot combine sel and INTEGER"),
    ],
)
def test_expression_violations(expr: str, code: str, fragment: str) -> None:
    found = _expr(expr)
    # an interval is two relations (12.2.4): each may be reported
    assert len(found) == (2 if expr.startswith("{") and "<= 2" not in expr else 1)
    assert found[0][0] == code and fragment in found[0][1], found


@pytest.mark.parametrize(
    "expr",
    [
        # 12.1 / 12.4 / 12.5 / 12.3
        "-1 + 2.0 * 3 DIV 2 MOD 5 / 1 ** 2",
        "NOT (TRUE AND UNKNOWN OR FALSE XOR TRUE)",
        "st + 'x' + st[1:2]",
        "bn + %01 + bn[1] + bn[1:2]",
        # 12.3.1 b/d: past the end or inverted is ? (not an error); e: ?
        "bn[9] + bn[3:2] + bn[2.0] + bn[?] + bn[1:?]",
        "st[3:2] + st[?:1] + st[4]",
        # 12.2.1: comparisons of like (and compatible) operands
        "(1 = 2.0) AND (st < 'b') AND (bn >= %1) AND (FALSE < UNKNOWN)",
        "(c < green) AND (c = red) AND (sh > light)",
        "(e = x1) AND (e <> em) AND (em = x3)",
        "(p = p) AND (p = point(1.0) || cpoint(red)) AND (s = b) AND (a = [1, 2])",
        "(l = [1, 2]) AND (sp = sp) AND (p :=: sl)",
        # 12.2.3 / 12.2.4 / 12.2.5
        "(1 IN s) AND (2.0 IN l) AND (p IN sp) AND ({1 <= 2.5 < 3})",
        "({'a' < st <= 'z'}) AND ({red <= c <= green}) AND ('x' LIKE '@')",
        # 12.6: aggregate operators on the operand kinds of Tables 16-19
        "s * b + b * b + s * s",
        "b + s + b + l + 1 + [2] - 3",
        "s + l + s - b - 4",
        "l + l + [5] + 6",
        "7 + l + 8",
        "(s <= b) AND (b >= s) AND (s <= [1])",
        "SIZEOF(sp + so + sp * so - so) + SIZEOF(QUERY(i <* a | i > 0))",
        "s[1] + l[1] + a[2]",
        # 12.7: attribute and group references (subtype attributes too)
        r"(p.x > 0.0) AND (p.c = red) AND (p\point.x > 0.0) AND (p\cpoint.c = red)",
        r"(p\point = p\point) AND (p\point || cpoint(red) = p)",
        r"TYPEOF(p\point) <> TYPEOF(p)",
        "sl.x > 0.0",
        # 12.9 / 12.10
        "SIZEOF([1:3, 2, 4:0]) + SIZEOF([])",
        "point(1.0) || cpoint(red) :<>: p",
        # 12.12: some members of the SELECT valid
        "(ns + 1 = ns) AND (-ns = ns)",
    ],
)
def test_expressions_legal(expr: str) -> None:
    assert _expr(expr) == []


def test_select_operands_in_binary_expressions() -> None:
    """12.12.2 b: some non-select types of each side valid: accepted."""
    assert _expr("(ns < 'x') AND (ns < 3) AND (ns + 'x' = ns)") == []
    assert _expr("ns < TRUE") == [
        ("type", "operator < cannot combine nsel and LOGICAL")
    ]


def test_precedence_and_grammar() -> None:
    """Table 10 and rule 217: `**` does not chain; literals take no index."""
    assert _expr("2 ** 3 ** 2")[0] == ("syntax", "expected ')', found '**'")
    assert _expr("(2 ** 3) ** 2") == []
    assert _expr("%0101[1]")[0] == ("syntax", "expected ')', found '['")
    found = _expr("'abc'[1]")
    assert found == [
        (
            "grammar",
            "qualifiers follow only a name or a call (ISO 10303-11 Annex A rule 269)",
        )
    ]


# -- the standard's examples (static) ---------------------------------------------

_EX_12_2_2_2 = """
SCHEMA s;
ENTITY person; END_ENTITY;
ENTITY female SUBTYPE OF (person); END_ENTITY;
ENTITY male SUBTYPE OF (person); END_ENTITY;

ENTITY child
SUBTYPE OF (person);
mother : female; -- we are not interested in more than one generation
father : male;
END_ENTITY;

ENTITY sibling
SUBTYPE OF (child);
siblings : SET [1:?] sibling;
WHERE
               -- make sure that the current entity instance
               -- is not one of its siblings
not_identical: SIZEOF ( QUERY ( i <* siblings | i :=: SELF ) ) = 0;
               -- make sure that each of the siblings shares either a mother
               -- or a father with the current entity instance
same_parent : SIZEOF ( QUERY ( i <* siblings |
                               ( i.mother :=: SELF.mother ) OR
                               ( i.father :=: SELF.father ) ) =
              SIZEOF ( siblings ));
END_ENTITY;
END_SCHEMA;
"""

#: 12.2.2.2's example with its two errors corrected.
EX_12_2_2_2 = _EX_12_2_2_2.replace("SET [1:?] sibling", "SET [1:?] OF sibling").replace(
    """same_parent : SIZEOF ( QUERY ( i <* siblings |
                               ( i.mother :=: SELF.mother ) OR
                               ( i.father :=: SELF.father ) ) =
              SIZEOF ( siblings ));""",
    """same_parent : SIZEOF ( QUERY ( i <* siblings |
                               ( i.mother :=: SELF.mother ) OR
                               ( i.father :=: SELF.father ) ) ) =
              SIZEOF ( siblings );""",
)


def test_errors_in_the_standards_examples() -> None:
    """Errors in clause 12's examples (both fixed in EX_12_2_2_2).

    Not testable here, also noted: Table 12 prints its last row as
    `TRUE | TRUE` (it is FALSE -> TRUE, `test_logical_tables`); 12.6.3 d puts
    a right-hand element "at position SIZEOF(A+1)" (SIZEOF(A) + 1); 12.1's
    DIV/MOD identity for a negative divisor (`test_runtime_errors`).
    """
    # 12.2.2.2: `SET [1:?] sibling` lacks OF (rule 303) ...
    found = _findings(_EX_12_2_2_2)
    assert found[0] == ("syntax", "expected 'OF', found 'sibling'")
    # ... and same_parent closes its outer SIZEOF after the comparison:
    # SIZEOF(QUERY(...) = SIZEOF(siblings)) compares a SET with an INTEGER
    # and takes the size of a LOGICAL
    fixed_of = _EX_12_2_2_2.replace("SET [1:?] sibling", "SET [1:?] OF sibling")
    assert _findings(fixed_of) == [
        ("type", "argument 1 of SIZEOF needs AGGREGATE, not LOGICAL"),
        ("type", "WHERE rule same_parent must be LOGICAL, not INTEGER"),
        ("type", "operator = cannot combine SET [1:?] OF sibling and INTEGER"),
    ]
    assert _findings(EX_12_2_2_2) == []


_EX_12_7_4 = r"""
SCHEMA this;
ENTITY E1
ABSTRACT SUPERTYPE;
  attrib1 : REAL;
  attrib2 : REAL;
  attrib3 : REAL;
END_ENTITY;

ENTITY E2
SUBTYPE OF (E1);
  attribA : INTEGER;
  attribB : INTEGER;
  attribC : INTEGER;
END_ENTITY;

ENTITY foo1;
  attr : REAL;
END_ENTITY;

ENTITY foo2
  SUBTYPE OF (foo1);
  attr2 : BOOLEAN;
END_ENTITY;

ENTITY t;
  attr : BINARY;
END_ENTITY;

TYPE crazy=SELECT(foo2,t);
END_TYPE;

FUNCTION example_1 : LOGICAL;
LOCAL
  a : E1;
  b : E2;
END_LOCAL;
a := E1(0.0,1.0,2.0)||E2(1,2,3);
b := E1(0.0,1.0,2.0)||E2(3,2,1);
RETURN (a\E1 = b\E1);
END_FUNCTION;

FUNCTION example_2 (v : crazy) : REAL;
IF 'THIS.FOO2' IN TYPEOF(v) THEN
  RETURN (v\foo1.attr);
END_IF;
RETURN (?);
END_FUNCTION;
END_SCHEMA;
"""

_EX_12_10 = """
SCHEMA s;
ENTITY a
ABSTRACT SUPERTYPE;
  a1 : INTEGER;
END_ENTITY;

ENTITY b SUBTYPE OF (a);
  b1 : STRING;
END_ENTITY;

ENTITY c SUBTYPE OF (a);
  c1 : REAL;
END_ENTITY;

FUNCTION build (n : INTEGER) : SET OF STRING;
LOCAL
  v1 : a ;
  v2 : c ;
END_LOCAL;

v2 := a(2) || c(7.998e-5);   -- this is of type a&c
IF n = 1 THEN RETURN (TYPEOF(v2)); END_IF;
v1 := v2 || b('abc');        -- this is of type a&b&c
IF n = 2 THEN RETURN (TYPEOF(v1)); END_IF;
v1 := v2\\a || b("00002639"); -- this is of type a&b
IF n = 3 THEN RETURN (TYPEOF(v1)); END_IF;
v1 := v1 || v2;              -- this is invalid since it would be of type a&b&a&c
RETURN (TYPEOF(v1));
END_FUNCTION;
END_SCHEMA;
"""


@pytest.mark.parametrize(
    "text", [EX_12_2_2_2, _EX_12_7_4, _EX_12_10], ids=["12.2.2.2", "12.7.4", "12.10"]
)
def test_examples_check_clean(text: str) -> None:
    assert _findings(text) == []


_EX_12_11 = """
TYPE natural = REAL;
WHERE SELF >= 0.0;
END_TYPE;

TYPE positive = natural;
WHERE SELF > 0.0;
END_TYPE;

TYPE bag_of_natural = BAG OF natural;
END_TYPE;

TYPE set_of_up_to_five_positive = SET [0:5] OF positive;
END_TYPE;
"""

#: 12.11's table: each given type is compatible with each listed one.
_COMPATIBLE = {
    "REAL": ["INTEGER", "REAL", "NUMBER", "natural", "positive"],
    "natural": ["REAL", "NUMBER", "natural", "positive"],
    "positive": ["REAL", "NUMBER", "natural", "positive"],
    "bag_of_natural": [
        "BAG OF REAL", "BAG OF NUMBER", "BAG OF natural", "BAG OF positive",
        "SET OF REAL", "SET OF NUMBER", "SET OF natural", "SET OF positive",
        "bag_of_natural", "set_of_up_to_five_positive",
    ],
    "set_of_up_to_five_positive": [
        "BAG OF REAL", "BAG OF NUMBER", "BAG OF natural", "BAG OF positive",
        "SET OF REAL", "SET OF NUMBER", "SET OF natural", "SET OF positive",
        "bag_of_natural", "set_of_up_to_five_positive",
    ],
}  # fmt: skip


@pytest.mark.parametrize(
    ("given", "other"),
    [(g, o) for g, others in _COMPATIBLE.items() for o in others],
)
def test_example_12_11_compatible(given: str, other: str) -> None:
    """12.11's table: = and :=: accept each pair, either way round."""
    text = (
        f"SCHEMA s;{_EX_12_11} FUNCTION f (x : {given}; y : {other}) : LOGICAL;"
        " RETURN ((x = y) AND (y = x) AND (x :=: y)); END_FUNCTION; END_SCHEMA;"
    )
    assert _findings(text) == []


@pytest.mark.parametrize(
    ("given", "other"),
    [
        ("bag_of_natural", "LIST OF natural"),
        ("set_of_up_to_five_positive", "ARRAY [1:5] OF positive"),
        ("bag_of_natural", "SET OF STRING"),
        ("natural", "STRING"),
    ],
)
def test_example_12_11_incompatible(given: str, other: str) -> None:
    text = (
        f"SCHEMA s;{_EX_12_11} FUNCTION f (x : {given}; y : {other}) : LOGICAL;"
        " RETURN (x = y); END_FUNCTION; END_SCHEMA;"
    )
    found = _findings(text)
    assert len(found) == 1 and found[0][0] == "type", found


# -- run time ----------------------------------------------------------------------

INTERP = r"""
SCHEMA d;
TYPE colour = ENUMERATION OF (red, pink, scarlet, green); END_TYPE;
TYPE ext = EXTENSIBLE ENUMERATION OF (x1, x2); END_TYPE;
ENTITY point; x, y, z : REAL; END_ENTITY;
ENTITY coloured_point SUBTYPE OF (point); colour : colour; END_ENTITY;
ENTITY loop_of_integer; int : INTEGER; next : loop_of_integer; END_ENTITY;
ENTITY e1 ABSTRACT SUPERTYPE; attrib1, attrib2, attrib3 : REAL; END_ENTITY;
ENTITY e2 SUBTYPE OF (e1); attribA, attribB, attribC : INTEGER; END_ENTITY;
ENTITY a ABSTRACT SUPERTYPE; a1 : INTEGER; END_ENTITY;
ENTITY b SUBTYPE OF (a); b1 : STRING; END_ENTITY;
ENTITY c SUBTYPE OF (a); c1 : REAL; END_ENTITY;
ENTITY opt; v : OPTIONAL INTEGER; END_ENTITY;

FUNCTION example_12_2_1_7 (n : INTEGER) : LOGICAL;
LOCAL
  i1, i2 : loop_of_integer ;
END_LOCAL;
i1 := loop_of_integer(5,loop_of_integer(3,SELF));
i2 := loop_of_integer(3,loop_of_integer(5,SELF));
IF n = 1 THEN RETURN (i1 = i2); END_IF;
IF n = 2 THEN RETURN (i1.next.next :=: i1.next); END_IF;
i2 := loop_of_integer(5,loop_of_integer(3,SELF));
RETURN (i1 = i2);
END_FUNCTION;

FUNCTION example_12_7_4 (whole : BOOLEAN) : LOGICAL;
LOCAL
  a : e1;
  b : e2;
END_LOCAL;
a := e1(0.0,1.0,2.0)||e2(1,2,3);
b := e1(0.0,1.0,2.0)||e2(3,2,1);
IF whole THEN RETURN (a = b); END_IF;
RETURN (a\e1 = b\e1);
END_FUNCTION;

FUNCTION example_12_10 (n : INTEGER) : SET OF STRING;
LOCAL
  v1 : a ;
  v2 : c ;
END_LOCAL;
v2 := a(2) || c(7.998e-5);
IF n = 1 THEN RETURN (TYPEOF(v2)); END_IF;
v1 := v2 || b('abc');
IF n = 2 THEN RETURN (TYPEOF(v1)); END_IF;
v1 := v2\a || b('x');
IF n = 3 THEN RETURN (TYPEOF(v1)); END_IF;
v1 := v1 || v2;
RETURN (TYPEOF(v1));
END_FUNCTION;

FUNCTION shallow_copy : LOGICAL;
LOCAL
  v1 : a ;
  v2 : c ;
END_LOCAL;
v2 := a(2) || c(1.0);
v1 := v2 || b('abc');
RETURN (v1\c.c1 = v2.c1);
END_FUNCTION;

FUNCTION example_12_7_3 (n : INTEGER) : LOGICAL;
LOCAL
  first : point := point(1.0, 2.0, 3.0);
  second : coloured_point := point(1.0,2.0,3.0)||coloured_point(red);
  x_coord : REAL;
END_LOCAL;
x_coord := first.x;
IF n = 1 THEN RETURN (x_coord = 1.0); END_IF;
IF n = 2 THEN RETURN (first.colour = red); END_IF;
RETURN (second.colour = red);
END_FUNCTION;

FUNCTION example_12_1 : REAL;
LOCAL
  distance : REAL(6);
  x1, y1, z1 : REAL;
  x2, y2, z2 : REAL;
END_LOCAL;
x1 := 0.; y1 := 0.; z1 := 0.;
x2 := 10.; y2 := 11.; z2 := 12.;
distance := SQRT((x2-x1)**2 + (y2-y1)**2 + (z2-z1)**2);
RETURN (distance);
END_FUNCTION;

FUNCTION example_12_2_1_1 : LOGICAL;
LOCAL
  a : REAL(3) := 1.23;
  b : REAL(5) := 1.2300;
END_LOCAL;
RETURN (a = b);
END_FUNCTION;

FUNCTION rounded (x : REAL; p : INTEGER) : REAL;
LOCAL r : REAL(p); END_LOCAL;
r := x;
RETURN (r);
END_FUNCTION;

FUNCTION example_12_3_1 (n : INTEGER) : LOGICAL;
LOCAL image : BINARY; END_LOCAL;
image := %01010101;
IF n = 1 THEN RETURN (image[4]=%1); END_IF;
IF n = 2 THEN RETURN (image[4:4]=%1); END_IF;
image := %01010111101; -- Example 2 leaves image open: Example 1's has 8 bits
RETURN (image[4:10]=%1011110);
END_FUNCTION;

FUNCTION bit (b : BINARY; i : INTEGER) : BINARY; RETURN (b[i]); END_FUNCTION;
FUNCTION bits (b : BINARY; i, j : INTEGER) : BINARY; RETURN (b[i:j]); END_FUNCTION;

FUNCTION example_12_3_2 : BINARY;
LOCAL image : BINARY; END_LOCAL;
image := %101000101 + %101001 ;
RETURN (image);
END_FUNCTION;

FUNCTION example_12_5_2 : STRING;
LOCAL name : STRING; END_LOCAL;
name := 'ABC' + ' ' + 'DEF' ;
RETURN (name);
END_FUNCTION;

FUNCTION set_product(a_set : SET OF INTEGER):INTEGER;
LOCAL
  result: INTEGER := 1;
END_LOCAL;
  REPEAT index := LOINDEX(a_set) TO HIINDEX(a_set);
    result := result * a_set[index];
  END_REPEAT;

  RETURN(result);
END_FUNCTION;

FUNCTION example_12_6_7 : ARRAY [1:4] OF OPTIONAL colour;
LOCAL
  colours : ARRAY [1:4] OF colour := [red, pink, green, scarlet];
  reds : ARRAY [1:4] OF OPTIONAL colour;
END_LOCAL;
reds := QUERY ( element <* colours | ( element = pink ) OR
                                     ( element = scarlet ) ) ;
RETURN (reds);
END_FUNCTION;

FUNCTION example_12_9_1 : SET OF INTEGER;
LOCAL a : SET OF INTEGER; END_LOCAL;
a := [ 1, 3, 6, 9*8, -12 ] ; -- 9*8 is an expression = 72
RETURN (a);
END_FUNCTION;

FUNCTION example_12_9_2 (repeated : BOOLEAN) : BAG OF BOOLEAN;
LOCAL a : BAG OF BOOLEAN ; END_LOCAL;
IF repeated THEN a := [ TRUE:5 ]; ELSE a := [ TRUE, TRUE, TRUE, TRUE, TRUE ]; END_IF;
RETURN (a);
END_FUNCTION;

FUNCTION example_12_6_4 : BAG OF INTEGER;
LOCAL x : BAG OF INTEGER := [1,2,1,3]; END_LOCAL;
RETURN (x - 1);
END_FUNCTION;

FUNCTION a_bag (items : BAG OF GENERIC:g) : BAG OF GENERIC:g;
  RETURN (items); END_FUNCTION;
FUNCTION a_set (items : SET OF GENERIC:g) : SET OF GENERIC:g;
  RETURN (items); END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(INTERP)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of("", schema="D"), schema)


def _run(it: Interpreter, expr: str) -> object:
    v = it.evaluate(expr)
    if isinstance(v, NameSet):
        return sorted(str(s) for s in v.items)
    return v.items if isinstance(v, Agg) else v


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # Table 10 and its example: precedence, left association
        ("-10**2", 100),
        # 12.1: ** on INTEGERs stays INTEGER where it can (1 or -1 as base)
        ("(-1) ** -1", -1),
        ("1 ** -5", 1),
        ("2.0 ** -1", 0.5),
        ("(-8.0) ** 2", 64.0),
        ("10/20*30", 15.0),
        ("2 + 3 * 4 ** 2", 50),
        ("NOT FALSE AND FALSE", False),
        ("1 + 2 = 3", True),
        ("8 DIV 2 DIV 2", 2),
        # 12.1: unary operators, indeterminate operands
        ("+?", None),
        ("-?", None),
        ("-(-3)", 3),
        ("1 + ?", None),
        ("? ** 2", None),
        # ... integer results from integers, REAL otherwise, / always REAL
        ("2 + 3", 5),
        ("2 * 3.0", 6.0),
        ("4 / 2", 2.0),
        ("2 ** 3", 8),
        ("(2 ** 0.5) ** 2", 2.0000000000000004),
        # ... DIV and MOD: REAL operands truncated; MOD has the divisor's sign
        ("7 DIV 2", 3),
        ("-7 DIV 2", -4),
        ("-7 MOD 2", 1),
        ("7.9 DIV 2", 3),
        ("7.9 MOD 2.2", 1),
        ("-7.9 DIV 2", -4),
        ("6 DIV -2", -3),
        ("6 MOD -3", 0),
        # Real number rounding and its example
        ("example_12_1()", 19.105),
        ("rounded(0.5, 1)", 0.5),
        ("rounded(1.5, 1)", 2.0),
        ("rounded(-1.5, 1)", -1.0),
        ("rounded(-1.6, 1)", -2.0),
        ("rounded(2.45, 2)", 2.5),
        ("rounded(-2.45, 2)", -2.4),
        ("rounded(-2.46, 2)", -2.5),
        ("rounded(9.96, 2)", 10.0),
        ("rounded(123456.0, 3)", 123000.0),
        ("rounded(0.000123456, 3)", 0.000123),
        # 12.2: a relation with an indeterminate operand is UNKNOWN
        ("1 = ?", UNKNOWN),
        ("? <> ?", UNKNOWN),
        ("'a' < ?", UNKNOWN),
        # 12.2.1.1: numeric order; precision is not considered
        ("1 = 1.0", True),
        ("example_12_2_1_1()", True),
        # 12.2.1.2: bit by bit, then shorter is less
        ("%0 < %1", True),
        ("%01 < %1", True),
        ("%1 < %10", True),
        ("%10 = %10", True),
        # 12.2.1.3: FALSE < UNKNOWN < TRUE
        ("FALSE < UNKNOWN", True),
        ("UNKNOWN < TRUE", True),
        ("UNKNOWN = UNKNOWN", True),
        # 12.2.1.4: by ISO 10646 code, then shorter is less
        ("'ab' < 'b'", True),
        ("'a' < 'ab'", True),
        ("'B' < 'a'", True),
        # 12.2.1.5: by position; extensible enumerations only = and <>
        ("red < green", True),
        ("scarlet > pink", True),
        ("x1 <> x2", True),
        # 12.2.1.6: aggregates element by element, bags by occurrences
        ("[1, 2] = [1, 2]", True),
        ("[1, 2] = [2, 1]", False),
        ("[1, 2] = [1, 2, 3]", False),
        ("[1, ?] = [1, 2]", UNKNOWN),
        ("[1, ?] = [2, ?]", False),
        ("a_bag([1, 2, 1]) = a_bag([1, 1, 2])", True),
        ("a_bag([1, 2, 1]) = a_bag([1, 2, 2])", False),
        ("a_bag([1, ?]) = a_bag([1, 2])", UNKNOWN),
        ("a_set([1, 2]) = a_bag([2, 1])", True),
        # 12.2.1.7: entity values; its Example 2 (cyclic instances)
        ("point(1.0, 2.0, 3.0) = point(1.0, 2.0, 3.0)", True),
        ("point(1.0, 2.0, 3.0) = point(1.0, 2.0, 4.0)", False),
        ("opt(1) = opt(?)", UNKNOWN),
        ("point(1.0,2.0,3.0) = (point(1.0,2.0,3.0)||coloured_point(red))", False),
        ("example_12_2_1_7(1)", False),
        ("example_12_2_1_7(2)", True),
        ("example_12_2_1_7(3)", True),
        # ... of group-qualified instances: the entity's own attributes
        ("example_12_7_4(FALSE)", True),
        ("example_12_7_4(TRUE)", False),
        # 12.2.2: instance comparison
        ("1 :=: 1.0", True),
        ("'a' :<>: 'b'", True),
        ("[1, 2] :=: [1, 2]", True),
        ("a_set([1, 2]) :=: a_bag([2, 1, 2])", False),
        ("a_set([1, 2]) :=: a_bag([2, 1])", True),
        ("point(1.0, 2.0, 3.0) :=: point(1.0, 2.0, 3.0)", False),
        ("? :=: 1", UNKNOWN),
        # 12.2.3: IN by instance comparison (a)-(d)
        ("? IN [1]", UNKNOWN),
        ("1 IN ?", UNKNOWN),
        ("1 IN [1, ?]", True),
        ("2 IN [1, ?]", UNKNOWN),
        ("2 IN [1]", False),
        ("point(1.0, 2.0, 3.0) IN [point(1.0, 2.0, 3.0)]", False),
        # 12.2.4: an interval is two relations ANDed, item evaluated once
        ("{5.0 < 20.0 <= 100.0}", True),
        ("{1 < 1 <= 3}", False),
        ("{1 <= 1 <= 3}", True),
        ("{1 < ? < 3}", UNKNOWN),
        ("{5 < 1 < ?}", False),
        ("{red <= pink < green}", True),
        ("{'a' < 'b' < 'c'}", True),
        # 12.2.5: LIKE, its examples (a := '\AAAA') and Table 11
        (r"'\AAAA' LIKE '\\AAAA'", True),
        (r"'\AAAA' LIKE '\AAAA'", False),
        (r"'\AAAA' LIKE '\\A?AA'", True),
        (r"'\AAAA' LIKE '\\!\\AAA'", True),
        (r"'\AAAA' LIKE '\\&'", True),
        (r"'\AAAA' LIKE '\$'", False),
        ("'The quick red fox' LIKE '$$$$'", True),
        ("'Page 407' LIKE '$*'", True),
        ("'@' LIKE '\\@'", True),
        ("'x' LIKE '\\@'", False),
        ("'q' LIKE '@'", True),
        ("'Q' LIKE '^'", True),
        ("'q' LIKE '^'", False),
        ("'7' LIKE '#'", True),
        ("'x' LIKE '#'", False),
        ("'b' LIKE '!a'", True),
        ("'a' LIKE '!a'", False),
        ("'5' LIKE '!@'", True),
        ("'abc' LIKE 'a*c'", True),
        ("'ac' LIKE 'a*c'", True),
        ("'abc' LIKE 'a&'", True),
        ("'abc' LIKE '?b?'", True),
        ("'abc' LIKE '??'", False),
        ("'one' LIKE '$'", True),
        ("? LIKE 'a'", UNKNOWN),
        ("'a' LIKE ?", UNKNOWN),
        # 12.3.1: binary indexing, its examples; 12.3.2 concatenation
        ("example_12_3_1(1)", True),
        ("example_12_3_1(2)", True),
        ("example_12_3_1(3)", True),
        ("example_12_3_2()", Bits("101000101101001")),
        ("bit(%01010101, 1)", Bits("0")),
        ("bit(%01010101, 8)", Bits("1")),
        ("bits(%01010101, 1, 8)", Bits("01010101")),
        ("bits(%01010101, 2, 5)", Bits("1010")),
        ("bit(%01010101, 0)", None),
        ("bit(%01010101, 9)", None),
        ("bits(%01010101, 4, 10)", None),
        ("bits(%01010101, 3, 2)", None),
        ("bit(%01010101, ?)", None),
        ("bits(%01010101, 2, ?)", None),
        ("bits(%01010101, ?, 3)", None),
        ("bit(?, 1)", None),
        ("%1 + ?", None),
        # 12.4: ? is UNKNOWN to the logical operators
        ("NOT ?", UNKNOWN),
        ("? AND FALSE", False),
        ("TRUE OR ?", True),
        ("? XOR TRUE", UNKNOWN),
        # 12.5.1: string indexing (b)-(f); 12.5.2 concatenation
        ("'abcdefghij'[7:10]", "ghij"),
        ("'abc'[2]", "b"),
        ("'abc'[2:2]", "b"),
        ("'abc'[4]", None),
        ("'abc'[0]", None),
        ("'abc'[2:1]", None),
        ("'abc'[2:4]", None),
        ("'abc'[?]", None),
        ("'abc'[1:?]", None),
        ("example_12_5_2()", "ABC DEF"),
        ("'a' + ?", None),
        # 12.6.1: aggregate indexing (c), (g), (h); the example
        ("[1, 2][3]", None),
        ("[1, 2][0]", None),
        ("[1, 2][?]", None),
        ("set_product([2, 3, 4])", 24),
        # 12.6.2-12.6.6 (more in test_set_logic.py) and 12.6.4's example
        ("a_bag([1, 1, 2]) * a_bag([1, 1, 1, 3])", [1, 1]),
        ("a_set([1, 2]) * a_bag([2, 2, 3])", [2]),
        ("[1, 2] + [3]", [1, 2, 3]),
        ("0 + [1]", [0, 1]),
        ("[1] + 2", [1, 2]),
        ("a_set([1, 2]) + 2", [1, 2]),
        ("a_bag([1, 2]) + 2", [1, 2, 2]),
        ("SIZEOF(example_12_6_4())", 3),
        ("example_12_6_4() = a_bag([2, 1, 3])", True),
        ("a_bag([1, 2, 1]) - a_bag([1, 1, 1])", [2]),
        ("a_set([1, 2]) - a_bag([3])", [1, 2]),
        ("a_bag([1, 1]) <= a_bag([1, 2, 1])", True),
        ("a_bag([1, 1]) <= a_set([1, 2])", False),
        ("a_set([1]) >= a_bag([1, 1])", False),
        ("a_set([1]) <= ?", UNKNOWN),
        ("a_set([1]) + ?", None),
        # 12.6.7: QUERY; over an ARRAY the result keeps the positions
        ("example_12_6_7()", [None, "PINK", None, "SCARLET"]),
        ("QUERY(e <* [3, 1, 2] | e > 1)", [3, 2]),
        ("QUERY(e <* [1, ?, 3] | e > 1)", [3]),
        ("QUERY(e <* ? | TRUE)", None),
        ("QUERY(e <* [] | TRUE)", []),
        # 12.7.3: an attribute the instance lacks is ?; its example
        ("example_12_7_3(1)", True),
        ("example_12_7_3(2)", UNKNOWN),
        ("example_12_7_3(3)", True),
        # 12.9: aggregate initializers and repetitions; its examples
        ("example_12_9_1()", [1, 3, 6, 72, -12]),
        ("example_12_9_2(TRUE) = example_12_9_2(FALSE)", True),
        ("[TRUE:?, FALSE]", [False]),
        ("[1:0, 2]", [2]),
        ("[]", []),
        # 12.10: its example; a shallow copy of the operands
        ("example_12_10(1)", ["D.A", "D.C"]),
        ("example_12_10(2)", ["D.A", "D.B", "D.C"]),
        ("example_12_10(3)", ["D.A", "D.B"]),
        ("shallow_copy()", True),
        ("point(1.0, 2.0, 3.0) || ?", None),
    ],
)
def test_runtime_values(it: Interpreter, expr: str, expected: object) -> None:
    got = _run(it, expr)
    if isinstance(got, list):
        got = [v.item if isinstance(v, EnumValue) else v for v in got]
    if isinstance(expected, float) and isinstance(got, float):
        assert got == pytest.approx(expected), expr
        return
    assert got == expected, expr


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        # 12.1: the doubtful negative-divisor identity is not applied
        ("7 DIV -2", "12.1's rule for a negative divisor is doubtful"),
        ("-7 MOD -3", "12.1's rule for a negative divisor is doubtful"),
        ("1 DIV 0", "arithmetic error"),
        # 12.1: INTEGER ** INTEGER is an INTEGER, which 2 ** -1 cannot be;
        # a negative base to a fractional power has no real value
        ("2 ** -1", "two INTEGERs give an INTEGER (12.1)"),
        ("(-8.0) ** (1.0 / 3.0)", "has no real value"),
        ("(-2) ** 0.5", "has no real value"),
        # 12.2.1.5: extensible enumerations are not ordered
        ("x1 < x2", "enumeration EXT is extensible and not ordered"),
        # 12.2.5, Table 11 NOTE: ! before any character, not & * $
        ("'a' LIKE '!*'", "the negation of * is not defined (Table 11)"),
        ("'a' LIKE 'a!'", "LIKE pattern ends in the negation character !"),
        # 12.6.1 a: one index on an aggregate
        ("[1, 2][1:2]", "index range on an aggregate"),
        # 12.9: a negative repetition
        ("[1:-1]", "repetition -1 is negative (12.9)"),
        # 12.10: a partial value twice at one level (the example's last line)
        ("example_12_10(4)", "A occurs twice in one complex entity instance"),
        ("point(1.0,2.0,3.0) || point(1.0,2.0,3.0)", "POINT occurs twice in one"),
    ],
)
def test_runtime_errors(it: Interpreter, expr: str, message: str) -> None:
    with pytest.raises(EvalError, match=re.escape(message)):
        it.evaluate(expr)


# -- Hypothesis oracles ------------------------------------------------------------

_LOG = {"TRUE": True, "FALSE": False, "UNKNOWN": UNKNOWN}

#: Tables 12-15 as printed, but Table 12's last row: the standard prints
#: "TRUE | TRUE" for the third operand value, which can only be FALSE.
_TABLES = {
    "NOT": {"TRUE": "FALSE", "UNKNOWN": "UNKNOWN", "FALSE": "TRUE"},
    "AND": "TTT TUU TFF UTU UUU UFF FTF FUF FFF",
    "OR": "TTT TUT TFT UTT UUU UFU FTT FUU FFF",
    "XOR": "TTF TUU TFT UTU UUU UFU FTT FUU FFF",
}
_LETTER = {"T": "TRUE", "U": "UNKNOWN", "F": "FALSE"}


def test_logical_tables(it: Interpreter) -> None:
    """Tables 12-15 row by row; ? behaves as UNKNOWN (12.4)."""
    for operand, result in cast_dict(_TABLES["NOT"]).items():
        assert it.evaluate(f"NOT {operand}") is _LOG[result]
    for op in ("AND", "OR", "XOR"):
        for row in str(_TABLES[op]).split():
            x, y, r = (_LETTER[ch] for ch in row)
            assert it.evaluate(f"{x} {op} {y}") is _LOG[r], (x, op, y)
            assert it.evaluate(f"{y} {op} {x}") is _LOG[r]  # commutative
            q = "?" if x == "UNKNOWN" else x
            assert it.evaluate(f"{q} {op} {y}") is _LOG[r]


def cast_dict(v: object) -> dict[str, str]:
    assert isinstance(v, dict)
    return v


_ints = st.integers(min_value=-60, max_value=60)


@settings(max_examples=150, deadline=None)
@given(_ints, st.integers(min_value=1, max_value=20))
def test_div_mod_identity(a: int, b: int) -> None:
    """12.1: (a DIV b)*b + a MOD b = a; |a MOD b| < |b|; MOD has b's sign."""
    it = _plain_interpreter()
    q, r = it.evaluate(f"{a} DIV {b}"), it.evaluate(f"{a} MOD {b}")
    assert isinstance(q, int) and isinstance(r, int)
    assert q * b + r == a and 0 <= r < b


@settings(max_examples=150, deadline=None)
@given(
    st.decimals(
        min_value=-1000, max_value=1000, places=4, allow_nan=False, allow_infinity=False
    ),
    st.integers(min_value=1, max_value=5),
)
def test_real_rounding(x: object, p: int) -> None:
    """12.1's algorithm against a digit-by-digit reading of it."""
    text = format(x, "f")
    value = float(text)
    got = _plain_interpreter(INTERP).evaluate(f"rounded({text}, {p})")
    digits = text.lstrip("-").replace(".", "").lstrip("0")
    if value == 0 or len(digits) <= p:
        assert got == value
        return
    expected = round_by_hand(text, p)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def round_by_hand(text: str, p: int) -> float:
    """Steps a-h: keep p significant digits; the next one rounds."""
    negative = text.startswith("-")
    body = text.lstrip("-")
    whole, _, frac = body.partition(".")
    digits = (whole + frac).lstrip("0")
    lead = (
        len(whole.lstrip("0"))
        if whole.lstrip("0")
        else -(len(frac) - len(frac.lstrip("0")))
    )
    kept = int(digits[:p])
    if int(digits[p]) >= (6 if negative else 5):
        kept += 1
    value = kept * 10.0 ** (lead - p)
    return -value if negative else value


_strings = st.text(alphabet="ab ", max_size=5)


@settings(max_examples=150, deadline=None)
@given(_strings, _strings)
def test_string_and_binary_order(x: str, y: str) -> None:
    """12.2.1.2/12.2.1.4 a-c: one of < = > holds; <= is < OR =."""
    it = _plain_interpreter()
    lt, eq, gt = (it.evaluate(f"'{x}' {op} '{y}'") for op in ("<", "=", ">"))
    assert [lt, eq, gt].count(True) == 1
    assert lt is (x < y)
    assert it.evaluate(f"'{x}' <= '{y}'") is (lt or eq)
    bx, by = (
        x.replace("a", "0").replace("b", "1"),
        y.replace("a", "0").replace("b", "1"),
    )
    bx, by = bx.replace(" ", ""), by.replace(" ", "")
    assert it.evaluate(f"%{bx or 0} < %{by or 0}") is ((bx or "0") < (by or "0"))


_maybe = st.one_of(st.none(), st.integers(min_value=0, max_value=4))


@settings(max_examples=150, deadline=None)
@given(
    _maybe, _maybe, _maybe, st.sampled_from(["<", "<="]), st.sampled_from(["<", "<="])
)
def test_interval_is_two_relations(
    lo: int | None, x: int | None, hi: int | None, op1: str, op2: str
) -> None:
    """12.2.4 NOTE: {l op1 x op2 h} = (l op1 x) AND (x op2 h)."""
    it = _plain_interpreter()

    def show(v: int | None) -> str:
        return "?" if v is None else str(v)

    got = it.evaluate(f"{{{show(lo)} {op1} {show(x)} {op2} {show(hi)}}}")
    want = it.evaluate(f"({show(lo)} {op1} {show(x)}) AND ({show(x)} {op2} {show(hi)})")
    assert got is want


_bags = st.lists(st.integers(min_value=0, max_value=3), max_size=5)


@settings(max_examples=150, deadline=None)
@given(_bags, _bags)
def test_bag_equality_by_occurrences(x: list[int], y: list[int]) -> None:
    """12.2.1.6: bags are equal when every element occurs as often."""
    it = _plain_interpreter(INTERP)
    got = it.evaluate(f"a_bag({x}) = a_bag({y})")
    assert got is (Counter(x) == Counter(y))
    assert it.evaluate(f"a_bag({x}) <> a_bag({y})") is (Counter(x) != Counter(y))


_PATTERN_CHARS = "@^?&#$*\\!"


@settings(max_examples=150, deadline=None)
@given(st.text(alphabet="aZ5 @$*!\\?&#^", max_size=6))
def test_like_escaped_text_matches_itself(text: str) -> None:
    """12.2.5: escaping each special character matches the text literally."""
    it = _plain_interpreter()
    quoted = text.replace("'", "''")
    escaped = "".join("\\" + ch if ch in _PATTERN_CHARS else ch for ch in quoted)
    assert it.evaluate(f"'{quoted}' LIKE '{escaped}'") is True
    assert it.evaluate(f"'{quoted}' LIKE '*'") is True
    assert it.evaluate(f"'{quoted}' LIKE '&'") is True
    assert it.evaluate(f"'{quoted}' LIKE '{'?' * len(text)}'") is True
    if text:
        assert it.evaluate(f"'{quoted}' LIKE '{'?' * (len(text) + 1)}'") is False
        first = escaped[:2] if escaped.startswith("\\") else escaped[:1]
        rest = escaped[len(first) :]
        assert it.evaluate(f"'{quoted}' LIKE '!{first}{rest}'") is False


_PLAIN: dict[str, Interpreter] = {}


def _plain_interpreter(text: str = "SCHEMA d; END_SCHEMA;") -> Interpreter:
    if text not in _PLAIN:
        _PLAIN[text] = Interpreter(model_of("", schema="D"), Schema.from_express(text))
    return _PLAIN[text]


# -- instance data (validate) ------------------------------------------------------


def test_example_12_6_7_2_on_data() -> None:
    """12.6.7 Example 2: model instances compared with a constructed value."""
    text = """
    SCHEMA s;
    ENTITY point; x, y, z : REAL; END_ENTITY;
    RULE two_points_at_origin FOR (point);
    WHERE
      SIZEOF(QUERY(temp <* point | temp = point(0.0,0.0,0.0))) = 2;
    END_RULE;
    END_SCHEMA;
    """
    schema = Schema.from_express(text)
    assert schema.check() == []

    def rules(records: str) -> list[str]:
        result = validate(model_of(records, schema="S"), schema, check_where=True)
        return [i.message for i in result if i.code == "rule"]

    two = "#1=POINT(0.,0.,0.);#2=POINT(0.,0.,0.);#3=POINT(1.,0.,0.);"
    assert rules(two) == []
    assert rules("#1=POINT(0.,0.,0.);#2=POINT(0.,1.,0.);") == [
        "global rule two_points_at_origin.WR1 is not satisfied"
    ]


def test_example_12_2_2_2_on_data() -> None:
    """12.2.2.2 (corrected): siblings by instance comparison."""
    schema = Schema.from_express(EX_12_2_2_2)
    model = model_of(
        "#1=FEMALE();#2=MALE();#3=MALE();"
        "#10=SIBLING(#1,#2,(#11));#11=SIBLING(#1,#3,(#10));"
        "#12=SIBLING(#1,#2,(#12));"
        "#13=SIBLING(#14,#3,(#10));#14=FEMALE();",
        schema="S",
    )
    found = sorted(
        (i.instance_id, i.message)
        for i in validate(model, schema, check_where=True)
        if i.code == "where"
    )
    assert found == [
        (12, "WHERE rule SIBLING.not_identical is not satisfied"),
        (13, "WHERE rule SIBLING.same_parent is not satisfied"),
    ]


@pytest.mark.parametrize(
    ("value", "violated"),
    [("'NIST-12'", False), ("'NIST 12'", True), ("'nist-1'", True), ("$", False)],
)
def test_like_in_a_where_rule(value: str, violated: bool) -> None:
    """12.2.5 on instance data: an unset OPTIONAL attribute is ?: UNKNOWN."""
    schema = Schema.from_express(
        "SCHEMA s; ENTITY tag; code : OPTIONAL STRING;"
        " WHERE wr1 : code LIKE '^^^^-#&'; END_ENTITY; END_SCHEMA;"
    )
    found = validate(
        model_of(f"#1=TAG({value});", schema="S"), schema, check_where=True
    )
    assert any(i.code == "where" for i in found) is violated


def test_complex_construction_from_model_instances() -> None:
    """12.10: `||` copies a model instance, whole or through a group reference."""
    text = r"""
    SCHEMA s;
    ENTITY point; x : REAL; END_ENTITY;
    ENTITY tag; name : STRING; END_ENTITY;
    RULE copies FOR (point);
    WHERE
      wr1 : SIZEOF(QUERY(p <* point | (p || tag('a')) = (point(p.x) || tag('a'))))
            = SIZEOF(point);
      wr2 : SIZEOF(QUERY(p <* point | (p\point || tag('a')) :<>: p)) = SIZEOF(point);
      wr3 : SIZEOF(QUERY(p <* point | (p || tag('a')) = (point(0.0) || tag('a'))))
            = 0;
    END_RULE;
    END_SCHEMA;
    """
    schema = Schema.from_express(text)
    assert schema.check() == []
    model = model_of("#1=POINT(1.);#2=POINT(2.);", schema="S")
    result = validate(model, schema, check_where=True)
    assert [i.message for i in result if i.code == "rule"] == []


def test_attribute_renamed_twice_after_a_group_reference() -> None:
    """12.7.3: a RENAMED name of a RENAMED attribute belongs to the entity."""
    text = r"""
    SCHEMA s;
    ENTITY a; v : REAL; END_ENTITY;
    ENTITY b SUBTYPE OF (a); SELF\a.v RENAMED w : REAL; END_ENTITY;
    ENTITY c SUBTYPE OF (b); SELF\b.w RENAMED u : REAL; END_ENTITY;
    ENTITY d; x : c; WHERE wr1 : (x\c.u > 0.0) AND (x\b.w > 0.0); END_ENTITY;
    END_SCHEMA;
    """
    assert _findings(text) == []
    bad = text.replace(r"x\b.w", r"x\a.w")
    assert _findings(bad) == [
        ("type", r"\a.w: a neither declares nor inherits 'w' (12.7.3)")
    ]


# --------------------------------------------------------------------------
# Resource limits: hostile constant expressions are not folded, and at run
# time they count against the evaluation step budget.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("op", "x", "y"),
    [
        ("**", 10**4000, 64),  # the exponent is small, the result is not
        ("**", 1e300, 2.0),  # float overflow
        ("*", 10**3000, 10**3000),
        ("+", "a" * 40_000, "b" * 40_000),
    ],
    ids=["huge-power", "float-overflow", "huge-product", "huge-string"],
)
def test_the_folder_refuses_huge_results(op: str, x: float, y: float) -> None:
    from step21.express_types import NOVALUE, _binary

    assert _binary(op, x, y) is NOVALUE


def test_the_folder_still_folds_ordinary_powers() -> None:
    from step21.express_types import _binary

    assert _binary("**", 2, 64) == 2**64
    assert _binary("*", 10**100, 10**100) == 10**200
    assert _binary("+", "ab", "cd") == "abcd"
