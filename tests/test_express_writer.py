"""EXPRESS writer: `parse_express(write_express(tree))` gives back `tree`."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import express as ex
from step21.express import parse_express, parse_expression
from step21.express_writer import (
    expression_text,
    statement_text,
    supertype_text,
    type_node_text,
    write_express,
)

DOCS = Path(__file__).resolve().parent.parent / "docs"


def shape(value: object) -> object:
    """A tree without source positions and normalised text, for comparison."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = [
            shape(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if f.name not in ("pos", "text") and not f.name.startswith("_")
        ]
        return (type(value).__name__, *fields)
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return tuple(shape(v) for v in value)
    return value


def round_trip(text: str) -> str:
    """Parse, write, parse again; check the trees agree and writing is stable."""
    tree = parse_express(text, strict=True)
    written = write_express(tree)
    again = parse_express(written, strict=True)
    assert shape(again.schemas) == shape(tree.schemas)
    assert write_express(again) == written
    return written


# --------------------------------------------------------------------------
# Every construct of the grammar
# --------------------------------------------------------------------------
EVERYTHING = r"""
SCHEMA everything 'version 1';
  USE FROM other;
  REFERENCE FROM other (thing AS renamed_thing, other_thing);
  CONSTANT
    origin : point := point(0.0, 0.0);
    limits : SET [0 : 2] OF INTEGER := [1, 2 : 3];
  END_CONSTANT;
  TYPE label = STRING(80) FIXED;
  WHERE
    not_empty : LENGTH(SELF) > 0;
  END_TYPE;
  TYPE weight = REAL(6); END_TYPE;
  TYPE colour = ENUMERATION OF (red, green); END_TYPE;
  TYPE more_colours = EXTENSIBLE ENUMERATION BASED_ON colour WITH (blue); END_TYPE;
  TYPE any_colour = EXTENSIBLE ENUMERATION; END_TYPE;
  TYPE item = SELECT (point, label); END_TYPE;
  TYPE open_item = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;
  TYPE more_items = SELECT BASED_ON open_item WITH (point); END_TYPE;
  TYPE grid = ARRAY [1 : 3] OF OPTIONAL UNIQUE LIST [0 : ?] OF UNIQUE BAG OF SET OF
    BINARY(8); END_TYPE;
  ENTITY point
    ABSTRACT SUPERTYPE OF (ONEOF(a, b) ANDOR (c AND d) AND e);
    x, y : REAL;
    z : OPTIONAL REAL;
  DERIVE
    norm : REAL := SQRT(x ** 2 + y ** 2);
  INVERSE
    users : SET [1 : ?] OF line FOR ends;
    owner : BAG OF line FOR line.ends;
    single : line FOR first;
  UNIQUE
    ur1 : x, y;
    named : SELF\point.x;
  WHERE
    wr1 : {-1.5 <= x < 1E10};
    wr2 : NOT (x = y) AND (z :<>: ?) OR TRUE XOR FALSE;
    wr3 : 'it''s' + "000000E9" LIKE '*\@*';
    wr4 : %0101 IN [x : 2, -(-y)];
    wr5 : QUERY(p <* [SELF] | p\point.x > 0)[1].x = (1 + 2) * 3 - 4 / 5 DIV 6 MOD 7;
    wr6 : (a.b < c) = UNKNOWN;
  END_ENTITY;
  ENTITY line
    SUBTYPE OF (geometry, item);
    SELF\geometry.dim RENAMED d : INTEGER;
    ends : LIST [2 : 2] OF point;
    first : point;
  END_ENTITY;
  ENTITY e ABSTRACT; END_ENTITY;
  SUBTYPE_CONSTRAINT sc FOR point;
    ABSTRACT SUPERTYPE;
    TOTAL_OVER (a, b);
    a ANDOR ONEOF(b, c AND d);
  END_SUBTYPE_CONSTRAINT;
  SUBTYPE_CONSTRAINT empty FOR line; END_SUBTYPE_CONSTRAINT;
  FUNCTION f (a, b : GENERIC:t; VAR c : AGGREGATE:t OF GENERIC_ENTITY:e) : LOGICAL;
    ENTITY local_e; END_ENTITY;
    TYPE local_t = INTEGER; END_TYPE;
    FUNCTION g : INTEGER; RETURN (1); END_FUNCTION;
    PROCEDURE h; END_PROCEDURE;
    CONSTANT k : INTEGER := 3; END_CONSTANT;
    LOCAL
      i, j : INTEGER := 0;
      s : SET OF INTEGER;
    END_LOCAL;
    ;
    i := a[1 : 2][3];
    s[1] := i;
    INSERT(s, i, 0);
    h;
    IF i > j THEN
      RETURN (TRUE);
    ELSE
      ESCAPE;
    END_IF;
    IF a THEN SKIP; END_IF;
    CASE i OF
      1, 2 : i := 3;
      k : BEGIN i := 4; RETURN; END;
      OTHERWISE : ;
    END_CASE;
    CASE j OF END_CASE;
    REPEAT i := 1 TO 10 BY -2 WHILE i < 5 UNTIL i = j;
      ALIAS q FOR a.b; q := 1; END_ALIAS;
    END_REPEAT;
    REPEAT; END_REPEAT;
    REPEAT UNTIL TRUE; END_REPEAT;
    RETURN (local_e() || point(1, 2));
  END_FUNCTION;
  PROCEDURE p (VAR x : INTEGER);
    x := x + 1;
  END_PROCEDURE;
  RULE r FOR (point, line);
    LOCAL n : INTEGER; END_LOCAL;
    n := SIZEOF(point);
  WHERE
    wr1 : n > 0;
    wr2 : -PI < CONST_E;
  END_RULE;
END_SCHEMA;

SCHEMA other;
  ENTITY thing; END_ENTITY;
  ENTITY other_thing; END_ENTITY;
END_SCHEMA;
"""


def test_every_construct_round_trips() -> None:
    written = round_trip(EVERYTHING)
    assert written.startswith("SCHEMA everything 'version 1';\n  USE FROM other;\n")
    assert "\n\nSCHEMA other;\n" in written
    assert "wr5 : QUERY(p <* [SELF] | p\\point.x > 0)[1].x = (1 + 2) * 3" in written
    assert "'it''s' + \"000000E9\" LIKE" in written  # é is not ASCII: encoded


def test_bare_declarations_and_layout() -> None:
    written = round_trip("ENTITY e; a : INTEGER; END_ENTITY;")
    assert written == "ENTITY e;\n  a : INTEGER;\nEND_ENTITY;\n"
    schema = parse_express("SCHEMA s; TYPE t = INTEGER; END_TYPE; END_SCHEMA;")
    assert write_express(schema.schemas[0]) == (
        "SCHEMA s;\n\n  TYPE t = INTEGER;\n  END_TYPE;\n\nEND_SCHEMA;\n"
    )


def test_parts_print_alone() -> None:
    assert type_node_text(ex.SimpleType("STRING", ex.Literal_("int", 3))) == "STRING(3)"
    expr = ex.AndOrExpr(
        ex.SupertypeRef("a"),
        ex.AndOrExpr(ex.SupertypeRef("b"), ex.SupertypeRef("c")),
    )
    assert supertype_text(expr) == "a ANDOR (b ANDOR c)"
    stmt = ex.If(ex.Name("x"), (ex.Return(),))
    assert statement_text(stmt, 1) == "  IF x THEN\n    RETURN;\n  END_IF;"
    assert expression_text(ex.Literal_("real", 2.0)) == "2.0"
    # Annex A rule 142 wants a '.' before an exponent too
    assert expression_text(ex.Literal_("real", 1e18)) == "1.0e+18"
    assert expression_text(ex.Literal_("real", 1.5e-9)) == "1.5e-09"
    # rule 306: a unary operand that is not a primary is parenthesised
    assert expression_text(ex.UnaryOp("-", ex.Literal_("int", -5))) == "-(-5)"


# --------------------------------------------------------------------------
# Expressions: any tree, with parentheses exactly where they are needed
# --------------------------------------------------------------------------
_names = st.sampled_from(["a", "b", "x1", "SELF", "PI", "my_attr"])
_ops = sorted(ex._REL_OPS | ex._ADD_OPS | ex._MUL_OPS | {"**"})
_leaves: st.SearchStrategy[ex.Expr] = st.one_of(
    st.builds(ex.Name, _names),
    st.builds(lambda v: ex.Literal_("int", v), st.integers(0, 10**12)),
    st.builds(
        lambda v: ex.Literal_("real", v),
        st.floats(0, 1e300, allow_nan=False, allow_infinity=False),
    ),
    st.builds(lambda v: ex.Literal_("str", v), st.text(max_size=6)),
    st.builds(lambda v: ex.Literal_("bin", v), st.text("01", min_size=1, max_size=8)),
    st.sampled_from(
        [
            ex.Literal_("logical", True),
            ex.Literal_("logical", False),
            ex.Literal_("logical", None),
            ex.Literal_("indeterminate", None),
        ]
    ),
)


def _composites(children: st.SearchStrategy[ex.Expr]) -> st.SearchStrategy[ex.Expr]:
    small = st.lists(children, max_size=3).map(tuple)
    return st.one_of(
        st.builds(ex.UnaryOp, st.sampled_from(["+", "-", "NOT"]), children),
        st.builds(ex.BinaryOp, st.sampled_from(_ops), children, children),
        st.builds(ex.Call, st.sampled_from(["f", "point", "SQRT"]), small),
        st.builds(ex.AttributeQualifier, children, _names),
        st.builds(ex.GroupQualifier, children, st.sampled_from(["e", "point"])),
        st.builds(ex.IndexQualifier, children, children, st.none() | children),
        st.builds(
            ex.Interval,
            children,
            st.sampled_from(["<", "<="]),
            children,
            st.sampled_from(["<", "<="]),
            children,
        ),
        st.builds(ex.Query, st.sampled_from(["q", "v"]), children, children),
        st.builds(
            ex.AggregateInit,
            st.lists(st.tuples(children, st.none() | children), max_size=3).map(tuple),
        ),
    )


expressions = st.recursive(_leaves, _composites, max_leaves=12)


@settings(max_examples=400, deadline=None)
@given(expressions)
def test_any_expression_round_trips(expr: ex.Expr) -> None:
    text = expression_text(expr)
    parsed = parse_expression(text)
    assert parsed is not None, text
    assert shape(parsed) == shape(expr), text


@pytest.mark.parametrize(
    ("expr", "text"),
    [
        ("a - (b - c)", "a - (b - c)"),
        ("(a - b) - c", "a - b - c"),
        ("(a = b) = c", "(a = b) = c"),
        ("(a ** b) ** c", "(a ** b) ** c"),
        ("-(a ** b)", "-(a ** b)"),
        ("(-a) ** b", "-a ** b"),
        ("-(-a)", "-(-a)"),
        ("a - (-b)", "a - -b"),
        ("NOT (a AND b)", "NOT (a AND b)"),
        ("NOT ({1 < a < 2})", "NOT ({1 < a < 2})"),
        ("-([1])", "-([1])"),
        ("NOT (QUERY(q <* s | TRUE))", "NOT (QUERY(q <* s | TRUE))"),
        ("-a.b[1]", "-a.b[1]"),
        ("(a OR b) AND c", "(a OR b) AND c"),
        ("(1).x", "(1).x"),
        ("(a + b)[1]", "(a + b)[1]"),
        ("[a = b : (c < d)]", "[a = b : (c < d)]"),
    ],
)
def test_minimal_parentheses(expr: str, text: str) -> None:
    tree = parse_expression(expr)
    assert tree is not None
    assert expression_text(tree) == text


# --------------------------------------------------------------------------
# Real schemas
# --------------------------------------------------------------------------
_REAL = [
    "mim_lf.exp",
    "ISO 10303-21/step_merged_ap_schema.exp",
    "smrl/modules/ap242_managed_model_based_3d_engineering/mim_concatenated.exp",
    "smrl/modules/ap242_managed_model_based_3d_engineering/arm_concatenated.exp",
    "smrl/modules/ap210_electronic_assembly_interconnect_and_packaging_design/arm_lf.exp",
    "smrl/resources/mathematical_functions_schema/mathematical_functions_schema.exp",
]


@pytest.mark.parametrize("name", _REAL)
def test_real_schemas_round_trip(name: str) -> None:
    path = DOCS / name
    if not path.exists():  # pragma: no cover - reference data is in the repo
        pytest.skip(f"{name} not present")
    text = path.read_text(encoding="utf-8", errors="replace")
    tree = parse_express(text)
    assert [i.code for i in tree.issues if i.code != "reserved"] == (
        # assembled from HTML pages in name order, its CONSTANT block follows
        # the declarations (Annex A rule 295); the writer puts it first
        ["grammar"] if name.startswith("ISO 10303-21/") else []
    )
    written = write_express(tree)
    again = parse_express(written)
    # writing yields what Annex A allows, warnings included
    assert [i for i in again.issues if i.code != "reserved"] == []
    assert shape(again.schemas) == shape(tree.schemas)
    assert write_express(again) == written
