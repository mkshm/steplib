"""The EXPRESS (ISO 10303-11) parser and reference checker."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

import step21
from step21 import Schema
from step21.express import (
    AggregateInit,
    AggregationType,
    Alias,
    AndExpr,
    AndOrExpr,
    Assignment,
    AttributeQualifier,
    BinaryOp,
    Call,
    Case,
    Compound,
    EntityDecl,
    EnumerationType,
    Escape,
    ExpressSyntaxError,
    GenericType,
    GroupQualifier,
    If,
    IndexQualifier,
    Interval,
    Literal_,
    Name,
    NamedType,
    NullStmt,
    OneOf,
    ProcedureCall,
    Query,
    Repeat,
    Return,
    SelectType,
    SimpleType,
    Skip,
    UnaryOp,
    check_references,
    parse_express,
    parse_type,
    supertype_names,
)
from step21.express_html import express_from_html_dir, extract_express_from_html

MERGED = (
    Path(__file__).parent.parent / "docs" / "ISO 10303-21" / "step_merged_ap_schema.exp"
)


def only_schema(text: str) -> EntityDecl | None:
    f = parse_express(text)
    assert f.issues == [], [str(i) for i in f.issues]
    return None


def expr_of(text: str) -> object:
    """Parse `text` as the WHERE expression of a throwaway entity."""
    f = parse_express(f"ENTITY e; WHERE wr1: {text}; END_ENTITY;")
    assert f.issues == [], [str(i) for i in f.issues]
    return f.schemas[0].entities["E"].where[0].expr


# --------------------------------------------------------------------------
# Lexical elements (clause 7)
# --------------------------------------------------------------------------
def test_lexical_elements() -> None:
    f = parse_express(
        """
        (* outer (* nested *) still a comment *)
        SCHEMA s 'version 1';  -- tail remark
        CONSTANT
          a : STRING := 'it''s';
          b : STRING := "000000410000263A";
          c : BINARY := %1011;
          d : REAL := 1.5E-3;
          e : INTEGER := 42;
        END_CONSTANT;
        END_SCHEMA;
        """
    )
    assert f.issues == []
    (s,) = f.schemas
    assert (s.name, s.version) == ("s", "version 1")
    values = {k: c.value for k, c in s.constants.items()}
    assert values["A"] == Literal_("str", "it's", values["A"].pos)
    assert isinstance(values["B"], Literal_) and values["B"].value == "A☺"
    assert isinstance(values["C"], Literal_) and values["C"].value == "1011"
    assert isinstance(values["D"], Literal_) and values["D"].value == 1.5e-3
    assert isinstance(values["E"], Literal_) and values["E"].kind == "int"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("(* never closed", "unterminated comment"),
        ("CONSTANT x : STRING := 'open", "unterminated string"),
        # 7.5.4: a newline ends a string literal abnormally (7.1.5.2)
        (
            "CONSTANT x : STRING := 'two\nlines'; END_CONSTANT;",
            "a string literal cannot span lines",
        ),
        (
            "CONSTANT x : STRING := 'two\r\nlines'; END_CONSTANT;",
            "a string literal cannot span lines",
        ),
        ('CONSTANT x : STRING := "0000', "unterminated encoded string"),
        (
            'CONSTANT x : STRING := "ZZZZZZZZ"; END_CONSTANT;',
            "malformed encoded string",
        ),
        ("ENTITY e; a : REAL; END_ENTITY; $", "unexpected character"),
    ],
)
def test_lexical_errors(text: str, message: str) -> None:
    assert any(message in i.message for i in parse_express(text).issues)
    with pytest.raises(ExpressSyntaxError, match=message):
        parse_express(text, strict=True)


def test_string_on_two_lines_is_recovered_locally() -> None:
    """The string ends at the newline; only the items it breaks are lost."""
    f = parse_express(
        "SCHEMA s; CONSTANT\n a : STRING := 'one';\n"
        " b : STRING := 'Ed''s Computer\n Store';\n"
        " c : STRING := 'tab\there';\n END_CONSTANT;\n"
        " ENTITY e; END_ENTITY; END_SCHEMA;"
    )
    errors = [(i.line, i.message) for i in f.issues]
    assert errors[0] == (
        3,
        "unterminated string: a string literal cannot span lines (7.5.4)",
    )
    assert all(line in (3, 4) for line, _ in errors)  # nothing past line 4
    (s,) = f.schemas
    assert list(s.entities) == ["E"]
    a = s.constants["A"].value
    assert isinstance(a, Literal_) and a.value == "one"


# --------------------------------------------------------------------------
# Declarations (clause 9)
# --------------------------------------------------------------------------
ENTITIES = """
SCHEMA geo;
ENTITY shape ABSTRACT SUPERTYPE OF (ONEOF(circle, square) ANDOR (tagged AND named));
  label : OPTIONAL STRING(8) FIXED;
END_ENTITY;
ENTITY circle SUBTYPE OF (shape);
  radius, r2 : REAL(6);
  centre : point;
DERIVE
  area : REAL := PI * radius ** 2;
  SELF\\shape.label RENAMED tag : STRING := 'c';
INVERSE
  owners : SET [1:?] OF holder FOR held;
  one : holder FOR single;
  many : BAG OF holder FOR held;
UNIQUE
  ur1 : radius, centre;
  SELF\\shape.label;
WHERE
  positive : radius > 0;
  radius < 100;
END_ENTITY;
ENTITY square SUBTYPE OF (shape); side : REAL; END_ENTITY;
ENTITY tagged SUBTYPE OF (shape); END_ENTITY;
ENTITY named SUBTYPE OF (shape); END_ENTITY;
ENTITY point; xy : ARRAY [1:2] OF OPTIONAL UNIQUE REAL; END_ENTITY;
ENTITY holder; held : SET [0:?] OF circle; single : circle; END_ENTITY;
ENTITY plain ABSTRACT; END_ENTITY;
END_SCHEMA;
"""


def test_entity_clauses() -> None:
    f = parse_express(ENTITIES)
    assert f.issues == []
    s = f.schemas[0]
    shape = s.entities["SHAPE"]
    assert shape.abstract and shape.supertype_of is not None
    assert isinstance(shape.supertype_of, AndOrExpr)
    assert isinstance(shape.supertype_of.left, OneOf)
    assert isinstance(shape.supertype_of.right, AndExpr)
    assert [r.name for r in supertype_names(shape.supertype_of)] == [
        "circle", "square", "tagged", "named",
    ]  # fmt: skip
    label_type = shape.explicit[0].type
    assert isinstance(label_type, SimpleType) and label_type.fixed
    assert shape.explicit[0].optional
    assert s.entities["PLAIN"].abstract and s.entities["PLAIN"].supertype_of is None

    c = s.entities["CIRCLE"]
    assert c.subtype_of == ("shape",)
    assert [a.name for a in c.explicit[0].names] == ["radius", "r2"]
    assert [d.target.visible_name for d in c.derived] == ["area", "tag"]
    renamed = c.derived[1].target
    assert (renamed.entity, renamed.name, renamed.renamed) == ("shape", "label", "tag")
    assert c.derived[0].text == "PI * radius ** 2"
    owners, one, many = c.inverse
    assert owners.aggregate == "SET" and isinstance(owners.low, Literal_)
    assert one.aggregate is None and one.attribute == "single"
    assert many.aggregate == "BAG" and many.low is None
    assert [u.label for u in c.unique] == ["ur1", "UR2"]
    assert c.unique[1].attributes[0].entity == "shape"
    assert [(w.label, w.text) for w in c.where] == [
        ("positive", "radius > 0"),
        ("WR2", "radius < 100"),
    ]
    xy = s.entities["POINT"].explicit[0].type
    assert isinstance(xy, AggregationType)
    assert (xy.kind, xy.optional, xy.unique) == ("ARRAY", True, True)
    assert xy.text == "ARRAY [1:2] OF OPTIONAL UNIQUE REAL"
    assert check_references(f) == []


def test_types_including_2004_extensions() -> None:
    f = parse_express(
        """
        SCHEMA t;
        TYPE base_sel = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;
        TYPE ext_sel = SELECT BASED_ON base_sel WITH (thing); END_TYPE;
        TYPE plain_sel = SELECT (thing, measure); END_TYPE;
        TYPE base_enum = EXTENSIBLE ENUMERATION; END_TYPE;
        TYPE ext_enum = ENUMERATION BASED_ON base_enum WITH (extra); END_TYPE;
        TYPE colour = ENUMERATION OF (red, green); END_TYPE;
        TYPE measure = REAL; WHERE wr1 : SELF >= 0.0; END_TYPE;
        TYPE pts = LIST [1:?] OF UNIQUE thing; END_TYPE;
        ENTITY thing; END_ENTITY;
        END_SCHEMA;
        """
    )
    assert f.issues == []
    types = f.schemas[0].types
    base = types["BASE_SEL"].underlying
    assert isinstance(base, SelectType) and base.extensible and base.generic_entity
    ext = types["EXT_SEL"].underlying
    assert isinstance(ext, SelectType) and ext.based_on == "base_sel"
    assert ext.items == ("thing",)
    e = types["EXT_ENUM"].underlying
    assert isinstance(e, EnumerationType) and e.based_on == "base_enum"
    assert isinstance(types["BASE_ENUM"].underlying, EnumerationType)
    assert types["MEASURE"].where[0].text == "SELF >= 0.0"
    assert check_references(f) == []


ALGORITHMS = """
SCHEMA alg;
CONSTANT limit : INTEGER := 10; END_CONSTANT;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
ENTITY item; size : INTEGER; parts : LIST OF item; END_ENTITY;
FUNCTION total (items : AGGREGATE:agg OF GENERIC:gen; VAR acc : INTEGER;
                k : GENERIC_ENTITY) : INTEGER;
  TYPE local_t = INTEGER; END_TYPE;
  FUNCTION helper (x : INTEGER) : INTEGER; RETURN (x + 1); END_FUNCTION;
  CONSTANT step : INTEGER := 1; END_CONSTANT;
  LOCAL
    n : local_t := 0;
    s : SET OF item := [];
    c : colour;
  END_LOCAL;
  REPEAT i := 1 TO HIINDEX(items) BY step WHILE n < limit UNTIL n > 100;
    n := n + helper(i);
    IF NOT (n IN [1, 2:3]) THEN SKIP; ELSE ; END_IF;
  END_REPEAT;
  CASE n OF
    1, 2 : n := 0;
    3 : BEGIN ESCAPE; END;
    OTHERWISE : n := -n;
  END_CASE;
  ALIAS it FOR s; INSERT(it, item(1, []), 0); END_ALIAS;
  bump(acc);
  s := QUERY(x <* s | {0 < x.size <= limit} AND (x :<>: x));
  c := colour.red;
  n := SIZEOF(s) MOD 2 + s[1].parts[1]\\item.size;
  RETURN (n);
END_FUNCTION;
PROCEDURE bump (VAR v : INTEGER); v := v + 1; END_PROCEDURE;
RULE limited FOR (item);
  LOCAL big : SET OF item := []; END_LOCAL;
  big := QUERY(it <* item | it.size > limit);
WHERE
  wr1 : SIZEOF(big) = 0;
END_RULE;
SUBTYPE_CONSTRAINT item_sc FOR item;
  ABSTRACT SUPERTYPE;
  TOTAL_OVER (item);
  ONEOF(item);
END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""


def test_functions_procedures_rules_and_statements() -> None:
    f = parse_express(ALGORITHMS)
    # `VAR` on a function parameter is read, but Annex A allows it only on
    # procedures (rule 221 vs 272)
    assert [(i.severity, i.code, i.line) for i in f.issues] == [
        ("warning", "grammar", 6)
    ], [str(i) for i in f.issues]
    s = f.schemas[0]
    fn = s.functions["TOTAL"]
    assert [p.names for p in fn.params] == [("items",), ("acc",), ("k",)]
    assert [p.var for p in fn.params] == [False, True, False]
    agg = fn.params[0].type
    assert isinstance(agg, AggregationType) and agg.kind == "AGGREGATE"
    assert agg.label == "agg" and isinstance(agg.element, GenericType)
    assert isinstance(fn.params[2].type, GenericType) and fn.params[2].type.entity
    assert [d.name for d in fn.declarations] == ["local_t", "helper"]
    assert [lv.names for lv in fn.locals] == [("n",), ("s",), ("c",)]
    kinds = [type(st) for st in fn.body]
    assert kinds == [
        Repeat,
        Case,
        Alias,
        ProcedureCall,
        Assignment,
        Assignment,
        Assignment,
        Return,
    ]
    rep = fn.body[0]
    assert isinstance(rep, Repeat) and rep.variable == "i" and rep.step is not None
    assert rep.while_ is not None and rep.until is not None
    assert isinstance(rep.body[1], If) and isinstance(rep.body[1].then[0], Skip)
    assert isinstance(rep.body[1].otherwise[0], NullStmt)
    case = fn.body[1]
    assert (
        isinstance(case, Case) and len(case.actions) == 2 and case.otherwise is not None
    )
    assert isinstance(case.actions[1][1], Compound)
    assert isinstance(case.actions[1][1].body[0], Escape)
    alias = fn.body[2]
    assert isinstance(alias, Alias) and isinstance(alias.body[0], ProcedureCall)
    assert s.procedures["BUMP"].params[0].var
    rule = s.rules["LIMITED"]
    assert rule.entities == ("item",) and rule.where[0].label == "wr1"
    sc = s.subtype_constraints["ITEM_SC"]
    assert sc.abstract and sc.total_over == ("item",) and isinstance(sc.expr, OneOf)
    assert check_references(f) == []


def test_expression_precedence_and_forms() -> None:
    e = expr_of("a + b * c ** 2 > -d")
    assert isinstance(e, BinaryOp) and e.op == ">"
    assert isinstance(e.left, BinaryOp) and e.left.op == "+"
    mul = e.left.right
    assert isinstance(mul, BinaryOp) and mul.op == "*"
    assert isinstance(mul.right, BinaryOp) and mul.right.op == "**"
    assert isinstance(e.right, UnaryOp)
    e = expr_of("NOT a AND b")
    assert isinstance(e, BinaryOp) and e.op == "AND" and isinstance(e.left, UnaryOp)
    e = expr_of("SELF\\base.x[1:2].y")
    assert isinstance(e, AttributeQualifier)
    assert isinstance(e.base, IndexQualifier) and e.base.high is not None
    assert isinstance(e.base.base, AttributeQualifier)
    assert isinstance(e.base.base.base, GroupQualifier)
    e = expr_of("[a, b : 3] || e(1, ?)")
    assert isinstance(e, BinaryOp) and e.op == "||"
    assert isinstance(e.left, AggregateInit) and e.left.elements[1][1] is not None
    assert isinstance(e.right, Call) and e.right.args[1] == Literal_(
        "indeterminate", None, e.right.args[1].pos
    )
    e = expr_of("{1 <= x < 2} AND (QUERY(q <* s | TRUE) :=: s) OR n[1] LIKE 'a?'")
    assert isinstance(e, BinaryOp) and e.op == "LIKE"
    left = e.left
    assert isinstance(left, BinaryOp) and left.op == "OR"
    assert isinstance(left.left, BinaryOp) and isinstance(left.left.left, Interval)
    assert isinstance(left.left.right, BinaryOp)
    assert isinstance(left.left.right.left, Query)
    e = expr_of("UNKNOWN XOR FALSE")
    assert isinstance(e, BinaryOp) and e.left == Literal_("logical", None, e.left.pos)
    assert isinstance(expr_of("x DIV 2 - y / 3.0"), BinaryOp)
    assert isinstance(expr_of("e.x"), AttributeQualifier)
    assert isinstance(expr_of("n"), Name)


def test_parse_type() -> None:
    node = parse_type("LIST [1:?] OF UNIQUE point")
    assert isinstance(node, AggregationType) and node.unique
    assert isinstance(node.element, NamedType)
    assert isinstance(parse_type("SELECT (a, b)"), SelectType)
    assert isinstance(parse_type("STRING(5) FIXED"), SimpleType)
    assert parse_type("LIST OF") is None
    assert parse_type("REAL extra") is None
    assert parse_type("'unterminated") is None


# --------------------------------------------------------------------------
# Error recovery and diagnostics
# --------------------------------------------------------------------------
def test_recovery_skips_only_the_broken_declaration() -> None:
    f = parse_express(
        """
        SCHEMA s;
        ENTITY broken; x : ; END_ENTITY;
        ENTITY fine; y : REAL; END_ENTITY;
        FUNCTION bad (x : REAL) : REAL; RETURN (x +); END_FUNCTION;
        TYPE ok = INTEGER; END_TYPE;
        stray tokens ;
        ENTITY fine; z : REAL; END_ENTITY;
        END_SCHEMA;
        """
    )
    s = f.schemas[0]
    # a broken attribute loses only itself; a broken statement its declaration
    assert set(s.entities) == {"BROKEN", "FINE"} and s.entities["BROKEN"].explicit == ()
    assert set(s.types) == {"OK"} and not s.functions
    assert [i.code for i in f.issues] == ["syntax", "syntax", "syntax", "duplicate"]
    assert f.issues[0].line == 3 and "expected" in f.issues[0].message
    assert str(f.issues[0]).startswith("line 3:")
    with pytest.raises(ExpressSyntaxError) as exc:
        parse_express(
            "SCHEMA s; ENTITY broken; x : ; END_ENTITY; END_SCHEMA;", strict=True
        )
    assert exc.value.line == 1


def test_recovery_inside_declarations() -> None:
    """Each `;`-terminated item recovers alone; unlabelled rules keep the
    numbers of their positions."""
    f = parse_express(
        """
        SCHEMA s;
        ENTITY e;
          a : INTEGER;
          b : LIST [1 : ) OF INTEGER;
          c : REAL;
        DERIVE
          d : REAL := c * ;
          e2 : REAL := c * 2;
        INVERSE
          users : SET OF e FOR ;
        UNIQUE
          a;
          b c;
          c;
        WHERE
          a > (0;
          c > 0;
          wr9 : TRUE;
        END_ENTITY;
        TYPE t = INTEGER;
        WHERE
          SELF > ;
          SELF < 10;
        END_TYPE;
        CONSTANT
          broken : INTEGER := ;
          fine : INTEGER := 1;
        END_CONSTANT;
        FUNCTION f : INTEGER;
          LOCAL x : := 1; y : INTEGER := 2; END_LOCAL;
          RETURN (y);
        END_FUNCTION;
        END_SCHEMA;
        """
    )
    s = f.schemas[0]
    e = s.entities["E"]
    assert [n.name for a in e.explicit for n in a.names] == ["a", "c"]
    assert [d.target.name for d in e.derived] == ["e2"]
    assert e.inverse == ()
    assert [u.label for u in e.unique] == ["UR1", "UR3"]
    assert [w.label for w in e.where] == ["WR2", "wr9"]
    assert [w.label for w in s.types["T"].where] == ["WR2"]
    assert list(s.constants) == ["FINE"]
    assert [v.names for v in s.functions["F"].locals] == [("y",)]
    # the CONSTANT block after declarations is read, with a rule 295 warning
    assert [(i.code, i.line) for i in f.issues] == sorted(
        [("syntax", n) for n in (5, 8, 11, 14, 17, 23, 27, 31)] + [("grammar", 26)],
        key=lambda c: c[1],
    )
    # no item boundary before the end of the file: the declaration is lost
    g = parse_express("SCHEMA s; ENTITY e; a : INTEGER")
    assert g.schemas[0].entities == {} and g.issues


def test_schema_header_and_end_errors() -> None:
    f = parse_express("SCHEMA ; ENTITY e; END_ENTITY; END_SCHEMA")
    assert [i.code for i in f.issues] == ["syntax", "syntax"]
    assert "E" in f.schemas[0].entities
    f = parse_express("SCHEMA s; ENTITY e; END_ENTITY;")
    assert "missing END_SCHEMA" in f.issues[0].message


def test_reserved_word_names_are_warned_not_rejected() -> None:
    f = parse_express(
        "ENTITY fixed; length : REAL; END_ENTITY; TYPE value = REAL; END_TYPE;"
    )
    assert {i.code for i in f.issues} == {"reserved"}
    assert all(i.severity == "warning" for i in f.issues)
    assert set(f.schemas[0].entities) == {"FIXED"}
    assert f.schemas[0].name == ""  # bare declarations form an unnamed schema


# --------------------------------------------------------------------------
# Reference checking
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("decl", "message"),
    [
        ("ENTITY e SUBTYPE OF (nope); END_ENTITY;", "unknown supertype 'nope'"),
        ("ENTITY e SUPERTYPE OF (ONEOF(nope)); END_ENTITY;", "unknown subtype 'nope'"),
        ("ENTITY e; a : nope; END_ENTITY;", "unknown type 'nope'"),
        ("ENTITY e; a : LIST [1:n] OF REAL; END_ENTITY;", "unresolved name 'n'"),
        ("ENTITY e; WHERE wr1 : nope > 0; END_ENTITY;", "unresolved name 'nope'"),
        ("ENTITY e; WHERE wr1 : nope(1); END_ENTITY;", "unknown function or entity"),
        (
            "ENTITY e; WHERE wr1 : SELF\\nope.x = 1; END_ENTITY;",
            "unknown entity 'nope'",
        ),
        (
            "ENTITY e SUBTYPE OF (base); SELF\\other.x : REAL; END_ENTITY;",
            "not a supertype",
        ),
        (
            "ENTITY e SUBTYPE OF (base); SELF\\base.nope : REAL; END_ENTITY;",
            "does not exist",
        ),
        (
            "ENTITY e; INVERSE i : SET OF nope FOR x; END_ENTITY;",
            "unknown entity 'nope'",
        ),
        ("ENTITY e; INVERSE i : SET OF base FOR nope; END_ENTITY;", "does not exist"),
        ("ENTITY e; UNIQUE ur1 : nope; END_ENTITY;", "unknown attribute 'nope'"),
        ("TYPE t = SELECT (base, nope); END_TYPE;", "unknown SELECT item 'nope'"),
        ("TYPE t = SELECT BASED_ON nope; END_TYPE;", "unknown BASED_ON type"),
        ("TYPE t = ENUMERATION BASED_ON nope; END_TYPE;", "unknown BASED_ON type"),
        ("TYPE t = REAL; WHERE wr1 : nope; END_TYPE;", "unresolved name 'nope'"),
        ("RULE r FOR (nope); WHERE wr1 : TRUE; END_RULE;", "unknown entity 'nope'"),
        (
            "FUNCTION f : REAL; nope(1); RETURN (0.0); END_FUNCTION;",
            "unknown procedure",
        ),
        (
            "FUNCTION f : REAL; RETURN (QUERY(q <* [1] | z)); END_FUNCTION;",
            "unresolved name 'z'",
        ),
        ("FUNCTION f : nope; RETURN (?); END_FUNCTION;", "unknown type 'nope'"),
        ("CONSTANT k : nope := 1; END_CONSTANT;", "unknown type 'nope'"),
        (
            "SUBTYPE_CONSTRAINT sc FOR nope; END_SUBTYPE_CONSTRAINT;",
            "unknown entity 'nope'",
        ),
        (
            "SUBTYPE_CONSTRAINT sc FOR base; TOTAL_OVER (nope); "
            "END_SUBTYPE_CONSTRAINT;",
            "TOTAL_OVER",
        ),
        (
            "SUBTYPE_CONSTRAINT sc FOR base; ONEOF(nope); END_SUBTYPE_CONSTRAINT;",
            "unknown entity",
        ),
        ("USE FROM missing;", "interfaced schema 'missing' not found"),
    ],
)
def test_unresolved_references(decl: str, message: str) -> None:
    # `decl` first: interfaces and constants precede declarations (rule 295)
    f = parse_express(
        f"SCHEMA s; {decl} ENTITY base; x : REAL; END_ENTITY; END_SCHEMA;"
    )
    assert f.issues == [], [str(i) for i in f.issues]
    issues = check_references(f)
    assert any(message in i.message for i in issues), [str(i) for i in issues]
    assert all(i.code == "unresolved" and i.line == 1 for i in issues)


def test_resolution_scopes() -> None:
    """Names that must resolve: inherited/derived/inverse attributes, locals,
    loop and alias variables, enumeration items, constants, nested types."""
    f = parse_express(
        """
        SCHEMA s;
        CONSTANT k : INTEGER := 2; END_CONSTANT;
        TYPE colour = ENUMERATION OF (red); END_TYPE;
        ENTITY base; x : REAL; DERIVE d : REAL := x * k; END_ENTITY;
        ENTITY sub SUBTYPE OF (base);
          c : colour;
        INVERSE back : SET OF holder FOR held;
        UNIQUE ur1 : x;
        WHERE
          wr1 : (d > x) AND (c = red) AND (SIZEOF(back) >= 0);
          wr2 : SELF\\base.x > 0;
        END_ENTITY;
        ENTITY holder; held : sub; END_ENTITY;
        FUNCTION f (a : INTEGER) : INTEGER;
          ENTITY local_e; END_ENTITY;
          LOCAL v : local_e; END_LOCAL;
          REPEAT j := 1 TO a; ALIAS w FOR v; ; END_ALIAS; END_REPEAT;
          RETURN (a + k);
        END_FUNCTION;
        END_SCHEMA;
        """
    )
    assert f.issues == []
    assert check_references(f) == []


def test_interfaces_between_schemas() -> None:
    text = """
    SCHEMA lib;
      TYPE colour = ENUMERATION OF (red, green); END_TYPE;
      ENTITY shape; c : colour; END_ENTITY;
      ENTITY spare; END_ENTITY;
    END_SCHEMA;
    SCHEMA mid;
      USE FROM lib (shape AS figure);
      REFERENCE FROM lib;
    END_SCHEMA;
    SCHEMA app;
      USE FROM mid;
      USE FROM lib (nothing_here);
      ENTITY drawing; f : figure; s : spare; WHERE wr1 : f.c = red; END_ENTITY;
    END_SCHEMA;
    """
    f = parse_express(text)
    assert f.issues == []
    issues = check_references(f)
    # mid only REFERENCEs spare and colour, and REFERENCE does not chain
    # (11.3): app sees neither, nor colour's item red (10.2 f)
    assert [i.message for i in issues] == [
        "lib does not declare 'nothing_here'",
        "unknown type 'spare'",
        "unresolved name 'red'",
    ]
    schema = Schema.from_express(text)
    assert schema.name == "app"
    assert {"DRAWING", "SHAPE", "FIGURE", "SPARE"} <= set(schema.entities)
    assert schema.entities["FIGURE"] is schema.entities["SHAPE"]
    lib = Schema.from_express(text, schema="lib")
    assert lib.name == "lib" and "DRAWING" not in lib.entities
    assert Schema.from_express(text, schema="absent").entities == {}


def test_interfaced_items_can_be_interfaced_on() -> None:
    """`USE FROM mid (item)` where mid only interfaces item (Part 11 11.4)."""
    f = parse_express(
        """
        SCHEMA base; ENTITY item; END_ENTITY; END_SCHEMA;
        SCHEMA mid; USE FROM base (item AS piece); END_SCHEMA;
        SCHEMA app;
          USE FROM mid (piece);
          REFERENCE FROM mid (item);
          ENTITY holder; p : piece; END_ENTITY;
        END_SCHEMA;
        """
    )
    # `item` is visible in mid only as `piece`
    assert [i.message for i in check_references(f)] == ["mid does not declare 'item'"]


def test_implicit_interfaces_give_structure_not_names() -> None:
    """Interfacing an entity brings its supertypes along (11.4.3): their
    attributes are inherited, but they cannot be named."""
    f = parse_express(
        """
        SCHEMA res;
          ENTITY representation; items : SET OF INTEGER; END_ENTITY;
          ENTITY shape_representation SUBTYPE OF (representation); END_ENTITY;
        END_SCHEMA;
        SCHEMA module;
          USE FROM res (shape_representation);
          ENTITY wire_representation SUBTYPE OF (shape_representation);
          WHERE
            wr1 : SIZEOF(items) > 0;
            wr2 : SIZEOF(SELF.items) > 0;
          END_ENTITY;
          ENTITY holder; r : representation; END_ENTITY;
        END_SCHEMA;
        """
    )
    assert [i.message for i in check_references(f)] == ["unknown type 'representation'"]
    assert step21.check_types(f) == []


def test_interface_graphs_are_walked_once() -> None:
    """Selective interfaces forming diamonds, 2**24 paths deep.

    The checker used to walk every path (exponential: it never finished on
    SMRL's AP242 short forms); each schema is now computed once.
    """
    layers = 24
    text = ["SCHEMA a0; ENTITY e; END_ENTITY; END_SCHEMA;"]
    text.append("SCHEMA b0; USE FROM a0 (e); END_SCHEMA;")
    for i in range(1, layers + 1):
        for side in "ab":
            text.append(
                f"SCHEMA {side}{i}; USE FROM a{i - 1} (e); USE FROM b{i - 1} (e);"
                " END_SCHEMA;"
            )
    text.append(
        f"SCHEMA app; USE FROM a{layers} (e); ENTITY h; x : e; END_ENTITY; END_SCHEMA;"
    )
    f = parse_express("\n".join(text))
    start = time.perf_counter()
    assert check_references(f) == []
    assert step21.check_semantics(f) == []
    assert time.perf_counter() - start < 10  # milliseconds now; hours before


def test_missing_schema_is_reported_where_it_is_interfaced() -> None:
    f = parse_express(
        "SCHEMA a; USE FROM missing; END_SCHEMA; SCHEMA b; USE FROM a; END_SCHEMA;"
    )
    assert [(i.message, i.scope) for i in check_references(f)] == [
        ("interfaced schema 'missing' not found", "schema a")
    ]


def test_tagged_remarks_resolve_in_their_scope() -> None:
    """Part 11 7.1.6.3: `(*"tag" ...*)` and `--"tag" ...` are about an item."""
    f = parse_express(
        """(*"s" The schema. *)
        SCHEMA s;
          TYPE colour = ENUMERATION OF (red, green); END_TYPE;
          ENTITY e;
            a : INTEGER; --"a" an attribute, tagged inside its entity
          WHERE
            wr1 : a > 0;
          END_ENTITY;
          (* "e.wr1" from the schema scope, (* nested *) and spread
             over lines *)
          (*"colour.red" an enumeration item*)
          --"s.e" a fully qualified tag
          -- an untagged remark
          (*"nothing.here" names nothing *)
          FUNCTION f (x : INTEGER) : INTEGER;
            LOCAL y : INTEGER; END_LOCAL;
            (*"y" a local *)
            RETURN (x);
          END_FUNCTION;
        END_SCHEMA;
        """
    )
    targets = [(r.tag, f.remark_target(r), r.embedded) for r in f.remarks]
    assert targets == [
        (("s",), ("S",), True),
        (("a",), ("S", "E", "A"), False),
        (("e", "wr1"), ("S", "E", "WR1"), True),
        (("colour", "red"), ("S", "COLOUR", "RED"), True),
        (("s", "e"), ("S", "E"), False),
        ((), None, False),
        (("nothing", "here"), None, True),
        (("y",), ("S", "F", "Y"), True),
    ]
    assert [r.text for r in f.remarks_on("S", "E", "WR1")] == [
        " from the schema scope, (* nested *) and spread\n             over lines "
    ]
    assert [r.text for r in f.remarks_on("s", "e", "a")] == [
        " an attribute, tagged inside its entity"
    ]
    assert f.remarks[0].text == " The schema. "


def test_unclosed_remark_is_read_unnested() -> None:
    """Remarks nest, so `(*$id$)` would swallow the file (SMRL's AP209)."""
    f = parse_express(
        "(*$id$)\n(* header *)\nSCHEMA s; ENTITY e; END_ENTITY; END_SCHEMA;"
    )
    assert [i.message for i in f.issues] == [
        "unterminated comment (read up to its first '*)')"
    ]
    assert list(f.schemas[0].entities) == ["E"]
    g = parse_express("SCHEMA s; ENTITY e; END_ENTITY; END_SCHEMA; (* open")
    assert [i.message for i in g.issues] == ["unterminated comment"]


# --------------------------------------------------------------------------
# Real-world acceptance: the merged AP242 long form
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def merged_text() -> str:
    if not MERGED.exists():  # pragma: no cover - reference data is in the repo
        pytest.skip("merged AP schema not present")
    return MERGED.read_text(encoding="utf-8")


def test_merged_ap_schema_parses_and_resolves_completely(merged_text: str) -> None:
    f = parse_express(merged_text)
    # The file is assembled from HTML pages in name order (`express_html`),
    # which puts its CONSTANT block (t_constant.html) after the declarations:
    # Annex A rule 295 wants it first. Read the same either way.
    assert [(i.severity, i.code, i.message) for i in f.issues] == [
        (
            "warning",
            "grammar",
            "a schema has at most one constant block, before its declarations "
            "(ISO 10303-11 Annex A rule 295)",
        )
    ]
    (s,) = f.schemas
    assert s.name == "step_merged_ap_schema"
    counts = (
        len(s.entities), len(s.types), len(s.functions), len(s.rules), len(s.constants),
    )  # fmt: skip
    assert counts == (2580, 544, 402, 371, 36)
    assert check_references(f) == []
    schema = Schema.from_express(merged_text)
    # legality and type findings are pinned in test_express_check.py, the
    # grammar warning above
    assert [
        i
        for i in schema.check()
        if i.code not in ("illegal", "uninstantiable", "type", "grammar")
    ] == []
    inverses = sum(len(e.inverses) for e in schema.entities.values())
    uniques = sum(len(e.uniques) for e in schema.entities.values())
    derived = sum(len(e.derived) for e in schema.entities.values())
    assert inverses > 50 and uniques > 50 and derived > 200


# --------------------------------------------------------------------------
# HTML extraction keeps only complete declarations
# --------------------------------------------------------------------------
def test_html_extraction_keeps_constants_and_drops_outlines(tmp_path: Path) -> None:
    (tmp_path / "schema.html").write_text(
        "<PRE>SCHEMA s;\n CONSTANT;\n TYPE <A>t</A>;\nEND_SCHEMA;</PRE>",
        encoding="utf-8",
    )
    (tmp_path / "t_constant.html").write_text(
        "<PRE>(* SCHEMA s; *)</PRE>"
        "<PRE>CONSTANT\n k : INTEGER := 1;\nEND_CONSTANT;</PRE>",
        encoding="utf-8",
    )
    text = express_from_html_dir(tmp_path)
    assert "schema.html" not in text and "END_CONSTANT" in text
    assert "(* SCHEMA" not in text
    assert extract_express_from_html("<PRE>ENTITY e;</PRE>") == ""
    assert Schema.from_express(text).constants.keys() == {"K"}


# --------------------------------------------------------------------------
# Annex A conformance: accepted, but warned about with the rule
# --------------------------------------------------------------------------
_FN = "FUNCTION f : INTEGER; {} RETURN (1); END_FUNCTION;"


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        (_FN.format("n := 1e5;"), 142),
        (_FN.format("n := 'a\tb';"), None),  # tab: allowed in strings
        (_FN.format("n := 'café';"), 144),
        (_FN.format("n := 'a\x01';"), 144),
        (_FN.format('n := "";'), 140),
        (_FN.format('n := "0000004";'), 140),
        (_FN.format('n := "00000041 00000042";'), 140),
        (_FN.format('n := "0000004100000042";'), None),
        ("(* caf\u00e9 *)", 145),  # outside the EXPRESS character set (7.1)
        ("-- caf\u00e9", 149),
        ("(* tab\tand (* nested *) *) -- tab\t", None),
        ("(* \x0c form feed *)", 145),
        (_FN.format("INSERT();"), 167),
        (_FN.format("p();"), 167),
        (_FN.format("n := SIZEOF();"), 167),
        (_FN.format("n := -[1];"), 306),
        (_FN.format("n := - -1;"), 306),
        (_FN.format("n := NOT NOT TRUE;"), 306),
        (_FN.format("n := NOT {1 < 2 < 3};"), 306),
        (_FN.format("n := NOT ({1 < 2 < 3});"), None),
        (_FN.format("n := 'abc'[1];"), 269),
        (_FN.format("n := (n).x;"), 269),
        (_FN.format("n := [1, 2][1];"), 269),
        (_FN.format("n := QUERY(q <* s | TRUE)[1];"), 269),
        (_FN.format("g(1) := 2;"), 176),
        (_FN.format("g(1).x := 2;"), 176),
        (_FN.format("n.x[1] := 2;"), None),
        (_FN.format("ALIAS a FOR g(1); ; END_ALIAS;"), 174),
        (_FN.format("ALIAS a FOR n; END_ALIAS;"), 174),
        (_FN.format("BEGIN END;"), 192),
        (_FN.format("IF TRUE THEN END_IF;"), 233),
        (_FN.format("IF TRUE THEN ; ELSE END_IF;"), 233),
        (_FN.format("REPEAT UNTIL TRUE; END_REPEAT;"), 286),
        (_FN.format("CASE 1 OF OTHERWISE : ; 1 : ; END_CASE;"), 191),
        (_FN.format("CASE 1 OF OTHERWISE : ; OTHERWISE : ; END_CASE;"), 191),
        (_FN.format("CASE 1 OF 1 : ; OTHERWISE : ; END_CASE;"), None),
        ("FUNCTION f : INTEGER; END_FUNCTION;", 220),
        ("PROCEDURE p; END_PROCEDURE;", None),
        ("FUNCTION f (VAR x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;", 221),
        ("PROCEDURE p (VAR x : INTEGER); END_PROCEDURE;", None),
        ("FUNCTION f : INTEGER; LOCAL END_LOCAL; RETURN (1); END_FUNCTION;", 252),
        ("TYPE t = GENERIC; END_TYPE;", 332),
        ("TYPE t = GENERIC_ENTITY; END_TYPE;", 332),
        ("TYPE t = AGGREGATE OF INTEGER; END_TYPE;", 332),
        ("TYPE t = ARRAY OF INTEGER; END_TYPE;", 175),
        ("TYPE t = SET OF ARRAY OF INTEGER; END_TYPE;", 175),
        ("TYPE t = LIST OF GENERIC; END_TYPE;", 240),
        ("TYPE t = SET OF INTEGER; END_TYPE;", None),
        ("TYPE t = INTEGER(5); END_TYPE;", 241),
        ("TYPE t = NUMBER(5); END_TYPE;", 261),
        ("TYPE t = BOOLEAN(5); END_TYPE;", 182),
        ("TYPE t = LOGICAL(5); END_TYPE;", 256),
        ("TYPE t = REAL(5); END_TYPE;", None),
        ("TYPE t = STRING(5) FIXED; END_TYPE;", None),
        ("TYPE t = EXTENSIBLE GENERIC_ENTITY ENUMERATION; END_TYPE;", 213),
        ("TYPE t = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;", None),
        ("CONSTANT c : GENERIC := 1; END_CONSTANT;", 194),
        ("CONSTANT END_CONSTANT;", 195),
        ("ENTITY e; a : GENERIC; END_ENTITY;", None),  # parameter type
        ("ENTITY e; DERIVE END_ENTITY;", 201),
        ("ENTITY e; INVERSE WHERE TRUE; END_ENTITY;", 249),
        ("ENTITY e; a : INTEGER; UNIQUE END_ENTITY;", 333),
        ("ENTITY e; WHERE END_ENTITY;", 338),
        ("TYPE t = INTEGER; WHERE END_TYPE;", 338),
        (
            "ENTITY e; a : INTEGER; END_ENTITY; "
            "ENTITY s SUBTYPE OF (e); UNIQUE SELF\\e.a RENAMED b; END_ENTITY;",
            334,
        ),
        ("ENTITY e; END_ENTITY; RULE r FOR (e); END_RULE;", 291),
        # as in Annex B example 3
        (
            "ENTITY e; END_ENTITY; SUBTYPE_CONSTRAINT c FOR e; ABSTRACT; "
            "END_SUBTYPE_CONSTRAINT;",
            165,
        ),
        (
            "ENTITY e; END_ENTITY; SUBTYPE_CONSTRAINT c FOR e; ABSTRACT SUPERTYPE; "
            "END_SUBTYPE_CONSTRAINT;",
            None,
        ),
        ("ENTITY e; END_ENTITY; USE FROM t;", 295),
        ("ENTITY e; END_ENTITY; CONSTANT c : INTEGER := 1; END_CONSTANT;", 295),
        (
            "CONSTANT c : INTEGER := 1; END_CONSTANT; "
            "CONSTANT d : INTEGER := 1; END_CONSTANT;",
            295,
        ),
        (
            "USE FROM t; REFERENCE FROM u; CONSTANT c : INTEGER := 1; END_CONSTANT; "
            "ENTITY e; END_ENTITY;",
            None,
        ),
    ],
)
def test_annex_a_deviations_are_warned(source: str, rule: int | None) -> None:
    """Each construct is read, with one `grammar` warning citing its rule."""
    f = parse_express(f"SCHEMA s;\n{source}\nEND_SCHEMA;", strict=True)
    grammar = [i for i in f.issues if i.code == "grammar"]
    assert [i for i in f.issues if i not in grammar] == []
    if rule is None:
        assert grammar == []
    else:
        assert [i.severity for i in grammar] == ["warning"]
        assert grammar[0].message.endswith(f"(ISO 10303-11 Annex A rule {rule})")
        assert grammar[0].line == 2


def test_reserved_word_as_statement_target_is_warned() -> None:
    f = parse_express(_FN.format("then := 1;"), strict=True)
    assert [(i.severity, i.code) for i in f.issues] == [("warning", "reserved")]


def test_empty_call_needs_resolution() -> None:
    """`f()` is legal only for an entity constructor (rule 205); which one a
    user name is takes reference checking (rule 167)."""
    f = parse_express(
        "SCHEMA s; ENTITY e; END_ENTITY; FUNCTION g (x : INTEGER) : e;"
        " RETURN (e()); END_FUNCTION; FUNCTION h : e; RETURN (g()); END_FUNCTION;"
        " END_SCHEMA;"
    )
    assert f.issues == []
    issues = check_references(f)
    assert [(i.severity, i.code, i.message) for i in issues] == [
        (
            "warning",
            "grammar",
            "call of 'g' without a parameter (ISO 10303-11 Annex A rule 167)",
        )
    ]


def test_skipped_items_leave_no_grammar_warnings() -> None:
    """A broken item or declaration is skipped, so what was read of it does
    not report deviations."""
    f = parse_express(
        "SCHEMA s; ENTITY e; a : INTEGER(5) junk; END_ENTITY;"
        " TYPE t = ARRAY OF INTEGER junk; END_TYPE; END_SCHEMA;"
    )
    assert [i.code for i in f.issues] == ["syntax", "syntax"]


def test_abstract_entity_is_not_an_abstract_supertype() -> None:
    """`ABSTRACT` (9.2.4, rule 164) and `ABSTRACT SUPERTYPE` (9.2.5.1, rule
    166) are different declarations and stay so through writing."""
    from step21.express_writer import write_express

    f = parse_express(
        "SCHEMA s; ENTITY a ABSTRACT; v : GENERIC_ENTITY; END_ENTITY;"
        " ENTITY b ABSTRACT SUPERTYPE; END_ENTITY;"
        " ENTITY c ABSTRACT SUPERTYPE OF (ONEOF(d)); END_ENTITY;"
        " ENTITY d SUBTYPE OF (c); END_ENTITY; END_SCHEMA;",
        strict=True,
    )
    entities = f.schemas[0].entities
    assert [(e.abstract, e.abstract_entity) for e in entities.values()] == [
        (True, True),
        (True, False),
        (True, False),
        (False, False),
    ]
    text = write_express(f)
    assert "ENTITY a\n    ABSTRACT;" in text
    assert "ENTITY b\n    ABSTRACT SUPERTYPE;" in text
    again = parse_express(text, strict=True).schemas[0].entities
    assert [(e.abstract, e.abstract_entity) for e in again.values()] == [
        (e.abstract, e.abstract_entity) for e in entities.values()
    ]
