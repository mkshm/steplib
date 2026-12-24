"""ISO 10303-11 clause 11 (interface specification) across every layer.

Each rule is checked where it can be broken:

- in a schema (`check_references`): what `USE` (11.1) and `REFERENCE`
  (11.2) may interface, `AS` renames, the interaction of the two and their
  chaining (11.3), and implicitly interfaced items being unnameable (11.4);
- in a long form (`long_form`), which is the schema with everything
  explicitly and implicitly interfaced into it (11.4.1-11.4.7);
- in instance data (`validate`): what may be instantiated independently (the
  clause's introduction, 11.1-11.3), what may not be instantiated at all
  (11.4, Annex C), and which global rules apply (11.4.3).

As in `test_declarations.py`, rules come in pairs - a violation and the
nearest legal text. The clause's examples run as written, apart from 11.4's
`END_SCHEMA:` (`test_errors_in_the_standards_examples`).

Known departures of `long_form` from 11.4, both deliberate and neither
observable by validation (no entity enters or leaves the entity pool):
a SELECT listing an interfaced type or entity is not added (11.4.2 last
bullet, 11.4.3 last bullet) - a long form would have to prune its items -
and a `BASED_ON` select family is closed into one domain, as ISO's long forms
do, so its items are kept although 11.4.2 excludes selectable items.
"""

from __future__ import annotations

import pytest

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.express_longform import long_form

from support import model_of


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes, warnings too."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


#: A foreign schema with one item of every kind.
S1 = """
SCHEMA s1;
CONSTANT k : INTEGER := 1; END_CONSTANT;
TYPE t1 = REAL; END_TYPE;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
ENTITY e1; a : t1; END_ENTITY;
ENTITY e2; a1 : e1; c : colour; END_ENTITY;
ENTITY e3 SUBTYPE OF (e1); END_ENTITY;
FUNCTION f1 (x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;
PROCEDURE p1 (VAR x : INTEGER); x := 1; END_PROCEDURE;
RULE r1 FOR (e1); WHERE wr1 : SIZEOF(e1) >= 0; END_RULE;
SUBTYPE_CONSTRAINT sc1 FOR e1; e3; END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""


def _s2(interfaces: str, body: str = "") -> list[tuple[str, str]]:
    return _findings(f"{S1}\nSCHEMA s2;\n{interfaces}\n{body}\nEND_SCHEMA;")


# -- schema (static) -------------------------------------------------------------

_USE_ONLY = "USE interfaces only entity and defined data types (11.1)"
_NO_RULES = "REFERENCE does not interface rules or subtype constraints (11.2)"


@pytest.mark.parametrize(
    ("interfaces", "body", "fragment"),
    [
        # 11.1: USE interfaces named data types only
        ("USE FROM s1 (f1);", "", f"'f1' is a function of s1: {_USE_ONLY}"),
        ("USE FROM s1 (k);", "", f"'k' is a constant of s1: {_USE_ONLY}"),
        ("USE FROM s1 (p1);", "", f"'p1' is a procedure of s1: {_USE_ONLY}"),
        ("USE FROM s1 (r1);", "", f"'r1' is a rule of s1: {_USE_ONLY}"),
        ("USE FROM s1 (sc1);", "", f"'sc1' is a subtype constraint of s1: {_USE_ONLY}"),
        # ... also with no list: a function or constant is not made visible
        (
            "USE FROM s1;",
            "FUNCTION h : INTEGER; RETURN (f1(1)); END_FUNCTION;",
            "unknown function or entity 'f1'",
        ),
        (
            "USE FROM s1;",
            "FUNCTION h : INTEGER; RETURN (k); END_FUNCTION;",
            "unresolved name 'k'",
        ),
        # 11.2: REFERENCE interfaces all declarations but rules and schemas
        # (and subtype constraints, rule 289)
        ("REFERENCE FROM s1 (r1);", "", f"'r1' is a rule of s1: {_NO_RULES}"),
        (
            "REFERENCE FROM s1 (sc1);",
            "",
            f"'sc1' is a subtype constraint of s1: {_NO_RULES}",
        ),
        # an item the foreign schema does not have; a schema that is not there
        ("USE FROM s1 (nothing);", "", "s1 does not declare 'nothing'"),
        ("REFERENCE FROM s9 (e1);", "", "interfaced schema 's9' not found"),
        # 11: an item renamed by AS is referred to by the new name only
        (
            "USE FROM s1 (e1 AS first);",
            "ENTITY z; a : e1; END_ENTITY;",
            "unknown type 'e1'",
        ),
        (
            "REFERENCE FROM s1 (f1 AS g1);",
            "FUNCTION h : INTEGER; RETURN (f1(1)); END_FUNCTION;",
            "unknown function or entity 'f1'",
        ),
        # 11.4: implicitly interfaced items cannot be mentioned (e1 and t1
        # through e2's attribute; colour and so its item red likewise)
        (
            "REFERENCE FROM s1 (e2);",
            "ENTITY z; a3 : e2; b : e1; END_ENTITY;",
            "unknown type 'e1'",
        ),
        (
            "REFERENCE FROM s1 (e2);",
            "ENTITY z; a3 : e2; b : t1; END_ENTITY;",
            "unknown type 't1'",
        ),
        (
            "USE FROM s1 (e2);",
            "ENTITY z; b : e2; WHERE wr1 : b.c = red; END_ENTITY;",
            "unresolved name 'red'",
        ),
        # ... but they give the structure: e1.a is a t1, a REAL
        (
            "REFERENCE FROM s1 (e2);",
            "ENTITY z; a3 : e2; WHERE wr1 : a3.a1.a > 'x'; END_ENTITY;",
            "operator > cannot combine t1 (REAL) and STRING",
        ),
    ],
)
def test_interface_violations(interfaces: str, body: str, fragment: str) -> None:
    found = _s2(interfaces, body)
    assert len(found) == 1, found
    assert fragment in found[0][1], found


@pytest.mark.parametrize(
    ("interfaces", "body"),
    [
        # 11.1: entity and defined data types, named or all of them
        ("USE FROM s1 (e1, t1, colour);", "ENTITY z; a : e1; b : t1; END_ENTITY;"),
        (
            "USE FROM s1;",
            "ENTITY z; a : e2; b : t1; c : colour; WHERE wr1 : c <> red; END_ENTITY;",
        ),
        # 11.2: constants, entities, functions, procedures and types
        (
            "REFERENCE FROM s1 (k, t1, e1, f1, p1);",
            "FUNCTION h (y : e1) : t1; LOCAL n : INTEGER := f1(k); END_LOCAL;"
            " p1(n); RETURN (y.a); END_FUNCTION;",
        ),
        (
            "REFERENCE FROM s1;",
            "FUNCTION h : INTEGER; LOCAL n : INTEGER := f1(k); END_LOCAL;"
            " p1(n); RETURN (n); END_FUNCTION;",
        ),
        # 11: the new name of an AS
        ("USE FROM s1 (e1 AS first);", "ENTITY z; a : first; END_ENTITY;"),
        (
            "REFERENCE FROM s1 (f1 AS g1, k AS kk);",
            "FUNCTION h : INTEGER; RETURN (g1(kk)); END_FUNCTION;",
        ),
        # 11.3 Example 1: USE and REFERENCE of one item
        ("USE FROM s1 (e1); REFERENCE FROM s1 (e1);", "ENTITY z; a : e1; END_ENTITY;"),
        # 10.2 f: an enumeration item comes with its type
        (
            "USE FROM s1 (colour);",
            "ENTITY z; c : colour; WHERE wr1 : c = red; END_ENTITY;",
        ),
        # 11.4: implicitly interfaced items give inherited attributes
        ("USE FROM s1 (e3);", "ENTITY z; v : e3; WHERE wr1 : v.a > 0.0; END_ENTITY;"),
        (
            "REFERENCE FROM s1 (e2);",
            "ENTITY z; a3 : e2; WHERE wr1 : a3.a1.a > 0.0; END_ENTITY;",
        ),
    ],
)
def test_interfaces_legal(interfaces: str, body: str) -> None:
    assert [(c, m) for c, m in _s2(interfaces, body) if c != "grammar"] == []


#: s2 USEs t1 and only REFERENCEs e1 and f1.
_CHAIN = S1 + "SCHEMA s2; USE FROM s1 (t1); REFERENCE FROM s1 (e1, f1); END_SCHEMA;"


@pytest.mark.parametrize(
    ("s3", "expected"),
    [
        # 11.3: USE chains, named or by schema, and may be REFERENCEd on
        ("USE FROM s2 (t1); ENTITY z; a : t1; END_ENTITY;", []),
        ("USE FROM s2; ENTITY z; a : t1; END_ENTITY;", []),
        ("REFERENCE FROM s2 (t1); ENTITY z; a : t1; END_ENTITY;", []),
        ("REFERENCE FROM s2; ENTITY z; a : t1; END_ENTITY;", []),
        # ... REFERENCE does not chain, by either interface
        (
            "REFERENCE FROM s2 (e1);",
            ["s2 only REFERENCEs 'e1', and REFERENCE does not chain (11.3)"],
        ),
        (
            "USE FROM s2 (e1);",
            ["s2 only REFERENCEs 'e1', and REFERENCE does not chain (11.3)"],
        ),
        (
            "REFERENCE FROM s2 (f1);",
            ["s2 only REFERENCEs 'f1', and REFERENCE does not chain (11.3)"],
        ),
        ("REFERENCE FROM s2; ENTITY z; a : e1; END_ENTITY;", ["unknown type 'e1'"]),
        ("USE FROM s2; ENTITY z; a : e1; END_ENTITY;", ["unknown type 'e1'"]),
        (
            "REFERENCE FROM s2; FUNCTION h : INTEGER; RETURN (f1(1)); END_FUNCTION;",
            ["unknown function or entity 'f1'"],
        ),
    ],
)
def test_chaining(s3: str, expected: list[str]) -> None:
    found = [m for _, m in _findings(f"{_CHAIN} SCHEMA s3; {s3} END_SCHEMA;")]
    assert found == expected


_EX2 = """
SCHEMA s1;
  ENTITY e1;
  END_ENTITY;
END_SCHEMA;

SCHEMA s2;
USE FROM s1 (e1 AS e2);
END_SCHEMA;
"""


@pytest.mark.parametrize(
    "s3", ["USE FROM s1 (e1 AS e2);", "USE FROM s2 (e2);"], ids=["direct", "chained"]
)
def test_example_11_3_2(s3: str) -> None:
    """11.3 Example 2: the two s3 are equivalent."""
    text = f"{_EX2}\nSCHEMA s3;\n{s3}\nEND_SCHEMA;\n"
    assert _findings(text) == []
    # e2 names e1's declaration; e1 itself cannot be mentioned in s3
    head = text[: text.rindex("END_SCHEMA;")]
    uses = f"{head} ENTITY z; a : e2; END_ENTITY; END_SCHEMA;"
    assert _findings(uses) == []
    bad = f"{head} ENTITY z; a : e1; END_ENTITY; END_SCHEMA;"
    assert _findings(bad) == [("unresolved", "unknown type 'e1'")]
    schema = Schema.from_express(text, schema="s3")
    assert schema.entities["E2"] is schema.entities["E1"]
    assert schema.independent == frozenset({"E1", "E2"})
    assert sorted(long_form(parse_express(text), "s3").entities) == ["E1"]


_EX_11_4 = """
SCHEMA s1;

  TYPE t1 = REAL;
  END_TYPE;

  ENTITY e1;
    a : t1;
  END_ENTITY;

  ENTITY e2;
    a1 : e1;
  END_ENTITY;

END_SCHEMA;

SCHEMA s2;
  REFERENCE FROM s1 (e2);

  ENTITY e3;
    a3 : e2;
  END_ENTITY;
END_SCHEMA;
"""


def test_example_11_4() -> None:
    """11.4 Example: e1 and t1 are implicitly interfaced into s2, unnameable."""
    f = parse_express(_EX_11_4)
    assert _findings(_EX_11_4) == []
    lf = long_form(f, "s2")
    assert sorted(lf.entities) == ["E1", "E2", "E3"]
    assert sorted(lf.types) == ["T1"]
    mention = _EX_11_4.replace("a3 : e2;", "a3 : e2; b : e1; c : t1;")
    assert [m for _, m in _findings(mention)] == [
        "unknown type 'e1'",
        "unknown type 't1'",
    ]


def test_errors_in_the_standards_examples() -> None:
    """11.4's example ends s1 with `END_SCHEMA:`; Annex A is authoritative."""
    found = _findings(
        _EX_11_4.replace("END_SCHEMA;\n\nSCHEMA s2", "END_SCHEMA:\n\nSCHEMA s2")
    )
    assert ("syntax", "expected ';' after END_SCHEMA, found ':'") in found


def test_example_11_4_2() -> None:
    """11.4.2 Example: s2 references t1; it checks clean (sel1 is implicit)."""
    text = """
    SCHEMA s1;
      TYPE sel1 = SELECT (e1,t1);
      END_TYPE;
      TYPE t1 = INTEGER;
      END_TYPE;
      ENTITY e1;
      END_ENTITY;
    END_SCHEMA;

    SCHEMA s2;
    REFERENCE FROM s1 (t1);
    END_SCHEMA;
    """
    assert _findings(text) == []
    lf = long_form(parse_express(text), "s2")
    # e1 is a selectable item of sel1: not implicitly interfaced (11.4.2)
    assert "E1" not in lf.entities and "T1" in lf.types


# -- implicit interfaces: the long form ---------------------------------------------

#: One foreign schema exercising every bullet of 11.4.1-11.4.7.
IMPLICIT = """
SCHEMA s1;
CONSTANT
  c_ent : INTEGER := 2;
  c_type : INTEGER := 3;
  c_const : INTEGER := c_inner * 2;
  c_inner : INTEGER := 1;
  c_fn : INTEGER := f_const(1);
  c_dom : INTEGER := 0;
  c_unused : INTEGER := 9;
  c_used_by_fn : INTEGER := 4;
  c_rule : INTEGER := 5;
END_CONSTANT;
TYPE t1 = REAL; END_TYPE;
TYPE t_dom = INTEGER; WHERE wr1 : SELF > c_type; END_TYPE;
TYPE t_arr = ARRAY [1:c_ent] OF INTEGER; END_TYPE;
TYPE t_unused = STRING; END_TYPE;
ENTITY e1; a : t1; END_ENTITY;
ENTITY e2; a1 : e1; END_ENTITY;
ENTITY e3 SUBTYPE OF (e1); END_ENTITY;
ENTITY e4; END_ENTITY;
ENTITY e5 SUBTYPE OF (e2); b : t_dom; WHERE wr1 : f_dom(b) AND (b > c_dom);
END_ENTITY;
ENTITY e6; END_ENTITY;
ENTITY e7; END_ENTITY;
ENTITY e8; END_ENTITY;
FUNCTION f_const (x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;
FUNCTION f_dom (x : INTEGER) : BOOLEAN; RETURN (TRUE); END_FUNCTION;
FUNCTION f_main (p : e6) : e7; LOCAL l : t_arr; END_LOCAL;
  RETURN (f_inner(c_used_by_fn)); END_FUNCTION;
FUNCTION f_inner (x : INTEGER) : e7; LOCAL n : INTEGER := x; END_LOCAL;
  p_inner(n); RETURN (?); END_FUNCTION;
FUNCTION f_rule (x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;
PROCEDURE p_inner (VAR x : INTEGER); x := 0; END_PROCEDURE;
PROCEDURE p_main (p : e6; VAR q : t1); LOCAL l : e7; n : INTEGER := 0;
  END_LOCAL; p_inner(n); END_PROCEDURE;
PROCEDURE p_rule (VAR x : INTEGER); x := 0; END_PROCEDURE;
RULE r_e1 FOR (e1); LOCAL l : e8; n : INTEGER := f_rule(c_rule); END_LOCAL;
  p_rule(n); WHERE wr1 : SIZEOF(e1) >= n; END_RULE;
RULE r_e1_e4 FOR (e1, e4); WHERE wr1 : SIZEOF(e1) >= SIZEOF(e4); END_RULE;
SUBTYPE_CONSTRAINT sc_e1 FOR e1; ABSTRACT SUPERTYPE; END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""

#: r_e1's own dependencies (11.4.6), present whenever e1 is interfaced.
_R_E1 = {
    "entities": {"E8"},
    "functions": {"F_RULE"},
    "procedures": {"P_RULE"},
    "constants": {"C_RULE"},
    "rules": {"R_E1"},
}


def _contents(interfaces: str) -> dict[str, set[str]]:
    lf = long_form(
        parse_express(f"{IMPLICIT} SCHEMA s2; {interfaces} END_SCHEMA;"), "s2"
    )
    tables = ("entities", "types", "functions", "procedures", "constants", "rules")
    return {t: set(getattr(lf, t)) for t in tables if getattr(lf, t)}


def _with(base: dict[str, set[str]], extra: dict[str, set[str]]) -> dict[str, set[str]]:
    out = {k: set(v) for k, v in base.items()}
    for k, v in extra.items():
        out.setdefault(k, set()).update(v)
    return out


@pytest.mark.parametrize(
    ("interfaces", "expected"),
    [
        # 11.4.1: types, entities, constants and functions of the declaration
        (
            "REFERENCE FROM s1 (c_const, c_fn);",
            {"constants": {"C_CONST", "C_FN", "C_INNER"}, "functions": {"F_CONST"}},
        ),
        # 11.4.2: the representation's constants; the domain rules' ones
        ("REFERENCE FROM s1 (t_arr);", {"types": {"T_ARR"}, "constants": {"C_ENT"}}),
        ("REFERENCE FROM s1 (t_dom);", {"types": {"T_DOM"}, "constants": {"C_TYPE"}}),
        # 11.4.3: supertypes (not subtypes), attribute types, rules for
        # interfaced entities only, and so on down the chain
        (
            "USE FROM s1 (e2);",
            _with(_R_E1, {"entities": {"E1", "E2"}, "types": {"T1"}}),
        ),
        (
            "USE FROM s1 (e5);",
            _with(
                _R_E1,
                {
                    "entities": {"E1", "E2", "E5"},
                    "types": {"T1", "T_DOM"},
                    "functions": {"F_DOM"},
                    "constants": {"C_DOM", "C_TYPE"},
                },
            ),
        ),
        (
            "USE FROM s1 (e1, e4);",
            _with(
                _R_E1, {"entities": {"E1", "E4"}, "types": {"T1"}, "rules": {"R_E1_E4"}}
            ),
        ),
        # 11.4.4: parameter, result and local types; constants, functions and
        # procedures used
        (
            "REFERENCE FROM s1 (f_main);",
            {
                "entities": {"E6", "E7"},
                "types": {"T_ARR"},
                "functions": {"F_MAIN", "F_INNER"},
                "procedures": {"P_INNER"},
                "constants": {"C_ENT", "C_USED_BY_FN"},
            },
        ),
        # 11.4.5: parameter and local types; procedures and constants used
        (
            "REFERENCE FROM s1 (p_main);",
            {
                "entities": {"E6", "E7"},
                "types": {"T1"},
                "procedures": {"P_MAIN", "P_INNER"},
            },
        ),
    ],
)
def test_implicit_interfaces(interfaces: str, expected: dict[str, set[str]]) -> None:
    assert _contents(interfaces) == expected


def test_subtype_constraints_come_with_their_entity() -> None:
    """11.4.3: sc_e1 (ABSTRACT SUPERTYPE) holds for e1 in s2; 11.4.7: it
    brings nothing - e3, which it names, stays out."""
    lf = long_form(
        parse_express(f"{IMPLICIT} SCHEMA s2; USE FROM s1 (e1); END_SCHEMA;"), "s2"
    )
    assert lf.entities["E1"].abstract
    assert "E3" not in lf.entities


# -- instance data (validate) --------------------------------------------------------

#: s1 for the instance checks: e3 is a subtype of e1, e2 refers to e1.
DATA_S1 = """
SCHEMA s1;
ENTITY e1; END_ENTITY;
ENTITY e2; a1 : e1; END_ENTITY;
ENTITY e3 SUBTYPE OF (e1); END_ENTITY;
ENTITY e4; END_ENTITY;
RULE r_e1 FOR (e1); WHERE wr1 : SIZEOF(e1) > 1; END_RULE;
RULE r_e1_e4 FOR (e1, e4); WHERE wr1 : SIZEOF(e4) > 0; END_RULE;
END_SCHEMA;
"""


def _issues(
    s3: str, records: str, *, where: bool = False
) -> list[tuple[str, int | None]]:
    schema = Schema.from_express(DATA_S1 + s3)
    model = model_of(records, schema="S3")
    return [(i.code, i.instance_id) for i in validate(model, schema, check_where=where)]


_S3_REF = "SCHEMA s3; REFERENCE FROM s1 (e1); ENTITY h; r : e1; END_ENTITY; END_SCHEMA;"
_S2_REF = "SCHEMA s2; REFERENCE FROM s1 (e1); ENTITY k; r : e1; END_ENTITY; END_SCHEMA;"


@pytest.mark.parametrize(
    ("s3", "records", "expected"),
    [
        # 11.1: USE'd entities may be independent, under either name
        ("SCHEMA s3; USE FROM s1 (e1); END_SCHEMA;", "#1=E1();", []),
        ("SCHEMA s3; USE FROM s1 (e1 AS x1); END_SCHEMA;", "#1=E1();", []),
        # 11.2: REFERENCE'd ones only as an attribute's value
        (_S3_REF, "#1=E1();", [("reference-only", 1)]),
        (_S3_REF, "#1=E1();#2=H(#1);", []),
        (
            "SCHEMA s3; REFERENCE FROM s1; END_SCHEMA;",
            "#1=E4();",
            [("reference-only", 1)],
        ),
        # 11.3: USE takes precedence over REFERENCE, in either order
        (
            "SCHEMA s3; USE FROM s1 (e1); REFERENCE FROM s1 (e1); END_SCHEMA;",
            "#1=E1();",
            [],
        ),
        (
            "SCHEMA s3; REFERENCE FROM s1 (e1); USE FROM s1 (e1); END_SCHEMA;",
            "#1=E1();",
            [],
        ),
        # ... USE chains
        (
            "SCHEMA s2; USE FROM s1 (e1); END_SCHEMA;"
            " SCHEMA s3; USE FROM s2; END_SCHEMA;",
            "#1=E1();",
            [],
        ),
        # ... REFERENCE does not: e1 reaches s3 only implicitly, through k
        (
            _S2_REF + " SCHEMA s3; USE FROM s2; END_SCHEMA;",
            "#1=E1();",
            [("interfaced-only", 1)],
        ),
        (_S2_REF + " SCHEMA s3; USE FROM s2; END_SCHEMA;", "#1=E1();#2=K(#1);", []),
        (
            _S2_REF + " SCHEMA s3; REFERENCE FROM s2; END_SCHEMA;",
            "#1=E1();#2=K(#1);",
            [("reference-only", 2)],
        ),
        # 11.4: implicitly interfaced ones only as an attribute's value
        (
            "SCHEMA s3; USE FROM s1 (e2); END_SCHEMA;",
            "#1=E1();",
            [("interfaced-only", 1)],
        ),
        ("SCHEMA s3; USE FROM s1 (e2); END_SCHEMA;", "#1=E1();#2=E2(#1);", []),
        # ... and what is not interfaced at all, not even so: not a subtype
        # (11.4.3 NOTE), not an unrelated entity, whatever refers to it
        (
            "SCHEMA s3; USE FROM s1 (e1); END_SCHEMA;",
            "#1=E4();",
            [("not-interfaced", 1)],
        ),
        (
            "SCHEMA s3; USE FROM s1 (e1); END_SCHEMA;",
            "#1=(E1()E3());",
            [("not-interfaced", 1)],
        ),
        (
            "SCHEMA s3; USE FROM s1 (e2); END_SCHEMA;",
            "#1=E3();#2=E2(#1);",
            [("not-interfaced", 1)],
        ),
        ("SCHEMA s3; USE FROM s1 (e1, e3); END_SCHEMA;", "#1=(E1()E3());", []),
    ],
)
def test_instantiation(s3: str, records: str, expected: list[tuple[str, int]]) -> None:
    assert _issues(s3, records) == expected


@pytest.mark.parametrize(
    ("s3", "expected"),
    [
        # 11.4.3: a rule comes with its entities - all of them
        ("SCHEMA s3; USE FROM s1 (e1); END_SCHEMA;", ["r_e1.wr1"]),
        ("SCHEMA s3; USE FROM s1 (e1 AS x); END_SCHEMA;", ["r_e1.wr1"]),
        ("SCHEMA s3; USE FROM s1 (e1, e4); END_SCHEMA;", ["r_e1.wr1", "r_e1_e4.wr1"]),
        ("SCHEMA s3; USE FROM s1 (e2); END_SCHEMA;", ["r_e1.wr1"]),
        ("SCHEMA s3; USE FROM s1 (e4); END_SCHEMA;", []),
    ],
)
def test_interfaced_rules(s3: str, expected: list[str]) -> None:
    schema = Schema.from_express(DATA_S1 + s3)
    result = validate(model_of("#1=E1();", schema="S3"), schema, check_where=True)
    found = sorted(i.message for i in result if i.code == "rule")
    assert len(found) == len(expected), found
    for message, rule in zip(found, expected, strict=True):
        assert rule in message, found
