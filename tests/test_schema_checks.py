"""Schema-level validation: declared types, DERIVE '*', INVERSE, UNIQUE, Annex B."""

from __future__ import annotations

import pytest

import step21
from step21 import Schema, validate

from support import DATA_DIR, model_of

SCHEMA = """
SCHEMA d;
TYPE label = STRING; END_TYPE;
TYPE code = STRING(3) FIXED; END_TYPE;
TYPE short = STRING(4); END_TYPE;
TYPE bits = BINARY(4) FIXED; END_TYPE;
TYPE count = INTEGER; END_TYPE;
TYPE distance = REAL; END_TYPE;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
TYPE more_colour = EXTENSIBLE ENUMERATION OF (base_item); END_TYPE;
TYPE extra_colour = ENUMERATION BASED_ON more_colour WITH (extra_item); END_TYPE;
TYPE measure_select = SELECT (distance, count, thing); END_TYPE;
TYPE outer_select = SELECT (measure_select, widget); END_TYPE;
TYPE thing_alias = thing; END_TYPE;
TYPE alias_select = SELECT (thing_alias); END_TYPE;

ENTITY thing; name : label; END_ENTITY;
ENTITY widget SUBTYPE OF (thing); END_ENTITY;
ENTITY gadget; END_ENTITY;

ENTITY typed;
  t : thing;
  n : count;
  r : distance;
  s : code;
  sh : short;
  b : bits;
  f : BOOLEAN;
  l : LOGICAL;
  c : colour;
  m : more_colour;
  sel : outer_select;
  items : LIST [0:?] OF thing;
  holes : ARRAY [1:2] OF OPTIONAL INTEGER;
  aliased : alias_select;
END_ENTITY;

ENTITY unit; dims : INTEGER; END_ENTITY;
ENTITY si_unit SUBTYPE OF (unit);
DERIVE SELF\\unit.dims : INTEGER := 0;
END_ENTITY;
ENTITY length_unit SUBTYPE OF (unit); END_ENTITY;

ENTITY owner;
INVERSE
  parts : SET [1:2] OF part FOR of_owner;
  tagged : BAG [0:1] OF tag FOR target;
END_ENTITY;
ENTITY part; of_owner : owner; END_ENTITY;
ENTITY tag; target : owner; END_ENTITY;
ENTITY single_owner;
INVERSE solo : part2 FOR of_owner;
END_ENTITY;
ENTITY part2; of_owner : single_owner; END_ENTITY;
ENTITY strict_owner SUBTYPE OF (owner);
INVERSE SELF\\owner.parts : SET [2:2] OF part FOR of_owner;
END_ENTITY;

ENTITY keyed; k : STRING; scope : OPTIONAL thing;
UNIQUE ur1 : k, scope; ur2 : SELF\\keyed.k;
END_ENTITY;
ENTITY sub_keyed SUBTYPE OF (keyed); END_ENTITY;
ENTITY keyed_derived; a : INTEGER; DERIVE b : INTEGER := a; UNIQUE ur1 : b; END_ENTITY;

ENTITY shape ABSTRACT SUPERTYPE OF (ONEOF(circle, square)); END_ENTITY;
ENTITY circle SUBTYPE OF (shape); END_ENTITY;
ENTITY square SUBTYPE OF (shape); END_ENTITY;
ENTITY coloured SUBTYPE OF (shape); END_ENTITY;
ENTITY hub; END_ENTITY;
ENTITY spoke SUBTYPE OF (hub); END_ENTITY;
ENTITY rim SUBTYPE OF (hub); END_ENTITY;
SUBTYPE_CONSTRAINT hub_sc FOR hub;
  ABSTRACT SUPERTYPE;
  TOTAL_OVER (spoke, rim);
END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""

GOOD_TYPED = (
    "#1=THING('a');#2=WIDGET('w');"
    "#9=TYPED(#2,3,4,'abc','ab',\"04\",.T.,.U.,.RED.,.EXTRA_ITEM.,"
    "DISTANCE(2.5),(#1,#2),(1,$),#1);"
)


@pytest.fixture(scope="module")
def schema() -> Schema:
    s = Schema.from_express(SCHEMA)
    # thing_alias is illegal (8.6.3: an entity cannot be an underlying type),
    # kept on purpose: validation must still read such schemas.
    assert [(i.code, i.scope) for i in s.check()] == [
        ("illegal", "type thing_alias")
    ], [str(i) for i in s.check()]
    return s


def issues(schema: Schema, data: str) -> list[tuple[str, int | None, str]]:
    return [
        (i.code, i.instance_id, i.message)
        for i in validate(model_of(data, schema="D"), schema)
    ]


def codes(schema: Schema, data: str) -> set[tuple[str, int | None]]:
    return {(c, i) for c, i, _ in issues(schema, data)}


# --------------------------------------------------------------------------
# Declared-type checks
# --------------------------------------------------------------------------
def test_conforming_values_pass(schema: Schema) -> None:
    assert issues(schema, GOOD_TYPED) == []


@pytest.mark.parametrize(
    ("position", "value", "fragment"),
    [
        (0, "#7", "must reference a THING but #7 is a GADGET"),
        (0, "'lit'", "expects a reference to THING but has a string"),
        (1, "4.0", "expects INTEGER but has a real"),
        (1, "#1", "expects INTEGER but has a reference"),
        (2, "'x'", "expects REAL but has a string"),
        (3, "'abcd'", "exactly 3 characters"),
        (4, "'abcde'", "at most 4 characters"),
        (5, '"1F"', "exactly 4 bits"),
        (5, "'x'", "expects BINARY"),
        (6, ".U.", "expects BOOLEAN but has .U."),
        (7, ".X.", "expects LOGICAL"),
        (8, ".BLUE.", "not an item of COLOUR"),
        (8, "'red'", "expects enumeration COLOUR"),
        (9, ".NOPE.", "not an item of MORE_COLOUR"),
        (10, "#7", "does not admit #7, a GADGET"),
        (10, "2.5", "must be written as TYPE_NAME(value)"),
        (10, "LABEL('x')", "does not admit a typed LABEL value"),
        (10, "DISTANCE('x')", "DISTANCE(...) expects REAL but has a string"),
        (10, "COUNT(1,2)", "must wrap exactly one value"),
        (10, "(1.,2.)", "has an aggregate"),
        (11, "(#1,#7)", "items'[2] must reference a THING"),
        (11, "#1", "expects an aggregate"),
        (11, "(#1,$)", "items'[2] is $ but elements are not OPTIONAL"),
        (13, "#7", "does not admit #7"),
    ],
)
def test_type_violations(
    schema: Schema, position: int, value: str, fragment: str
) -> None:
    params = ["#2", "3", "4", "'abc'", "'ab'", '"04"', ".T.", ".U.", ".RED.",
              ".EXTRA_ITEM.", "DISTANCE(2.5)", "(#1,#2)", "(1,$)", "#1"]  # fmt: skip
    params[position] = value
    data = (
        "#1=THING('a');#2=WIDGET('w');#7=GADGET();#9=TYPED(" + ",".join(params) + ");"
    )
    found = [m for c, i, m in issues(schema, data) if c == "type" and i == 9]
    assert len(found) == 1 and fragment in found[0], found


def test_nested_selects_and_entity_aliases(schema: Schema) -> None:
    # outer_select admits widget directly and thing through measure_select;
    # alias_select admits thing through the defined type thing_alias.
    data = GOOD_TYPED.replace("DISTANCE(2.5)", "#1")
    assert issues(schema, data) == []
    assert schema.select_domain("outer_select") == (
        frozenset({"THING", "WIDGET"}),
        frozenset({"DISTANCE", "COUNT"}),
    )
    assert schema.enum_items("more_colour") == {"BASE_ITEM", "EXTRA_ITEM"}
    assert schema.enum_items("extra_colour") == {"BASE_ITEM", "EXTRA_ITEM"}
    assert schema.enum_items("nope") == frozenset()


def test_unresolvable_targets_are_not_judged(schema: Schema) -> None:
    # #8 is an entity unknown to the schema: no type error, only unknown-entity.
    data = GOOD_TYPED.replace("TYPED(#2", "TYPED(#8") + "#8=MYSTERY();"
    assert codes(schema, data) == {("unknown-entity", 8)}


# --------------------------------------------------------------------------
# DERIVE redeclarations and '*'
# --------------------------------------------------------------------------
def test_derived_attributes_must_be_asterisk(schema: Schema) -> None:
    assert issues(schema, "#1=SI_UNIT(*);#2=(LENGTH_UNIT()SI_UNIT()UNIT(*));") == []
    found = codes(
        schema,
        "#1=SI_UNIT(3);#2=UNIT(*);#3=(LENGTH_UNIT()SI_UNIT()UNIT(3));#4=LENGTH_UNIT(*);",
    )
    assert found == {("derived", 1), ("derived", 2), ("derived", 3), ("derived", 4)}
    messages = [m for _, _, m in issues(schema, "#1=SI_UNIT(3);#2=UNIT(*);")]
    assert "redeclared as DERIVE in SI_UNIT" in messages[0]
    assert "is '*' but is not redeclared" in messages[1]


# --------------------------------------------------------------------------
# INVERSE cardinality
# --------------------------------------------------------------------------
def test_inverse_cardinality(schema: Schema) -> None:
    ok = "#1=OWNER();#2=PART(#1);#3=PART(#1);#4=TAG(#1);#5=SINGLE_OWNER();#6=PART2(#5);"
    assert issues(schema, ok) == []
    data = (
        "#1=OWNER();"  # no parts: SET [1:2] violated
        "#2=OWNER();#3=PART(#2);#4=PART(#2);#5=PART(#2);"  # three parts
        "#6=OWNER();#7=PART(#6);#8=TAG(#6);#9=TAG(#6);"  # BAG [0:1] of tags: 2
        "#10=SINGLE_OWNER();"  # exactly one part2 required
        "#11=STRICT_OWNER();#12=PART(#11);"  # redeclared to SET [2:2]
    )
    found = issues(schema, data)
    assert {(c, i) for c, i, _ in found} == {
        ("inverse", 1), ("inverse", 2), ("inverse", 6),
        ("inverse", 10), ("inverse", 11),
    }  # fmt: skip
    by_id = {i: m for _, i, m in found}
    assert "SET [1:2] of PART" in by_id[1] and "found 0" in by_id[1]
    assert "exactly 1 PART2" in by_id[10]
    assert "SET [2:2]" in by_id[11]


def test_inverse_skips_unresolvable_referrers(schema: Schema) -> None:
    # #3's record is unknown, so references it makes are not counted at all.
    data = "#1=OWNER();#2=PART(#1);#3=(MYSTERY()PART(#1));"
    assert ("inverse", 1) not in codes(schema, data)


# --------------------------------------------------------------------------
# UNIQUE clauses
# --------------------------------------------------------------------------
def test_unique_rules(schema: Schema) -> None:
    data = (
        "#1=THING('t');"
        "#2=KEYED('a',#1);#3=SUB_KEYED('a',#1);"  # ur1 and ur2 clash with #2
        "#4=KEYED('b',$);#5=KEYED('b',$);"  # ur1 indeterminate; ur2 clashes
        "#6=KEYED_DERIVED(1);#7=KEYED_DERIVED(1);"  # rule on a derived attr: skipped
    )
    found = issues(schema, data)
    assert sorted((c, i) for c, i, _ in found) == [
        ("unique", 3), ("unique", 3), ("unique", 5),
    ]  # fmt: skip
    assert any("KEYED.ur1 (k, scope)" in m and "#2" in m for _, _, m in found)


# --------------------------------------------------------------------------
# Instance structure (Annex B)
# --------------------------------------------------------------------------
def test_abstract_oneof_total_over_and_complex_structure(schema: Schema) -> None:
    assert (
        issues(schema, "#1=CIRCLE();#2=(CIRCLE()COLOURED()SHAPE());#3=SPOKE();") == []
    )
    found = issues(
        schema,
        "#1=SHAPE();"  # abstract on its own
        "#2=(CIRCLE()SHAPE()SQUARE());"  # ONEOF(circle, square) both present
        "#3=HUB();"  # abstract via SUBTYPE_CONSTRAINT and TOTAL_OVER
        "#4=(CIRCLE()COLOURED());"  # missing partial record SHAPE
        "#5=(SHAPE()CIRCLE());",  # records out of alphabetical order
    )
    got = sorted((c, i) for c, i, _ in found)
    assert got == [
        ("abstract", 1), ("abstract", 3), ("complex", 4), ("complex-order", 5),
        ("oneof", 2), ("total-over", 3),
    ]  # fmt: skip
    messages = {(c, i): m for c, i, m in found}
    assert "combines CIRCLE, SQUARE" in messages[("oneof", 2)]
    assert "lacks the partial record SHAPE" in messages[("complex", 4)]
    severities = {
        i.code: i.severity for i in validate(model_of("#5=(SHAPE()CIRCLE());"), schema)
    }
    assert severities == {"complex-order": "warning"}


MODULAR = """
SCHEMA lib;
  ENTITY point; x : REAL; END_ENTITY;
  ENTITY label; text : STRING; END_ENTITY;
  ENTITY note; text : STRING; END_ENTITY;
  ENTITY base; END_ENTITY;
  ENTITY derived_one SUBTYPE OF (base); END_ENTITY;
END_SCHEMA;
SCHEMA app;
  REFERENCE FROM lib (point, label AS tag, note, derived_one);
  USE FROM lib (note);
  ENTITY line; a, b : point; END_ENTITY;
  ENTITY tagged; t : OPTIONAL tag; END_ENTITY;
END_SCHEMA;
"""


def test_referenced_entities_are_not_independent() -> None:
    """`REFERENCE FROM` (Part 11 11.2) and Annex C: such instances must be used."""
    schema = Schema.from_express(MODULAR)
    assert schema.reference_only == {"POINT", "TAG", "DERIVED_ONE"}
    assert schema.independent == frozenset({"LINE", "TAGGED", "NOTE"})
    found = issues(
        schema,
        "#1=POINT(0.);#2=POINT(1.);#3=LINE(#1,#2);"  # used: fine
        "#4=POINT(2.);"  # on its own
        "#5=TAG('x');#6=TAGGED($);"  # alias, unused
        "#7=NOTE('n');"  # also USEd: independent (11.3)
        # Annex C: no entity declared or USEd, so not independent either
        "#8=(BASE()DERIVED_ONE());"  # BASE is only implicitly interfaced
        "#9=POINT(3.);#10=TAG('y');"
        "#11=BASE();"  # implicit only
        "#12=LABEL('z');"  # TAG under its declared name
        "#13=UNKNOWN();#14=(BASE()UNKNOWN());",  # unknown: not judged
    )
    assert sorted((c, i) for c, i, _ in found) == [
        ("interfaced-only", 8), ("interfaced-only", 11), ("interfaced-only", 12),
        ("reference-only", 4), ("reference-only", 5), ("reference-only", 9),
        ("reference-only", 10), ("unknown-entity", 13), ("unknown-entity", 14),
    ]  # fmt: skip
    messages = {i: m for _, i, m in found}
    assert "POINT is interfaced into app by REFERENCE only" in messages[4]
    assert "BASE, DERIVED_ONE is interfaced into app only implicitly" in messages[8]
    # a schema loaded on its own, or with no single root, has no restriction
    lib = Schema.from_express(MODULAR, schema="lib")
    assert lib.reference_only == set()
    assert lib.independent == frozenset(
        {"POINT", "LABEL", "NOTE", "BASE", "DERIVED_ONE"}
    )
    assert issues(lib, "#1=POINT(0.);#2=(BASE()DERIVED_ONE());") == []
    two_roots = MODULAR + "SCHEMA other; END_SCHEMA;"
    assert Schema.from_express(two_roots).reference_only == set()
    assert Schema.from_express(two_roots).independent is None
    assert issues(Schema.from_express(two_roots), "#1=BASE();") == []
    assert Schema.from_express(two_roots, schema="app").reference_only == {
        "POINT", "TAG", "DERIVED_ONE"
    }  # fmt: skip


def test_use_takes_part_in_independence() -> None:
    """USE with no list, AS renames and chained USEs (Part 11 11.1, 11.3)."""
    text = (
        "SCHEMA s1; ENTITY e1; END_ENTITY; ENTITY e2 SUBTYPE OF (e1); END_ENTITY;"
        " END_SCHEMA;"
        " SCHEMA s2; USE FROM s1 (e1 AS first); END_SCHEMA;"
        " SCHEMA s3; USE FROM s2; USE FROM nowhere (x); END_SCHEMA;"
    )
    s3 = Schema.from_express(text)
    # s2 re-exports e1 as FIRST; e2 is not interfaced at all, not even as part
    # of a complex instance (11.4.3 NOTE: subtypes are not implicitly)
    assert s3.independent == frozenset({"FIRST", "E1"})
    found = issues(s3, "#1=FIRST();#2=E1();#3=(E1()E2());#4=E2();")
    assert [(c, i) for c, i, _ in found] == [
        ("not-interfaced", 3),
        ("not-interfaced", 4),
    ]
    assert issues(Schema.from_express(text, schema="s1"), "#1=E2();") == []


# --------------------------------------------------------------------------
# NIST corpus against the merged AP242 schema
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ap242() -> Schema:
    path = (
        DATA_DIR.parent.parent.parent
        / "docs"
        / "ISO 10303-21"
        / "step_merged_ap_schema.exp"
    )
    if not path.exists():  # pragma: no cover - reference data is in the repo
        pytest.skip("merged AP schema not present")
    return step21.load_express(path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # Known genuine problems in the corpus (see the README).
        ("nist_ctc_01_asme1_ap242-e1.stp", {"type": 21, "inverse": 1, "unique": 43}),
        (
            "nist_stc_07_asme1_ap242-e3.stp",
            {"derived": 8, "inverse": 1, "cardinality": 2},
        ),
    ],
)
def test_corpus_findings(ap242: Schema, name: str, expected: dict[str, int]) -> None:
    result = validate(step21.load(DATA_DIR / name), ap242)
    counts: dict[str, int] = {}
    for issue in result:
        counts[issue.code] = counts.get(issue.code, 0) + 1
    for code, n in expected.items():
        assert counts.get(code) == n, (code, counts)
    # The corpus is structurally sound: no Annex B or unknown-entity findings.
    assert (
        not {
            "complex",
            "abstract",
            "oneof",
            "supertype",
            "total-over",
            "unknown-entity",
        }
        & counts.keys()
    )


def test_corpus_rules_are_evaluated(ap242: Schema) -> None:
    """Entity, domain and global rules on CTC-01 (each finding checked by hand)."""
    result = validate(
        step21.load(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp"),
        ap242,
        check_where=True,
    )
    stats = result.where_stats
    assert stats is not None
    # every rule is evaluated: ambiguous `x.name` on complex instances is
    # resolved by the static type of `x` (express_types)
    assert stats.coverage == 1.0
    assert stats.errors == 0, stats.failures
    counts: dict[str, int] = {}
    for issue in result:
        if issue.code == "where":
            rule = issue.message.split()[2]
            counts[rule] = counts.get(rule, 0) + 1
    assert counts == {
        "TESSELLATED_ITEM.WR1": 175,  # draughting models are not tessellated reps
        "ANNOTATION_OCCURRENCE.WR1": 23,  # not geometric_representation_items
        "REPRESENTATION_ITEM.WR1": 18,  # tolerance bounds used by no representation
        "DIMENSIONAL_SIZE.WR1": 9,  # applies_to.product_definitional is .F.
        # #3401 has one property: HIINDEX = 1 is TRUE and properties[2] is ?,
        # whose TYPEOF is the empty set (15.25), unequal to a non-empty one:
        # TRUE XOR TRUE. As written the rule rejects every single property
        # (OR was meant)
        "SURFACE_STYLE_RENDERING_WITH_PROPERTIES.WR1": 1,
    }
    globals_ = {i.message for i in result if i.code == "rule"}
    assert "global rule part_requires_project_order.wr1 is not satisfied" in globals_
    assert all(i.instance_id is None for i in result if i.code == "rule")
