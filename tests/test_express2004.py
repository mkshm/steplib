r"""ISO 10303-11:2004 additions, end to end on a modular (short-form) schema set.

Covers what the 2004 edition added over 1994 as it affects validation and
rule evaluation: `EXTENSIBLE` / `GENERIC_ENTITY` selects and `BASED_ON ...
WITH` extensions across schemas, extensible enumerations, `RENAMED`
attribute redeclarations, qualified enumeration references (`type.item`),
`GENERIC_ENTITY` formal parameters, `SUBTYPE_CONSTRAINT`s and schema
version identifiers.
"""

from __future__ import annotations

import pytest

from step21 import EvalError, Interpreter, Schema, validate
from step21.express import check_references, parse_express

from support import model_of

#: Two modules in the style of the modular APs: a base module declaring open
#: (extensible) types and an extending module that USEs it.
MODULES = r"""
SCHEMA base_arm '{ iso standard 10303 part(1001) version(1) }';
TYPE item_kind = EXTENSIBLE ENUMERATION OF (part_kind, tool_kind); END_TYPE;
TYPE classified_item = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;
TYPE named_item = EXTENSIBLE SELECT (product); END_TYPE;
TYPE grade = ENUMERATION OF (low, mid, high); END_TYPE;
ENTITY product;
  id : STRING;
  kind : item_kind;
END_ENTITY;
ENTITY classification;
  items : SET [1:?] OF classified_item;
END_ENTITY;
ENTITY naming;
  target : named_item;
END_ENTITY;
ENTITY shape ABSTRACT;
  name : STRING;
END_ENTITY;
ENTITY measure_item;
  amount : REAL;
  unit : STRING;
END_ENTITY;
ENTITY length_item SUBTYPE OF (measure_item);
  SELF\measure_item.amount RENAMED span : REAL;
UNIQUE
  ur1 : span;
WHERE
  positive : span > 0.0;
END_ENTITY;
ENTITY gauge;
  reading : length_item;
END_ENTITY;
ENTITY graded;
  g : grade;
WHERE
  above_low : g > low;
END_ENTITY;
END_SCHEMA;

SCHEMA ext_arm '{ iso standard 10303 part(1002) }';
USE FROM base_arm;
TYPE more_kind = ENUMERATION BASED_ON item_kind WITH (fixture_kind); END_TYPE;
TYPE more_items = SELECT BASED_ON classified_item WITH (product, document);
END_TYPE;
TYPE more_named = SELECT BASED_ON named_item WITH (document); END_TYPE;
ENTITY document;
  title : STRING;
  k : more_kind;
WHERE
  not_fixture : k <> fixture_kind;
  is_part : k = item_kind.part_kind;
  named : 'EXT_ARM.NAMED_ITEM' IN TYPEOF(SELF);
END_ENTITY;
ENTITY sized SUBTYPE OF (length_item);
INVERSE
  gauges : SET [1:1] OF gauge FOR reading;
END_ENTITY;
ENTITY solid SUBTYPE OF (shape); END_ENTITY;
ENTITY sheet SUBTYPE OF (shape); END_ENTITY;
ENTITY wire SUBTYPE OF (shape); END_ENTITY;
SUBTYPE_CONSTRAINT shape_kinds FOR shape;
  TOTAL_OVER (solid, sheet);
  ONEOF (solid, sheet);
END_SUBTYPE_CONSTRAINT;
FUNCTION count_entities (items : AGGREGATE OF GENERIC_ENTITY) : INTEGER;
  RETURN (SIZEOF(items));
END_FUNCTION;
RULE every_classification_classifies FOR (classification);
WHERE
  r1 : SIZEOF(QUERY(c <* classification | count_entities(c.items) = 0)) = 0;
END_RULE;
END_SCHEMA;
"""

FULL = Schema.from_express(MODULES)
BASE_ONLY = Schema.from_express(MODULES, schema="base_arm")


def _issues(data: str, schema: Schema = FULL, **kw: bool) -> list[tuple[int, str]]:
    r = validate(model_of(data, schema="EXT_ARM"), schema, **kw)
    return [(i.instance_id or 0, i.code) for i in r]


def _eval(data: str, expr: str, self_id: int) -> object:
    return Interpreter(model_of(data, schema="EXT_ARM"), FULL).evaluate(
        expr, self_id=self_id
    )


# -- reading the modules ----------------------------------------------------


def test_modules_parse_and_resolve_cleanly() -> None:
    file = parse_express(MODULES, strict=True)
    assert [s.name for s in file.schemas] == ["base_arm", "ext_arm"]
    assert file.issues == []
    assert check_references(file) == []
    assert FULL.check() == []
    # the root is ext_arm (nobody interfaces it); base_arm comes in via USE
    assert FULL.name == "ext_arm"
    assert {"PRODUCT", "DOCUMENT"} <= FULL.entities.keys()
    assert FULL.unloaded_extensions == frozenset()


def test_extension_domains() -> None:
    assert FULL.select_domain("named_item")[0] == {"PRODUCT", "DOCUMENT"}
    assert FULL.select_domain("more_named")[0] == {"PRODUCT", "DOCUMENT"}
    assert FULL.select_domain("classified_item")[0] == {"PRODUCT", "DOCUMENT"}
    assert FULL.enum_items("item_kind") == {"PART_KIND", "TOOL_KIND", "FIXTURE_KIND"}
    assert FULL.enum_items("more_kind") == FULL.enum_items("item_kind")
    assert [t.name for t in FULL.related_types("more_kind")] == [
        "MORE_KIND",
        "ITEM_KIND",
    ]


def test_open_types() -> None:
    # every extension is loaded: nothing is open
    for name in ("classified_item", "named_item", "item_kind", "grade", "product"):
        assert not FULL.is_open(name)
    # base module alone: its extensions live in ext_arm, which is not loaded
    assert BASE_ONLY.unloaded_extensions == {
        "CLASSIFIED_ITEM",
        "NAMED_ITEM",
        "ITEM_KIND",
    }
    assert BASE_ONLY.is_open("classified_item")
    assert BASE_ONLY.is_open("item_kind")
    assert not BASE_ONLY.is_open("grade")  # not extensible
    # an extensible select nobody extends has an empty, i.e. unknown, domain
    alone = Schema.from_express(
        "SCHEMA m; TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;"
        " TYPE e = EXTENSIBLE ENUMERATION; END_TYPE;"
        " TYPE c = EXTENSIBLE SELECT (x); END_TYPE; ENTITY x; END_ENTITY;"
        " END_SCHEMA;"
    )
    assert alone.is_open("s")
    assert alone.is_open("e")
    assert not alone.is_open("c")


# -- validation ---------------------------------------------------------------

GOOD = """
#1=PRODUCT('p',.FIXTURE_KIND.);
#2=DOCUMENT('d',.PART_KIND.);
#3=CLASSIFICATION((#1,#2));
#4=NAMING(#2);
#5=(SHAPE('s')SOLID());
#6=LENGTH_ITEM(2.0,'mm');
#7=SIZED(3.0,'mm');
#8=GAUGE(#7);
#9=GRADED(.MID.);
"""


def test_valid_population_has_no_issues() -> None:
    r = validate(model_of(GOOD, schema="EXT_ARM"), FULL, check_where=True)
    assert list(r) == []
    stats = r.where_stats
    assert stats is not None
    assert (stats.rules_total, stats.rules_supported, stats.errors) == (6, 6, 0)


def test_extension_members_are_admitted_through_the_base_type() -> None:
    # NAMING.target is named_item; DOCUMENT is only added by more_named.
    # PRODUCT.kind is item_kind; FIXTURE_KIND is only added by more_kind.
    assert _issues("#1=PRODUCT('p',.FIXTURE_KIND.);#2=DOCUMENT('d',.PART_KIND.);"
                   "#4=NAMING(#2);") == []  # fmt: skip


def test_non_members_of_a_closed_domain_are_errors() -> None:
    assert _issues("#1=PRODUCT('p',.NO_KIND.);") == [(1, "type")]
    assert _issues("#1=GAUGE(#2);#2=GRADED(.LOW.);#3=NAMING(#1);") == [
        (1, "type"),
        (3, "type"),
    ]


def test_open_types_are_not_judged_when_the_extensions_are_not_loaded() -> None:
    # Against the base module alone, PRODUCT is not (yet) a classified_item
    # and FIXTURE_KIND is not an item_kind: the extensions are elsewhere.
    data = "#1=PRODUCT('p',.FIXTURE_KIND.);#3=CLASSIFICATION((#1));"
    assert _issues(data, BASE_ONLY) == []
    # closed types are still checked
    assert _issues("#1=GRADED(.TOP.);", BASE_ONLY) == [(1, "type")]


def test_subtype_constraint() -> None:
    data = "#1=(SHAPE('s')SHEET()SOLID());#2=(SHAPE('s')WIRE());#3=SHAPE('s');"
    assert sorted(_issues(data)) == [
        (1, "oneof"),
        (2, "total-over"),
        (3, "abstract"),
        (3, "total-over"),
    ]


def test_renamed_attribute_in_where_unique_and_inverse() -> None:
    data = "#1=LENGTH_ITEM(-1.0,'mm');#2=LENGTH_ITEM(-1.0,'in');#3=SIZED(4.0,'m');"
    assert sorted(_issues(data, check_where=True)) == [
        (1, "where"),
        (2, "unique"),  # same span as #1
        (2, "where"),
        (3, "inverse"),  # no GAUGE reads it
    ]


# -- the interpreter ----------------------------------------------------------


def test_renamed_attribute_access() -> None:
    data = "#1=SIZED(4.0,'m');"
    assert _eval(data, "SELF.span", 1) == 4.0
    assert _eval(data, "SELF\\measure_item.amount", 1) == 4.0
    assert _eval(data, "SELF\\length_item.span", 1) == 4.0
    with pytest.raises(EvalError, match="no attribute 'span'"):
        _eval(data, "SELF\\measure_item.span", 1)


def test_qualified_enumeration_references() -> None:
    data = "#1=DOCUMENT('d',.FIXTURE_KIND.);"
    assert _eval(data, "SELF.k = more_kind.fixture_kind", 1) is True
    assert _eval(data, "SELF.k = item_kind.fixture_kind", 1) is True  # extension
    assert _eval(data, "SELF.k <> item_kind.part_kind", 1) is True
    assert _eval(data, "'EXT_ARM.MORE_KIND' IN TYPEOF(SELF.k)", 1) is True
    with pytest.raises(EvalError, match="not an item of enumeration GRADE"):
        _eval(data, "grade.part_kind", 1)
    with pytest.raises(EvalError, match="not an item of enumeration NAMED_ITEM"):
        _eval(data, "named_item.part_kind", 1)  # a SELECT, not an enumeration


def test_extensible_enumerations_are_not_ordered() -> None:
    data = "#1=GRADED(.HIGH.);"
    assert _eval(data, "grade.low < grade.high", 1) is True
    with pytest.raises(EvalError, match="extensible and not ordered"):
        _eval(data, "item_kind.part_kind < item_kind.tool_kind", 1)
    with pytest.raises(EvalError, match="extensible and not ordered"):
        _eval(data, "more_kind.fixture_kind > more_kind.fixture_kind", 1)


def test_typeof_includes_extended_selects() -> None:
    data = "#1=DOCUMENT('d',.PART_KIND.);"
    expr = "TYPEOF(SELF) * ['EXT_ARM.NAMED_ITEM', 'EXT_ARM.CLASSIFIED_ITEM']"
    assert _eval(data, f"SIZEOF({expr})", 1) == 2


def test_generic_entity_parameter_and_global_rule() -> None:
    data = "#1=PRODUCT('p',.PART_KIND.);#3=CLASSIFICATION((#1));"
    assert _eval(data, "count_entities(SELF.items)", 3) == 1
    r = validate(
        model_of("#1=PRODUCT('p',.PART_KIND.);#3=CLASSIFICATION(());", schema="E"),
        FULL,
        check_where=True,
    )
    assert ("rule", None) in [(i.code, i.instance_id) for i in r]
