"""Short form to long form (`step21.long_form`) on small schema sets.

The acceptance tests on ISO's modular APs are in `test_smrl.py`.
"""

from __future__ import annotations

import pytest

from step21 import Schema, check_semantics, long_form, parse_express, write_express
from step21 import express as ex
from step21.annex_b import EvaluatedSet, complex_entity_types
from step21.express_writer import expression_text, supertype_text

from support import EXAMPLE_3

SHORT = """
SCHEMA app;
  USE FROM geometry (point, curve AS path, colour);
  REFERENCE FROM geometry (tagged);
  ENTITY drawing;
    items : SET OF path;
    spot : point;
  WHERE
    wr1 : SIZEOF(QUERY(i <* items | 'APP.PATH' IN TYPEOF(i))) >= 0;
    wr2 : 'GEOMETRY.PATH' IN TYPEOF(items[1]);
  END_ENTITY;
  TYPE app_item = SELECT BASED_ON item WITH (drawing); END_TYPE;
END_SCHEMA;

SCHEMA geometry;
  USE FROM support;
  TYPE colour = ENUMERATION OF (red, green); END_TYPE;
  TYPE item = EXTENSIBLE GENERIC_ENTITY SELECT (point); END_TYPE;
  TYPE empty = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;
  ENTITY base SUPERTYPE OF (ONEOF(point, curve, unused)); END_ENTITY;
  ENTITY point SUBTYPE OF (base); x : length; END_ENTITY;
  ENTITY curve SUBTYPE OF (base);
  WHERE
    wr1 : is_red(red) AND EXISTS(SELF);
  END_ENTITY;
  ENTITY unused SUBTYPE OF (base); END_ENTITY;
  ENTITY tagged; t : item; END_ENTITY;
  SUBTYPE_CONSTRAINT one_point FOR point; ABSTRACT SUPERTYPE; END_SUBTYPE_CONSTRAINT;
  SUBTYPE_CONSTRAINT bases FOR base; ONEOF(point, curve); END_SUBTYPE_CONSTRAINT;
  SUBTYPE_CONSTRAINT total FOR base; TOTAL_OVER (point, curve, unused);
  END_SUBTYPE_CONSTRAINT;
  SUBTYPE_CONSTRAINT dropped FOR unused; ABSTRACT SUPERTYPE; END_SUBTYPE_CONSTRAINT;
  FUNCTION is_red (c : colour) : BOOLEAN; RETURN (c = red); END_FUNCTION;
  FUNCTION never_called : BOOLEAN; RETURN (TRUE); END_FUNCTION;
  RULE points_exist FOR (point); WHERE wr1 : SIZEOF(point) >= 0; END_RULE;
  RULE about_unused FOR (unused); WHERE wr1 : TRUE; END_RULE;
END_SCHEMA;

SCHEMA support;
  TYPE length = REAL; END_TYPE;
  TYPE unrelated = INTEGER; END_TYPE;
END_SCHEMA;
"""


def test_contents_are_what_the_root_reaches() -> None:
    s = long_form(parse_express(SHORT))
    assert s.name == "app_lf" and s.interfaces == []
    assert sorted(s.entities) == ["BASE", "CURVE", "DRAWING", "POINT", "TAGGED"]
    # app_item extends item; item's family (and so `empty`) closed or kept
    assert sorted(s.types) == ["APP_ITEM", "COLOUR", "ITEM", "LENGTH"]
    assert sorted(s.functions) == ["IS_RED"]  # called by curve's rule
    assert sorted(s.rules) == ["POINTS_EXIST"]  # about_unused is FOR unused
    everything = long_form(parse_express(SHORT), name="all", everything=True)
    assert everything.name == "all"
    assert {"UNUSED", "NEVER_CALLED", "UNRELATED", "EMPTY", "ABOUT_UNUSED"} <= (
        set(everything.entities) | set(everything.functions)
        | set(everything.types) | set(everything.rules)
    )  # fmt: skip


def test_aliases_and_schema_prefixes_are_renamed() -> None:
    s = long_form(parse_express(SHORT))
    drawing = s.entities["DRAWING"]
    assert drawing.explicit[0].type.element.name == "curve"  # type: ignore[union-attr]  # SET OF curve
    wr1, wr2 = (expression_text(w.expr) for w in drawing.where)
    assert "'APP_LF.CURVE' IN TYPEOF(i)" in wr1
    assert wr2 == "'APP_LF.CURVE' IN TYPEOF(items[1])"


def test_supertype_expressions_and_constraints() -> None:
    s = long_form(parse_express(SHORT))
    base = s.entities["BASE"]
    assert base.supertype_of is not None
    # `unused` is not reached: gone from the ONEOF; `bases` is ANDOR-ed on
    assert supertype_text(base.supertype_of) == (
        "ONEOF(point, curve) ANDOR ONEOF(point, curve)"
    )
    assert s.entities["POINT"].abstract  # one_point folded in
    assert list(s.subtype_constraints) == ["TOTAL"]  # TOTAL_OVER has no 1994 form
    assert s.subtype_constraints["TOTAL"].total_over == ("point", "curve")


def test_extensible_families_are_closed() -> None:
    s = long_form(parse_express(SHORT))
    for name in ("ITEM", "APP_ITEM"):
        u = s.types[name].underlying
        assert u.items == ("point", "drawing")  # type: ignore[union-attr]  # a select
        assert not u.extensible and u.based_on is None  # type: ignore[union-attr]  # a select
    everything = long_form(parse_express(SHORT), everything=True)
    empty = everything.types["EMPTY"].underlying
    assert empty.extensible and empty.items == ()  # type: ignore[union-attr]  # no family items: stays open


def test_the_long_form_checks_clean_and_round_trips() -> None:
    text = write_express(long_form(parse_express(SHORT)))
    schema = Schema.from_express(text)
    assert [i for i in schema.check() if i.code != "reserved"] == []
    assert write_express(parse_express(text)) == text


def test_choosing_the_root() -> None:
    tree = parse_express(SHORT)
    assert long_form(tree, "geometry").name == "geometry_lf"
    with pytest.raises(ValueError, match="'nope' not found"):
        long_form(tree, "nope")
    two = parse_express("SCHEMA a; END_SCHEMA; SCHEMA b; END_SCHEMA;")
    with pytest.raises(ValueError, match="a single root schema"):
        long_form(two)


# Annex L (L.1): the 2004 constructs - ABSTRACT entities with generalized
# attributes, RENAMED, BASED_ON, a SUBTYPE_CONSTRAINT in another schema.
ANNEX_L = """
SCHEMA my_product_management;

USE FROM generic_product_management;

TYPE my_additional_categories = ENUMERATION BASED_ON product_category_names WITH
  ( document, drawing, electromechanical, mechanical, electrical, pump );
END_TYPE;

TYPE my_additional_values = ENUMERATION BASED_ON approval_status_values WITH
  ( approved, disapproved, pending );
END_TYPE;

TYPE my_approvable_objects = EXTENSIBLE SELECT BASED_ON approvable_objects WITH
  ( product, product_category, product_to_category_relationship );
END_TYPE;

ENTITY approval_by_person_in_organization
  SUBTYPE OF ( approval );
  SELF\\approval.approved_by : person_in_organization_relationship;
END_ENTITY;

ENTITY approval_by_person
  SUBTYPE OF ( approval );
  SELF\\approval.approved_by : person;
END_ENTITY;

SUBTYPE_CONSTRAINT not_both FOR approval;
  ONEOF ( approval_by_person, approval_by_person_in_organization );
END_SUBTYPE_CONSTRAINT;

END_SCHEMA;

SCHEMA generic_product_management;

TYPE product_category_names = EXTENSIBLE ENUMERATION OF ( part, tool, raw_material );
END_TYPE;

TYPE approval_status_values = EXTENSIBLE ENUMERATION;
END_TYPE;

TYPE approvable_objects = EXTENSIBLE GENERIC_ENTITY SELECT;
END_TYPE;

ENTITY product;
  name : STRING;
END_ENTITY;

ENTITY product_category;
  name : product_category_names;
END_ENTITY;

ENTITY binary_entity_relationship ABSTRACT;
  end_one : GENERIC_ENTITY;
  end_two : GENERIC_ENTITY;
END_ENTITY;

ENTITY product_to_category_relationship
  SUBTYPE OF ( binary_entity_relationship );
  SELF\\binary_entity_relationship.end_one RENAMED the_category : product_category;
  SELF\\binary_entity_relationship.end_two RENAMED the_product : product;
END_ENTITY;

ENTITY approval ABSTRACT;
  approved_by : GENERIC_ENTITY;
  status : approval_status_values;
  approved_items : SET[1:?] OF approvable_objects;
END_ENTITY;

ENTITY person;
  name : STRING;
END_ENTITY;

ENTITY organization;
  name : STRING;
END_ENTITY;

ENTITY person_in_organization_relationship
  SUBTYPE OF ( binary_entity_relationship );
  role_of_person : STRING;
  SELF\\binary_entity_relationship.end_one RENAMED the_person : person;
  SELF\\binary_entity_relationship.end_two RENAMED the_organization : organization;
END_ENTITY;

END_SCHEMA;
"""


def test_abstract_entities_keep_their_subtype_constraints() -> None:
    """Annex K deprecates SUPERTYPE OF in the entity; for an ABSTRACT entity
    (9.2.4) it would even change the meaning - ABSTRACT SUPERTYPE OF makes an
    abstract supertype, whose GENERIC_ENTITY attribute is illegal (8.6.1)."""
    f = parse_express(ANNEX_L, strict=True)
    # Annex L's example itself omits GENERIC_ENTITY on an extension of a
    # GENERIC_ENTITY select, which 8.4.2 requires (normative text wins).
    assert [i.message for i in check_semantics(f)] == [
        "my_approvable_objects extends the GENERIC_ENTITY SELECT "
        "approvable_objects, so it has to be GENERIC_ENTITY too (8.4.2)"
    ]
    s = long_form(f, "my_product_management")
    approval = s.entities["APPROVAL"]
    assert approval.abstract_entity and approval.supertype_of is None
    assert list(s.subtype_constraints) == ["NOT_BOTH"]
    text = write_express(s)
    assert "ENTITY approval\n    ABSTRACT;\n" in text
    again = parse_express(text, strict=True)
    assert check_semantics(again) == []
    assert Schema.from_express(text).check() == []
    # Annex B: an ABSTRACT entity is instantiated only with a subtype
    assert complex_entity_types(again.schemas[0]) == EvaluatedSet.of(
        "approval&approval_by_person",
        "approval&approval_by_person_in_organization",
        "binary_entity_relationship&person_in_organization_relationship",
        "binary_entity_relationship&product_to_category_relationship",
        "binary_entity_relationship&person_in_organization_relationship"
        "&product_to_category_relationship",
        "organization",
        "person",
        "product",
        "product_category",
    )


def test_enumeration_families_stay_one_type() -> None:
    """8.4.1 Example 3, `s4`: one enumeration, the extensions alias it.

    The same item in two unrelated enumerations is two values (8.4.1 h, i),
    so closing each member into its own enumeration would split the family:
    the base lists every item, and each member keeps its own domain with
    `SELF <> base.item` rules, as ISO's long forms do.
    """
    f = long_form(parse_express(EXAMPLE_3), "s4")
    assert check_semantics(parse_express(write_express(f))) == []
    types = {k.lower(): t for k, t in f.types.items()}
    base = types["general_approval"].underlying
    assert isinstance(base, ex.EnumerationType) and not base.extensible
    assert set(base.items) == {"approved", "rejected", "pending", "cancelled", "rework"}
    excluded = {
        name: sorted(r.text.rsplit(".", 1)[1] for r in t.where)
        for name, t in types.items()
        if name != "general_approval"
    }
    assert excluded == {
        "domain2_approval": ["cancelled"],  # its extension's rework is its own
        "domain3_approval": ["pending", "rework"],  # not a sibling's items
        "specific_approval": ["cancelled"],
    }
    for name in excluded:
        assert types[name].underlying == ex.NamedType(
            "general_approval", "general_approval"
        )
