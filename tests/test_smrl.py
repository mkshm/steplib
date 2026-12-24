"""Acceptance on ISO's STEP Module and Resource Library (SMRL v12).

`docs/smrl/` holds every EXPRESS file of the SMRL, unmodified (see its
README): about 590 modules' ARM/MIM short forms, 136 resource schemas, and
for the application protocols and top modules their long forms
(`arm_lf.exp`/`mim_lf.exp`) and *concatenated* files, which hold every short
form a protocol needs (300-420 schemas linked by `USE`/`REFERENCE FROM`, with
the 2004 constructs the long forms flatten away).

Every file must parse; every long-form and concatenated file must check
with exactly the pinned findings. Each finding class was verified by hand
against the source (see `_VERIFIED`); a change in a count means a new false
positive or a lost true finding, and must be justified the same way.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pytest

import step21
from step21 import (
    Schema,
    check_legality,
    check_references,
    check_types,
    long_form,
    write_express,
)
from step21.express import parse_express

SMRL = Path(__file__).parent.parent / "docs" / "smrl"
MODULES = SMRL / "modules"
AP242 = MODULES / "ap242_managed_model_based_3d_engineering"

pytestmark = pytest.mark.skipif(
    not SMRL.is_dir(), reason="docs/smrl (SMRL v12 schemas) not present"
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _checked_files() -> list[str]:
    if not MODULES.is_dir():  # pragma: no cover - reference data is in the repo
        return []
    found = {
        p.relative_to(MODULES).as_posix()
        for pattern in ("*_lf.exp", "*concatenated*.exp")
        for p in MODULES.rglob(pattern)
    }
    return sorted(found)


# --------------------------------------------------------------------------
# Parsing: the whole library
# --------------------------------------------------------------------------
#: The two files with syntax errors, both genuine: AP209's concatenated MIM
#: starts with `(*$id$)`, a remark that never closes (remarks nest, so it
#: would swallow the file; it is read up to its first `*)` instead), and
#: Revisedent.exp is a prose note, not EXPRESS.
_SYNTAX = {
    "modules/ap209_multidisciplinary_analysis_and_design/mim_concatenated.exp": [
        "unterminated comment (read up to its first '*)')"
    ],
    "modules/solid_with_local_modification/Revisedent.exp": [
        "expected a declaration, found 'Alternative'",
        "expected a declaration, found 'blended_edges'",
        "expected a declaration, found 'END_ENTITY'",
        "expected ';', found end of input",
    ],
}


def test_every_file_parses() -> None:
    files = sorted(SMRL.rglob("*.exp"))
    assert len(files) == 1450
    schemas = 0
    errors: dict[str, list[str]] = {}
    for f in files:
        tree = parse_express(_read(f))
        schemas += len(tree.schemas)
        found = [i.message for i in tree.issues if i.severity == "error"]
        if found:
            errors[f.relative_to(SMRL).as_posix()] = found
    assert errors == _SYNTAX
    assert schemas == 5145


def test_unclosed_remark_recovers_the_file() -> None:
    tree = parse_express(
        _read(
            MODULES
            / "ap209_multidisciplinary_analysis_and_design"
            / "mim_concatenated.exp"
        )
    )
    assert len(tree.schemas) == 415  # its header: "415 Schemata for Concatenated File"


# --------------------------------------------------------------------------
# Checking: every long form and concatenated file
# --------------------------------------------------------------------------
#: What each finding class is (all checked against the schema text):
_VERIFIED = """
type  FACE_BOUND can never be a path/vertex_loop: (non_)manifold_surface_shape_
      representation WHERE rules write fb\\path for a face_bound (pinned in
      test_express_check.py for AP242).
type  argument 1 of valid_csg_2d_primitives: the operands are boolean_operand_2d,
      which a ONEOF of geometric_representation_item keeps from being csg_solid_2d.
type  Odd_function / is_int_expr(SELF): an odd_function is a Boolean_expression,
      Expression is ONEOF(Numeric_expression, Boolean_expression); the MIM has
      the intended is_int_expr(operand).
type  make_extended_tuple_space(the_integer_tuples, ...): the older mathematical
      functions schema declares base : product_space, which an extended_tuple_
      space can never be (ONEOF of maths_space); AP242's copy takes tuple_space.
type  acyclic_uuid_relationship: USEDIN(relation.uuid_1, ...) of a uuid, a
      STRING type: USEDIN finds the users of an entity instance (15.26 a), so
      the recursion never runs (a QUERY on uuid_2 = uuid_1 was meant).
type  using_representations(item.fixed_attributes[i]): an instance_attribute_
      reference is neither a founded_item nor a representation_item.
type  DERIVE bag_to_set(USEDIN(..., 'X.Y.ATTR')): AP210 collects the referencing
      Y instances (Analytical_model_port_assignment, Template_location_in_
      structured_template) into a SET declared of another, unrelated entity.
type  STRUCTURED_TEMPLATE has no attribute 'composing_occurrence': it is declared
      on Stratum_stack_model, which a ONEOF of Template_definition separates
      from Geometric_template.
type  get_id_value / get_name_value / get_description_value / get_role(SELF):
      the long form of a small module closes the modular EXTENSIBLE selects to
      the items found in its closure, which omit the entities whose DERIVEs
      call them.
illegal redeclared ... not a specialization of managed_design_object /
      feature_select, INVERSE the_callout: the same closed selects.
illegal gps_filtration_type: a GENERIC_ENTITY SELECT listing an ENUMERATION.
illegal certification_item_203e2 (AP203 MIM) = SELECT BASED_ON
      certification_item, with no WITH list and not EXTENSIBLE: 8.4.2 f.
unresolved unknown type: the long-form generator comments out empty SELECTs
      ("(* TYPE groupable_item = SELECT (); END_TYPE; *)", "Pruned TYPE ... for
      lack of SELECT Items"), leaving their uses undeclared.
uninstantiable: entities under both alternatives of a ONEOF: line_and_point_on_
      plane (curve, point), area_with_outer_boundary (primitive_2d, half_space_
      2d), AP210's templates (geometric_template, single_stratum_template, ...),
      Datum_system_with_associated_model_coordinate_system (Datum_system,
      Axis_placement_shape_element); and abstract entities left with none.
      Zone_structural_makeup's ONEOF((Thickness_laminate_table AND Smeared_
      material), (Percentage_laminate_table AND Smeared_material), Thickness_
      laminate_table, Percentage_laminate_table, Smeared_material): each AND
      makes its two populations identical (Part 11 9.2.5.4), the ONEOF makes
      them disjoint from the bare operands (9.2.5.2), so Annex B steps j and k
      leave none of the three (in every AP with composites: 203, 209, 210, 242,
      the SysML reference schema). ISO's AP203 MIM long form lists mapped_item
      twice in representation_item's ONEOF (several ONEOFs flattened into one),
      so mapped_item and its subtypes are excluded too; our long form of the
      short forms keeps them apart.
illegal function ... can end without a RETURN (9.5.1 a), each path read off
      the text: acyclic/Acyclic in the ARMs and AP209/AP210 MIMs stop after
      their last IF (the Part 50 copy AP242's MIM uses ends in RETURN(result));
      md_pmi_name_and_type_correlation's CASE actions are IF ... THEN
      RETURN(TRUE); END_IF; with nothing after the CASE; no_2d/no_3d_location_
      for_component only RETURN(FALSE) inside their loop, so a component with
      no location falls off the end; valid_oem_stratum_references returns
      only when its IF holds.
illegal local previous_in_chain / all_instances of rule validate_dependently_
      instantiable_entity_data_types: LIST/SET OF GENERIC locals in a RULE
      (9.5.3.2 a: GENERIC only in functions and procedures), in the long
      forms built from older module versions.
illegal AP209's Assembly_shape_constraint redeclares part_shape_element.
      definition with a SELECT adding three *_relationship entities, and
      shape_element.identified_item (geometric_model_item) as assembly_
      constraint_select, whose Binary_assembly_constraint is neither of
      geometric_model_item's entities: both widen the domain (9.2.3.4 a).
unresolved names no interface brings (USE brings only entity and defined data
      types, 11.1; REFERENCE does not chain, 11.3): AP209's concatenated ARM
      has Scan_data_3d_shape_arm with only USE FROM Elemental_geometric_shape_
      arm, yet Scanned_data_item's WR1 calls using_representations (the
      module's current arm.exp adds the REFERENCE FROM Foundation_
      representation_arm (using_representations) it needs); AP210's MIM USEs
      AP242's MIM and REFERENCEs three of its constants, but its rule ap210_
      subtype_mandatory_shape_representation uses a fourth, ap242_shape_
      representation_reference_types (also so in the module's mim.exp).
illegal a group reference not qualified by an attribute outside = and ||
      (12.7.4): Odd_function's WR1 is_int_expr(SELF\numeric_expression)
      passes a partial complex entity value to a function (ARM and MIM long
      forms of the expression modules; the concatenated files have the
      is_int_expr(SELF) noted under type above). merged schema: rh_set +
      x\round_hole adds a partial value instead of the instance.
type  operator :<>: compares Interconnect_module_cavity_surface and
      cavity_reference_select (12.2.2, 12.11): its WR1 SELF :<>:
      reference_surface compares an instance with a primary or secondary
      surface, which Interconnect_module_surface_feature's ONEOF keeps apart
      from it, so the rule always holds (every AP210 ARM long form).
type  operator = compares Part_view_definition and Product_occurrence (12.11):
      AP210's terminal_usage_check tests p = main_upper_usage(...), two
      subtypes of a ONEOF of Product_view_definition, so it is always FALSE
      and the function returns FALSE for every occurrence terminal.
type  BAG OF placement + geometric_set_select (12.6.3 d): the MIM function
      collecting a geometric set's placements adds elements[i], a curve,
      point or surface, which geometric_representation_item's ONEOF keeps
      from ever being a placement: the branch is dead.
type  argument 1 of get_representations_for_items is LIST[1:?] OF ..., not
      compatible with SET OF founded_item_select (13.3.2, 9.2.7: a LIST is no
      SET): AP239's copy of hybrid_brep_vertex/edge/face_assignment's WR1
      passes the LIST attribute itself; AP242's copy of the same rules says
      list_to_set(...), the fix.
"""

#: Findings per module and file (code -> count); files not listed check clean.
PINNED: dict[str, dict[str, dict[str, int]]] = {
    "ap203_configuration_controlled_3d_design_of_mechanical_parts_and_assemblies": {
        "arm_lf.exp": {"uninstantiable": 3},
        "concatenated_arm.exp": {"uninstantiable": 3},
        "concatenated_mim.exp": {"illegal": 1, "type": 18, "uninstantiable": 3},
        "mim_lf.exp": {"illegal": 2, "type": 14, "uninstantiable": 14},
    },
    "ap209_multidisciplinary_analysis_and_design": {
        "arm_concatenated.exp": {
            "illegal": 2,
            "type": 1,
            "uninstantiable": 4,
            "unresolved": 1,
        },
        "arm_lf.exp": {"illegal": 4, "type": 1, "uninstantiable": 4},
        "mim_concatenated.exp": {
            "illegal": 1,
            "syntax": 1,
            "type": 14,
            "uninstantiable": 3,
        },
        "mim_lf.exp": {"illegal": 3, "type": 16, "uninstantiable": 3},
    },
    "ap210_assembly_functional_interface_requirements": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_assembly_functional_requirements": {
        "arm_lf.exp": {"illegal": 3, "type": 1, "uninstantiable": 8},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_assembly_physical_design": {
        "arm_lf.exp": {"type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "type": 7, "uninstantiable": 1},
    },
    "ap210_assembly_physical_interface_requirements": {
        "arm_lf.exp": {"illegal": 1, "type": 4, "uninstantiable": 12},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_assembly_physical_requirements": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_assembly_requirement_allocation": {
        "arm_lf.exp": {"illegal": 3, "type": 4, "uninstantiable": 12},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_assembly_technology_constraints": {
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_connection_zone_based_model_extraction": {
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_datum_difference_based_model_definition": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_device_functional_and_physical_characterization": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_electronic_assembly_interconnect_and_packaging_design": {
        "arm_concatenated.exp": {"illegal": 4, "type": 2, "uninstantiable": 25},
        "arm_lf.exp": {"illegal": 3, "type": 3, "uninstantiable": 25},
        "mim_concatenated.exp": {
            "illegal": 1,
            "type": 14,
            "uninstantiable": 24,
            "unresolved": 1,
        },
        "mim_lf.exp": {"illegal": 1, "type": 16, "uninstantiable": 24},
    },
    "ap210_functional_decomposition": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_functional_requirement_allocation": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_functional_specification": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_interconnect_design": {
        "arm_lf.exp": {"illegal": 2, "type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "type": 7, "uninstantiable": 1},
    },
    "ap210_interconnect_design_for_microwave": {
        "arm_lf.exp": {"illegal": 2, "type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "type": 7, "uninstantiable": 1},
    },
    "ap210_interconnect_functional_requirements": {
        "arm_lf.exp": {"illegal": 2, "type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_interconnect_physical_requirements": {
        "arm_lf.exp": {"type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_interconnect_requirement_allocation": {
        "arm_lf.exp": {"illegal": 2, "type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_interconnect_technology_constraints": {
        "arm_lf.exp": {"type": 1, "uninstantiable": 9},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 2},
    },
    "ap210_laminate_assembly_design": {
        "arm_lf.exp": {"illegal": 1, "type": 5, "uninstantiable": 16},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_package_functional_and_physical_characterization": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3},
    },
    "ap210_packaged_part_white_box_model": {
        "arm_lf.exp": {"type": 1},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 2},
    },
    "ap210_physical_unit_physical_characterization": {
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 2},
    },
    "ap210_printed_part_functional_and_physical_characterization": {
        "arm_lf.exp": {"type": 3, "uninstantiable": 12},
        "mim_lf.exp": {"illegal": 3, "uninstantiable": 1},
    },
    "ap210_production_rule": {
        "mim_lf.exp": {"illegal": 3},
    },
    "ap233_systems_engineering": {
        "arm_lf.exp": {"illegal": 2, "type": 1},
        "mim_lf.exp": {"illegal": 2},
    },
    "ap236_furniture_catalog_and_interior_design": {
        "arm_lf.exp": {"illegal": 2, "type": 1, "unresolved": 1},
        "mim_lf.exp": {"illegal": 4, "type": 8, "unresolved": 1},
    },
    "ap239_product_life_cycle_support": {
        "arm_concatenated.exp": {"illegal": 1, "type": 1},
        "arm_lf.exp": {"illegal": 1, "type": 1},
        "mim_concatenated.exp": {"type": 17},
    },
    "ap242_managed_model_based_3d_engineering": {
        "arm_concatenated.exp": {"illegal": 1, "type": 1, "uninstantiable": 3},
        "arm_lf.exp": {"illegal": 1, "type": 1, "uninstantiable": 4},
        "mim_concatenated.exp": {"illegal": 1, "type": 15, "uninstantiable": 4},
        "mim_lf.exp": {"illegal": 1, "type": 17, "uninstantiable": 4},
    },
    "catalog_data_information": {
        "arm_lf.exp": {"unresolved": 1},
        "mim_lf.exp": {"illegal": 2, "unresolved": 1},
    },
    "catalog_data_information_and_shape_representation": {
        "arm_lf.exp": {"unresolved": 1},
        "mim_lf.exp": {"illegal": 2, "type": 7, "unresolved": 1},
    },
    "decision_support": {
        "mim_lf.exp": {"illegal": 2},
    },
    "function_based_behaviour": {
        "arm_lf.exp": {"illegal": 2, "type": 1},
        "mim_lf.exp": {"illegal": 2},
    },
    "functional_data": {
        "mim_lf.exp": {"illegal": 2, "type": 4},
    },
    "functional_data_and_schematic_representation": {
        "mim_lf.exp": {"illegal": 2, "type": 4},
    },
    "furniture_interior_decoration": {
        "arm_lf.exp": {"unresolved": 1},
        "mim_lf.exp": {"illegal": 2, "type": 7, "unresolved": 1},
    },
    "issue_management": {
        "mim_lf.exp": {"illegal": 2},
    },
    "limited_length_or_area_indicator_assignment": {
        "mim_lf.exp": {"illegal": 2, "type": 34, "uninstantiable": 3, "unresolved": 8},
    },
    "parameterized_catalog_data_and_shape_representation": {
        "arm_lf.exp": {"illegal": 2, "type": 1, "unresolved": 1},
        "mim_lf.exp": {"illegal": 4, "type": 8, "unresolved": 1},
    },
    "parameterized_catalog_data_information": {
        "arm_lf.exp": {"illegal": 2, "type": 1, "unresolved": 1},
        "mim_lf.exp": {"illegal": 4, "type": 1, "unresolved": 1},
    },
    "program_management": {
        "mim_lf.exp": {"illegal": 2},
    },
    "project_management": {
        "mim_lf.exp": {"illegal": 2},
    },
    "reference_data_library": {
        "mim_lf.exp": {"illegal": 2, "type": 4},
    },
    "reference_schema_for_sysml_mapping": {
        "arm_concatenated.exp": {"illegal": 1, "type": 1, "uninstantiable": 3},
        "arm_lf.exp": {"illegal": 1, "type": 1, "uninstantiable": 4},
    },
    "state_based_behaviour": {
        "arm_lf.exp": {"illegal": 2, "type": 1},
        "mim_lf.exp": {"illegal": 2},
    },
    "system_behaviour": {
        "arm_lf.exp": {"illegal": 2, "type": 1},
        "mim_lf.exp": {"illegal": 2},
    },
    "system_modelling": {
        "arm_lf.exp": {"illegal": 2, "type": 1},
        "mim_lf.exp": {"illegal": 2},
    },
    "system_structure": {
        "mim_lf.exp": {"illegal": 2},
    },
}


def test_pinned_files_exist() -> None:
    files = _checked_files()
    assert len(files) == 114
    pinned = {f"{m}/{n}" for m, names in PINNED.items() for n in names}
    assert pinned <= set(files)
    assert len(files) - len(pinned) == 16  # check clean


@functools.cache
def _check(name: str) -> tuple[step21.ExpressIssue, ...]:
    """`Schema.check()` of a module file, once per run."""
    return tuple(Schema.from_express(_read(MODULES / name)).check())


@pytest.mark.parametrize("name", _checked_files())
def test_findings_are_pinned(name: str) -> None:
    found = Counter(i.code for i in _check(name) if i.code != "reserved")
    module, file = name.split("/")
    assert dict(found) == PINNED.get(module, {}).get(file, {})


# --------------------------------------------------------------------------
# AP242: the findings themselves, short forms against long forms
# --------------------------------------------------------------------------
_FACE_BOUND = {
    "FACE_BOUND can never be a path": 10,
    "FACE_BOUND can never be a vertex_loop": 4,
}
_LINE_AND_POINT = (
    "line_and_point_on_plane can never be instantiated: "
    "geometric_representation_item declares ONEOF(curve, point, ...) for its "
    "subtypes, which excludes combining curve, point"
)
_ACYCLIC = "function {} can end without a RETURN (9.5.1 a)"
_ODD_FUNCTION = (
    "argument 1 of {} is Odd_function, not compatible with Numeric_expression"
)


def _zone(smeared: str, percentage: str, thickness: str) -> list[str]:
    """Zone_structural_makeup's subtypes, all excluded (see `_VERIFIED`)."""
    return [
        f"{sub} can never be instantiated: zone_structural_makeup declares "
        f"ONEOF({table} AND {smeared}, {table}, {smeared}, ...) for its "
        f"subtypes, which excludes {sub.lower()} altogether"
        for sub, table in [
            (percentage, percentage),
            (smeared, percentage),
            (thickness, thickness),
        ]
    ]


_MIM_ZONE = _zone(
    "smeared_material_definition",
    "percentage_laminate_table",
    "thickness_laminate_table",
)
_ARM_ZONE = _zone(
    "Smeared_material", "Percentage_laminate_table", "Thickness_laminate_table"
)


def test_ap242_mim_long_form_is_the_docs_copy() -> None:
    assert (AP242 / "mim_lf.exp").read_bytes() == (
        SMRL.parent / "mim_lf.exp"
    ).read_bytes()


def test_ap242_mim_short_forms_match_the_long_form() -> None:
    """419 schemas, resolved through their interfaces: the long form's findings.

    Except `valid_csg_2d_primitives`: in the short forms its operand type
    includes `bounded_primitive_2d`, an EXTENSIBLE GENERIC_ENTITY SELECT
    extended by another module, which the checker does not judge.
    """
    tree = parse_express(_read(AP242 / "mim_concatenated.exp"))
    assert len(tree.schemas) == 419
    assert tree.issues == []
    assert check_references(tree) == []
    assert [i.message for i in check_legality(tree)] == [
        _LINE_AND_POINT,
        "function md_pmi_name_and_type_correlation can end without a RETURN (9.5.1 a)",
        *_MIM_ZONE,
    ]
    assert Counter(i.message for i in check_types(tree)) == _FACE_BOUND | {
        # acyclic_uuid_relationship (see `_VERIFIED`)
        "argument 1 of USEDIN needs ENTITY, not uuid (STRING (36) FIXED)": 1
    }


def test_ap242_arm() -> None:
    lf = parse_express(_read(AP242 / "arm_lf.exp"))
    assert check_references(lf) == []
    assert [i.message for i in check_legality(lf)] == [
        # Datum_system and Axis_placement_shape_element are alternatives of a
        # ONEOF of Shape_element. In the short forms that ONEOF is a
        # SUBTYPE_CONSTRAINT of Geometric_tolerance_arm, which the module
        # declaring the entity (Datum_and_datum_systems_arm) cannot see, so
        # only the long form shows it.
        "Datum_system_with_associated_model_coordinate_system can never be "
        "instantiated: shape_element declares ONEOF(Datum_system, "
        "Axis_placement_shape_element, ...) for its subtypes, which excludes "
        "combining axis_placement_shape_element, datum_system",
        *_ARM_ZONE,
        _ACYCLIC.format("acyclic"),
    ]
    assert [i.message for i in check_types(lf)] == [_ODD_FUNCTION.format("is_int_expr")]
    short = parse_express(_read(AP242 / "arm_concatenated.exp"))
    assert len(short.schemas) == 311
    assert check_references(short) == []
    assert [i.message for i in check_legality(short)] == [
        _ACYCLIC.format("Acyclic"),
        *_ARM_ZONE,
    ]
    assert [i.message for i in check_types(short)] == [
        _ODD_FUNCTION.format("Is_int_expr")
    ]


# --------------------------------------------------------------------------
# Long forms built from the concatenated short forms (`step21.long_form`)
# --------------------------------------------------------------------------
def _concatenated() -> list[str]:
    if not MODULES.is_dir():  # pragma: no cover - reference data is in the repo
        return []
    return sorted(
        p.relative_to(MODULES).as_posix() for p in MODULES.glob("*/*concat*.exp")
    )


@functools.cache
def _our_long_form(name: str) -> str:
    return write_express(long_form(parse_express(_read(MODULES / name))))


def _and_sorted(match: re.Match[str]) -> str:
    return " AND ".join(sorted(match.group(0).split(" AND ")))


def _findings(issues: Iterable[step21.ExpressIssue]) -> Counter[tuple[str, str]]:
    """Findings by code and message, the long form's own name left out.

    `a AND b` is put in one order: the short forms and ISO's long forms write
    Zone_structural_makeup's the other way round.
    """
    return Counter(
        (
            i.code,
            re.sub(
                r"\w+ AND \w+",
                _and_sorted,
                re.sub(r"\w+_lf\b", "LF", i.message, flags=re.IGNORECASE).upper(),
            ),
        )
        for i in issues
        if i.code != "reserved"
    )


#: Where ours differs from ISO's long form, the short forms differ from it:
#: v12's AP203 MIM modules call `make_extended_tuple_space(base :
#: product_space)` with an extended_tuple_space three times (the Part 50 bug
#: in `_VERIFIED`); ISO's AP203 long form predates that function.
_DIFFERENT_INPUT = {
    "ap203_configuration_controlled_3d_design_of_mechanical_parts_and_assemblies"
    "/concatenated_mim.exp": {
        ("type", "ARGUMENT 1 OF MAKE_EXTENDED_TUPLE_SPACE IS EXTENDED_TUPLE_SPACE, "
         "NOT COMPATIBLE WITH PRODUCT_SPACE"): 3,
    },
}  # fmt: skip

#: ... ISO's AP203 and AP209 MIM long forms have the rule validate_dependently_
#: instantiable_entity_data_types (GENERIC locals, see `_VERIFIED`), which no
#: v12 short form declares ...
_DEPENDENTLY = {
    ("illegal", f"LOCAL {local} OF RULE VALIDATE_DEPENDENTLY_INSTANTIABLE_ENTITY_"
     "DATA_TYPES IS OF A GENERALIZED TYPE: ONLY FUNCTIONS AND PROCEDURES HAVE "
     "THOSE (9.5.3)"): 1
    for local in ("PREVIOUS_IN_CHAIN", "ALL_INSTANCES")
}  # fmt: skip

#: ... and ISO's AP203 MIM long form lists mapped_item twice in a ONEOF (see
#: `_VERIFIED`), which the short forms do not.
_ISO_ONLY = {
    "ap203_configuration_controlled_3d_design_of_mechanical_parts_and_assemblies"
    "/concatenated_mim.exp": {
        ("uninstantiable", f"{sub.upper()} CAN NEVER BE INSTANTIATED: "
         "REPRESENTATION_ITEM DECLARES ONEOF(MAPPED_ITEM, MAPPED_ITEM, ...) FOR "
         f"ITS SUBTYPES, WHICH EXCLUDES MAPPED_ITEM ALTOGETHER"): 1
        for sub in [
            "annotation_symbol", "annotation_text", "annotation_text_character",
            "camera_image", "camera_image_3d_with_scale",
            "dimension_text_associativity", "included_text_block", "mapped_item",
            "user_defined_curve_font", "user_defined_marker",
            "user_defined_terminator_symbol",
        ]
    } | _DEPENDENTLY,
    "ap209_multidisciplinary_analysis_and_design/mim_concatenated.exp": _DEPENDENTLY,
}  # fmt: skip


@pytest.mark.parametrize("name", _concatenated())
def test_long_forms_have_the_findings_of_iso_s(name: str) -> None:
    """Our long form of every concatenated file is complete (nothing left
    unresolved) and, where ISO publishes one, has exactly its findings."""
    ours = _findings(Schema.from_express(_our_long_form(name)).check())
    assert not {"syntax", "unresolved", "duplicate"} & {code for code, _ in ours}
    kind = "arm" if "arm" in name.rsplit("/", 1)[1] else "mim"
    iso_name = f"{name.split('/')[0]}/{kind}_lf.exp"
    if (MODULES / iso_name).exists():
        iso = _findings(_check(iso_name))
        assert ours - iso == Counter(_DIFFERENT_INPUT.get(name, {}))
        assert iso - ours == Counter(_ISO_ONLY.get(name, {}))


def test_concatenated_files_with_long_forms() -> None:
    names = _concatenated()
    assert len(names) == 14
    kinds = ["arm" if "arm" in n.rsplit("/", 1)[1] else "mim" for n in names]
    with_iso = [
        n
        for n, kind in zip(names, kinds, strict=True)
        if (MODULES / n.split("/")[0] / f"{kind}_lf.exp").exists()
    ]
    assert len(with_iso) == 11


@pytest.mark.parametrize(
    "data", ["nist_ctc_01_asme1_ap242-e1.stp", "nist_stc_07_asme1_ap242-e3.stp"]
)
def test_ap242_long_form_validates_like_iso_s(data: str) -> None:
    """The NIST files give the same issues against both long forms."""
    corpus = SMRL.parent.parent / "tests" / "data" / "NIST" / data
    model = step21.load(corpus)
    ours = Schema.from_express(
        _our_long_form("ap242_managed_model_based_3d_engineering/mim_concatenated.exp")
    )
    iso = Schema.from_express(_read(AP242 / "mim_lf.exp"))

    def issues(schema: Schema) -> list[tuple[str, int | None, str]]:
        return sorted(
            (i.code, i.instance_id, i.message.replace("_LF", "").upper())
            for i in step21.validate(model, schema)
        )

    found = issues(ours)
    assert found == issues(iso)
    assert len(found) > 50
