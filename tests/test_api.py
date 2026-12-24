"""Public API surface: model accessors, serializer, schema queries, validation."""

from __future__ import annotations

import io
import math
import pickle
from pathlib import Path

import pytest

import step21
from step21 import (
    DERIVED,
    OMITTED,
    Binary,
    ConstantRef,
    DataSection,
    EntityInstance,
    EntityRef,
    Enumeration,
    ExchangeStructure,
    Resource,
    Schema,
    SimpleRecord,
    StepModel,
    StepReferenceError,
    TypedParameter,
    ValueRef,
    validate,
)
from step21.express_html import express_from_html_dir, schema_from_html_dir
from step21.schema import TypeRef
from step21.serializer import format_binary, format_real, format_value

from support import model_of, step_text


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def test_simple_only_accessors_raise_on_complex() -> None:
    inst = model_of("#1=(A(1)B(2));")[1]
    with pytest.raises(StepReferenceError, match="complex instance"):
        _ = inst.keyword
    with pytest.raises(StepReferenceError):
        _ = inst.parameters
    assert inst.record_of("C") is None
    assert not inst.has_type("C")


def test_instance_get_and_len() -> None:
    inst = model_of("#1=T(1,2);")[1]
    assert len(inst) == 2
    assert inst.get(1) == 2
    assert inst.get(5, "default") == "default"
    assert inst.get(-1) is None


def test_deref_requires_model() -> None:
    detached = EntityInstance(1, [SimpleRecord("T", [EntityRef(2)])])
    with pytest.raises(StepReferenceError, match="not attached"):
        detached.deref(detached[0])


def test_model_lookup_errors() -> None:
    m = model_of("#1=A();#2=B();#3=B();")
    with pytest.raises(StepReferenceError, match="no entity instance #9"):
        m.get(9)
    with pytest.raises(StepReferenceError, match="no instance of type 'C'"):
        m.one("C")
    with pytest.raises(StepReferenceError, match="more than one"):
        m.one("b")
    assert "1" not in m
    with pytest.raises(StepReferenceError):
        m.resolve([EntityRef(9)])


def test_resolve_typed_parameter_and_refs_from_dedup() -> None:
    m = model_of("#1=P();#2=T(WRAP(#1),(#1,#1,#9));")
    resolved = m.resolve(m[2][0])
    assert isinstance(resolved, TypedParameter)
    # resolve() fills the wrapper with instances, outside its declared
    # list[Parameter] type; widen to object to compare.
    inner: list[object] = list(resolved.parameters)
    assert inner == [m[1]]
    assert list(m.refs_from(m[2])) == [m[1]]  # deduplicated; dangling #9 skipped


def test_header_variants() -> None:
    def header_of(schema_record: str) -> step21.HeaderSection:
        text = (
            "ISO-10303-21;HEADER;" + schema_record + "ENDSEC;DATA;ENDSEC;"
            "END-ISO-10303-21;"
        )
        return step21.loads(text).header

    assert header_of("").schemas == []
    assert header_of("").file_description is None
    assert header_of("FILE_SCHEMA();").schemas == []
    assert header_of("FILE_SCHEMA('ONE');").schemas == ["ONE"]
    assert header_of("FILE_SCHEMA(('A','B'));").schemas == ["A", "B"]


def test_binary_to_bytes() -> None:
    assert Binary(0xA, 4).to_bytes() == b"\x0a"
    assert Binary(0x1FF, 9).to_bytes() == b"\x01\xff"
    assert Binary(0, 0).to_bytes() == b""


def test_value_reprs() -> None:
    assert repr(EntityRef(1)) == "#1"
    assert repr(ValueRef(2)) == "@2"
    assert repr(ConstantRef("C")) == "#C"
    assert repr(ConstantRef("C", value_instance=True)) == "@C"
    e = Enumeration("T")
    assert (repr(e), str(e)) == (".T.", "T")
    assert repr(Resource("u")) == "<u>"
    assert repr(Binary(0xA, 4)) == "Binary(4 bits, 0xA)"
    assert repr(TypedParameter("M", [0.5])) == "M(0.5)"
    complex_inst = model_of("#5=(A()B(1,'x',(2,$)));")[5]
    assert repr(complex_inst) == "#5=(A()B(1,'x',(2,OMITTED)))"


def test_data_section_iteration() -> None:
    ex = step21.loads(step_text("#1=A();#2=B();"), raw=True)
    section = ex.data_sections[0]
    assert len(section) == 2
    assert [i.id for i in section] == [1, 2]


def test_singletons_survive_pickle() -> None:
    assert pickle.loads(pickle.dumps(OMITTED)) is OMITTED  # noqa: S301
    assert pickle.loads(pickle.dumps(DERIVED)) is DERIVED  # noqa: S301


# --------------------------------------------------------------------------
# Loading and serialising
# --------------------------------------------------------------------------
def test_load_from_text_and_binary_file_objects() -> None:
    text = step_text("#1=T('\\X2\\00B1\\X0\\');")
    assert step21.load(io.StringIO(text))[1][0] == "±"
    assert step21.load(io.BytesIO(text.encode("ascii")))[1][0] == "±"
    raw = step21.load(io.StringIO(text), raw=True)
    assert isinstance(raw, ExchangeStructure)


def test_dump_to_path_and_file_object(tmp_path: Path) -> None:
    m = model_of("#1=T(1.5,'a');")
    dest = tmp_path / "out.stp"
    step21.dump(m, dest)
    buf = io.StringIO()
    step21.dump(m, buf)
    assert dest.read_text(encoding="utf-8") == buf.getvalue()
    assert step21.load(dest)[1].parameters == [1.5, "a"]


def test_dumps_rejects_other_types() -> None:
    with pytest.raises(TypeError, match="StepModel or ExchangeStructure"):
        step21.dumps("text")  # type: ignore[arg-type]


def test_format_value_python_conveniences() -> None:
    assert format_value(True) == ".T."
    assert format_value(False) == ".F."
    assert format_value(None) == "$"
    assert format_value((1, "a")) == "(1,'a')"
    assert format_value(Resource("u")) == "<u>"
    assert format_value(SimpleRecord("R", [ValueRef(3)])) == "R(@3)"
    assert format_value(ConstantRef("K", value_instance=True)) == "@K"
    assert format_value(DERIVED) == "*"
    with pytest.raises(TypeError, match="cannot serialise value of type object"):
        format_value(object())


def test_format_real_edges() -> None:
    assert format_real(1e22) == "1.E+22"
    assert format_real(-2.5e-10) == "-2.5E-10"
    assert format_binary(Binary(0, 0)) == '"0"'
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="non-finite"):
            format_real(bad)


# --------------------------------------------------------------------------
# Schema queries
# --------------------------------------------------------------------------
TYPES_SCHEMA = """
SCHEMA t;
TYPE length = REAL; END_TYPE;
TYPE flag = BOOLEAN; END_TYPE;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
TYPE shape_select = SELECT (inner_select, circle); END_TYPE;
TYPE inner_select = SELECT (square); END_TYPE;
TYPE loop_a = loop_b; END_TYPE;
TYPE loop_b = loop_a; END_TYPE;
ENTITY circle; r : length; END_ENTITY;
ENTITY square; side : length; END_ENTITY;
ENTITY orphan SUBTYPE OF (missing); END_ENTITY;
"""


def test_schema_categories() -> None:
    s = Schema.from_express(TYPES_SCHEMA)
    assert s.name == "t"
    cases = {
        "length": "real",
        "flag": "bool",
        "colour": "enum",
        "shape_select": "select",
        "circle": "entity",
        "LIST [1:?] OF length": "aggregate",
        "undeclared": "unknown",
        "loop_a": "unknown",  # alias cycle hits the depth guard
    }
    for text, category in cases.items():
        assert s.category(TypeRef(text)) == category, text


def test_schema_select_memberships_and_unknowns() -> None:
    s = Schema.from_express(TYPES_SCHEMA)
    assert "SHAPE_SELECT" in s.type_memberships("square")  # via nested SELECT
    assert "INNER_SELECT" in s.type_memberships("SQUARE")
    assert "INNER_SELECT" not in s.type_memberships("circle")
    assert s.own_attributes("nope") is None
    assert s.flat_attributes("orphan") is None  # unknown supertype
    assert s.flat_attributes("orphan") is None  # (cached path)


def test_typeref_scalars_and_expression_bounds() -> None:
    t = TypeRef("REAL")
    assert (t.is_aggregate, t.aggregate, t.element) == (False, None, None)
    assert TypeRef("").name == ""
    agg = TypeRef("LIST [1:n] OF REAL").aggregate
    assert agg is not None and (agg.lo, agg.hi) == (1, None)


def test_load_express_from_path_and_file(tmp_path: Path) -> None:
    path = tmp_path / "t.exp"
    path.write_text(TYPES_SCHEMA, encoding="utf-8")
    assert set(step21.load_express(path).entities) == {"CIRCLE", "SQUARE", "ORPHAN"}
    unnamed = step21.load_express(io.StringIO("ENTITY e; END_ENTITY;"))
    assert unnamed.name == ""
    assert unnamed.has_entity("e")


def test_schema_from_html_dir(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "t_a.html").write_text(
        "<PRE><B>ENTITY</B> a; x : REAL; <B>END_ENTITY</B>;</PRE>", encoding="utf-8"
    )
    (tmp_path / "sub" / "t_b.html").write_text(
        "<PRE>ENTITY b SUBTYPE OF (a); END_ENTITY;</PRE>", encoding="utf-8"
    )
    (tmp_path / "index.html").write_text("<PRE>no declarations</PRE>", "utf-8")
    express = express_from_html_dir(tmp_path)
    assert express.count("-- source:") == 2
    s = schema_from_html_dir(tmp_path)
    flat = s.flat_attributes("B")
    assert flat is not None and [a.name for a in flat] == ["x"]


# --------------------------------------------------------------------------
# Validation details
# --------------------------------------------------------------------------
def test_value_well_formedness_on_hand_built_model() -> None:
    record = SimpleRecord(
        "T",
        [
            Binary(-1, 4),
            Enumeration(""),
            math.inf,
            [Binary(1, -1)],
            TypedParameter("W", [math.nan]),
        ],
    )
    ex = ExchangeStructure(
        data_sections=[DataSection({1: EntityInstance(1, [record])})]
    )
    result = validate(StepModel(ex))
    codes = sorted(i.code for i in result)
    assert codes == ["bad-binary", "bad-binary", "bad-enum", "bad-real", "bad-real"]
    assert not result
    assert len(result) == 5
    assert repr(result) == "<ValidationResult 5 errors, 0 warnings>"


VALIDATE_SCHEMA = """
SCHEMA v;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
ENTITY item; label : STRING; tint : colour; END_ENTITY;
ENTITY pair; xs : LIST [1:2] OF UNIQUE REAL; END_ENTITY;
ENTITY nest; xs : SET [0:?] OF LIST [1:?] OF REAL; END_ENTITY;
ENTITY grid; cells : ARRAY [1:2] OF REAL; END_ENTITY;
ENTITY part; name : STRING; END_ENTITY;
END_SCHEMA;
"""


def _issues(data: str) -> list[tuple[str, str, int | None]]:
    schema = Schema.from_express(VALIDATE_SCHEMA)
    return [
        (i.severity, i.code, i.instance_id)
        for i in validate(model_of(data, schema="V"), schema)
    ]


def test_declared_type_mismatches_are_errors() -> None:
    issues = _issues("#1=ITEM(#2,'red');#2=PART('p');#3=ITEM('ok',.RED.);")
    assert ("error", "type", 1) in issues  # reference where STRING expected
    assert sum(1 for i in issues if i[2] == 1) == 2  # and literal where enum expected
    assert not any(i[2] == 3 for i in issues)


def test_aggregate_upper_bound_and_unique() -> None:
    issues = _issues("#1=PAIR((1.,2.,3.));#2=PAIR((1.,1.));#3=GRID((1.,2.));")
    assert ("error", "cardinality", 1) in issues
    assert ("error", "uniqueness", 2) in issues
    assert not any(i[2] == 3 for i in issues)


def test_set_of_unhashable_lists_detects_duplicates() -> None:
    issues = _issues("#1=NEST(((1.),(1.)));#2=NEST(((1.),(2.)));")
    assert ("error", "uniqueness", 1) in issues
    assert not any(i[2] == 2 for i in issues)


def test_complex_instance_checked_per_record() -> None:
    issues = _issues("#1=(PART('a')GADGET());#2=(PART()ITEM('x',.RED.));")
    assert ("warning", "unknown-entity", 1) in issues
    assert ("error", "arity", 2) in issues  # PART record has 0 of 1 attributes


def test_none_counts_as_omitted_for_required_attribute() -> None:
    record = SimpleRecord("PART", [None])  # type: ignore[list-item]
    ex = ExchangeStructure(
        data_sections=[DataSection({1: EntityInstance(1, [record])})]
    )
    result = validate(StepModel(ex), Schema.from_express(VALIDATE_SCHEMA))
    assert [i.code for i in result] == ["required"]


def test_schema_only_validation_skips_integrity() -> None:
    # PART.name is a STRING, so #99 is also a type error; only the integrity
    # layer reports that #99 does not exist.
    m = model_of("#1=PART(#99);", schema="V")
    schema = Schema.from_express(VALIDATE_SCHEMA)
    assert [i.code for i in validate(m, schema, integrity=False).errors] == ["type"]
    assert sorted(i.code for i in validate(m, schema).errors) == [
        "dangling-ref",
        "type",
    ]
