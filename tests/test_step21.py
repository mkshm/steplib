"""Core behaviour of the step21 package: grammar, model, round trip, validation."""

from __future__ import annotations

import math

import pytest

import step21
from step21 import (
    DERIVED,
    OMITTED,
    Binary,
    ConstantRef,
    EntityRef,
    Enumeration,
    Resource,
    Schema,
    StepModel,
    TypedParameter,
    ValueRef,
    build_inverse_index,
    dumps,
    validate,
)
from step21.express_html import extract_express_from_html
from step21.schema import TypeRef
from step21.serializer import format_binary, format_real
from step21.strings import decode_string, encode_string

from support import DATA_DIR, model_of, one_instance


def _corpus(pattern: str = "*ap242*.stp") -> list[str]:
    return sorted(str(p) for p in DATA_DIR.glob(pattern))


# --------------------------------------------------------------------------
# String control directives (ISO 10303-21:2016, clause 6.4.3, verbatim examples)
# --------------------------------------------------------------------------
def test_control_directives_from_standard() -> None:
    assert decode_string("\\X2\\03C0\\X0\\") == "π"  # π
    assert decode_string("\\X2\\03B103B203B3\\X0\\") == "αβγ"
    assert decode_string("\\X4\\0001F600\\X0\\") == "\U0001f600"  # 😀
    assert decode_string("see \\X\\A7 4.1") == "see § 4.1"  # §
    assert decode_string("line one\\X\\0Aline two") == "line one\nline two"
    # \S\ shift in ISO-8859-1: 'D' + 128 -> Ä ... example '\S\Drger' -> Ärger
    assert decode_string("\\S\\Drger") == "Ärger"
    assert decode_string("h\\S\\ttel") == "hôtel"


def test_escaped_apostrophe_and_backslash() -> None:
    assert decode_string("it''s") == "it's"
    assert decode_string(r"a\\b") == "a\\b"  # \\ -> single backslash
    assert decode_string(r"DIM\\w90") == r"DIM\w90"


def test_directive_ending_in_backslash_then_quote() -> None:
    # The bug class: a string body ending with \X0\ immediately before the
    # closing quote must tokenise as one string.
    model = model_of("#1=ITEM('a\\X2\\00B1\\X0\\','b');")
    assert model[1][0] == "a±"
    assert model[1][1] == "b"


def test_print_directive_toggle() -> None:
    assert decode_string(r"one\N\two") == "one\ntwo"
    assert decode_string(r"one\N\two", print_directives=False) == "onetwo"


def test_string_roundtrip() -> None:
    for s in ["plain", "it's", "a\\b", "π αβγ", "\U0001f600", "tab\tend", "§"]:
        assert decode_string(encode_string(s)) == s


# --------------------------------------------------------------------------
# Scalar / parameter grammar
# --------------------------------------------------------------------------
def test_scalar_types() -> None:
    inst = one_instance("1, 2.5, -3, 4.0E-2, 'str', .ENUM., $, *, #7, @8")
    assert inst[0] == 1
    assert inst[1] == 2.5
    assert inst[2] == -3
    assert math.isclose(inst[3], 0.04)
    assert inst[4] == "str"
    assert inst[5] == Enumeration("ENUM")
    assert inst[6] is OMITTED
    assert inst[7] is DERIVED
    assert inst[8] == EntityRef(7)
    assert inst[9] == ValueRef(8)


def test_constant_names() -> None:
    inst = one_instance("#CONST, @VCONST")
    assert inst[0] == ConstantRef("CONST", value_instance=False)
    assert inst[1] == ConstantRef("VCONST", value_instance=True)


def test_nested_lists_and_typed_parameters() -> None:
    inst = one_instance("((1,2),(3,4)), LENGTH_MEASURE(0.005)")
    assert inst[0] == [[1, 2], [3, 4]]
    tp = inst[1]
    assert isinstance(tp, TypedParameter)
    assert tp.keyword == "LENGTH_MEASURE"
    assert tp.parameters == [0.005]


def test_empty_list_and_empty_params() -> None:
    inst = one_instance("(), ''")
    assert inst[0] == []
    assert inst[1] == ""


def test_binary() -> None:
    # "0" + hex: 0 unused bits.  Value 0xA (1010).
    b = one_instance('"0A"')[0]
    assert isinstance(b, Binary)
    assert b.value == 0xA
    assert b.nbits == 4


# --------------------------------------------------------------------------
# Complex (combined) entity instances
# --------------------------------------------------------------------------
def test_complex_instance() -> None:
    inst = model_of("#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")[5]
    assert inst.is_complex
    assert inst.keywords == ["LENGTH_UNIT", "NAMED_UNIT", "SI_UNIT"]
    assert inst.has_type("SI_UNIT")
    si = inst.record_of("SI_UNIT")
    assert si is not None
    assert si.parameters == [Enumeration("MILLI"), Enumeration("METRE")]


# --------------------------------------------------------------------------
# Reference resolution
# --------------------------------------------------------------------------
def test_reference_resolution() -> None:
    m = model_of(
        "#1=CARTESIAN_POINT('p',(0.,0.,0.));#2=VERTEX_POINT('v',#1);#3=THING('t',(#1,#2));"
    )
    v = m[2]
    assert v.deref(v[1]) is m[1]
    things = m[3].deref(m[3][1])
    assert things == [m[1], m[2]]
    assert set(m.refs_from(m[3])) == {m[1], m[2]}


# --------------------------------------------------------------------------
# Edition-3 sections: anchor, reference, signature, multi/param DATA
# --------------------------------------------------------------------------
EDITION3 = (
    "ISO-10303-21;\n"
    "HEADER;\n"
    "FILE_DESCRIPTION((''),'2;1');\n"
    "FILE_NAME('e3','2024-01-01T00:00:00',(''),(''),'','','');\n"
    "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
    "ENDSEC;\n"
    "ANCHOR;\n"
    "<part1> = #10 {role: 'master'};\n"
    "<pi> = 3.14159;\n"
    "<ext> = <http://example.com/res#1>;\n"
    "ENDSEC;\n"
    "REFERENCE;\n"
    "#20 = <file://shared.stp#300>;\n"
    "@5 = <urn:x>;\n"
    "ENDSEC;\n"
    "DATA(1);\n"
    "#10=PRODUCT('P','desc','',(#11));\n"
    "#11=PRODUCT_CONTEXT('',#12,'mechanical');\n"
    "#12=APPLICATION_CONTEXT('core');\n"
    "ENDSEC;\n"
    "DATA;\n"
    "#30=THING('second section');\n"
    "ENDSEC;\n"
    "END-ISO-10303-21;\n"
    "SIGNATURE\nQUJDRA==\nENDSEC;\n"
)


def test_edition3_sections() -> None:
    ex = step21.loads(EDITION3, raw=True)
    # anchors
    assert len(ex.anchors) == 3
    a0 = ex.anchors[0]
    assert a0.name == "part1"
    assert a0.item == EntityRef(10)
    assert a0.tags["role"] == "master"
    assert ex.anchors[1].item == 3.14159
    assert ex.anchors[2].item == Resource("http://example.com/res#1")
    # references
    assert len(ex.references) == 2
    assert ex.references[0].name == "#20"
    assert ex.references[0].resource == "file://shared.stp#300"
    assert ex.references[1].is_value is True
    # two data sections, first parameterised
    assert len(ex.data_sections) == 2
    assert ex.data_sections[0].parameters == [1]
    # signature after the end marker
    assert len(ex.signatures) == 1
    assert ex.signatures[0].content == "QUJDRA=="


def test_edition3_model_merges_sections() -> None:
    m = step21.loads(EDITION3)
    assert 10 in m and 30 in m
    assert m.one("PRODUCT").id == 10
    assert m[10].deref(m[10][3]) == [m[11]]


# --------------------------------------------------------------------------
# Header access
# --------------------------------------------------------------------------
def test_header() -> None:
    m = step21.loads(EDITION3)
    assert m.schemas == ["AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF"]
    file_name = m.header.file_name
    assert file_name is not None
    assert file_name.parameters[0] == "e3"


# --------------------------------------------------------------------------
# Real NIST AP242 corpus (all editions)
# --------------------------------------------------------------------------
def test_real_corpus() -> None:
    files = _corpus()
    assert files, "no corpus files found"
    for f in files:
        m = step21.load(f)
        assert len(m) > 0
        assert m.schemas
        # every CARTESIAN_POINT should have 3 coords resolvable
        for pt in m.by_type("CARTESIAN_POINT"):
            coords = pt[-1]
            assert isinstance(coords, list) and len(coords) in (2, 3)


# --------------------------------------------------------------------------
# Error reporting
# --------------------------------------------------------------------------
def test_syntax_error_has_location() -> None:
    with pytest.raises(step21.StepSyntaxError) as info:
        step21.loads("ISO-10303-21;HEADER;FILE_DESCRIPTION((),'2;1')")  # no ;
    assert info.value.line is not None


# --------------------------------------------------------------------------
# Serializer / round trip
# --------------------------------------------------------------------------
def test_format_real() -> None:
    assert format_real(2.5) == "2.5"
    assert format_real(1.0) == "1.0"
    assert "." in format_real(1e-7) and "E" in format_real(1e-7)
    assert float(format_real(0.04)) == 0.04


def test_binary_roundtrip() -> None:
    for lit in ['"0A"', '"1F0"', '"3F"', '"08F2A0"', '"0"']:
        b = one_instance(lit)[0]
        assert isinstance(b, Binary)
        # re-parse the serialised binary and confirm identical value/nbits
        b2 = one_instance(format_binary(b))[0]
        assert (b.value, b.nbits) == (b2.value, b2.nbits)


def _semantic_key(model: StepModel) -> dict[int, list[tuple[str, str]]]:
    """A comparable snapshot of a model independent of text formatting."""
    return {
        inst.id: [(r.keyword, repr(r.parameters)) for r in inst.records]
        for inst in model
    }


def test_roundtrip_corpus() -> None:
    # A representative subset (one of each edition) keeps the test quick.
    wanted = ("ctc_01_asme1_ap242-e1", "ctc_02_asme1_ap242-e2", "stc_06_asme1_ap242-e3")
    pick = [f for f in _corpus() if any(t in f for t in wanted)]
    assert len(pick) == len(wanted)
    for f in pick:
        m1 = step21.load(f)
        m2 = step21.loads(dumps(m1))
        assert _semantic_key(m1) == _semantic_key(m2), f
        assert m1.schemas == m2.schemas


def test_roundtrip_edition3_sections() -> None:
    ex1 = step21.loads(EDITION3, raw=True)
    ex2 = step21.loads(dumps(ex1), raw=True)
    assert [a.name for a in ex1.anchors] == [a.name for a in ex2.anchors]
    assert ex2.anchors[0].tags["role"] == "master"
    assert ex2.anchors[2].item == Resource("http://example.com/res#1")
    assert ex1.references[0].resource == ex2.references[0].resource
    assert len(ex2.data_sections) == 2
    assert ex2.data_sections[0].parameters == [1]
    assert ex2.signatures[0].content == "QUJDRA=="


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def test_integrity_dangling_reference() -> None:
    result = validate(model_of("#1=VERTEX_POINT('v',#99);"))
    assert not result.is_valid
    assert any(i.code == "dangling-ref" and i.instance_id == 1 for i in result)


def test_integrity_clean_corpus_file() -> None:
    result = validate(step21.load(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp"))
    assert result.is_valid, [str(i) for i in result.errors[:5]]


SMALL_SCHEMA = """
SCHEMA demo;
TYPE length_measure = REAL; END_TYPE;
TYPE label = STRING; END_TYPE;
ENTITY point;
  name : label;
  coordinates : LIST [3:3] OF REAL;
END_ENTITY;
ENTITY named_thing ABSTRACT SUPERTYPE;
  name : label;
END_ENTITY;
ENTITY widget SUBTYPE OF (named_thing);
  size : length_measure;
  anchor : point;
  note : OPTIONAL label;
END_ENTITY;
END_SCHEMA;
"""


def test_schema_parsing() -> None:
    s = Schema.from_express(SMALL_SCHEMA)
    assert s.name.lower() == "demo"
    assert s.has_entity("POINT") and s.has_entity("WIDGET")
    # widget inherits name from named_thing, then its own three attributes
    flat = s.flat_attributes("WIDGET")
    assert flat is not None
    assert [a.name for a in flat] == ["name", "size", "anchor", "note"]
    widget = s.entity("WIDGET")
    assert widget is not None
    assert s.category(widget.attributes[1].type) == "entity"  # anchor
    assert widget.attributes[2].optional is True  # note


def test_schema_validation_ok() -> None:
    s = Schema.from_express(SMALL_SCHEMA)
    m = model_of("#1=POINT('p',(0.,0.,0.));#2=WIDGET('w',5.0,#1,$);", schema="DEMO")
    result = validate(m, s)
    assert result.is_valid, [str(i) for i in result]


def test_schema_validation_catches_errors() -> None:
    s = Schema.from_express(SMALL_SCHEMA)
    m = model_of(
        "#1=POINT('p',(0.,0.,0.));"
        "#2=WIDGET('w',5.0);"  # arity: 2 of 4
        "#3=WIDGET($,5.0,#1,$);"  # 'name' required but $
        "#4=GADGET('x');"  # unknown entity
        "#5=WIDGET('w',5.0,3.0,$);",  # anchor should be a reference
        schema="DEMO",
    )
    result = validate(m, s)
    codes = {(i.code, i.instance_id) for i in result}
    assert ("arity", 2) in codes
    assert ("required", 3) in codes
    assert ("unknown-entity", 4) in codes
    assert ("type", 5) in codes
    assert not result.is_valid


# --------------------------------------------------------------------------
# Schema reader: inheritance edge cases (regression tests for AIM validation)
# --------------------------------------------------------------------------
def _flat_names(s: Schema, keyword: str) -> list[str]:
    flat = s.flat_attributes(keyword)
    assert flat is not None
    return [a.name for a in flat]


def test_schema_diamond_inheritance_counts_once() -> None:
    # C inherits A twice (via A directly and via B); A's attribute appears once.
    s = Schema.from_express("""
    SCHEMA d;
    ENTITY a; x : REAL; END_ENTITY;
    ENTITY b SUBTYPE OF (a); y : REAL; END_ENTITY;
    ENTITY c SUBTYPE OF (a, b); z : REAL; END_ENTITY;
    END_SCHEMA;
    """)
    assert _flat_names(s, "C") == ["x", "y", "z"]


def test_schema_redeclaration_not_a_new_attribute() -> None:
    # 'SELF\base.x : newtype;' retypes an inherited attribute, no new slot.
    s = Schema.from_express("""
    SCHEMA d;
    ENTITY base; x : REAL; END_ENTITY;
    ENTITY sub SUBTYPE OF (base);
      SELF\\base.x : INTEGER;
      y : REAL;
    END_ENTITY;
    END_SCHEMA;
    """)
    assert _flat_names(s, "SUB") == ["x", "y"]


def test_schema_attribute_named_self_is_kept() -> None:
    # An attribute literally named 'self_intersect' must be counted.
    s = Schema.from_express("""
    SCHEMA d;
    ENTITY curve_thing;
      degree : INTEGER;
      self_intersect : LOGICAL;
    END_ENTITY;
    END_SCHEMA;
    """)
    assert _flat_names(s, "CURVE_THING") == ["degree", "self_intersect"]


def test_schema_skips_derive_block() -> None:
    s = Schema.from_express("""
    SCHEMA d;
    ENTITY e;
      a : REAL;
      b : REAL;
    DERIVE
      c : REAL := a + b;
    WHERE
      wr1 : a > 0;
    END_ENTITY;
    END_SCHEMA;
    """)
    assert _flat_names(s, "E") == ["a", "b"]


def test_express_html_extraction() -> None:
    # The STEP Tools HTML form, tags and all, must yield clean EXPRESS.
    html = (
        "<H1>ENTITY x</H1><PRE>(* <b>SCHEMA</b> s; *)</PRE>"
        "<PRE>\n<B>ENTITY</B> <A name='s.x'>x</A>\n"
        "   <B>SUBTYPE</B> <B>OF</B> <B>(</B><A href='t_p.html'>p</A><B>)</B><B>;</B>\n"
        "      <A name='s.x.v'>v</A> <B>:</B> <B>LIST</B> <B>[</B>1<B>:</B>3<B>]</B> "
        "<B>OF</B> <A href='t_r.html'>r</A><B>;</B>\n<B>END_ENTITY</B><B>;</B>\n</PRE>"
    )
    s = Schema.from_express(extract_express_from_html(html))
    ent = s.entity("X")
    assert ent is not None
    assert ent.supertypes == ["P"]
    assert [a.name for a in ent.attributes] == ["v"]


# --------------------------------------------------------------------------
# Aggregate cardinality + uniqueness + redeclared bounds
# --------------------------------------------------------------------------
CARD_SCHEMA = """
SCHEMA d;
ENTITY p; c : LIST [3:3] OF REAL; END_ENTITY;
ENTITY styles_holder; styles : SET [1:?] OF thing; END_ENTITY;
ENTITY grid; rows : LIST [1:?] OF LIST [2:2] OF REAL; END_ENTITY;
ENTITY fixed; slots : ARRAY [1:3] OF REAL; END_ENTITY;
ENTITY base_set; items : SET [0:?] OF thing; END_ENTITY;
ENTITY tight_set SUBTYPE OF (base_set);
  SELF\\base_set.items : SET [1:?] OF thing;
END_ENTITY;
ENTITY thing; name : STRING; END_ENTITY;
END_SCHEMA;
"""


def _codes(data: str, schema_text: str) -> list[str]:
    r = validate(model_of(data, schema="D"), Schema.from_express(schema_text))
    return [i.code for i in r]


def test_cardinality_list_too_short() -> None:
    assert "cardinality" in _codes("#1=P((1.,2.));", CARD_SCHEMA)


def test_cardinality_list_ok() -> None:
    assert "cardinality" not in _codes("#1=P((1.,2.,3.));", CARD_SCHEMA)


def test_cardinality_set_min_one() -> None:
    assert "cardinality" in _codes("#1=STYLES_HOLDER(());", CARD_SCHEMA)


def test_cardinality_array_fixed_size() -> None:
    assert "cardinality" in _codes("#1=FIXED((1.,2.));", CARD_SCHEMA)  # [1:3] w/ 2


def test_cardinality_nested_aggregate() -> None:
    # inner LIST[2:2] has 1 element
    assert "cardinality" in _codes("#1=GRID(((1.,2.),(3.)));", CARD_SCHEMA)


def test_uniqueness_set_duplicate_ref() -> None:
    codes = _codes("#9=THING('a');#1=STYLES_HOLDER((#9,#9));", CARD_SCHEMA)
    assert "uniqueness" in codes


def test_uniqueness_set_distinct_ok() -> None:
    codes = _codes(
        "#8=THING('a');#9=THING('b');#1=STYLES_HOLDER((#8,#9));", CARD_SCHEMA
    )
    assert "uniqueness" not in codes


def test_redeclaration_tightens_bounds() -> None:
    # base allows SET [0:?]; subtype redeclares to [1:?].  Empty must now fail.
    assert "cardinality" not in _codes("#1=BASE_SET(());", CARD_SCHEMA)
    assert "cardinality" in _codes("#1=TIGHT_SET(());", CARD_SCHEMA)


def test_typeref_aggregate_parsing() -> None:
    t = TypeRef("SET [1:?] OF UNIQUE thing")
    agg = t.aggregate
    assert agg is not None
    assert agg.kind == "SET" and agg.lo == 1 and agg.hi is None
    assert t.name == "THING"
    nested = TypeRef("LIST [0:3] OF LIST [2:2] OF REAL")
    outer = nested.aggregate
    assert outer is not None and outer.hi == 3
    element = nested.element
    assert element is not None
    inner = element.aggregate
    assert inner is not None and inner.kind == "LIST"
    assert nested.name == "REAL"


# --------------------------------------------------------------------------
# Pragmatic WHERE-rule subset (USEDIN cardinality, TYPEOF discrimination)
# --------------------------------------------------------------------------
WHERE_SCHEMA = """
SCHEMA d;
ENTITY base; END_ENTITY;
ENTITY uniform_thing SUBTYPE OF (base); END_ENTITY;
ENTITY thing SUBTYPE OF (base);
  partner : OPTIONAL ref_holder;
WHERE
  wr1 : ('D.UNIFORM_THING' IN TYPEOF(SELF)) OR ('D.SPECIAL_THING' IN TYPEOF(SELF));
  wr2 : SIZEOF(USEDIN(SELF, 'D.REF_HOLDER.TARGET')) <= 1;
END_ENTITY;
ENTITY special_thing SUBTYPE OF (thing); END_ENTITY;
ENTITY ref_holder;
  target : thing;
END_ENTITY;
END_SCHEMA;
"""


def _where_issues(data: str, schema_text: str = WHERE_SCHEMA) -> list[int | None]:
    r = validate(
        model_of(data, schema="D"), Schema.from_express(schema_text), check_where=True
    )
    return [i.instance_id for i in r if i.code == "where"]


def test_where_typeof_satisfied() -> None:
    # a SPECIAL_THING satisfies thing.wr1 (it is a special_thing)
    assert _where_issues("#1=SPECIAL_THING($);") == []


def test_where_typeof_violated() -> None:
    # a plain THING is neither uniform_thing nor special_thing -> wr1 FALSE
    assert 1 in _where_issues("#1=THING($);")


def test_where_usedin_cardinality() -> None:
    # #9 is referenced by two ref_holders -> USEDIN(...) <= 1 is violated on #9.
    src = "#9=SPECIAL_THING($);#1=REF_HOLDER(#9);#2=REF_HOLDER(#9);"
    assert 9 in _where_issues(src)
    # with a single reference the same rule passes
    assert _where_issues("#9=SPECIAL_THING($);#1=REF_HOLDER(#9);") == []


def test_where_unsupported_is_skipped_not_flagged() -> None:
    # A rule our matcher cannot parse must be skipped, never reported violated.
    s = Schema.from_express("""
    SCHEMA d;
    ENTITY e; a : INTEGER;
    WHERE wr1 : a > 0 AND odd(a);
    END_ENTITY;
    END_SCHEMA;
    """)
    r = validate(model_of("#1=E(-5);", schema="D"), s, check_where=True)
    assert not any(i.code == "where" for i in r)
    assert r.where_stats is not None
    assert r.where_stats.rules_skipped == 1
    assert r.where_stats.rules_supported == 0


def test_where_coverage_stats() -> None:
    s = Schema.from_express(WHERE_SCHEMA)
    m = model_of("#9=SPECIAL_THING($);#1=REF_HOLDER(#9);", schema="D")
    st = validate(m, s, check_where=True).where_stats
    assert st is not None
    assert st.rules_total >= 2 and st.rules_supported >= 2
    assert st.coverage == 1.0


def test_inverse_index() -> None:
    s = Schema.from_express(WHERE_SCHEMA)
    m = model_of("#9=SPECIAL_THING($);#1=REF_HOLDER(#9);#2=REF_HOLDER(#9);")
    idx = build_inverse_index(m, s)
    assert idx[9]["REF_HOLDER.TARGET"] == 2
