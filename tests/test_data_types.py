"""ISO 10303-11 clause 8 (data types) across every layer.

Each rule of clause 8 is checked where it can be broken: in a schema
(`check_semantics`), at run time (`Interpreter`: a value assigned, passed or
returned must lie in its declared type's domain) and in instance data
(`validate`). Rules come in pairs, a violation and the nearest legal text, so
that a check which fires too eagerly fails as surely as one that never fires.
Hypothesis drives bounds, widths and sizes against a small oracle written
from the clause's wording.
"""

from __future__ import annotations

import itertools
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import UNKNOWN, Agg, Bits, EvalError, Interpreter, Typed

from support import EXAMPLE_3, model_of

# -- schema (static) -------------------------------------------------------------


def _findings(body: str) -> list[tuple[str, str]]:
    """(code, message) of every issue a one-schema file has, all passes."""
    f = parse_express(f"SCHEMA s;\n{body}\nEND_SCHEMA;")
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _attr(type_text: str) -> str:
    return f"ENTITY e; a : {type_text}; END_ENTITY;"


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # 8.1.2 a: the precision is a positive integer
        (_attr("REAL(0)"), "value", "REAL(0): the precision must be positive"),
        (_attr("REAL(-2)"), "value", "the precision must be positive"),
        (_attr("REAL(1.5)"), "value", "REAL(1.5): the precision must be a positive"),
        (_attr("REAL('x')"), "value", "the precision must be a positive integer"),
        (_attr("REAL(?)"), "value", "REAL(?): the precision must be a positive"),
        (
            "CONSTANT p : INTEGER := 2 - 2; END_CONSTANT;" + _attr("REAL(p)"),
            "value",
            "REAL(0): the precision must be positive",
        ),
        # 8.1.6, 8.1.7: widths, FIXED or not
        (_attr("STRING(0)"), "value", "STRING(0): the width must be positive"),
        (_attr("STRING(-1) FIXED"), "value", "the width must be positive"),
        (_attr("STRING(2.5)"), "value", "STRING(2.5): the width must be a positive"),
        (_attr("STRING(?)"), "value", "STRING(?): the width must be a positive"),
        (_attr("BINARY(0) FIXED"), "value", "BINARY(0): the width must be positive"),
        (_attr("BINARY('8')"), "value", "BINARY('8'): the width must be a positive"),
        # widths and bounds deep inside a type, and in algorithms
        (_attr("LIST OF SET OF STRING(0)"), "value", "STRING(0)"),
        (_attr("LIST OF ARRAY [5:2] OF REAL"), "value", "ARRAY [5:2]: the lower"),
        (
            "FUNCTION f : INTEGER; LOCAL v : LIST [3:1] OF INTEGER; END_LOCAL;"
            " RETURN (1); END_FUNCTION;",
            "value",
            "LIST [3:1]: the lower bound exceeds the upper bound",
        ),
        (
            "TYPE t = SET [4:2] OF INTEGER; END_TYPE;",
            "value",
            "SET [4:2]: the lower bound exceeds the upper bound",
        ),
        # 8.2.1: ARRAY bounds are integers, never ?, low <= high (negative is fine)
        (_attr("ARRAY [5:1] OF INTEGER"), "value", "the lower bound exceeds"),
        (_attr("ARRAY [1:?] OF INTEGER"), "value", "upper bound shall not be indet"),
        (_attr("ARRAY [?:3] OF INTEGER"), "value", "lower bound shall not be indet"),
        (_attr("ARRAY [1.5:3] OF INTEGER"), "value", "lower bound is 1.5, not an"),
        (_attr("ARRAY [1:'3'] OF INTEGER"), "value", "upper bound is '3', not an"),
        # 8.2.2-8.2.4: bound_1 >= 0, not ?; bound_2 >= bound_1 or ?
        (_attr("LIST [-1:3] OF INTEGER"), "value", "LIST [-1:...]: the lower bound"),
        (_attr("LIST [3:1] OF INTEGER"), "value", "LIST [3:1]: the lower bound ex"),
        (_attr("LIST [?:3] OF INTEGER"), "value", "LIST bounds: the lower bound sh"),
        (_attr("BAG [2:1] OF INTEGER"), "value", "BAG [2:1]: the lower bound exc"),
        (_attr("BAG [?:?] OF INTEGER"), "value", "BAG bounds: the lower bound sha"),
        (_attr("SET [-1:?] OF INTEGER"), "value", "SET [-1:...]: the lower bound is"),
        (_attr("SET [1.0:3] OF INTEGER"), "value", "lower bound is 1.0, not an int"),
        (_attr("SET ['a':3] OF INTEGER"), "value", "lower bound is 'a', not an int"),
        # 8.4.1 f/g: only an EXTENSIBLE enumeration may list nothing (or add nothing)
        ("TYPE c = ENUMERATION; END_TYPE;", "illegal", "has to add items (8.4.1 f"),
        (
            "TYPE c = EXTENSIBLE ENUMERATION OF (r); END_TYPE;"
            " TYPE d = ENUMERATION BASED_ON c; END_TYPE;",
            "illegal",
            "enumeration d is not EXTENSIBLE, so it has to add items to its base",
        ),
        # 8.4.1 b/c: the base is an EXTENSIBLE enumeration; no item twice
        (
            "TYPE c = ENUMERATION OF (r); END_TYPE;"
            " TYPE d = ENUMERATION BASED_ON c WITH (g); END_TYPE;",
            "illegal",
            "d is BASED_ON c, which is not EXTENSIBLE",
        ),
        (
            "TYPE c = EXTENSIBLE ENUMERATION OF (r); END_TYPE;"
            " TYPE d = ENUMERATION BASED_ON c WITH (r); END_TYPE;",
            "illegal",
            "r is already an item of c",
        ),
        (
            "TYPE c = ENUMERATION OF (r, g, r); END_TYPE;",
            "illegal",
            "enumeration item R is listed twice",
        ),
        # 8.4.1 j: no domain rule on an enumeration
        (
            "TYPE c = ENUMERATION OF (r, g); WHERE wr1 : SELF <> c.r; END_TYPE;",
            "illegal",
            "enumeration c has a WHERE rule (8.4.1 j)",
        ),
        # 8.4.1 h: a qualified item names an item of that enumeration's family
        (
            "TYPE a = ENUMERATION OF (left, right); END_TYPE;"
            " TYPE b = ENUMERATION OF (up, down); END_TYPE;"
            " ENTITY e; x : a; WHERE wr1 : x <> b.left; END_ENTITY;",
            "type",
            "left is not an item of enumeration b (8.4.1 h)",
        ),
        (
            "TYPE r = REAL; END_TYPE; ENTITY e; x : REAL; WHERE wr1 : x > r.left;"
            " END_ENTITY;",
            "type",
            "r.left: r is not an enumeration type (8.4.1 h)",
        ),
        # 8.4.1 h: an item two unrelated enumerations declare has to be qualified
        (
            "TYPE a = ENUMERATION OF (left, right); END_TYPE;"
            " TYPE b = ENUMERATION OF (left, up); END_TYPE;"
            " ENTITY e; x : a; WHERE wr1 : x <> left; END_ENTITY;",
            "type",
            "left is an item of the unrelated enumerations a, b: qualify it",
        ),
        # 8.4.2 e/f: the same for SELECT
        (
            "ENTITY p; END_ENTITY; TYPE s = SELECT; END_TYPE;",
            "illegal",
            "SELECT s is not EXTENSIBLE, so it has to add items (8.4.2 e, f)",
        ),
        (
            "ENTITY p; END_ENTITY; TYPE s = EXTENSIBLE SELECT (p); END_TYPE;"
            " TYPE t = SELECT BASED_ON s; END_TYPE;",
            "illegal",
            "SELECT t is not EXTENSIBLE, so it has to add items to its base",
        ),
        (
            "ENTITY p; END_ENTITY; TYPE s = SELECT (p); END_TYPE;"
            " TYPE t = SELECT BASED_ON s WITH (p); END_TYPE;",
            "illegal",
            "t is BASED_ON s, which is not EXTENSIBLE",
        ),
        (
            "TYPE c = EXTENSIBLE ENUMERATION OF (r); END_TYPE;"
            " TYPE t = SELECT BASED_ON c; END_TYPE;",
            "illegal",
            "t is BASED_ON c, which is not a SELECT",
        ),
        # 8.4.2: GENERIC_ENTITY selects hold entities; their extensions say so
        (
            "TYPE r = REAL; END_TYPE; TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT (r);"
            " END_TYPE;",
            "illegal",
            "r is not an entity type, but s is a GENERIC_ENTITY SELECT",
        ),
        (
            "ENTITY p; END_ENTITY; TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT;"
            " END_TYPE; TYPE t = EXTENSIBLE SELECT BASED_ON s WITH (p); END_TYPE;",
            "illegal",
            "t extends the GENERIC_ENTITY SELECT s, so it has to be GENERIC_ENTITY",
        ),
        # 8.6.3 (Table 7 note 1): an entity is not an underlying type
        (
            "ENTITY p; END_ENTITY; TYPE t = p; END_TYPE;",
            "illegal",
            "only a defined type, not an entity, can be an underlying type",
        ),
        # 8.6.1 a: no constant of an abstract entity data type (rule 164)
        (
            "CONSTANT c : p := ?; END_CONSTANT; ENTITY p ABSTRACT; END_ENTITY;",
            "illegal",
            "constant c is of the ABSTRACT entity type p (8.6.1 a)",
        ),
    ],
)
def test_illegal_types(body: str, code: str, fragment: str) -> None:
    found = [(c, m) for c, m in _findings(body) if c != "grammar"]
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][1], found


def test_based_on_cycle() -> None:
    """8.4.1 a: a type is not (transitively) BASED_ON itself; each member says so."""
    body = (
        "TYPE c = EXTENSIBLE ENUMERATION BASED_ON d; END_TYPE;"
        " TYPE d = EXTENSIBLE ENUMERATION BASED_ON c; END_TYPE;"
    )
    assert _findings(body) == [
        ("illegal", "c is BASED_ON itself"),
        ("illegal", "d is BASED_ON itself"),
    ]


@pytest.mark.parametrize(
    "body",
    [
        _attr("REAL(6)"),
        _attr("REAL"),
        _attr("STRING(1) FIXED"),
        _attr("BINARY(8) FIXED"),
        "CONSTANT w : INTEGER := 4; END_CONSTANT;" + _attr("STRING(w)"),
        _attr("ARRAY [-3:-1] OF INTEGER"),
        _attr("ARRAY [0:0] OF OPTIONAL UNIQUE INTEGER"),
        _attr("LIST [0:?] OF UNIQUE INTEGER"),
        _attr("LIST OF LIST [2:2] OF REAL"),
        _attr("BAG [0:0] OF INTEGER"),
        _attr("SET [3:3] OF INTEGER"),
        # bounds may name the parameters of the algorithm
        "FUNCTION f (n : INTEGER) : INTEGER; LOCAL v : ARRAY [1:n] OF INTEGER;"
        " END_LOCAL; RETURN (n); END_FUNCTION;",
        # an empty EXTENSIBLE type, and an EXTENSIBLE extension adding nothing
        "TYPE c = EXTENSIBLE ENUMERATION; END_TYPE;"
        " TYPE d = EXTENSIBLE ENUMERATION BASED_ON c; END_TYPE;",
        "ENTITY p; END_ENTITY; TYPE s = EXTENSIBLE SELECT; END_TYPE;"
        " TYPE t = EXTENSIBLE SELECT BASED_ON s; END_TYPE;",
        # 8.4.1 i: one family, one value: `red` needs no qualification
        "TYPE colour = EXTENSIBLE ENUMERATION; END_TYPE;"
        " TYPE stop_light = ENUMERATION BASED_ON colour WITH (red, green); END_TYPE;"
        " TYPE flag = ENUMERATION BASED_ON colour WITH (red, white); END_TYPE;"
        " ENTITY e; x : colour; WHERE wr1 : x <> red; END_ENTITY;",
        # the domain of an extensible enumeration includes its extensions' items
        "TYPE colour = EXTENSIBLE ENUMERATION; END_TYPE;"
        " TYPE stop_light = ENUMERATION BASED_ON colour WITH (red, green); END_TYPE;"
        " ENTITY e; x : colour; WHERE wr1 : x <> colour.red; END_ENTITY;",
        # and an extension's domain includes its base's items
        "TYPE colour = EXTENSIBLE ENUMERATION OF (black); END_TYPE;"
        " TYPE stop_light = ENUMERATION BASED_ON colour WITH (red); END_TYPE;"
        " ENTITY e; x : stop_light; WHERE wr1 : x <> stop_light.black; END_ENTITY;",
        # unrelated items, qualified: legal
        "TYPE a = ENUMERATION OF (left, right); END_TYPE;"
        " TYPE b = ENUMERATION OF (left, up); END_TYPE;"
        " ENTITY e; x : a; WHERE wr1 : x <> a.left; END_ENTITY;",
        # GENERIC_ENTITY select and its GENERIC_ENTITY extension; a select of
        # entity selects; a select of a defined type (not an entity)
        "ENTITY p; END_ENTITY; TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT;"
        " END_TYPE; TYPE t = EXTENSIBLE GENERIC_ENTITY SELECT BASED_ON s WITH (p);"
        " END_TYPE;",
        "ENTITY p; END_ENTITY; TYPE i = SELECT (p); END_TYPE;"
        " TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT (i); END_TYPE;",
        # rule 302 allows GENERIC_ENTITY only after EXTENSIBLE, so a final
        # extension cannot say it (SMRL's modules do this 1614 times)
        "ENTITY p; END_ENTITY; TYPE s = EXTENSIBLE GENERIC_ENTITY SELECT;"
        " END_TYPE; TYPE t = SELECT BASED_ON s WITH (p); END_TYPE;",
        "TYPE r = REAL; END_TYPE; TYPE s = SELECT (r); END_TYPE;",
        # a constant of an ABSTRACT SUPERTYPE (not rule 164's abstract entity)
        "CONSTANT c : p := ?; END_CONSTANT; ENTITY p ABSTRACT SUPERTYPE; END_ENTITY;",
        # a domain rule on a defined type of a simple type
        "TYPE positive = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;",
    ],
)
def test_legal_types(body: str) -> None:
    assert _findings(body) == []


def test_constant_values_fit_their_types() -> None:
    """A constant's value lies in its type's domain (width, size, rules)."""
    body = (
        "CONSTANT"
        " s : STRING(3) := 'abcd';"
        " f : STRING(3) FIXED := 'ab';"
        " l : LIST [2:3] OF INTEGER := [1];"
        " p : positive := -1;"
        " ok : STRING(3) FIXED := 'abc';"
        " END_CONSTANT;"
        " TYPE positive = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
    )
    found = sorted(m for c, m in _findings(body) if c == "value")
    assert found == [
        "constant f has 2 characters; STRING(3) allows exactly 3",
        "constant l has 1 element(s), outside LIST [2:3]",
        "constant p = -1 violates the domain rule positive.wr1",
        "constant s has 4 characters; STRING(3) allows at most 3",
    ]


_BOUND = st.one_of(st.integers(-3, 5), st.just("?"))


@settings(max_examples=150, deadline=None)
@given(st.sampled_from(["ARRAY", "LIST", "BAG", "SET"]), _BOUND, _BOUND)
def test_aggregate_bounds(kind: str, lo: int | str, hi: int | str) -> None:
    """Every bound pair against 8.2.1-8.2.4, read literally."""
    expected = set()
    if lo == "?":
        expected.add("lower bound shall not be indeterminate")
    if hi == "?" and kind == "ARRAY":
        expected.add("upper bound shall not be indeterminate")
    if isinstance(lo, int) and isinstance(hi, int) and lo > hi:
        expected.add("the lower bound exceeds the upper bound")
    if isinstance(lo, int) and lo < 0 and kind != "ARRAY":
        expected.add("the lower bound is negative")
    found = _findings(_attr(f"{kind} [{lo}:{hi}] OF INTEGER"))
    assert all(code == "value" for code, _ in found), found
    assert {f for f in expected for _, m in found if f in m} == expected, found
    assert len(found) == len(expected), found


@settings(max_examples=100, deadline=None)
@given(
    st.sampled_from(["REAL", "STRING", "BINARY"]),
    st.one_of(st.integers(-3, 9), st.just("?"), st.just("2.5"), st.just("'x'")),
    st.booleans(),
)
def test_widths(name: str, width: int | str, fixed: bool) -> None:
    """Precision and width: a positive integer (8.1.2 a, 8.1.6, 8.1.7)."""
    suffix = " FIXED" if fixed and name != "REAL" else ""
    found = _findings(_attr(f"{name}({width}){suffix}"))
    if isinstance(width, int) and width > 0:
        assert found == []
    else:
        assert len(found) == 1 and found[0][0] == "value", found
        assert f"{name}({width})" in found[0][1], found


# -- run time (interpreter) -------------------------------------------------------

INTERP = """
SCHEMA d;
TYPE car = ENUMERATION OF (left, right, backward, forward); END_TYPE;
TYPE plane = ENUMERATION OF (left, right, up); END_TYPE;
TYPE colour = EXTENSIBLE ENUMERATION; END_TYPE;
TYPE stop_light = ENUMERATION BASED_ON colour WITH (red, yellow, green); END_TYPE;
TYPE flag = ENUMERATION BASED_ON colour WITH (red, white); END_TYPE;
TYPE word = STRING(3); END_TYPE;
TYPE code = STRING(3) FIXED; END_TYPE;
TYPE nibble = BINARY(4) FIXED; END_TYPE;
TYPE pair = LIST [2:2] OF INTEGER; END_TYPE;
ENTITY pt; x : REAL; END_ENTITY;
FUNCTION to_bool (v : LOGICAL) : BOOLEAN;
  LOCAL b : BOOLEAN; END_LOCAL; b := v; RETURN (b); END_FUNCTION;
FUNCTION to_int (v : REAL) : INTEGER;
  LOCAL i : INTEGER; END_LOCAL; i := v; RETURN (i); END_FUNCTION;
FUNCTION ret_int (v : REAL) : INTEGER; RETURN (v); END_FUNCTION;
FUNCTION to_real (v : INTEGER) : REAL;
  LOCAL r : REAL; END_LOCAL; r := v; RETURN (r); END_FUNCTION;
FUNCTION to_word (v : STRING) : word; RETURN (v); END_FUNCTION;
FUNCTION to_s3 (v : STRING) : STRING;
  LOCAL w : STRING(3); END_LOCAL; w := v; RETURN (w); END_FUNCTION;
FUNCTION to_code (v : STRING) : STRING;
  LOCAL w : STRING(3) FIXED; END_LOCAL; w := v; RETURN (w); END_FUNCTION;
FUNCTION to_nibble (v : BINARY) : BINARY;
  LOCAL w : nibble; END_LOCAL; w := v; RETURN (w); END_FUNCTION;
FUNCTION word_len (v : word) : INTEGER; RETURN (LENGTH(v)); END_FUNCTION;
FUNCTION arr : ARRAY [5:7] OF INTEGER;
  LOCAL a : ARRAY [5:7] OF INTEGER; END_LOCAL;
  a[5] := 1; a[6] := 2; a[7] := 3; RETURN (a); END_FUNCTION;
FUNCTION arr_init : ARRAY [5:7] OF INTEGER;
  LOCAL a : ARRAY [5:7] OF INTEGER := [1, 2]; END_LOCAL; RETURN (a); END_FUNCTION;
FUNCTION arr_big : ARRAY [5:7] OF INTEGER;
  LOCAL a : ARRAY [5:7] OF INTEGER := [1, 2, 3, 4]; END_LOCAL; RETURN (a);
END_FUNCTION;
FUNCTION to_set (v : AGGREGATE OF GENERIC:g) : SET OF GENERIC:g;
  LOCAL s : SET OF GENERIC:g; END_LOCAL; s := v; RETURN (s); END_FUNCTION;
FUNCTION to_bag (v : AGGREGATE OF INTEGER) : BAG OF INTEGER;
  LOCAL s : BAG OF INTEGER; END_LOCAL; s := v; RETURN (s); END_FUNCTION;
FUNCTION to_ulist (v : LIST OF INTEGER) : LIST OF UNIQUE INTEGER;
  LOCAL s : LIST OF UNIQUE INTEGER; END_LOCAL; s := v; RETURN (s); END_FUNCTION;
FUNCTION to_uarr (v : AGGREGATE OF INTEGER) : ARRAY [1:3] OF OPTIONAL UNIQUE INTEGER;
  RETURN (v); END_FUNCTION;
FUNCTION to_list2 (v : LIST OF INTEGER) : LIST [1:2] OF INTEGER; RETURN (v);
END_FUNCTION;
FUNCTION to_set2 (v : AGGREGATE OF INTEGER) : SET [2:3] OF INTEGER; RETURN (v);
END_FUNCTION;
FUNCTION to_pair (v : LIST OF INTEGER) : pair; RETURN (v); END_FUNCTION;
FUNCTION to_words (v : LIST OF STRING) : LIST OF word; RETURN (v); END_FUNCTION;
FUNCTION to_bools (v : LIST OF LOGICAL) : LIST OF BOOLEAN; RETURN (v); END_FUNCTION;
FUNCTION building : INTEGER;
  LOCAL s : SET [1:?] OF INTEGER := []; END_LOCAL;
  s := s + 4; s := []; s := s + 5; RETURN (SIZEOF(s)); END_FUNCTION;
FUNCTION built_empty : SET [1:?] OF INTEGER;
  LOCAL s : SET [1:?] OF INTEGER := []; END_LOCAL; RETURN (s); END_FUNCTION;
FUNCTION overfull : INTEGER;
  LOCAL s : LIST [0:1] OF INTEGER := []; END_LOCAL;
  s := s + 1; s := s + 2; RETURN (SIZEOF(s)); END_FUNCTION;
FUNCTION two_pts : LIST OF pt; RETURN ([pt(1.0), pt(1.0)]); END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(INTERP)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of("#1=PT(1.);", schema="D"), schema)


def _run(it: Interpreter, expr: str) -> object:
    v = it.evaluate(expr)
    while isinstance(v, Typed):  # a value of a defined type (15.25 a)
        v = v.value
    return v.items if isinstance(v, Agg) else v


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # 8.1.3, 8.1.5: integral values convert, REAL holds an INTEGER
        ("to_int(2.0)", 2),
        ("ret_int(-3.0)", -3),
        ("to_real(2)", 2),
        ("to_bool(TRUE)", True),
        ("to_bool(FALSE)", False),
        # 8.1.6/8.1.7: up to the width; FIXED exactly
        ("to_word('abc')", "abc"),
        ("to_word('')", ""),
        ("to_s3('ab')", "ab"),
        ("to_code('abc')", "abc"),
        ("to_nibble(%1010)", Bits("1010")),
        ("word_len('ab')", 2),
        # 8.2.1: ARRAY indexed from its lower bound, padded with ?
        ("arr()", [1, 2, 3]),
        ("LOINDEX(arr())", 5),
        ("HIINDEX(arr())", 7),
        ("LOBOUND(arr())", 5),
        ("HIBOUND(arr())", 7),
        ("SIZEOF(arr())", 3),
        ("arr()[5]", 1),
        ("arr()[4]", None),
        ("arr_init()", [1, 2, None]),
        ("to_uarr([1, 2])", [1, 2, None]),
        ("to_uarr([1, ?, ?])", [1, None, None]),
        # 8.2.2-8.2.4: bounds kept for LOBOUND/HIBOUND; SET drops duplicates,
        # BAG keeps them
        ("HIBOUND(to_list2([1]))", 2),
        ("LOBOUND(to_list2([1]))", 1),
        ("LOBOUND(to_set2([1, 2]))", 2),
        ("HIBOUND(to_set2([1, 2]))", 3),
        ("to_set([1, 1, 2])", [1, 2]),
        ("to_set([1, 1.0])", [1]),
        ("to_bag([1, 1, 2])", [1, 1, 2]),
        ("to_ulist([1, 2])", [1, 2]),
        ("to_pair([3, 4])", [3, 4]),
        ("to_words(['a', 'abc'])", ["a", "abc"]),
        ("to_bools([TRUE, FALSE])", [True, False]),
        # a local is filled in from below its lower bound
        ("building()", 1),
        # 8.4.1 h/i: same name, unrelated types: different values; one family: same
        ("car.left = plane.left", False),
        ("car.left :=: plane.left", False),
        ("car.left <> plane.left", True),
        ("car.left = car.left", True),
        ("stop_light.red = flag.red", True),
        ("stop_light.red = flag.white", False),
        ("car.left < car.right", True),
        ("car.forward > car.backward", True),
        # 8.1.4: string comparison is case-sensitive; 8.1.7: binary order
        ("'abc' = 'ABC'", False),
        ("'abc' < 'abd'", True),
        ("%01 < %10", True),
        ("%1 = %01", False),
        # 8.1.1: numbers compare by value
        ("2 = 2.0", True),
        ("1 IN [1.0, 2]", True),
        # constructed entities are value-equal when their attributes are,
        # never instance-equal
        ("pt(1.0) = pt(1.0)", True),
        ("pt(1.0) :=: pt(1.0)", False),
        ("pt(1.0) = pt(2.0)", False),
        ("[pt(1.0)] = [pt(1.0)]", True),
        ("VALUE_UNIQUE(two_pts())", False),
        ("SIZEOF(to_set(two_pts()))", 2),
        ("VALUE_UNIQUE([1, 1])", False),
        ("VALUE_UNIQUE([1, ?])", UNKNOWN),
    ],
)
def test_values_in_their_domains(it: Interpreter, expr: str, expected: object) -> None:
    assert _run(it, expr) == expected


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("to_bool(UNKNOWN)", "UNKNOWN is not a BOOLEAN value (8.1.5)"),
        ("to_bools([TRUE, UNKNOWN])", "UNKNOWN is not a BOOLEAN value"),
        ("to_int(1.5)", "1.5 is not an INTEGER value (8.1.3)"),
        ("ret_int(0.25)", "0.25 is not an INTEGER value"),
        ("to_word('abcd')", "4 characters is not a STRING(3) value"),
        ("word_len('abcd')", "4 characters is not a STRING(3) value"),
        ("to_s3('abcd')", "4 characters is not a STRING(3) value"),
        ("to_code('ab')", "2 characters is not a STRING(3) FIXED value"),
        ("to_words(['abcd'])", "4 characters is not a STRING(3) value"),
        ("to_nibble(%101)", "3 bits is not a BINARY(4) FIXED value"),
        ("to_nibble(%10101)", "5 bits is not a BINARY(4) FIXED value"),
        ("arr_big()", "4 elements do not fit ARRAY [5:7]"),
        ("to_uarr([1, 2, 3, 4])", "4 elements do not fit ARRAY [1:3]"),
        ("to_uarr([1, ?, 1])", "an ARRAY OF UNIQUE has a duplicate"),
        ("to_ulist([1, 1])", "a LIST OF UNIQUE has a duplicate"),
        ("to_ulist([1, 1.0])", "a LIST OF UNIQUE has a duplicate"),
        ("to_list2([1, 2, 3])", "3 elements are outside LIST [1:2]"),
        ("to_list2([])", "0 elements are outside LIST [1:2]"),
        ("to_set2([1, 1])", "1 elements are outside SET [2:3]"),
        ("to_pair([1])", "1 elements are outside LIST [2:2]"),
        ("built_empty()", "0 elements are outside SET [1:?]"),
        ("overfull()", "2 elements are outside LIST [0:1]"),
    ],
)
def test_values_outside_their_domains(it: Interpreter, expr: str, message: str) -> None:
    with pytest.raises(EvalError, match=re.escape(message)):
        it.evaluate(expr)


_LOGICAL = {"FALSE": 0, "UNKNOWN": 1, "TRUE": 2}


@pytest.mark.parametrize(("a", "b"), list(itertools.product(_LOGICAL, repeat=2)))
def test_logical_is_totally_ordered(it: Interpreter, a: str, b: str) -> None:
    """8.1.4: FALSE < UNKNOWN < TRUE, and comparisons answer TRUE or FALSE."""
    ra, rb = _LOGICAL[a], _LOGICAL[b]
    for op, want in [
        ("<", ra < rb),
        ("<=", ra <= rb),
        (">", ra > rb),
        (">=", ra >= rb),
        ("=", ra == rb),
        ("<>", ra != rb),
    ]:
        assert it.evaluate(f"{a} {op} {b}") is want, (a, op, b)


_CAR = ["left", "right", "backward", "forward"]


@pytest.mark.parametrize(("a", "b"), list(itertools.product(_CAR, repeat=2)))
def test_enumerations_are_ordered_by_position(it: Interpreter, a: str, b: str) -> None:
    """8.4.1: items are ordered as listed (a plain enumeration only)."""
    ia, ib = _CAR.index(a), _CAR.index(b)
    assert it.evaluate(f"car.{a} < car.{b}") is (ia < ib)
    assert it.evaluate(f"car.{a} >= car.{b}") is (ia >= ib)


def test_extensible_enumerations_are_not_ordered(it: Interpreter) -> None:
    """8.4.1 d: the order of an extensible family is not defined."""
    with pytest.raises(EvalError, match="not ordered"):
        it.evaluate("stop_light.red < stop_light.green")


_TEXT = st.text(alphabet="abcxyz", max_size=8)


@settings(max_examples=80, deadline=None)
@given(st.integers(1, 6), st.booleans(), _TEXT)
def test_string_widths_at_run_time(width: int, fixed: bool, text: str) -> None:
    """A value is assigned to STRING(w) [FIXED] exactly when it fits."""
    fx = " FIXED" if fixed else ""
    schema = Schema.from_express(
        f"SCHEMA d; FUNCTION f (v : STRING) : STRING; LOCAL w : STRING({width}){fx};"
        " END_LOCAL; w := v; RETURN (w); END_FUNCTION; END_SCHEMA;"
    )
    it = Interpreter(model_of("", schema="D"), schema)
    fits = len(text) == width if fixed else len(text) <= width
    if fits:
        assert it.evaluate(f"f('{text}')") == text
    else:
        with pytest.raises(EvalError, match="is not a STRING"):
            it.evaluate(f"f('{text}')")


@settings(max_examples=80, deadline=None)
@given(st.integers(1, 6), st.booleans(), st.text(alphabet="01", min_size=1, max_size=8))
def test_binary_widths_at_run_time(width: int, fixed: bool, bits: str) -> None:
    fx = " FIXED" if fixed else ""
    schema = Schema.from_express(
        f"SCHEMA d; FUNCTION f (v : BINARY) : BINARY({width}){fx}; RETURN (v);"
        " END_FUNCTION; END_SCHEMA;"
    )
    it = Interpreter(model_of("", schema="D"), schema)
    fits = len(bits) == width if fixed else len(bits) <= width
    if fits:
        assert it.evaluate(f"f(%{bits})") == Bits(bits)
    else:
        with pytest.raises(EvalError, match="is not a BINARY"):
            it.evaluate(f"f(%{bits})")


@settings(max_examples=120, deadline=None)
@given(
    st.sampled_from(["LIST", "BAG", "SET", "ARRAY"]),
    st.integers(0, 3),
    st.one_of(st.integers(0, 4), st.none()),
    st.integers(0, 5),
)
def test_aggregate_sizes_at_run_time(
    kind: str, lo: int, hi: int | None, n: int
) -> None:
    """A returned aggregate has a size its bounds admit (8.2).

    An ARRAY is padded with `?` up to its declared size, and indexed from
    its lower bound; LIST, BAG and SET keep their bounds for LOBOUND/HIBOUND.
    """
    if kind == "ARRAY" and hi is None:
        hi = lo + 2
    if hi is not None and hi < lo:
        lo, hi = hi, lo
    shown = "?" if hi is None else hi
    schema = Schema.from_express(
        f"SCHEMA d; FUNCTION f (v : LIST OF INTEGER) : {kind} [{lo}:{shown}] OF"
        " INTEGER; RETURN (v); END_FUNCTION; END_SCHEMA;"
    )
    it = Interpreter(model_of("", schema="D"), schema)
    arg = f"[{', '.join(str(i) for i in range(n))}]"
    if kind == "ARRAY":
        assert hi is not None
        size = hi - lo + 1
        if n > size:
            with pytest.raises(EvalError, match="do not fit"):
                it.evaluate(f"f({arg})")
            return
        result = it.evaluate(f"f({arg})")
        assert isinstance(result, Agg)
        assert result.items == list(range(n)) + [None] * (size - n)
        assert it.evaluate(f"LOINDEX(f({arg}))") == lo
        assert it.evaluate(f"HIINDEX(f({arg}))") == hi
        return
    if n < lo or (hi is not None and n > hi):
        with pytest.raises(EvalError, match="are outside"):
            it.evaluate(f"f({arg})")
        return
    assert it.evaluate(f"SIZEOF(f({arg}))") == n
    assert it.evaluate(f"LOBOUND(f({arg}))") == lo
    assert it.evaluate(f"HIBOUND(f({arg}))") == hi


@settings(max_examples=80, deadline=None)
@given(st.lists(st.integers(0, 4), max_size=6))
def test_set_bag_and_unique_list_at_run_time(values: list[int]) -> None:
    """SET = Python set, BAG = the list, LIST OF UNIQUE only without repeats."""
    schema = Schema.from_express(INTERP)
    it = Interpreter(model_of("", schema="D"), schema)
    arg = f"[{', '.join(map(str, values))}]"
    s = it.evaluate(f"to_set({arg})")
    assert isinstance(s, Agg) and sorted(s.items) == sorted(set(values))  # type: ignore[type-var]
    b = it.evaluate(f"to_bag({arg})")
    assert isinstance(b, Agg) and sorted(b.items) == sorted(values)  # type: ignore[type-var]
    if len(set(values)) == len(values):
        assert _run(it, f"to_ulist({arg})") == values
    else:
        with pytest.raises(EvalError, match="UNIQUE"):
            it.evaluate(f"to_ulist({arg})")


# -- instance data (validate) ----------------------------------------------------

DATA_SCHEMA = """
SCHEMA d;
TYPE colour = EXTENSIBLE ENUMERATION OF (black); END_TYPE;
TYPE stop_light = ENUMERATION BASED_ON colour WITH (red, green); END_TYPE;
TYPE car = ENUMERATION OF (left, right); END_TYPE;
TYPE thing = SELECT (pt, label); END_TYPE;
TYPE label = STRING; END_TYPE;
ENTITY pt; x : REAL; END_ENTITY;
ENTITY e;
  n : NUMBER; r : REAL; i : INTEGER; b : BOOLEAN; l : LOGICAL;
  s10 : STRING(10); s3f : STRING(3) FIXED; bn : BINARY(4); bnf : BINARY(4) FIXED;
  arr : ARRAY [5:7] OF INTEGER; arro : ARRAY [1:3] OF OPTIONAL UNIQUE INTEGER;
  arru : ARRAY [1:3] OF UNIQUE INTEGER;
  lst : LIST [1:2] OF INTEGER; lu : LIST OF UNIQUE INTEGER; bg : BAG [1:?] OF INTEGER;
  st : SET [0:2] OF pt; sectors : ARRAY [1:2] OF ARRAY [11:12] OF UNIQUE pt;
  c : colour; sl : stop_light; cr : car; th : thing;
END_ENTITY;
END_SCHEMA;
"""

_GOOD = {
    "n": "1",
    "r": "1.",
    "i": "1",
    "b": ".T.",
    "l": ".U.",
    "s10": "'abc'",
    "s3f": "'abc'",
    "bn": '"0F"',
    "bnf": '"0F"',
    "arr": "(1,2,3)",
    "arro": "(1,$,$)",
    "arru": "(1,2,3)",
    "lst": "(1)",
    "lu": "(1,2)",
    "bg": "(1,1)",
    "st": "(#1,#2)",
    "sectors": "((#1,#2),(#1,#2))",
    "c": ".BLACK.",
    "sl": ".RED.",
    "cr": ".LEFT.",
    "th": "#1",
}


@pytest.fixture(scope="module")
def data_schema() -> Schema:
    s = Schema.from_express(DATA_SCHEMA)
    assert s.check() == []
    return s


def _issues(schema: Schema, **values: str) -> list[tuple[str, str]]:
    row = ",".join({**_GOOD, **values}[k] for k in _GOOD)
    model = model_of(f"#1=PT(0.);#2=PT(1.);#9=E({row});", schema="D")
    return [(i.code, i.message) for i in validate(model, schema) if i.instance_id == 9]


@pytest.mark.parametrize(
    ("attr", "value"),
    [
        ("n", "1.5"),  # 8.1.1: NUMBER holds any number
        ("r", "1"),  # 8.1.2: an integer is a real number
        ("s10", "''"),  # 8.1.6: the empty string has width 0
        ("bn", '"0"'),  # 8.1.7: no bits
        ("arro", "(1,1,$)"),  # 8.2.1 NOTE 2: UNIQUE says nothing of ...
        ("arro", "(1,$,1)"),
        ("arro", "($,$,$)"),  # ... and OPTIONAL lets every element be absent
        ("st", "()"),  # 8.2.4: SET [0:2]
        ("c", ".RED."),  # 8.4.1: an extensible type includes its extensions' items
        ("sl", ".BLACK."),  # and an extension its base's
        ("th", "LABEL('x')"),  # 8.4.2: a defined type in a select, typed
    ],
)
def test_legal_instance_values(data_schema: Schema, attr: str, value: str) -> None:
    assert _issues(data_schema, **{attr: value}) == []


@pytest.mark.parametrize(
    ("attr", "value", "code", "fragment"),
    [
        ("n", "'x'", "type", "expects NUMBER but has a string"),
        ("i", "1.5", "type", "expects INTEGER but has a real"),
        ("b", ".U.", "type", "expects BOOLEAN but has .U."),
        ("l", ".X.", "type", "expects LOGICAL but has .X."),
        ("s10", "'abcdefghijk'", "type", "at most 10 characters but has 11"),
        ("s3f", "'ab'", "type", "exactly 3 characters but has 2"),
        ("bnf", '"1F"', "type", "exactly 4 bits but has 3"),
        ("bn", '"10F"', "type", "at most 4 bits but has 7"),
        ("arr", "(1,2)", "cardinality", "ARRAY [5:7] and must have 3 element(s)"),
        ("arr", "(1,$,3)", "type", "is $ but elements are not OPTIONAL"),
        ("arru", "(1,1,2)", "uniqueness", "is an ARRAY UNIQUE but has a duplicate"),
        ("lst", "()", "cardinality", "LIST [1:2] but has only 0 element(s)"),
        ("lst", "(1,2,3)", "cardinality", "LIST [1:2] but has 3 element(s)"),
        ("lu", "(1,1)", "uniqueness", "is a LIST UNIQUE but has a duplicate"),
        ("bg", "()", "cardinality", "BAG [1:?] but has only 0 element(s)"),
        ("st", "(#1,#1)", "uniqueness", "is a SET but has a duplicate element"),
        ("sectors", "((#1,#1),(#1,#2))", "uniqueness", "ARRAY UNIQUE"),
        ("sectors", "((#1,#2),(#1))", "cardinality", "ARRAY [11:12]"),
        ("c", ".PURPLE.", "type", ".PURPLE., which is not an item of COLOUR"),
        ("cr", ".RED.", "type", ".RED., which is not an item of CAR"),
        ("th", "'x'", "type", "must be written as"),
        ("th", "STOP_LIGHT(.RED.)", "type", "does not admit a typed STOP_LIGHT"),
    ],
)
def test_illegal_instance_values(
    data_schema: Schema, attr: str, value: str, code: str, fragment: str
) -> None:
    found = _issues(data_schema, **{attr: value})
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][1], found


def _binary(bits: str) -> str:
    """The Part 21 encoding of a bit string: unused-bit count, then hex."""
    pad = -len(bits) % 4
    digits = (len(bits) + pad) // 4
    hexed = format(int(bits, 2), f"0{digits}X") if bits else ""
    return f'"{pad}{hexed}"'


@settings(max_examples=80, deadline=None)
@given(_TEXT, st.text(alphabet="01", max_size=7))
def test_widths_in_instance_data(text: str, bits: str) -> None:
    schema = Schema.from_express(DATA_SCHEMA)
    found = _issues(
        schema, s10=f"'{text}'", s3f=f"'{text}'", bn=_binary(bits), bnf=_binary(bits)
    )
    expected = sorted(
        attr
        for attr, bad in [
            ("s10", len(text) > 10),
            ("s3f", len(text) != 3),
            ("bn", len(bits) > 4),
            ("bnf", len(bits) != 4),
        ]
        if bad
    )
    assert sorted(m.split("'")[1] for _, m in found) == expected, found


@settings(max_examples=80, deadline=None)
@given(st.integers(0, 5), st.integers(0, 5), st.integers(0, 4))
def test_sizes_in_instance_data(n_arr: int, n_lst: int, n_bag: int) -> None:
    schema = Schema.from_express(DATA_SCHEMA)

    def agg(n: int) -> str:
        return f"({','.join(str(i) for i in range(n))})"

    found = _issues(schema, arr=agg(n_arr), lst=agg(n_lst), bg=agg(n_bag))
    expected = sorted(
        attr
        for attr, bad in [
            ("arr", n_arr != 3),
            ("lst", not 1 <= n_lst <= 2),
            ("bg", n_bag < 1),
        ]
        if bad
    )
    assert all(c == "cardinality" for c, _ in found), found
    assert sorted(m.split("'")[1] for _, m in found) == expected, found


# -- domains of extensible types (8.4.1 Example 3, 8.4.2 Example 2) ------------------


@pytest.mark.parametrize(
    ("root", "domains"),
    [
        ("s1", {"general_approval": ({"approved", "rejected"}, True)}),
        (
            "s2",
            {
                "general_approval": ({"approved", "pending", "rejected"}, True),
                "domain2_approval": ({"approved", "pending", "rejected"}, True),
            },
        ),
        (
            "s3",
            {
                "general_approval": ({"approved", "cancelled", "rejected"}, True),
                # extensible, but nothing extends it anywhere: closed
                "domain3_approval": ({"approved", "cancelled", "rejected"}, False),
            },
        ),
        (
            "s4",
            {
                "general_approval": (
                    {"approved", "cancelled", "pending", "rejected", "rework"},
                    True,
                ),
                "domain2_approval": (
                    {"approved", "pending", "rejected", "rework"},
                    False,
                ),
                # a sibling's extension is not domain3_approval's
                "domain3_approval": ({"approved", "cancelled", "rejected"}, False),
                "specific_approval": (
                    {"approved", "pending", "rejected", "rework"},
                    False,
                ),
            },
        ),
        (
            "s5",
            {
                "general_approval": ({"approved", "rejected"}, True),
                "redundant_approval": ({"approved", "rejected"}, False),
            },
        ),
    ],
)
def test_example_3_domains(
    root: str, domains: dict[str, tuple[set[str], bool]]
) -> None:
    """8.4.1 Example 3: each schema's enumeration domains, and which are open.

    `is_open` (a value cannot be judged) holds only for a type that is itself
    EXTENSIBLE and extended by a schema not loaded: a type that is not
    EXTENSIBLE is fixed whatever its bases' other extensions do. `s5`'s
    `redundant_approval` adds an item already in its base, which 8.4.1 b
    forbids - the standard's example says so.
    """
    schema = Schema.from_express(EXAMPLE_3, schema=root)
    for name, (items, is_open) in domains.items():
        assert {i.lower() for i in schema.enum_items(name)} == items, name
        assert schema.is_open(name) is is_open, name


def test_only_extensible_types_are_open() -> None:
    """A type that is not EXTENSIBLE is never open, even with no items."""
    schema = Schema.from_express(
        "SCHEMA s; TYPE c = ENUMERATION; END_TYPE;"
        " TYPE x = EXTENSIBLE ENUMERATION; END_TYPE; END_SCHEMA;"
    )
    assert schema.is_open("c") is False
    assert schema.is_open("x") is True  # nothing extends it: unknown domain


def test_example_3_redundant_item_is_illegal() -> None:
    f = parse_express(EXAMPLE_3)
    assert [i.message for i in check_semantics(f)] == [
        "approved is already an item of general_approval"
    ]


def test_example_2_select_domain() -> None:
    """8.4.2 Example 2: an extension's domain is its base's plus its own."""
    schema = Schema.from_express(
        "SCHEMA s;"
        " TYPE attachment_method = EXTENSIBLE SELECT (nail, screw); END_TYPE;"
        " TYPE permanent_attachment = SELECT BASED_ON attachment_method"
        " WITH (glue, weld); END_TYPE;"
        " ENTITY nail; END_ENTITY; ENTITY screw; END_ENTITY;"
        " ENTITY glue; END_ENTITY; ENTITY weld; END_ENTITY;"
        " END_SCHEMA;"
    )
    assert schema.check() == []
    every = frozenset({"NAIL", "SCREW", "GLUE", "WELD"})
    assert schema.select_domain("attachment_method") == (every, frozenset())
    assert schema.select_domain("permanent_attachment") == (every, frozenset())
