"""The EXPRESS interpreter: expressions, statements, functions, entities."""

from __future__ import annotations

import math

import pytest

import step21
from step21 import Schema
from step21.interpreter import (
    UNKNOWN,
    Agg,
    Bits,
    EnumValue,
    EvalError,
    Interpreter,
    ModelEntity,
    NameSet,
    NewEntity,
    Typed,
)

from support import model_of

SCHEMA = """
SCHEMA d;
CONSTANT
  limit : INTEGER := 3;
  names : SET OF STRING := ['OTHER.POINT', 'OTHER.LINE'];
  loop_a : INTEGER := loop_b;
  loop_b : INTEGER := loop_a;
END_CONSTANT;
TYPE label = STRING; END_TYPE;
TYPE positive = REAL; WHERE wr1 : SELF > 0.0; END_TYPE;
TYPE size = positive; END_TYPE;
TYPE colour = ENUMERATION OF (red, green, blue); END_TYPE;
TYPE shade = ENUMERATION OF (light, dark); END_TYPE;
TYPE measure = SELECT (positive, label); END_TYPE;
TYPE item_select = SELECT (point, line); END_TYPE;
TYPE dims = ARRAY [0:2] OF REAL; END_TYPE;

ENTITY geo ABSTRACT SUPERTYPE; name : label; END_ENTITY;
ENTITY point SUBTYPE OF (geo);
  coords : LIST [1:3] OF REAL;
DERIVE
  dim : INTEGER := SIZEOF(coords);
INVERSE
  used_by : SET [0:?] OF line FOR ends;
END_ENTITY;
ENTITY line SUBTYPE OF (geo);
  ends : LIST [2:2] OF point;
  tint : OPTIONAL colour;
  flag : LOGICAL;
  raw : BINARY;
  m : measure;
  d : dims;
DERIVE
  length_sq : REAL := sq(ends[1].coords[1] - ends[2].coords[1]);
END_ENTITY;
ENTITY named_part; name : STRING; END_ENTITY;
ENTITY unit; dimensions : INTEGER; END_ENTITY;
ENTITY si SUBTYPE OF (unit); DERIVE SELF\\unit.dimensions : INTEGER := 7; END_ENTITY;
ENTITY pair; a : INTEGER; b : INTEGER; END_ENTITY;

FUNCTION sq (x : REAL) : REAL; RETURN (x * x); END_FUNCTION;
FUNCTION fact (n : INTEGER) : INTEGER;
  IF n <= 1 THEN RETURN (1); ELSE RETURN (n * fact(n - 1)); END_IF;
END_FUNCTION;
FUNCTION to_set (b : BAG OF GENERIC:t) : SET OF GENERIC:t;
  LOCAL s : SET OF GENERIC:t := []; END_LOCAL;
  REPEAT i := 1 TO HIINDEX(b); s := s + b[i]; END_REPEAT;
  RETURN (s);
END_FUNCTION;
FUNCTION to_array (l : LIST OF INTEGER; lo : INTEGER; hi : INTEGER)
  : ARRAY [lo:hi] OF INTEGER;
  LOCAL r : ARRAY [lo:hi] OF INTEGER; END_LOCAL;
  REPEAT i := 1 TO SIZEOF(l); r[lo + i - 1] := l[i]; END_REPEAT;
  RETURN (r);
END_FUNCTION;
FUNCTION statements (n : INTEGER) : LIST OF INTEGER;
  LOCAL out : LIST OF INTEGER := []; k : INTEGER := 0; END_LOCAL;
  REPEAT WHILE k < n;
    k := k + 1;
    IF k = 2 THEN SKIP; END_IF;
    IF k = 5 THEN ESCAPE; END_IF;
    CASE k OF
      1 : out := out + 10;
      3, 4 : BEGIN out := out + (k * 100); END;
      OTHERWISE : out := out + (-1);
    END_CASE;
  END_REPEAT;
  ALIAS o FOR out; INSERT(o, 99, 0); REMOVE(o, SIZEOF(o)); END_ALIAS;
  bump(k);
  RETURN (out + k);
END_FUNCTION;
PROCEDURE bump (VAR v : INTEGER); v := v + 1000; END_PROCEDURE;
FUNCTION make_pair (x : INTEGER) : pair;
  LOCAL p : pair; END_LOCAL;
  p := pair(x, 0);
  p.b := x * 2;
  RETURN (p);
END_FUNCTION;
FUNCTION forever (n : INTEGER) : INTEGER;
  LOCAL k : INTEGER := 0; END_LOCAL;
  REPEAT WHILE TRUE; k := k + 1; END_REPEAT;
  RETURN (k);
END_FUNCTION;

RULE few_lines FOR (line);
  LOCAL n : INTEGER; END_LOCAL;
  n := SIZEOF(line);
WHERE
  wr1 : n <= limit;
  wr2 : SIZEOF(QUERY(l <* line | NOT EXISTS(l.tint))) = 0;
END_RULE;
END_SCHEMA;
"""

DATA = (
    "#1=POINT('p1',(0.,0.,0.));#2=POINT('p2',(3.,4.,0.));"
    "#3=LINE('l',(#1,#2),.RED.,.U.,\"0B\",POSITIVE(2.5),(1.,2.,3.));"
    "#4=LINE('m',(#2,#1),$,.T.,\"05\",LABEL('x'),(0.,0.,0.));"
    "#5=(NAMED_PART('np')POINT((1.,1.,1.))GEO('g'));"
    "#6=SI(*);#7=UNIT(2);"
)


@pytest.fixture(scope="module")
def schema() -> Schema:
    s = Schema.from_express(SCHEMA)
    # loop_a/loop_b are cyclic on purpose (run-time "depends on itself"),
    # which is also illegal statically (9.4)
    assert [i.message for i in s.check()] == [
        "constant loop_a is initialised in terms of itself (9.4)",
        "constant loop_b is initialised in terms of itself (9.4)",
    ]
    return s


@pytest.fixture
def it(schema: Schema) -> Interpreter:
    return Interpreter(model_of(DATA, schema="D"), schema, budget=200_000)


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("7 DIV 2", 3),
        ("-7 MOD 3", 2),
        ("7 / 2", 3.5),
        ("2 ** 10", 1024),
        ("-(3)", -3),
        ("+4", 4),
        ("'ab' + 'cd'", "abcd"),
        ("'hello'[2]", "e"),
        ("'hello'[2:4]", "ell"),
        ("'hello'[9]", None),
        ("%101 + %1", Bits("1011")),
        ("1 < 2", True),
        ("'b' >= 'a'", True),
        ("2 = 2.0", True),
        ("2 <> 3", True),
        ("? = 1", UNKNOWN),
        ("? + 1", None),
        ("TRUE AND UNKNOWN", UNKNOWN),
        ("FALSE AND UNKNOWN", False),
        ("TRUE OR UNKNOWN", True),
        ("TRUE XOR FALSE", True),
        ("TRUE XOR UNKNOWN", UNKNOWN),
        ("NOT UNKNOWN", UNKNOWN),
        ("NOT ?", UNKNOWN),
        ("FALSE < UNKNOWN", True),
        ("{1 < 2 <= 2}", True),
        ("{1 < 0 <= 2}", False),
        ("{1 < ? <= 2}", UNKNOWN),
        ("3 IN [1, 2, 3]", True),
        ("4 IN [1, 2, 3]", False),
        ("? IN [1]", UNKNOWN),
        ("SIZEOF([1, 2:3, 3])", 5),
        ("SIZEOF([1, 2] + [3])", 3),
        ("SIZEOF([1, 2, 3] - [2])", 2),
        ("[1, 2] <= [1, 2, 3]", True),
        ("[1, 4] <= [1, 2, 3]", False),
        ("[1, 2, 3] >= [3]", True),
        ("[1, 2] = [1, 2]", True),
        ("[1, 2] = [2, 1]", False),
        ("'NIST-1' LIKE 'NIST-#'", True),
        ("'abc' LIKE 'a*'", True),
        ("'Abc' LIKE '^!!!!'", True),  # ! negates: two characters other than !
        ("'a.b' LIKE 'a\\.b'", True),
        ("'abc' LIKE 'a?'", False),
        ("'two words' LIKE '$&'", True),  # $ takes the space with it
        ("colour.red", EnumValue("RED", "COLOUR")),
        ("red < blue", True),
        ("limit + 1", 4),
        ("(PI > 3.14) AND (CONST_E < 2.72)", True),
    ],
)
def test_expressions(it: Interpreter, expr: str, expected: object) -> None:
    result = it.evaluate(expr)
    if isinstance(expected, float):
        assert result == pytest.approx(expected)
    else:
        assert result == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("ABS(-2)", 2),
        ("ABS(?)", None),
        ("SQRT(16.0)", 4.0),
        ("EXP(0.0)", 1.0),
        ("LOG(CONST_E)", 1.0),
        ("LOG2(8.0)", 3.0),
        ("LOG10(1000.0)", 3.0),
        ("COS(0.0) + SIN(0.0) + TAN(0.0)", 1.0),
        ("ACOS(1.0) + ASIN(0.0)", 0.0),
        ("ATAN(1.0, 1.0)", math.pi / 4),
        ("ATAN(1.0, 0.0)", math.pi / 2),
        ("BLENGTH(%1010)", 4),
        ("LENGTH('abc')", 3),
        ("EXISTS(?)", False),
        ("EXISTS(0)", True),
        ("NVL(?, 5)", 5),
        ("NVL(4, 5)", 4),
        ("ODD(3)", True),
        ("ODD(?)", None),  # 15: ? in, ? out
        ("VALUE('12')", 12),
        ("VALUE('1.5')", 1.5),
        ("VALUE('x')", None),
        ("VALUE_IN([1, 2], 2)", True),
        ("VALUE_IN([1, 2], 5)", False),
        ("VALUE_UNIQUE([1, 2, 1])", False),
        ("VALUE_UNIQUE([1, 2])", True),
        ("HIINDEX([5, 6, 7])", 3),
        ("LOINDEX([5, 6, 7])", 1),
        ("SIZEOF(?)", None),
        ("fact(5)", 120),
        ("SIZEOF(to_set([1, 1, 2]))", 2),
        ("to_array([7, 8], 0, 2)[1]", 8),
        ("HIINDEX(to_array([7], 0, 2))", 2),
        ("HIBOUND(to_array([7], 0, 2))", 2),
        ("LOBOUND(to_array([7], 0, 2))", 0),
    ],
)
def test_builtins_and_functions(it: Interpreter, expr: str, expected: object) -> None:
    result = it.evaluate(expr)
    if isinstance(expected, float):
        assert result == pytest.approx(expected)
    else:
        assert result == expected


def test_statements_and_procedures(it: Interpreter) -> None:
    result = it.evaluate("statements(9)")
    # k=1 -> 10, k=2 skipped, k=3/4 -> 300/400, k=5 escapes; INSERT 99 at the
    # front, REMOVE the last; bump adds 1000 to k (VAR); then + k.
    assert isinstance(result, Agg)
    assert result.items == [99, 10, 300, 1005]


def test_entity_constructor_and_attribute_assignment(it: Interpreter) -> None:
    p = it.evaluate("make_pair(3)")
    assert isinstance(p, NewEntity) and p.partials == {"PAIR": [3, 6]}
    assert it.evaluate("make_pair(3).b") == 6
    combined = it.evaluate("pair(1, 2) || unit(3)")
    assert isinstance(combined, NewEntity) and combined.types() == {"PAIR", "UNIT"}
    assert it.evaluate("(pair(1, 2) || unit(3)).dimensions") == 3
    assert it.evaluate("'D.UNIT' IN TYPEOF(pair(1, 2) || unit(3))") is True


# --------------------------------------------------------------------------
# Model values: attributes, TYPEOF, USEDIN, DERIVE, INVERSE
# --------------------------------------------------------------------------
def test_attributes_of_model_instances(it: Interpreter) -> None:
    assert it.evaluate("SELF.name", self_id=3) == Typed("LABEL", "l")
    assert it.evaluate("name = 'l'", self_id=3) is True
    assert it.evaluate("tint", self_id=3) == EnumValue("RED", "COLOUR")
    assert it.evaluate("tint", self_id=4) is None
    assert it.evaluate("flag", self_id=3) is UNKNOWN
    assert it.evaluate("flag", self_id=4) is True
    assert it.evaluate("raw", self_id=3) == Bits("1011")
    assert it.evaluate("m", self_id=3) == Typed("POSITIVE", 2.5)
    assert it.evaluate("m > 2", self_id=3) is True
    assert it.evaluate("d[0] + d[2]", self_id=3) == 4.0  # ARRAY [0:2]
    assert it.evaluate("ends[2].name", self_id=3) == Typed("LABEL", "p2")
    first = it.evaluate("ends[1]", self_id=3)
    assert isinstance(first, ModelEntity) and first.inst.id == 1
    assert it.evaluate("SELF\\geo.name", self_id=3) == Typed("LABEL", "l")
    assert it.evaluate("SELF\\unit.dimensions", self_id=3) is None  # not a unit


def test_derived_and_inverse_attributes(it: Interpreter) -> None:
    assert it.evaluate("dim", self_id=1) == 3
    assert it.evaluate("length_sq", self_id=3) == pytest.approx(9.0)
    used = it.evaluate("used_by", self_id=1)
    assert isinstance(used, Agg) and used.kind == "SET" and len(used.items) == 2
    # '*' resolves to the subtype's DERIVE of the inherited attribute
    assert it.evaluate("SELF\\unit.dimensions", self_id=6) == 7
    assert it.evaluate("dimensions", self_id=7) == 2


def test_typeof_ignores_schema_prefixes(it: Interpreter) -> None:
    types = it.evaluate("TYPEOF(SELF)", self_id=1)
    assert isinstance(types, NameSet)
    assert "D.POINT" in types.items and "D.ITEM_SELECT" in types.items
    assert it.evaluate("'ANY_SCHEMA.POINT' IN TYPEOF(SELF)", self_id=1) is True
    assert it.evaluate("SIZEOF(names * TYPEOF(SELF))", self_id=1) == 1
    assert it.evaluate(
        "TYPEOF(SELF) <= ['X.POINT', 'X.GEO', 'X.ITEM_SELECT']", self_id=1
    )
    assert it.evaluate("'D.POSITIVE' IN TYPEOF(m)", self_id=3) is True
    assert it.evaluate("'REAL' IN TYPEOF(m)", self_id=3) is True
    assert it.evaluate("'D.MEASURE' IN TYPEOF(m)", self_id=3) is True
    assert it.evaluate("SIZEOF(TYPEOF(?))") == 0  # 15.25
    assert it.evaluate("'INTEGER' IN TYPEOF(1)") is True
    assert it.evaluate("'LOGICAL' IN TYPEOF(UNKNOWN)") is True
    assert it.evaluate("'LIST' IN TYPEOF([1])") is True
    assert it.evaluate("'D.COLOUR' IN TYPEOF(red)") is True


def test_usedin_rolesof_and_populations(it: Interpreter) -> None:
    assert it.evaluate("SIZEOF(USEDIN(SELF, 'D.LINE.ENDS'))", self_id=1) == 2
    assert it.evaluate("SIZEOF(USEDIN(SELF, 'D.GEO.NAME'))", self_id=1) == 0
    assert it.evaluate("SIZEOF(USEDIN(SELF, ''))", self_id=1) == 2
    assert it.evaluate("SIZEOF(USEDIN(SELF, 'D.NOPE.ENDS'))", self_id=1) == 0
    assert it.evaluate("SIZEOF(USEDIN(1, ''))") == 0
    assert it.evaluate("'OTHER.LINE.ENDS' IN ROLESOF(SELF)", self_id=1) is True
    assert it.evaluate("SIZEOF(line)") == 2
    assert it.evaluate("SIZEOF(QUERY(p <* point | p.dim = 3))") == 3


def test_bare_names_resolve_in_the_owner_scope(it: Interpreter) -> None:
    # #5 is a NAMED_PART and a GEO: both declare 'name'.
    with pytest.raises(EvalError, match="ambiguous"):
        it.evaluate("name", self_id=5)
    assert it.evaluate("name", self_id=5, owner="geo") == Typed("LABEL", "g")
    assert it.evaluate("name", self_id=5, owner="named_part") == "np"
    assert it.evaluate("SELF\\named_part.name", self_id=5) == "np"


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("FORMAT(10, '+7I')", "    +10"),
        ("FORMAT(-10, '4I')", " -10"),
        ("FORMAT(10.0, '3I')", " 10"),
        ("FORMAT(123.456789, '8.2F')", "  123.46"),
        ("FORMAT(2, '+6.1F')", "  +2.0"),
        ("FORMAT(-0.26, '6.1F')", "  -0.3"),
        ("FORMAT(?, '3I')", None),
    ],
)
def test_format(it: Interpreter, expr: str, expected: str | None) -> None:
    """The symbolic `[+]wI` / `[+]w.dF` forms of Part 11 15.9."""
    assert it.evaluate(expr) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "FORMAT(1, 'x')",  # neither symbolic nor a picture
        "FORMAT(1.5, '3I')",  # a rounding tie
        "FORMAT(1, '4F')",  # ' 1.00': 15.9.1 and Table 20 disagree
        "FORMAT(-0.25, '6.1F')",  # a rounding tie: the standard's rule decides
        "FORMAT(12345, '3I')",  # does not fit
        "FORMAT(1e300, '9.1F')",  # wider than 9, no sign: disagree
        "FORMAT('1', '3I')",
        "FORMAT(1)",
    ],
)
def test_format_outside_the_supported_forms(it: Interpreter, expr: str) -> None:
    with pytest.raises(EvalError, match="FORMAT"):
        it.evaluate(expr)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("nope", "unresolved name"),
        ("nope(1)", "unknown function"),
        ("1 + 'a'", "operator +"),
        ("1 / 0", "arithmetic error"),
        ("NOT 1", "LOGICAL operand"),
        ("1 IN 2", "IN needs an aggregate"),
        ("'a' LIKE 1", "LIKE needs strings"),
        ("'a' < 1", "cannot order"),
        ("SIZEOF(1)", "SIZEOF needs an aggregate"),
        ("LOBOUND([1])", "unknown declared bounds"),
        ("pair(1)", "takes 2 argument"),
        ("fact(1, 2)", "takes 1 argument"),
        ("forever(1)", "budget"),
        ("[1 : 100000000]", "budget"),  # repetition counts against the budget
        ("10 ** 100000000", "budget"),  # so does the size of a power
        ("FORMAT(1, '100000000I')", "budget"),  # and a FORMAT width
        ("loop_a", "depends on itself"),
        ("SELF", "SELF outside"),
        ("'x'.y", "attribute"),
        ("ODD(1.5)", "INTEGER"),
        ("[1][1:2]", "index range"),
        ("1 ||  2", "partial entity"),
        ("QUERY(q <* 1 | TRUE)", "QUERY over"),
        ("(", "could not be parsed"),
        ("to_array([7, 8, 9], 0, 1)", "index 2 is outside the ARRAY"),
    ],
)
def test_evaluation_errors(it: Interpreter, expr: str, message: str) -> None:
    with pytest.raises(EvalError, match=message):
        it.evaluate(expr)


def test_unresolvable_self_and_variables(it: Interpreter, schema: Schema) -> None:
    with pytest.raises(EvalError, match="cannot be resolved"):
        it.evaluate("SELF", self_id=99)
    assert it.evaluate("x * 2", variables={"x": 21}) == 42
    unknown = Interpreter(model_of("#1=MYSTERY();", schema="D"), schema)
    with pytest.raises(EvalError):
        unknown.evaluate("SELF", self_id=1)
    assert UNKNOWN is type(UNKNOWN)()
    assert repr(UNKNOWN) == "UNKNOWN"


# --------------------------------------------------------------------------
# Rules through validate(check_where=True)
# --------------------------------------------------------------------------
def test_domain_and_global_rules(schema: Schema) -> None:
    data = (
        DATA.replace("POSITIVE(2.5)", "POSITIVE(-1.)")
        + "#8=LINE('n',(#1,#2),$,.F.,\"0\",LABEL('y'),(0.,0.,0.));"
    )
    result = step21.validate(model_of(data, schema="D"), schema, check_where=True)
    found = {(i.code, i.instance_id, i.message) for i in result}
    assert (
        "where",
        3,
        "domain rule POSITIVE.wr1 is not satisfied by attribute 'm'",
    ) in found
    rules = {m for c, i, m in found if c == "rule"}
    assert rules == {
        "global rule few_lines.wr2 is not satisfied",  # #4 and #8 have no tint
    }
    stats = result.where_stats
    assert stats is not None and stats.rules_supported == stats.rules_total
    # 3 lines <= limit, so wr1 holds; with a fourth it would not.
    more = data + "#9=LINE('o',(#1,#2),.RED.,.T.,\"0\",LABEL('z'),(0.,0.,0.));"
    result = step21.validate(model_of(more, schema="D"), schema, check_where=True)
    assert "global rule few_lines.wr1 is not satisfied" in {i.message for i in result}


def test_rule_failures_are_counted_not_reported() -> None:
    schema = Schema.from_express(
        """
        SCHEMA d;
        TYPE pos = REAL; WHERE wr1 : SELF > nope; END_TYPE;
        ENTITY e; v : pos; END_ENTITY;
        RULE r FOR (e); LOCAL x : INTEGER; END_LOCAL; x := 1 / 0;
        WHERE wr1 : FALSE; END_RULE;
        RULE ok FOR (e); WHERE wr1 : x_undefined; END_RULE;
        END_SCHEMA;
        """
    )
    result = step21.validate(model_of("#1=E(1.);#2=E(2.);"), schema, check_where=True)
    assert not [i for i in result if i.code in ("where", "rule")]
    stats = result.where_stats
    assert stats is not None
    assert (stats.rules_total, stats.rules_supported) == (3, 0)
    assert stats.errors == 4  # two domain values (one cached) + two global rules
    assert any("arithmetic error" in r for r in stats.failures)
    assert "0/3 distinct rules evaluated" in str(stats)


def test_products_count_against_the_budget(schema: Schema) -> None:
    it = Interpreter(model_of(DATA, schema="D"), schema, budget=400_000)
    assert it.evaluate("(10 ** 1000) * (10 ** 1000)") == 10**2000
    with pytest.raises(EvalError, match="budget"):
        it.evaluate("(10 ** 3000000) * (10 ** 3000000)")


def test_concatenation_counts_against_the_budget(schema: Schema) -> None:
    it = Interpreter(model_of(DATA, schema="D"), schema, budget=1_000)
    assert it.evaluate("'ab' + 'cd'") == "abcd"
    with pytest.raises(EvalError, match="budget"):
        it.evaluate("[1 : 600] + [2 : 600]")


_SIZES = """
SCHEMA sizes;
ENTITY thing; END_ENTITY;
FUNCTION blank : INTEGER;
  LOCAL a : ARRAY [1:900000] OF INTEGER; END_LOCAL;
  RETURN (1);
END_FUNCTION;
FUNCTION padded : INTEGER;
  LOCAL a : ARRAY [1:900000] OF OPTIONAL INTEGER; END_LOCAL;
  a := [1];
  RETURN (1);
END_FUNCTION;
FUNCTION copies(n : INTEGER) : INTEGER;
  LOCAL l : LIST OF INTEGER := [0 : 5000]; m : LIST OF INTEGER; END_LOCAL;
  REPEAT i := 1 TO n; m := l; END_REPEAT;
  RETURN (1);
END_FUNCTION;
END_SCHEMA;
"""


@pytest.mark.parametrize("expr", ["blank()", "padded()", "copies(100)"])
def test_array_space_and_copies_count_against_the_budget(expr: str) -> None:
    schema = Schema.from_express(_SIZES)
    it = Interpreter(model_of("#1=THING();", schema="SIZES"), schema, budget=100_000)
    assert it.evaluate("copies(1)") == 1
    with pytest.raises(EvalError, match="budget"):
        it.evaluate(expr)
