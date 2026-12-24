r"""ISO 10303-11 clauses 15 and 16 (built-in functions and procedures).

Each rule is checked where it can be broken:

- in a schema (`check_semantics`): each prototype's parameter types and
  result type, shared type labels (`NVL`'s GEN1, `VALUE_IN`'s GEN), the
  "Conditions" of ACOS, ASIN, ATAN, LOG, LOG2, LOG10, SQRT, INSERT and
  REMOVE on constant arguments, `NVL`'s substitute (15.18 b), INSERT and
  REMOVE's `VAR` list;
- at run time (`Interpreter`): every function on the clause's examples,
  `?` in and out (clause 15's opening rule and its stated exceptions:
  EXISTS, NVL, ROLESOF, TYPEOF, USEDIN, VALUE_IN, VALUE_UNIQUE; clause
  16's), FORMAT on Tables 20-22, the bounds functions on 15.10's nested
  aggregate, TYPEOF's examples, INSERT and REMOVE; Hypothesis oracles for
  VALUE, ODD, ABS, FORMAT, VALUE_IN/VALUE_UNIQUE, INSERT/REMOVE and the
  bounds functions;
- in instance data (`validate`): NVL's example, USEDIN's rule example,
  ROLESOF, TYPEOF of an unset attribute, VALUE of identifiers.

Rules come in pairs - a violation and the nearest legal text. The errors in
the clause's examples are pinned in `test_errors_in_the_standards_examples`
and `test_format_tables`.

Readings adopted where the clause is open or self-contradictory:

- A violated "Conditions" (ACOS(2.0), LOG(0), ATAN(0, 0), INSERT/REMOVE
  outside the list, an indeterminate NVL substitute) is an error: in a
  schema when the arguments are constant, an `EvalError` at run time.
- 15.9.1 says the width of a symbolic format "shall be ... greater than
  two" but at least two for type I: widths below 3 are refused. Its text
  makes the first character the sign (a space for a positive number);
  Table 20 drops that space when the width is full (`'1.23E+02'` for 8.2E):
  where the two disagree FORMAT raises `EvalError`. Rounding ties raise
  (no rule is given). In a picture, `+`, `-` and parentheses keep their
  position; a separator with no digit before it is blank; one kind of
  separator appearing twice (`'#,###,###'`) is refused, since 15.9.2 calls
  a lone separator the decimal character.
- VALUE reads 7.5's literals only (`'1e3'` and `'.5'` are `?`); a sign or
  blanks around a literal (`'-5'`, `' 20'`) raise `EvalError`, the strict
  reading (`?`) being doubtful.
- "Exact results": SIN, COS and TAN return 0.0 within rounding error of
  zero, and TAN is `?` where COS is (odd multiples of pi/2).
- ROLESOF of a constructed value raises `EvalError` (15.20's example counts
  roles in other local values, which are not tracked). Names compare without
  their schema prefix (as for TYPEOF), so a role or type reached through
  several schemas counts once.
- TYPEOF reports the defined type a value belongs to by declaration: of a
  variable, a function result, an attribute - not of a formal parameter
  (NOTE 2); an `AS` alias adds the name in each schema (15.25 b 4).
"""

from __future__ import annotations

import math
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import (
    UNKNOWN,
    Agg,
    Bits,
    EvalError,
    Interpreter,
    NameSet,
    Typed,
)

from support import model_of

# -- schema (static) -------------------------------------------------------------------

HEAD = """
ENTITY point; x : REAL; END_ENTITY;
ENTITY circle; centre : point; END_ENTITY;
"""

#: The parameters every static case may use.
PARAMS = (
    "n : INTEGER; r : REAL; s : STRING; b : BINARY; p : point; l : LIST OF INTEGER;"
    " st : SET OF INTEGER; lg : LOGICAL; bo : BOOLEAN; nu : NUMBER;"
    " ss : SET OF STRING; bg : BAG OF circle; a : ARRAY [1:3] OF INTEGER"
)


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _in(body: str) -> list[tuple[str, str]]:
    """Findings of statements in a function."""
    function = f"FUNCTION t1 ({PARAMS}) : INTEGER; {body} RETURN (0); END_FUNCTION;"
    return _findings(f"SCHEMA s;{HEAD}{function} END_SCHEMA;")


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # the prototypes' parameter types ...
        ("n := ABS('x');", "type", "argument 1 of ABS needs NUMBER, not STRING"),
        ("r := LOG('x');", "type", "argument 1 of LOG needs NUMBER, not STRING"),
        ("n := BLENGTH('01');", "type", "argument 1 of BLENGTH needs BINARY"),
        ("n := LENGTH(%1);", "type", "argument 1 of LENGTH needs STRING, not BINARY"),
        ("s := FORMAT('x', '7I');", "type", "argument 1 of FORMAT needs NUMBER"),
        ("s := FORMAT(1, 7);", "type", "argument 2 of FORMAT needs STRING"),
        ("n := HIBOUND(n);", "type", "argument 1 of HIBOUND needs AGGREGATE"),
        ("n := SIZEOF(s);", "type", "argument 1 of SIZEOF needs AGGREGATE"),
        ("n := LOINDEX(p);", "type", "argument 1 of LOINDEX needs AGGREGATE"),
        ("lg := ODD('a');", "type", "argument 1 of ODD needs NUMBER, not STRING"),
        ("ss := ROLESOF(1);", "type", "argument 1 of ROLESOF needs ENTITY"),
        ("bg := USEDIN(1, '');", "type", "argument 1 of USEDIN needs ENTITY"),
        ("bg := USEDIN(p, 1);", "type", "argument 2 of USEDIN needs STRING"),
        ("nu := VALUE(1);", "type", "argument 1 of VALUE needs STRING"),
        ("lg := VALUE_IN(1, 1);", "type", "argument 1 of VALUE_IN needs AGGREGATE"),
        ("lg := VALUE_UNIQUE(1);", "type", "argument 1 of VALUE_UNIQUE needs"),
        # ... and their results
        ("s := ABS(1);", "type", "assignment: INTEGER is not compatible with STRING"),
        ("n := EXISTS(n);", "type", "BOOLEAN is not compatible with INTEGER"),
        ("n := ODD(3);", "type", "LOGICAL is not compatible with INTEGER"),
        ("n := TYPEOF(n);", "type", "SET OF STRING is not compatible with INTEGER"),
        ("n := ROLESOF(p);", "type", "SET OF STRING is not compatible with INTEGER"),
        ("s := VALUE('1');", "type", "NUMBER is not compatible with STRING"),
        ("s := NVL(r, 0.0);", "type", "REAL is not compatible with STRING"),
        ("p := USEDIN(p, 'S.CIRCLE.CENTRE');", "type", "BAG OF CIRCLE is not"),
        # 15.18: V and SUBSTITUTE share GEN1; the substitute is never ?
        ("n := NVL(n, 'x');", "type", "type label gen1 stands for INTEGER (9.5.3.4 b)"),
        (
            "r := NVL(r, ?);",
            "value",
            "the SUBSTITUTE of NVL shall not be indeterminate",
        ),
        # 15.28 b: V is compatible with the base type of C
        (
            "lg := VALUE_IN(l, 'x');",
            "type",
            "type label gen stands for INTEGER (15.28 b)",
        ),
        # Conditions, on constant arguments
        ("r := ACOS(2.0);", "value", "ACOS(2.0): the cosine shall be in [-1.0, 1.0]"),
        ("r := ASIN(-1.5);", "value", "ASIN(-1.5): the sine shall be in [-1.0, 1.0]"),
        ("r := ATAN(0, 0);", "value", "ATAN(0, 0): V1 and V2 shall not both be zero"),
        ("r := LOG(0);", "value", "LOG(0): the argument shall be greater than 0.0"),
        ("r := LOG2(0.0);", "value", "LOG2(0.0): the argument shall be greater"),
        ("r := LOG10(-5);", "value", "LOG10(-5): the argument shall be greater"),
        ("r := SQRT(-1);", "value", "SQRT(-1): the argument shall not be negative"),
        ("r := SQRT(1 - 2);", "value", "SQRT(-1): the argument shall not be negative"),
        # an INTEGER parameter: no fraction (8.1.3)
        ("lg := ODD(1.5);", "value", "argument 1 of ODD: 1.5 is not an INTEGER"),
        # 16.1, 16.2: a LIST variable, an element of its type, a position
        ("INSERT(st, 1, 0);", "type", "argument 1 of INSERT needs a LIST, not SET"),
        ("REMOVE(a, 1);", "type", "argument 1 of REMOVE needs a LIST, not ARRAY"),
        ("INSERT(l, 'x', 0);", "type", "argument 2 of INSERT: STRING is not"),
        ("INSERT([1], 1, 0);", "illegal", "argument 1 of INSERT is a VAR parameter"),
        ("REMOVE(l);", "illegal", "REMOVE takes 2 argument(s), not 1"),
        ("REMOVE(l, 'x');", "type", "argument 2 of REMOVE needs NUMBER, not STRING"),
        ("INSERT(l, 1, -1);", "value", "INSERT position -1: the condition is 0 <= P"),
        ("REMOVE(l, 0);", "value", "REMOVE position 0: the condition is 1 <= P"),
        ("INSERT(l, 1, 1.5);", "value", "argument 3 of INSERT: 1.5 is not an INTEGER"),
        # a built-in's arity
        ("r := ATAN(1.0);", "illegal", "ATAN takes 2 argument(s), not 1"),
        ("n := SIZEOF(l, l);", "illegal", "SIZEOF takes 1 argument(s), not 2"),
    ],
)
def test_builtin_violations(body: str, code: str, fragment: str) -> None:
    """Each rule broken once: exactly one finding."""
    found = _in(body)
    assert len(found) == 1, found
    assert found[0][0] == code
    assert fragment in found[0][1]


@pytest.mark.parametrize(
    "body",
    [
        # the nearest legal text of the violations
        "n := ABS(-10); r := ABS(-1.5); nu := ABS(nu); n := ABS(r);",
        "r := ACOS(0.3) + ASIN(-1.0) + ATAN(-5.5, 3.0) + ATAN(1, 0) + COS(0.5);",
        "r := EXP(10) + LOG(4.5) + LOG2(8) + LOG10(10) + SIN(PI) + SQRT(0) + TAN(0.0);",
        "r := LOG(r); r := SQRT(n); r := ATAN(n, 0);",  # not constants: run time
        "n := BLENGTH(%01010010); n := LENGTH('abc') + LENGTH(\"0000795E00006238\");",
        "bo := EXISTS(?); bo := EXISTS(p); s := FORMAT(10, '+7I'); s := FORMAT(r, '');",
        "n := HIBOUND(a) + HIINDEX(l) + LOBOUND(st) + LOINDEX(a) + SIZEOF(st);",
        "r := NVL(r, 0.0); n := NVL(n, 0); p := NVL(p, p); r := NVL(r, n);",
        "lg := ODD(121); lg := ODD(n); lg := ODD(4.0);",
        "ss := ROLESOF(p); ss := TYPEOF(n); ss := TYPEOF(?);",
        "bg := USEDIN(p, 'S.CIRCLE.CENTRE'); bg := USEDIN(p, '');",
        "nu := VALUE('1.234'); n := VALUE('20'); nu := VALUE('abc');",
        "lg := VALUE_IN(l, 1); lg := VALUE_IN(l, ?); lg := VALUE_UNIQUE(l);",
        "INSERT(l, 1, 0); INSERT(l, 1, SIZEOF(l)); REMOVE(l, 1); REMOVE(l, n);",
        "INSERT(l, ?, 0); REMOVE(l, ?);",
    ],
)
def test_builtins_legal(body: str) -> None:
    """Every built-in used as its prototype says checks clean."""
    assert _in(body) == []


# -- the standard's examples -----------------------------------------------------------

_BOUNDS = """
LOCAL
  a : ARRAY[-3:19] OF SET[2:4] OF LIST[0:?] OF INTEGER;
  h1, h2, h3 : INTEGER;
END_LOCAL;
  a[-3][1][1] := 2; -- places a value in the list
  h1 := HIBOUND(a); -- =19 (upper bound of array)
  h2 := HIBOUND(a[-3]); -- = 4 (upper bound of set)
  h3 := HIBOUND(a[-3][1]); -- = ? (upper bound of list (unbounded))
"""

_ROLESOF = """
SCHEMA that_schema;
ENTITY point;
  x, y, z : REAL;
END_ENTITY;
ENTITY line;
  start,
  end : point;
END_ENTITY;
END_SCHEMA;
"""

_CLEAN_EXAMPLES = {
    "15.5": "SCHEMA s; FUNCTION f : NUMBER; LOCAL n : NUMBER; x : BINARY := %01010010 ;"
    " END_LOCAL; n := BLENGTH ( x ); RETURN (n); END_FUNCTION; END_SCHEMA;",
    "15.12": "SCHEMA s; FUNCTION f : NUMBER; LOCAL n : NUMBER; x1 : STRING := 'abc';"
    ' x2 : STRING := "0000795E00006238"; END_LOCAL; n := LENGTH ( x1 );'
    " n := LENGTH ( x2 ); RETURN (n); END_FUNCTION; END_SCHEMA;",
    "15.18": "SCHEMA s; ENTITY unit_vector; x, y : REAL; z : OPTIONAL REAL;"
    " WHERE x**2 + y**2 + NVL(z, 0.0)**2 = 1.0; END_ENTITY; END_SCHEMA;",
    # `b` is not declared in the example
    "15.22": "SCHEMA s; TYPE b = INTEGER; END_TYPE; FUNCTION f : NUMBER;"
    " LOCAL n : NUMBER; y : ARRAY[2:5] OF b; END_LOCAL; n := SIZEOF (y);"
    " RETURN (n); END_FUNCTION; END_SCHEMA;",
    "15.25": "SCHEMA this_schema; TYPE mylist = LIST [1 : 20] OF REAL; END_TYPE;"
    " FUNCTION f : LOGICAL; LOCAL lst : mylist; END_LOCAL;"
    " RETURN ((TYPEOF (lst) = ['THIS_SCHEMA.MYLIST', 'LIST'])"
    " AND (TYPEOF (lst [17]) = ['REAL', 'NUMBER'])); END_FUNCTION; END_SCHEMA;",
    "15.28-29": "SCHEMA s; ENTITY point; x, y, z : REAL; END_ENTITY;"
    " FUNCTION f : LOGICAL; LOCAL points : SET OF point; END_LOCAL;"
    " IF VALUE_IN(points, point(0.0, 0.0, 0.0)) THEN RETURN (TRUE); END_IF;"
    " IF VALUE_UNIQUE(points) THEN RETURN (FALSE); END_IF; RETURN (?);"
    " END_FUNCTION; END_SCHEMA;",
}

#: 15.26's rule, `vector` declared (the example leaves it out).
USEDIN_EXAMPLE = """
SCHEMA this_schema;
ENTITY point; x, y, z : REAL; END_ENTITY;
ENTITY vector; a, b, c : REAL; END_ENTITY;
ENTITY circle; centre : point; axis : vector; radius : REAL; END_ENTITY;
RULE example FOR (point);
LOCAL
  circles : SET OF circle := []; -- an empty set of circle
END_LOCAL;
REPEAT i := LOINDEX(point) TO HIINDEX(point);
  circles := circles +
             USEDIN(point[i],'THIS_SCHEMA.CIRCLE.CENTRE');
END_REPEAT;
WHERE R1 : SIZEOF(
             QUERY(                 -- start query
               at_zero <* circles | -- get all points
               (at_zero.centre = point(0.0, 0.0, 0.0)) -- at 0,0,0
             )
           ) >= 1; -- at least one
END_RULE;
END_SCHEMA;
"""


@pytest.mark.parametrize("clause", sorted(_CLEAN_EXAMPLES))
def test_examples_check_clean(clause: str) -> None:
    """The examples as written (gaps filled) have no findings."""
    assert _findings(_CLEAN_EXAMPLES[clause]) == []


def test_usedin_example_checks_clean() -> None:
    assert _findings(USEDIN_EXAMPLE) == []


def test_errors_in_the_standards_examples() -> None:
    """The errors in clause 15's examples."""
    # 15.10, 15.11, 15.13, 15.17: a[-3] is a SET, whose elements cannot be
    # assigned (13.3.2) - and a[-3] is not initialised either
    found = _findings(
        f"SCHEMA s; FUNCTION f : INTEGER; {_BOUNDS} RETURN (h1); END_FUNCTION;"
        " END_SCHEMA;"
    )
    assert found == [
        (
            "illegal",
            "cannot assign to an element of SET[2:4] OF LIST[0:?] OF INTEGER: only "
            "of an ARRAY, BINARY, LIST or STRING (13.3.2)",
        )
    ]
    # 15.20: END is a reserved word, no attribute name
    assert _findings(_ROLESOF)[0] == ("syntax", "expected an identifier, found 'end'")


# -- run time --------------------------------------------------------------------------

INTERP = r"""
SCHEMA d;
TYPE mylist = LIST [1:20] OF REAL; END_TYPE;
TYPE label = STRING; END_TYPE;
TYPE name = label; END_TYPE;
ENTITY point; x, y, z : REAL; END_ENTITY;
FUNCTION bounds (k : INTEGER) : INTEGER;
-- 15.10's aggregate, with a[-3] given a value a SET may hold
LOCAL a : ARRAY [-3:19] OF SET [2:4] OF LIST [0:?] OF INTEGER; END_LOCAL;
a[-3] := [[2], [3]];
CASE k OF
  1 : RETURN (HIBOUND(a)); 2 : RETURN (HIBOUND(a[-3])); 3 : RETURN (HIBOUND(a[-3][1]));
  4 : RETURN (HIINDEX(a)); 5 : RETURN (HIINDEX(a[-3])); 6 : RETURN (HIINDEX(a[-3][1]));
  7 : RETURN (LOBOUND(a)); 8 : RETURN (LOBOUND(a[-3])); 9 : RETURN (LOBOUND(a[-3][1]));
  10 : RETURN (LOINDEX(a)); 11 : RETURN (LOINDEX(a[-3]));
  12 : RETURN (LOINDEX(a[-3][1]));
  13 : RETURN (SIZEOF(a)); 14 : RETURN (SIZEOF(a[-3]));
END_CASE;
RETURN (0);
END_FUNCTION;
FUNCTION unbounded (k : INTEGER) : INTEGER;
LOCAL l : LIST OF INTEGER := [1, 2]; b : BAG [3:?] OF INTEGER := [1, 2, 3]; END_LOCAL;
CASE k OF
  1 : RETURN (LOBOUND(l)); 2 : RETURN (HIBOUND(l));
  3 : RETURN (LOBOUND(b)); 4 : RETURN (HIBOUND(b));
  5 : RETURN (HIINDEX(b)); 6 : RETURN (LOINDEX(b));
END_CASE;
RETURN (0);
END_FUNCTION;
FUNCTION blen : INTEGER;
LOCAL x : BINARY := %01010010; END_LOCAL;
RETURN (BLENGTH(x));
END_FUNCTION;
FUNCTION sizes : INTEGER;
LOCAL y : ARRAY [2:5] OF INTEGER; END_LOCAL;
RETURN (SIZEOF(y));
END_FUNCTION;
FUNCTION lst_types (k : INTEGER) : SET OF STRING;
LOCAL lst : mylist := [0.5:17]; s : name := 'n'; END_LOCAL;
CASE k OF
  1 : RETURN (TYPEOF(lst));
  2 : RETURN (TYPEOF(lst[17]));
  3 : RETURN (TYPEOF(s));
  4 : RETURN (passed(s));
  5 : RETURN (passed('n'));
END_CASE;
RETURN ([]);
END_FUNCTION;
FUNCTION passed (v : label) : SET OF STRING;
RETURN (TYPEOF(v));
END_FUNCTION;
FUNCTION named (v : STRING) : name;
RETURN (v);
END_FUNCTION;
FUNCTION list_op (k : INTEGER) : LIST OF INTEGER;
LOCAL l : LIST OF INTEGER := [1, 2]; u : LIST [0:3] OF UNIQUE INTEGER := [1, 2];
  short : LIST [0:2] OF INTEGER := [1, 2]; END_LOCAL;
CASE k OF
  1 : INSERT(l, 9, 0); 2 : INSERT(l, 9, 2); 3 : INSERT(l, 9, 1);
  4 : INSERT(l, ?, 1); 5 : INSERT(l, 9, ?); 6 : REMOVE(l, 1);
  7 : REMOVE(l, 2); 8 : REMOVE(l, ?); 9 : INSERT(l, 9, 3);
  -- positions computed from k: constants are flagged in the schema
  10 : REMOVE(l, k - 7); 11 : REMOVE(l, k - 11); 12 : INSERT(l, 9, k - 13);
  13 : BEGIN INSERT(u, 1, 0); RETURN (u); END;
  14 : BEGIN INSERT(u, 3, 0); RETURN (u); END;
  15 : BEGIN INSERT(short, 3, 0); RETURN (short); END;
END_CASE;
RETURN (l);
END_FUNCTION;
FUNCTION not_a_list (s : AGGREGATE OF INTEGER) : INTEGER;
-- s is a SET at run time: the schema cannot see it
INSERT(s, 2, 0);
RETURN (0);
END_FUNCTION;
FUNCTION a_set (s : SET OF INTEGER) : SET OF INTEGER; RETURN (s); END_FUNCTION;
FUNCTION constructed : SET OF STRING;
RETURN (ROLESOF(point(0.0, 0.0, 0.0)));
END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    """An interpreter over the fixture schema (which checks clean)."""
    schema = Schema.from_express(INTERP)
    assert schema.check() == []
    return Interpreter(model_of("#1=POINT(0.,0.,0.);", schema="D"), schema)


def _value(v: object) -> object:
    """A runtime value as plain Python: defined types, aggregates and sets."""
    while isinstance(v, Typed):
        v = v.value
    if isinstance(v, NameSet):
        return set(map(str, v.items))
    return v.items if isinstance(v, Agg) else v


def _approx(expected: float) -> object:
    """The examples print truncated digits (`1.266103...`)."""
    return pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # each function's example ...
        ("ABS(-10)", 10),
        ("ACOS(0.3)", _approx(1.266103)),
        ("ASIN(0.3)", _approx(3.04692e-1)),
        ("ATAN(-5.5, 3.0)", _approx(-1.071449)),
        ("blen()", 8),
        ("COS(0.5)", _approx(8.77582e-1)),
        ("EXP(10)", _approx(2.202646e4)),
        ("LENGTH('abc')", 3),
        ('LENGTH("0000795E00006238")', 2),
        ("LOG(4.5)", _approx(1.504077)),
        ("LOG2(8)", 3.0),
        ("LOG10(10)", 1.0),
        ("ODD(121)", True),
        ("SIN(PI)", 0.0),
        ("sizes()", 4),
        ("SQRT(121)", 11.0),
        ("TAN(0.0)", 0.0),
        ("VALUE('1.234')", 1.234),
        ("VALUE('20')", 20),
        ("VALUE('abc')", None),
        # ... and what the text says beyond them
        ("ABS(-1.5)", 1.5),
        ("ATAN(1, 0)", math.pi / 2),  # "pi/2 or -pi/2 depending on V1"
        ("ATAN(-1, 0.0)", -math.pi / 2),
        ("COS(PI / 2)", 0.0),  # exact results
        ("TAN(PI / 2)", None),  # nπ/2, n odd
        ("TAN(-3 * PI / 2)", None),
        ("ODD(0)", False),  # "Zero is not odd"
        ("ODD(-3)", True),  # -3 MOD 2 = 1
        ("ODD(4.0)", False),
        ("LOG(CONST_E)", 1.0),
        ("SQRT(0)", 0.0),
        ("NVL(?, 1)", 1),
        ("NVL(2, ?)", 2),
        ("NVL(2, 3)", 2),
        ("EXISTS(?)", False),
        ("EXISTS(0)", True),
        ("VALUE('5.')", 5.0),
        ("VALUE('1.e3')", 1000.0),
        ("VALUE('1.5E-2')", 0.015),
        ("VALUE('1e3')", None),  # no decimal point: no real literal (7.5.3)
        ("VALUE('.5')", None),
        ("VALUE('inf')", None),
        ("VALUE('1_000')", None),
        ("VALUE('')", None),
        ("VALUE_IN([1, 2], 2)", True),
        ("VALUE_IN([1, ?], 1)", True),  # b before c
        ("VALUE_IN([1, ?], 2)", UNKNOWN),
        ("VALUE_IN([1, 2], 3)", False),
        ("VALUE_IN([point(1.0, 2.0, 3.0)], point(1.0, 2.0, 3.0))", True),
        ("VALUE_UNIQUE([1, 2])", True),
        ("VALUE_UNIQUE([1, 1, ?])", False),  # b before c
        ("VALUE_UNIQUE([1, ?])", UNKNOWN),
        ("VALUE_UNIQUE([?])", UNKNOWN),
        ("VALUE_UNIQUE([])", True),
        ("VALUE_UNIQUE([point(1.0, 2.0, 3.0), point(1.0, 2.0, 3.0)])", False),
        # clause 15: a ? argument gives ?, except where a function says
        ("ABS(?)", None),
        ("ATAN(?, 1)", None),
        ("BLENGTH(?)", None),
        ("FORMAT(?, '7I')", None),
        ("HIBOUND(?)", None),
        ("LENGTH(?)", None),
        ("ODD(?)", None),
        ("SIN(?)", None),
        ("TAN(?)", None),
        ("SIZEOF(?)", None),
        ("VALUE(?)", None),
        ("NVL(?, 0.0)", 0.0),
        ("TYPEOF(?)", set()),  # 15.25 a
        ("ROLESOF(?)", set()),  # 15.20
        ("USEDIN(?, '')", []),  # 15.26
        ("USEDIN(point(1.0, 2.0, 3.0), ?)", []),
        ("VALUE_IN(?, 1)", UNKNOWN),  # 15.28 a
        ("VALUE_IN([1], ?)", UNKNOWN),
        ("VALUE_UNIQUE(?)", UNKNOWN),  # 15.29 a
        # USEDIN: an unknown or malformed role finds nothing
        ("USEDIN(point(1.0, 2.0, 3.0), '')", []),
        ("USEDIN(point(1.0, 2.0, 3.0), 'D.NOTHING.HERE')", []),
        ("USEDIN(point(1.0, 2.0, 3.0), 'x')", []),
    ],
)
def test_runtime_values(it: Interpreter, expression: str, expected: object) -> None:
    """Each function on its example, the text's rules and `?`."""
    assert _value(it.evaluate(expression)) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        # Conditions
        ("ACOS(2.0)", r"ACOS\(2.0\): the cosine shall be in \[-1.0, 1.0\] \(15.2\)"),
        ("ASIN(-1.01)", r"ASIN\(-1.01\): the sine shall be in"),
        ("ATAN(0, 0)", r"V1 and V2 shall not both be zero \(15.4\)"),
        ("LOG(0)", r"LOG\(0\): the argument shall be greater than 0.0 \(15.14\)"),
        ("LOG2(-1)", r"LOG2\(-1\): the argument shall be greater than 0.0"),
        ("LOG10(0.0)", r"LOG10\(0.0\): the argument shall be greater than 0.0"),
        ("SQRT(-1)", r"SQRT\(-1\): the argument shall not be negative \(15.23\)"),
        ("NVL(?, ?)", r"the SUBSTITUTE of NVL shall not be indeterminate"),
        ("ODD(1.5)", "ODD needs an INTEGER"),
        # values of the wrong type
        ("ABS('x')", "ABS needs a number"),
        ("BLENGTH('1')", "BLENGTH needs a BINARY"),
        ("LENGTH(1)", "LENGTH needs a STRING"),
        ("SIZEOF(1)", "SIZEOF needs an aggregate"),
        ("VALUE(1)", "VALUE needs a STRING"),
        ("TAN('x')", "TAN needs a number"),
        ("ROLESOF(1)", "ROLESOF needs an entity instance"),
        # VALUE of a sign or blanks around a literal: not judged
        ("VALUE('-5')", r"not a literal as written \(7.5\)"),
        ("VALUE(' 20')", r"not a literal as written \(7.5\)"),
        # roles among local values are not tracked
        ("constructed()", "ROLESOF of a constructed entity value"),
    ],
)
def test_runtime_errors(it: Interpreter, expression: str, message: str) -> None:
    """Conditions broken and arguments of the wrong type stop the evaluation."""
    with pytest.raises(EvalError, match=message):
        it.evaluate(expression)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        # 15.10-15.13, 15.17, 15.22 on the examples' aggregate
        (1, 19),  # HIBOUND of the ARRAY: its upper index
        (2, 4),  # ... of the SET: its declared upper bound
        (3, None),  # ... of the LIST [0:?]: ?
        (4, 19),  # HIINDEX of the ARRAY: its upper index
        (5, 2),  # ... of the SET: its size (the example has 1: invalid, 15.11)
        (6, 1),  # ... of the LIST: its size
        (7, -3),  # LOBOUND of the ARRAY: its lower index
        (8, 2),  # ... of the SET: its declared lower bound
        (9, 0),  # ... of the LIST
        (10, -3),  # LOINDEX of the ARRAY
        (11, 1),  # ... of a SET or LIST: 1
        (12, 1),
        (13, 23),  # SIZEOF of the ARRAY: its declared size
        (14, 2),  # ... of the SET: its elements
    ],
)
def test_bounds_functions(it: Interpreter, k: int, expected: int | None) -> None:
    """15.10's nested aggregate, a[-3] given a value its SET [2:4] may hold."""
    assert it.evaluate(f"bounds({k})") == expected


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, 0),  # no lower bound declared: 0 (15.13 b)
        (2, None),  # no upper bound declared: ? (15.10 b)
        (3, 3),
        (4, None),  # declared ?: ?
        (5, 3),
        (6, 1),
    ],
)
def test_bounds_not_declared(it: Interpreter, k: int, expected: int | None) -> None:
    assert it.evaluate(f"unbounded({k})") == expected


def test_typeof(it: Interpreter) -> None:
    """15.25: the types a value belongs to, by declaration and as instance."""
    # EXAMPLE 1
    assert _value(it.evaluate("lst_types(1)")) == {"D.MYLIST", "LIST"}
    assert _value(it.evaluate("lst_types(2)")) == {"REAL", "NUMBER"}
    # a defined type based on another: both, and the simple type (b 1)
    assert _value(it.evaluate("lst_types(3)")) == {"D.NAME", "D.LABEL", "STRING"}
    # NOTE 2: a formal parameter does not add its type
    assert _value(it.evaluate("lst_types(4)")) == {"D.NAME", "D.LABEL", "STRING"}
    assert _value(it.evaluate("lst_types(5)")) == {"STRING"}
    # a function result is of its declared type
    assert _value(it.evaluate("TYPEOF(named('x'))")) == {"D.NAME", "D.LABEL", "STRING"}
    # the comparison of the example
    assert it.evaluate("TYPEOF(lst_types(1)) = ['SET']") is True
    assert it.evaluate("lst_types(1) = ['D.MYLIST', 'LIST']") is True
    assert it.evaluate("'THIS_SCHEMA.MYLIST' IN lst_types(1)") is True  # no prefix


def test_typeof_through_an_interface() -> None:
    """15.25 EXAMPLE 2: a renamed type is named in both schemas."""
    schema = Schema.from_express(
        """
        SCHEMA this_schema;
        TYPE mylist = LIST [1 : 20] OF REAL; END_TYPE;
        END_SCHEMA;
        SCHEMA another_schema;
        REFERENCE FROM this_schema (mylist AS hislist);
        FUNCTION f : SET OF STRING;
        LOCAL lst : hislist := [1.0]; END_LOCAL;
        RETURN (TYPEOF(lst));
        END_FUNCTION;
        END_SCHEMA;
        """
    )
    assert schema.check() == []
    it = Interpreter(model_of("", schema="ANOTHER_SCHEMA"), schema)
    assert it.evaluate("SIZEOF(f())") == 3
    for name in ("ANOTHER_SCHEMA.HISLIST", "THIS_SCHEMA.MYLIST", "LIST"):
        assert it.evaluate(f"'{name}' IN f()") is True


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        # 16.1: "the insertion follows the existing element at position P"
        (1, [9, 1, 2]),  # P = 0: first
        (2, [1, 2, 9]),  # P = SIZEOF(L): last
        (3, [1, 9, 2]),
        # 16: not performed with an indeterminate parameter
        (4, [1, 2]),
        (5, [1, 2]),
        (8, [1, 2]),
        # 16.2
        (6, [2]),
        (7, [1]),
    ],
)
def test_list_procedures(it: Interpreter, k: int, expected: list[int]) -> None:
    assert _value(it.evaluate(f"list_op({k})")) == expected


@pytest.mark.parametrize(
    ("k", "message"),
    [
        (9, "INSERT position out of range"),  # 0 <= P <= SIZEOF(L)
        (12, "INSERT position out of range"),
        (10, "REMOVE position out of range"),  # 1 <= P <= SIZEOF(L)
        (11, "REMOVE position out of range"),
        # the list keeps its declared type
        (13, r"a LIST OF UNIQUE has a duplicate"),
        (15, r"3 elements are outside LIST \[0:2\]"),
    ],
)
def test_list_procedure_errors(it: Interpreter, k: int, message: str) -> None:
    with pytest.raises(EvalError, match=message):
        it.evaluate(f"list_op({k})")


def test_list_procedures_take_a_list(it: Interpreter) -> None:
    assert _value(it.evaluate("list_op(14)")) == [3, 1, 2]
    with pytest.raises(EvalError, match=r"INSERT needs a LIST \(16.1, 16.2\)"):
        it.evaluate("not_a_list(a_set([1]))")


# -- FORMAT ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("number", "fmt", "display"),
    [
        # Table 20, the rows 15.9.1's text agrees with
        ("10", "+7I", "    +10"),
        ("10", "+07I", "+000010"),
        ("10", "10.3E", " 1.000E+01"),
        ("32.777", "6I", "    33"),
        # Table 22
        ("10", "###", " 10"),
        ("10", "(###)", "  10 "),
        ("-10", "(###)", "( 10)"),
        ("7123.456", "###,###.##", "  7,123.46"),
        ("7123.456", "###.###,##", "  7.123,46"),
        # 15.9.1's text beyond the tables
        ("-10", "7I", "    -10"),
        ("0", "+7I", "      0"),  # with +, a space for zero
        ("10", "07I", " 000010"),  # the sign first, then zeros
        ("123.456789", "8.2F", "  123.46"),  # Table 20 prints ' 123.46'
        ("123.456789", "9F", "   123.46"),  # F: two decimals by default
        ("-123.456789", "08.2E", "-0.12E+03"),  # Table 20 prints '0.12E+02'
        ("-9.876E123", "8.2E", "-9.88E+123"),  # wider than 8, exponent of 3
        ("9.996", "10.2E", "  1.00E+01"),  # rounding carries into the exponent
        ("0", "10.2E", "  0.00E+00"),
        ("0.001234", "+10.2E", " +1.23E-03"),
        ("-12345", "3I", "-12345"),  # too wide: as many characters as needed
        # 15.9.3: the standard representations
        ("10", "", "     10"),
        ("1.5", "", "   1.5E+00"),
        # pictures: signs keep their place, blanks for missing digits
        ("5", "+###", "+  5"),
        ("-5", "+###", "-  5"),
        ("-5", "###-", "  5-"),
        ("5", "###-", "  5 "),
        ("0.5", "##.##", " 0.50"),
        ("123.4", "###,###.##", "    123.40"),
        ("12", "Nr ###", "Nr  12"),
        ("-5.5", "##.#-", " 5.5-"),
    ],
)
def test_format(it: Interpreter, number: str, fmt: str, display: str) -> None:
    """15.9, Tables 20 and 22 (see the module docstring for the readings)."""
    assert it.evaluate(f"FORMAT({number}, '{fmt}')") == display


@pytest.mark.parametrize(
    ("number", "fmt", "message"),
    [
        # Table 20's 8.2E rows drop the sign's space the text requires
        ("123.456789", "8.2E", "15.9.1 and Table 20 disagree"),
        ("9.876E123", "8.2E", "15.9.1 and Table 20 disagree"),
        ("123.456789", "08.2E", "15.9.1 and Table 20 disagree"),
        # formats 15.9.1 forbids
        ("1", "2I", r"the width shall be at least 3"),
        ("1", "3F", r"the width shall be at least 4"),
        ("1", "6.1E", r"the width shall be at least 7"),
        ("1", "7.1I", r"type I takes no decimals"),
        ("1", "7.0F", r"decimals shall be positive"),
        ("1", "9E", r"type E needs its decimals"),
        # no rounding rule is given for ties
        ("2.5", "6I", "halfway between two roundings"),
        ("2.675", "8.2F", "halfway between two roundings"),
        ("0.125", "##.##", "halfway between two roundings"),
        # pictures 15.9.2 leaves open
        ("1", "abc", "neither a symbolic format nor a picture"),
        ("-5", "###", "no place for the sign"),
        ("1234", "##", "does not fit the picture"),
        ("1", "#,###,###", "separators 15.9.2 does not interpret"),
        ("1", "#,##.#.#", "two decimal characters"),
    ],
)
def test_format_errors(it: Interpreter, number: str, fmt: str, message: str) -> None:
    with pytest.raises(EvalError, match=message):
        it.evaluate(f"FORMAT({number}, '{fmt}')")


def test_format_tables() -> None:
    """The rows of Table 20 that are wrong whichever reading is taken."""
    # '8.2F' gives 8 characters; the table prints 7
    assert len(" 123.46") == 7
    # '08.2E': 0.12E+02 is 12, not 123.456789 (a zero-led mantissa needs E+03)
    assert float("0.12E+02") != pytest.approx(123.456789, rel=0.01)


# -- Hypothesis oracles ----------------------------------------------------------------

_INTERP_CACHE: dict[str, Interpreter] = {}


def _bare() -> Interpreter:
    if "it" not in _INTERP_CACHE:
        schema = Schema.from_express(INTERP)
        _INTERP_CACHE["it"] = Interpreter(model_of("", schema="D"), schema)
    return _INTERP_CACHE["it"]


@settings(max_examples=150, deadline=None)
@given(st.text(alphabet="0123456789.eE+- x", max_size=8))
def test_value_reads_literals(text: str) -> None:
    """15.27: a 7.5 literal gives its number, anything else ? (or is refused)."""
    it = _bare()
    literal = re.fullmatch(r"\d+(\.\d*([eE][+-]?\d+)?)?", text)
    signed = re.fullmatch(r"\s*[+-]?\s*\d+(\.\d*([eE][+-]?\d+)?)?\s*", text)
    if literal is None and signed is not None:
        with pytest.raises(EvalError):
            it.evaluate(f"VALUE('{text}')")
        return
    value = it.evaluate(f"VALUE('{text}')")
    if literal is None:
        assert value is None
    elif literal.group(1) is None:
        assert value == int(text) and isinstance(value, int)
    else:
        assert value == float(text) and isinstance(value, float)


@settings(max_examples=100, deadline=None)
@given(st.integers(-(10**6), 10**6))
def test_odd_and_abs(n: int) -> None:
    """15.19: TRUE when V MOD 2 = 1; 15.1: the type of V is kept."""
    it = _bare()
    expr = f"({n})"
    assert it.evaluate(f"ODD{expr}") is (n % 2 == 1)
    assert it.evaluate(f"ABS{expr}") == abs(n)
    assert isinstance(it.evaluate(f"ABS{expr}"), int)


@settings(max_examples=100, deadline=None)
@given(st.integers(-(10**8), 10**8), st.integers(3, 12), st.booleans())
def test_format_integers(n: int, width: int, plus: bool) -> None:
    """Symbolic `[+]wI` and a `#` picture against a Python oracle."""
    it = _bare()
    mark = "-" if n < 0 else "+" if plus and n > 0 else " "
    text = mark + str(abs(n))
    fmt = f"{'+' if plus else ''}{width}I"
    if len(text) > width and mark == " ":
        with pytest.raises(EvalError):
            it.evaluate(f"FORMAT({n}, '{fmt}')")
    else:
        assert it.evaluate(f"FORMAT({n}, '{fmt}')") == text.rjust(width)
    picture = "-" + "#" * width
    if len(str(abs(n))) <= width:
        expected = ("-" if n < 0 else " ") + str(abs(n)).rjust(width)
        assert it.evaluate(f"FORMAT({n}, '{picture}')") == expected


_ELEMENT = st.one_of(st.integers(0, 4), st.none())


def _literal(items: list[int | None]) -> str:
    return "[" + ", ".join("?" if x is None else str(x) for x in items) + "]"


@settings(max_examples=150, deadline=None)
@given(st.lists(_ELEMENT, max_size=6), _ELEMENT)
def test_value_in_and_value_unique(items: list[int | None], v: int | None) -> None:
    """15.28 a-d and 15.29 b-d, in their order, against Python."""
    it = _bare()
    known = [x for x in items if x is not None]
    if v is None:
        member: object = UNKNOWN
    elif v in known:
        member = True
    elif None in items:
        member = UNKNOWN
    else:
        member = False
    assert (
        it.evaluate(f"VALUE_IN({_literal(items)}, {'?' if v is None else v})") is member
    )
    if len(set(known)) < len(known):
        unique: object = False
    elif None in items:
        unique = UNKNOWN
    else:
        unique = True
    assert it.evaluate(f"VALUE_UNIQUE({_literal(items)})") is unique


@settings(max_examples=100, deadline=None)
@given(st.lists(st.integers(0, 9), max_size=6), st.integers(-1, 7), st.integers(0, 9))
def test_insert_and_remove(items: list[int], p: int, e: int) -> None:
    """16.1/16.2 against list.insert and del, conditions included."""
    schema = Schema.from_express(
        f"""
        SCHEMA d;
        FUNCTION ins : LIST OF INTEGER;
        LOCAL l : LIST OF INTEGER := {_literal(list(items))}; END_LOCAL;
        INSERT(l, {e}, {p}); RETURN (l);
        END_FUNCTION;
        FUNCTION rem : LIST OF INTEGER;
        LOCAL l : LIST OF INTEGER := {_literal(list(items))}; END_LOCAL;
        REMOVE(l, {p}); RETURN (l);
        END_FUNCTION;
        END_SCHEMA;
        """
    )
    it = Interpreter(model_of("", schema="D"), schema)
    if 0 <= p <= len(items):
        assert _value(it.evaluate("ins()")) == [*items[:p], e, *items[p:]]
    else:
        with pytest.raises(EvalError):
            it.evaluate("ins()")
    if 1 <= p <= len(items):
        assert _value(it.evaluate("rem()")) == items[: p - 1] + items[p:]
    else:
        with pytest.raises(EvalError):
            it.evaluate("rem()")


@settings(max_examples=60, deadline=None)
@given(st.integers(-5, 5), st.integers(0, 6), st.integers(0, 3))
def test_bounds_on_arrays_and_lists(low: int, size: int, n: int) -> None:
    """HIBOUND/HIINDEX/LOBOUND/LOINDEX/SIZEOF of an ARRAY and a LIST."""
    high = low + size
    schema = Schema.from_express(
        f"""
        SCHEMA d;
        FUNCTION f (k : INTEGER) : INTEGER;
        LOCAL a : ARRAY [{low}:{high}] OF INTEGER;
          l : LIST [{n}:?] OF INTEGER := [7:{n + 1}]; END_LOCAL;
        CASE k OF
          1 : RETURN (HIBOUND(a)); 2 : RETURN (HIINDEX(a)); 3 : RETURN (LOBOUND(a));
          4 : RETURN (LOINDEX(a)); 5 : RETURN (SIZEOF(a)); 6 : RETURN (HIBOUND(l));
          7 : RETURN (HIINDEX(l)); 8 : RETURN (LOBOUND(l)); 9 : RETURN (LOINDEX(l));
          10 : RETURN (SIZEOF(l));
        END_CASE;
        RETURN (0);
        END_FUNCTION;
        END_SCHEMA;
        """
    )
    it = Interpreter(model_of("", schema="D"), schema)
    expected = [high, high, low, low, size + 1, None, n + 1, n, 1, n + 1]
    assert [it.evaluate(f"f({k})") for k in range(1, 11)] == expected


@settings(max_examples=60, deadline=None)
@given(st.integers(-40, 40))
def test_trigonometry_is_exact_at_multiples_of_half_pi(k: int) -> None:
    """Exact results (clause 15): zeros at multiples of pi/2, TAN's ?."""
    it = _bare()
    x = f"({k} * PI / 2)"
    sin, cos, tan = (it.evaluate(f"{fn}{x}") for fn in ("SIN", "COS", "TAN"))
    assert sin == (0.0 if k % 2 == 0 else pytest.approx((-1) ** (k // 2 % 2)))
    assert cos == (0.0 if k % 2 else pytest.approx((-1) ** (k // 2 % 2)))
    assert tan == (None if k % 2 else 0.0)


# -- instance data ---------------------------------------------------------------------

DATA = """
SCHEMA d;
TYPE label = STRING; END_TYPE;
ENTITY unit_vector;
  x, y : REAL;
  z : OPTIONAL REAL;
WHERE
  x**2 + y**2 + NVL(z, 0.0)**2 = 1.0;
END_ENTITY;
ENTITY marker; END_ENTITY;
ENTITY holder;
  link : OPTIONAL marker;
WHERE
  wr1 : 'D.MARKER' IN TYPEOF(link);
END_ENTITY;
ENTITY tagged;
  id : label;
WHERE
  wr1 : 0 < VALUE(id);
  wr2 : 'D.LABEL' IN TYPEOF(id);
END_ENTITY;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def data_schema() -> Schema:
    schema = Schema.from_express(DATA)
    assert schema.check() == []
    return schema


@pytest.mark.parametrize(
    ("record", "violated"),
    [
        # 15.18's example
        ("#1=UNIT_VECTOR(0.6,0.8,$);", []),
        ("#1=UNIT_VECTOR(0.6,0.,0.8);", []),
        ("#1=UNIT_VECTOR(0.6,0.6,$);", ["UNIT_VECTOR.WR1"]),
        # 15.25: TYPEOF(?) is the empty set, so membership is FALSE
        ("#1=MARKER();#2=HOLDER(#1);", []),
        ("#1=HOLDER($);", ["HOLDER.wr1"]),
        # 15.27: VALUE of a literal; ? (UNKNOWN) otherwise; a declared label
        ("#1=TAGGED('12');", []),
        ("#1=TAGGED('0');", ["TAGGED.wr1"]),
        ("#1=TAGGED('abc');", []),
        ("#1=TAGGED(' 12');", []),  # not judged
    ],
)
def test_builtins_on_instance_data(
    data_schema: Schema, record: str, violated: list[str]
) -> None:
    found = validate(model_of(record, schema="D"), data_schema, check_where=True)
    assert [i.message.split()[2] for i in found if i.code == "where"] == violated


@pytest.mark.parametrize(
    ("record", "violated"),
    [
        ("#1=POINT(0.,0.,0.);#2=VECTOR(1.,1.,1.);#3=CIRCLE(#1,#2,1.);", False),
        ("#1=POINT(0.,0.,1.);#2=VECTOR(1.,1.,1.);#3=CIRCLE(#1,#2,1.);", True),
        # a point at the origin that is no centre does not count
        (
            "#1=POINT(0.,0.,1.);#2=VECTOR(1.,1.,1.);#3=CIRCLE(#1,#2,1.);"
            "#4=POINT(0.,0.,0.);",
            True,
        ),
    ],
)
def test_usedin_example_on_instance_data(record: str, violated: bool) -> None:
    """15.26's rule: some circle is centred at the origin."""
    schema = Schema.from_express(USEDIN_EXAMPLE)
    found = validate(model_of(record, schema="THIS_SCHEMA"), schema, check_where=True)
    rules = [i.message for i in found if i.code == "rule"]
    assert rules == (["global rule example.R1 is not satisfied"] if violated else [])


def test_rolesof_on_instance_data() -> None:
    """15.20's example on model instances (END renamed: it is reserved)."""
    schema = Schema.from_express(
        _ROLESOF.replace("end :", "finish :")
        + """
        SCHEMA this_schema;
        USE FROM that_schema (point, line);
        ENTITY circle; centre : point; radius : REAL; END_ENTITY;
        END_SCHEMA;
        """
    )
    assert schema.check() == []
    model = model_of(
        "#1=POINT(1.,0.,0.);#2=POINT(0.,0.,0.);#3=CIRCLE(#1,1.);#4=LINE(#1,#2);",
        schema="THIS_SCHEMA",
    )
    it = Interpreter(model, schema)
    p = {"P": it.entity(1)}
    for role, held in [
        ("THIS_SCHEMA.CIRCLE.CENTRE", True),
        ("THIS_SCHEMA.LINE.START", True),
        ("THAT_SCHEMA.LINE.START", True),
        ("THIS_SCHEMA.LINE.FINISH", False),
    ]:
        assert it.evaluate(f"'{role}' IN ROLESOF(p)", variables=p) is held
    origin = {"P": it.entity(2)}
    assert it.evaluate("'THAT_SCHEMA.LINE.FINISH' IN ROLESOF(p)", variables=origin)
    assert it.evaluate("SIZEOF(USEDIN(p, ''))", variables=p) == 2
    assert it.evaluate("SIZEOF(USEDIN(p, 'THAT_SCHEMA.LINE.START'))", variables=p) == 1


def test_bits_and_binary_functions(it: Interpreter) -> None:
    """BLENGTH counts bits, leading zeros included."""
    assert it.evaluate("BLENGTH(%0001)") == 4
    assert isinstance(it.evaluate("%0001"), Bits)
