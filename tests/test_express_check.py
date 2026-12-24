"""EXPRESS legality and type checking (`step21.express_check`).

Every rule is tested both ways: the illegal form is reported, and the closest
legal form is not (the checks must never report what they cannot prove).
The real schemas' findings are pinned at the end; each was verified by hand.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

import step21
from step21 import (
    EvalError,
    Interpreter,
    Schema,
    check_legality,
    check_semantics,
    check_types,
    check_values,
    parse_express,
    validate,
)

from support import model_of

DOCS = Path(__file__).parent.parent / "docs"


def _schema(body: str) -> str:
    return f"SCHEMA s;\n{body}\nEND_SCHEMA;\n"


def _illegal(body: str) -> list[str]:
    return [i.message for i in check_legality(parse_express(_schema(body)))]


def _types(body: str) -> list[str]:
    return [i.message for i in check_types(parse_express(_schema(body)))]


def _one(messages: list[str], fragment: str) -> None:
    """One finding (a cycle: one per member), each naming `fragment`."""
    assert messages, fragment
    assert all(fragment in m for m in messages), messages
    assert len(messages) == 1 or "itself" in fragment or "cyclic" in fragment


# --------------------------------------------------------------------------
# Legality (no type inference needed)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (
            "FUNCTION f : INTEGER; ESCAPE; RETURN (1); END_FUNCTION;",
            "ESCAPE outside a REPEAT",
        ),
        (
            "FUNCTION f : INTEGER; IF TRUE THEN SKIP; END_IF; RETURN (1);"
            " END_FUNCTION;",
            "SKIP outside a REPEAT",
        ),
        ("FUNCTION f : INTEGER; RETURN; END_FUNCTION;", "needs a value"),
        (
            "PROCEDURE p; RETURN (1); END_PROCEDURE;",
            "RETURN with a value in a procedure",
        ),
        (
            "ENTITY e; END_ENTITY; RULE r FOR (e); RETURN (1); WHERE TRUE; END_RULE;",
            "RETURN in a rule: only a FUNCTION or PROCEDURE (13.10)",
        ),
        (
            "FUNCTION f (VAR x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;",
            "VAR parameter x in a function",
        ),
        (
            "CONSTANT c : INTEGER := 1; END_CONSTANT;"
            " PROCEDURE p; c := 2; END_PROCEDURE;",
            "cannot assign to the constant c",
        ),
        (
            "PROCEDURE p; CONSTANT k : INTEGER := 1; END_CONSTANT; k := 2;"
            " END_PROCEDURE;",
            "cannot assign to the constant k",
        ),
        (
            "PROCEDURE p; REPEAT i := 1 TO 3; i := 2; END_REPEAT; END_PROCEDURE;",
            "cannot assign to the REPEAT loop variable i",
        ),
        ("PROCEDURE p; PI := 3; END_PROCEDURE;", "cannot assign to PI"),
        (
            "PROCEDURE q (VAR x : INTEGER); END_PROCEDURE;"
            " PROCEDURE p; q(1); END_PROCEDURE;",
            "is a VAR parameter and needs a variable",
        ),
        (
            "PROCEDURE p; LOCAL l : LIST OF INTEGER := []; END_LOCAL;"
            " INSERT([1], 2, 0); END_PROCEDURE;",
            "is a VAR parameter",
        ),
        (
            "FUNCTION f (a : INTEGER) : INTEGER; RETURN (f(1, 2)); END_FUNCTION;",
            "f takes 1 argument(s), not 2",
        ),
        ("CONSTANT c : INTEGER := SIZEOF([1], 2); END_CONSTANT;", "SIZEOF takes 1"),
        (
            "PROCEDURE q (x : INTEGER); END_PROCEDURE;"
            " PROCEDURE p; q(); END_PROCEDURE;",
            "q takes 1 argument(s), not 0",
        ),
        (
            "FUNCTION f (a : INTEGER) : INTEGER; LOCAL a : INTEGER; END_LOCAL;"
            " RETURN (a); END_FUNCTION;",
            "A is declared twice in function f",
        ),
        ("TYPE t = ENUMERATION OF (a, b, a); END_TYPE;", "enumeration item A"),
        ("ENTITY x; END_ENTITY; TYPE t = SELECT (x, x); END_TYPE;", "SELECT item X"),
        (
            "ENTITY e; a : INTEGER; a : REAL; END_ENTITY;",
            "attribute A is declared twice",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : a > 0; wr1 : a < 9; END_ENTITY;",
            "rule label WR1 is used twice",
        ),
        (
            "ENTITY a; END_ENTITY; ENTITY e SUBTYPE OF (a, a); END_ENTITY;",
            "supertype A is listed twice",
        ),
        (
            "ENTITY a; n : INTEGER; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); n : INTEGER; END_ENTITY;",
            "attribute N is already inherited",
        ),
        (
            "ENTITY a; n : INTEGER; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); SELF\\a.n : REAL; END_ENTITY;",
            "is not a specialization of INTEGER",
        ),
        (
            "ENTITY a; n : BOOLEAN; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); SELF\\a.n : LOGICAL; END_ENTITY;",
            "is not a specialization of BOOLEAN",
        ),
        (
            "ENTITY a; n : INTEGER; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); SELF\\a.n : OPTIONAL INTEGER; END_ENTITY;",
            "makes the mandatory a.n OPTIONAL",
        ),
        (
            "ENTITY p; END_ENTITY; ENTITY q SUBTYPE OF (p); END_ENTITY;"
            " ENTITY a; n : q; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); SELF\\a.n : p; END_ENTITY;",
            "is not a specialization of q",
        ),
        (
            "ENTITY a; n : LIST OF INTEGER; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); SELF\\a.n : LIST OF STRING; END_ENTITY;",
            "not a specialization",
        ),
        (
            "ENTITY a; n : INTEGER; END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); DERIVE SELF\\a.n : STRING := 'x'; END_ENTITY;",
            "not a specialization",
        ),
        (
            "ENTITY h; v : INTEGER; END_ENTITY;"
            " ENTITY e; INVERSE hs : SET OF h FOR v; END_ENTITY;",
            "h.v (INTEGER) can never refer to a e",
        ),
        (
            "ENTITY r; END_ENTITY; ENTITY h; v : r; END_ENTITY;"
            " ENTITY e; INVERSE hs : SET OF h FOR v; END_ENTITY;",
            "can never refer to a e",
        ),
        (
            "ENTITY a SUPERTYPE OF (b); END_ENTITY; ENTITY b; END_ENTITY;",
            "names b, which is not a subtype of a",
        ),
        (
            "ENTITY a; END_ENTITY; ENTITY b; END_ENTITY;"
            " SUBTYPE_CONSTRAINT c FOR a; TOTAL_OVER (b); END_SUBTYPE_CONSTRAINT;",
            "b is not a subtype of a",
        ),
        (
            "ENTITY a SUBTYPE OF (b); END_ENTITY; ENTITY b SUBTYPE OF (a); END_ENTITY;",
            "cyclic SUBTYPE OF",
        ),
        ("TYPE t = u; END_TYPE; TYPE u = t; END_TYPE;", "defined in terms of itself"),
        (
            "TYPE b = ENUMERATION OF (x); END_TYPE;"
            " TYPE t = ENUMERATION BASED_ON b WITH (y); END_TYPE;",
            "which is not EXTENSIBLE",
        ),
        (
            "TYPE b = EXTENSIBLE ENUMERATION OF (x); END_TYPE;"
            " TYPE t = SELECT BASED_ON b; END_TYPE;",
            "which is not a SELECT",
        ),
        (
            "TYPE b = EXTENSIBLE ENUMERATION OF (x); END_TYPE;"
            " TYPE t = ENUMERATION BASED_ON b WITH (x); END_TYPE;",
            "x is already an item of b",
        ),
        (
            "TYPE t = EXTENSIBLE ENUMERATION BASED_ON u; END_TYPE;"
            " TYPE u = EXTENSIBLE ENUMERATION BASED_ON t; END_TYPE;",
            "BASED_ON itself",
        ),
        (
            "TYPE n = INTEGER; END_TYPE; ENTITY x; END_ENTITY;"
            " TYPE g = EXTENSIBLE GENERIC_ENTITY SELECT (x); END_TYPE;"
            " TYPE t = SELECT BASED_ON g WITH (n); END_TYPE;",
            "n is not an entity type",
        ),
        # generalized attribute types: only in an ABSTRACT entity (8.6.1 b,
        # 9.2.4); ABSTRACT SUPERTYPE is not one (9.2.4 a)
        (
            "ENTITY e; a : GENERIC_ENTITY; END_ENTITY;",
            "attribute a is of the generalized type GENERIC_ENTITY",
        ),
        (
            "ENTITY e ABSTRACT SUPERTYPE; a : AGGREGATE OF INTEGER; END_ENTITY;",
            "attribute a is of the generalized type AGGREGATE OF INTEGER",
        ),
        (
            "ENTITY e; d : LIST OF GENERIC:t; END_ENTITY;",
            "attribute d is of the generalized type LIST OF GENERIC:t",
        ),
        (
            "ENTITY e ABSTRACT; a : GENERIC; END_ENTITY;"
            " ENTITY s SUBTYPE OF (e); END_ENTITY;",
            "attribute a, inherited from e, is of the generalized type GENERIC: "
            "only an ABSTRACT entity (not ABSTRACT SUPERTYPE) may leave it",
        ),
    ],
)
def test_illegal(body: str, fragment: str) -> None:
    _one(_illegal(body), fragment)


@pytest.mark.parametrize(
    "body",
    [
        "FUNCTION f : INTEGER; REPEAT i := 1 TO 3; IF i = 2 THEN ESCAPE; END_IF;"
        " SKIP; END_REPEAT; RETURN (1); END_FUNCTION;",
        "PROCEDURE p; RETURN; END_PROCEDURE;",
        "PROCEDURE p (VAR x : INTEGER); x := 1; END_PROCEDURE;",
        "PROCEDURE q (VAR x : INTEGER); END_PROCEDURE;"
        " PROCEDURE p; LOCAL l : INTEGER; END_LOCAL; q(l); END_PROCEDURE;",
        "PROCEDURE p; LOCAL l : LIST OF INTEGER := []; END_LOCAL;"
        " INSERT(l, 2, 0); REMOVE(l, 1); END_PROCEDURE;",
        "FUNCTION f (a : INTEGER) : INTEGER;"
        " ALIAS x FOR a; x := 2; END_ALIAS; RETURN (a); END_FUNCTION;",
        # a redeclaration may narrow: REAL -> INTEGER, supertype -> subtype,
        # OPTIONAL -> mandatory, and be RENAMED
        "ENTITY p; END_ENTITY; ENTITY q SUBTYPE OF (p); END_ENTITY;"
        " ENTITY a; n : REAL; m : OPTIONAL p; END_ENTITY;"
        " ENTITY b SUBTYPE OF (a); SELF\\a.n RENAMED k : INTEGER; SELF\\a.m : q;"
        " END_ENTITY;",
        # same attribute name in two unrelated supertypes is allowed
        "ENTITY a; n : INTEGER; END_ENTITY; ENTITY b; n : INTEGER; END_ENTITY;"
        " ENTITY c SUBTYPE OF (a, b); END_ENTITY;",
        # INVERSE through a supertype, a SELECT and nested lists
        "ENTITY base; END_ENTITY; ENTITY e SUBTYPE OF (base); INVERSE"
        " hs : SET OF h FOR v; gs : SET OF g FOR w; ls : SET OF l FOR x; END_ENTITY;"
        " TYPE sel = SELECT (e); END_TYPE; ENTITY h; v : base; END_ENTITY;"
        " ENTITY g; w : sel; END_ENTITY; ENTITY l; x : LIST OF LIST OF e; END_ENTITY;",
        "ENTITY a SUPERTYPE OF (ONEOF(b, c)); END_ENTITY;"
        " ENTITY b SUBTYPE OF (a); END_ENTITY; ENTITY c SUBTYPE OF (a); END_ENTITY;"
        " ENTITY d SUBTYPE OF (b); END_ENTITY;",
        "TYPE b = EXTENSIBLE ENUMERATION OF (x); END_TYPE;"
        " TYPE t = EXTENSIBLE ENUMERATION BASED_ON b WITH (y); END_TYPE;"
        " TYPE u = ENUMERATION BASED_ON t WITH (z); END_TYPE;",
        "TYPE t = ENUMERATION OF (a, b); END_TYPE;"
        " TYPE u = ENUMERATION OF (a); END_TYPE;",
        # Annex L's pattern: an ABSTRACT entity's generalized attributes,
        # redeclared (or RENAMED) in its subtypes or left to ABSTRACT ones
        "ENTITY p; END_ENTITY; ENTITY r ABSTRACT; one : GENERIC_ENTITY;"
        " two : LIST OF GENERIC; END_ENTITY;"
        " ENTITY s SUBTYPE OF (r); SELF\\r.one RENAMED the_p : p;"
        " SELF\\r.two : LIST OF INTEGER; END_ENTITY;"
        " ENTITY t ABSTRACT SUBTYPE OF (r); END_ENTITY;",
    ],
)
def test_legal(body: str) -> None:
    assert _illegal(body) == []
    assert _types(body) == []


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------
_SHAPES = """
ENTITY item ABSTRACT SUPERTYPE OF (ONEOF(point, curve)); name : STRING; END_ENTITY;
ENTITY point SUBTYPE OF (item); x : REAL; END_ENTITY;
ENTITY curve SUBTYPE OF (item); degree : INTEGER; END_ENTITY;
ENTITY line SUBTYPE OF (curve); END_ENTITY;
ENTITY styled SUBTYPE OF (item); END_ENTITY;
TYPE pick = SELECT (point, curve); END_TYPE;
TYPE open_pick = EXTENSIBLE SELECT (point); END_TYPE;
TYPE label = STRING; END_TYPE;
"""


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : a + 1; END_ENTITY;",
            "WHERE rule wr1 must",
        ),
        ("ENTITY e; a : INTEGER; WHERE wr1 : a AND TRUE; END_ENTITY;", "operator AND"),
        ("ENTITY e; a : STRING; WHERE wr1 : NOT a; END_ENTITY;", "NOT needs LOGICAL"),
        ("ENTITY e; a : label; WHERE wr1 : a + 1 > 0; END_ENTITY;", "label (STRING)"),
        ("ENTITY e; a : STRING; WHERE wr1 : a < 3; END_ENTITY;", "operator <"),
        ("ENTITY e; a : INTEGER; WHERE wr1 : a LIKE 'x'; END_ENTITY;", "operator LIKE"),
        ("ENTITY e; a : INTEGER; WHERE wr1 : 1 IN a; END_ENTITY;", "operator IN"),
        ("ENTITY e; a : STRING; WHERE wr1 : -a = a; END_ENTITY;", "unary -"),
        ("ENTITY e; a : point; WHERE wr1 : a.degree > 1; END_ENTITY;", "no attribute"),
        ("ENTITY e; a : STRING; WHERE wr1 : a.x > 1; END_ENTITY;", "attribute 'x' of"),
        ("ENTITY e; a : pick; WHERE wr1 : a.nope > 1; END_ENTITY;", "no attribute"),
        ("ENTITY e; a : point; WHERE wr1 : EXISTS(a\\curve); END_ENTITY;", "never be"),
        ("ENTITY e; a : REAL; WHERE wr1 : EXISTS(a\\curve); END_ENTITY;", "on REAL"),
        ("ENTITY e; a : INTEGER; WHERE wr1 : a[1] > 0; END_ENTITY;", "indexing needs"),
        (
            "ENTITY e; a : LIST OF INTEGER; WHERE wr1 : a['x'] > 0; END_ENTITY;",
            "an index needs NUMBER",
        ),
        ("ENTITY e; a : STRING; WHERE wr1 : SIZEOF(a) > 0; END_ENTITY;", "SIZEOF"),
        ("ENTITY e; a : INTEGER; WHERE wr1 : LENGTH(a) > 0; END_ENTITY;", "LENGTH"),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : EXISTS(QUERY(q <* a | TRUE));"
            " END_ENTITY;",
            "QUERY needs AGGREGATE",
        ),
        (
            "ENTITY e; a : LIST OF INTEGER;"
            " WHERE wr1 : SIZEOF(QUERY(q <* a | q + 1)) = 0; END_ENTITY;",
            "QUERY condition needs LOGICAL",
        ),
        (
            "FUNCTION f (p : point) : REAL; RETURN (p.x); END_FUNCTION;"
            " ENTITY e; c : curve; WHERE wr1 : f(c) > 0; END_ENTITY;",
            "argument 1 of f is curve, not compatible with point",
        ),
        ("FUNCTION f : INTEGER; RETURN ('x'); END_FUNCTION;", "RETURN value"),
        (
            "FUNCTION f : INTEGER; LOCAL a : INTEGER; END_LOCAL; a := 'x'; RETURN (a);"
            " END_FUNCTION;",
            "assignment",
        ),
        (
            "FUNCTION f : INTEGER; LOCAL a : INTEGER := 'x'; END_LOCAL; RETURN (a);"
            " END_FUNCTION;",
            "initial value of a",
        ),
        ("CONSTANT c : STRING := 1; END_CONSTANT;", "constant value"),
        ("ENTITY e; DERIVE d : STRING := 1; END_ENTITY;", "DERIVE d"),
        (
            "FUNCTION f : INTEGER; IF 1 THEN RETURN (1); END_IF; RETURN (0);"
            " END_FUNCTION;",
            "IF condition",
        ),
        (
            "FUNCTION f : INTEGER; REPEAT i := 1 TO 'x'; END_REPEAT; RETURN (0);"
            " END_FUNCTION;",
            "REPEAT bound",
        ),
        (
            "FUNCTION f : INTEGER; REPEAT WHILE 1; END_REPEAT; RETURN (0);"
            " END_FUNCTION;",
            "WHILE condition",
        ),
        (
            "FUNCTION f : INTEGER; REPEAT UNTIL 'x'; END_REPEAT; RETURN (0);"
            " END_FUNCTION;",
            "UNTIL condition",
        ),
        (
            "FUNCTION f (a : INTEGER) : INTEGER; CASE a OF 'x' : RETURN (1); END_CASE;"
            " RETURN (0); END_FUNCTION;",
            "CASE label",
        ),
        (
            "PROCEDURE p; LOCAL l : LIST OF INTEGER := []; END_LOCAL;"
            " INSERT(l, 1, 'first'); END_PROCEDURE;",
            "argument 3 of INSERT",
        ),
        (
            "PROCEDURE q (a : STRING); END_PROCEDURE;"
            " PROCEDURE p; q(1); END_PROCEDURE;",
            "argument 1 of q",
        ),
        (
            "ENTITY e; a : LIST OF INTEGER; WHERE wr1 : SIZEOF([1, 'x'] * 'y') = 0;"
            " END_ENTITY;",
            "operator *",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : SIZEOF([a : 'x']) = 1; END_ENTITY;",
            "repetition",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : {1 <= a < 'x'}; END_ENTITY;",
            "operator < cannot combine INTEGER and STRING",  # the second relation
        ),
        # generic results are instantiated from the actual parameters
        (
            "FUNCTION first (a : AGGREGATE OF GENERIC:g) : GENERIC:g; RETURN (a[1]);"
            " END_FUNCTION; ENTITY e; ps : LIST OF point;"
            " WHERE wr1 : first(ps).degree > 1; END_ENTITY;",
            "POINT has no attribute 'degree'",
        ),
        # USEDIN with a constant role yields instances of that entity
        (
            "ENTITY h; t : point; END_ENTITY; ENTITY e SUBTYPE OF (point);"
            " WHERE wr1 : SIZEOF(QUERY(u <* USEDIN(SELF, 'S.H.T') | u.nope = 1)) = 0;"
            " END_ENTITY;",
            "H has no attribute 'nope'",
        ),
    ],
)
def test_type_errors(body: str, fragment: str) -> None:
    _one(_types(_SHAPES + body), fragment)


@pytest.mark.parametrize(
    "body",
    [
        # an attribute only a subtype declares is still reachable
        "ENTITY e; a : item; WHERE wr1 : a.degree > 1; END_ENTITY;",
        # both SELECT members have it; and subtype-of-member
        "ENTITY e; a : pick; WHERE wr1 : a.name <> ''; END_ENTITY;",
        # open SELECT, generic and unknown types are never judged
        "ENTITY e; a : open_pick; WHERE wr1 : a.whatever > 1; END_ENTITY;",
        "FUNCTION f (g : GENERIC) : LOGICAL; RETURN (g.anything + 'x' > 3);"
        " END_FUNCTION;",
        "ENTITY e ABSTRACT; a : LIST OF GENERIC;"
        " WHERE wr1 : a[1].x = a[2]; END_ENTITY;",
        # styled and point may share an instance (ANDOR), curve and point may
        # not (TYPEOF may take a bare group reference: test_expressions.py)
        "ENTITY e; a : point;"
        " WHERE wr1 : TYPEOF(a\\styled) <> TYPEOF(a\\item); END_ENTITY;",
        # aggregate operators, string and binary concatenation, comparisons
        "ENTITY e; a : SET OF point; b : point; s : STRING; n : BINARY;"
        " WHERE wr1 : (SIZEOF(a + b - a * a) >= 0) AND (s + 'x' LIKE 'x*')"
        " AND (BLENGTH(n + n) > 0) AND (a <= a) AND (b IN a) AND (b :=: b)"
        " AND (ABS(-2) DIV 2 MOD 1 = 0) AND (2 ** 3 / 2 > 1.5) AND {1 <= 2 < 3}"
        " AND (s[1] = 'x') AND (NVL(s, 'y') <> '') AND (ODD(3) XOR FALSE);"
        " END_ENTITY;",
        # enumeration references, by name and qualified; INTEGER accepted as REAL
        "TYPE colour = ENUMERATION OF (red, green); END_TYPE;"
        " FUNCTION f (r : REAL) : REAL; RETURN (r); END_FUNCTION;"
        " ENTITY e; c : colour; WHERE wr1 : (c <> red) AND (c = colour.green)"
        " AND (f(1) > 0) AND (f(PI) > 0); END_ENTITY;",
        # entity constructors and complex values
        "FUNCTION f : point; RETURN (item('n') || point(1.0)); END_FUNCTION;",
        # nested functions see their own parameters and hide global names
        "FUNCTION f (x : STRING) : STRING;"
        "  FUNCTION g (y : INTEGER) : INTEGER; RETURN (y + 1); END_FUNCTION;"
        "  RETURN (x + 'a'); END_FUNCTION;"
        " FUNCTION g (y : STRING) : STRING; RETURN (y); END_FUNCTION;",
        # type domain rules on SELF
        "TYPE pos = REAL; WHERE wr1 : SELF > 0; END_TYPE;",
        # a rule with locals and an ALIAS
        "RULE r FOR (point); LOCAL n : INTEGER := 0; END_LOCAL;"
        " REPEAT i := 1 TO SIZEOF(point); ALIAS q FOR point[i]; n := n + 1;"
        " END_ALIAS; END_REPEAT; WHERE wr1 : n = SIZEOF(point); END_RULE;",
    ],
)
def test_well_typed(body: str) -> None:
    assert _types(_SHAPES + body) == []
    assert _illegal(_SHAPES + body) == []


# --------------------------------------------------------------------------
# Values (constant expressions)
# --------------------------------------------------------------------------
def _values(body: str) -> list[str]:
    return [i.message for i in check_values(parse_express(_schema(body)))]


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ("ENTITY e; a : LIST [3:1] OF INTEGER; END_ENTITY;", "LIST [3:1]: the lower"),
        ("ENTITY e; a : SET [-1:?] OF INTEGER; END_ENTITY;", "lower bound is negative"),
        (
            "CONSTANT n : INTEGER := 2; END_CONSTANT;"
            " ENTITY e; a : ARRAY [n + 1:n] OF INTEGER; END_ENTITY;",
            "ARRAY [3:2]",
        ),
        ("ENTITY e; a : STRING(0); END_ENTITY;", "STRING(0): the width"),
        ("ENTITY e; a : REAL(-2); END_ENTITY;", "REAL(-2): the precision"),
        (
            "ENTITY e; INVERSE b : SET [2:1] OF h FOR r; END_ENTITY;"
            " ENTITY h; r : e; END_ENTITY;",
            "SET [2:1]",
        ),
        ("TYPE t = BAG [5:4] OF INTEGER; END_TYPE;", "BAG [5:4]"),
        (
            "FUNCTION f (a : LIST [2:1] OF INTEGER) : INTEGER; RETURN (1);"
            " END_FUNCTION;",
            "LIST [2:1]",
        ),
        (
            "FUNCTION f : INTEGER; LOCAL a : LIST [2:1] OF INTEGER; END_LOCAL;"
            " RETURN (1); END_FUNCTION;",
            "LIST [2:1]",
        ),
        ("CONSTANT c : REAL := 1 / 0; END_CONSTANT;", "division by zero (/"),
        (
            "CONSTANT z : INTEGER := 0; END_CONSTANT;"
            " ENTITY e; a : INTEGER; WHERE wr1 : a MOD z = 0; END_ENTITY;",
            "(MOD by a constant 0)",
        ),
        (
            "ENTITY e; a : ARRAY [1:3] OF INTEGER; WHERE wr1 : a[4] > 0; END_ENTITY;",
            "index 4 is outside the bounds [1:3]",
        ),
        (
            "ENTITY e; a : ARRAY [-1:1] OF INTEGER; WHERE wr1 : a[-2] > 0; END_ENTITY;",
            "index -2",
        ),
        ("ENTITY e; a : LIST OF INTEGER; WHERE wr1 : a[0] > 0; END_ENTITY;", "[1:?]"),
        (
            "ENTITY e; a : LIST [1:2] OF INTEGER; WHERE wr1 : a[1:3] = a; END_ENTITY;",
            "index 3",
        ),
        (
            "CONSTANT c : INTEGER := [1, 2][3]; END_CONSTANT;",
            "index 3 is outside the bounds [1:2]",
        ),
        ("CONSTANT c : STRING := 'ab'[5]; END_CONSTANT;", "index 5"),
        (
            "CONSTANT c : SET OF INTEGER := [1 : -1]; END_CONSTANT;",
            "repetition count -1",
        ),
        (
            "FUNCTION f : INTEGER; REPEAT i := 1 TO 3 BY 0; END_REPEAT; RETURN (0);"
            " END_FUNCTION;",
            "BY 0 is never executed (13.9.1 d)",
        ),
        (
            "CONSTANT c : SET [1:2] OF INTEGER := [1, 2, 3]; END_CONSTANT;",
            "3 element(s), outside SET [1:2]",
        ),
        ("CONSTANT c : LIST [2:?] OF INTEGER := [1]; END_CONSTANT;", "1 element(s)"),
        ("CONSTANT c : STRING(2) := 'abc'; END_CONSTANT;", "allows at most 2"),
        ("CONSTANT c : STRING(2) FIXED := 'a'; END_CONSTANT;", "allows exactly 2"),
        (
            "TYPE pos = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
            " CONSTANT c : pos := 1 - 2; END_CONSTANT;",
            "constant c = -1 violates the domain rule pos.wr1",
        ),
        (
            "TYPE pos = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
            " TYPE small = pos; WHERE wr1 : SELF < 9; END_TYPE;"
            " CONSTANT c : LIST OF small := [3, 0]; END_CONSTANT;",
            "an element of constant c = 0 violates the domain rule pos.wr1",
        ),
        (
            "TYPE name = STRING; WHERE wr1 : LENGTH(SELF) > 0; END_TYPE;"
            " FUNCTION f : INTEGER; CONSTANT k : name := ''; END_CONSTANT;"
            " RETURN (0); END_FUNCTION;",
            "constant k = '' violates the domain rule name.wr1",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : 1 > 2; END_ENTITY;",
            "WHERE rule wr1 is always FALSE",
        ),
        (
            "CONSTANT on : BOOLEAN := FALSE; END_CONSTANT;"
            " ENTITY e; WHERE wr1 : on OR (SIZEOF([1, 2]) = 3); END_ENTITY;",
            "always FALSE",
        ),
        (
            "ENTITY x; END_ENTITY;"
            " RULE r FOR (x); WHERE wr1 : NOT (2 ** 3 = 8.0); END_RULE;",
            "always FALSE",
        ),
        ("TYPE t = INTEGER; WHERE wr1 : {3 <= 2 <= 5}; END_TYPE;", "always FALSE"),
    ],
)
def test_value_errors(body: str, fragment: str) -> None:
    _one(_values(body), fragment)


@pytest.mark.parametrize(
    "body",
    [
        "ENTITY e; a : ARRAY [-1:1] OF INTEGER; b : LIST [0:?] OF INTEGER;"
        " c : STRING(4) FIXED; d : SET [2:2] OF INTEGER; END_ENTITY;",
        # bounds naming attributes or parameters are not constant
        "ENTITY e; n : INTEGER; a : ARRAY [1:n] OF INTEGER;"
        " WHERE wr1 : a[n + 1] > 0; END_ENTITY;",
        "FUNCTION f (n : INTEGER) : INTEGER; LOCAL a : LIST [1:n] OF INTEGER;"
        " END_LOCAL; RETURN (a[5] DIV n); END_FUNCTION;",
        # in range, nonzero, satisfied, or not computable without data
        "ENTITY e; a : ARRAY [1:3] OF INTEGER; WHERE wr1 : a[3] > 0;"
        " wr2 : TRUE; wr3 : (1 < 2) AND ('a' + 'b' = 'ab') AND (7 DIV 2 = 3)"
        " AND (7 MOD 2 = 1) AND (-1 < ABS(-2)) AND ODD(3) AND (2 IN [1, 2])"
        " AND (LENGTH('ab') = 2) AND (HIINDEX([1]) = LOINDEX([1])) AND (PI > 3)"
        " AND (CONST_E > 2) AND ('a' <> 'b') AND (TRUE XOR FALSE)"
        " AND NOT (FALSE = TRUE) AND (1 <= 2) AND (2 >= 1) AND ('b' > 'a');"
        " wr4 : UNKNOWN; wr5 : SIZEOF(a) > 99; END_ENTITY;",
        "CONSTANT c : SET [1:3] OF INTEGER := [1, 2]; s : STRING(3) := 'abc';"
        " big : LIST OF INTEGER := [0 : 20000]; END_CONSTANT;",
        "TYPE pos = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
        " CONSTANT c : pos := 3; d : pos := ?; END_CONSTANT;",
        "FUNCTION f : REAL; RETURN (1 / 0.5 + 2.0 ** -1); END_FUNCTION;",
        "FUNCTION f : INTEGER; REPEAT i := 3 TO 1 BY -1; END_REPEAT; RETURN (0);"
        " END_FUNCTION;",
    ],
)
def test_values_fine(body: str) -> None:
    assert _values(body) == []


def test_annex_b_relatedness() -> None:
    """Which entity types one instance can combine (used by every check)."""
    from step21.express_types import Declarations

    f = parse_express(
        _schema(
            _SHAPES
            + "ENTITY root2; END_ENTITY; ENTITY bridge SUBTYPE OF (point, root2);"
            " END_ENTITY; ENTITY alone; END_ENTITY;"
            " SUBTYPE_CONSTRAINT sc FOR item; ONEOF(styled, line); "
            "END_SUBTYPE_CONSTRAINT;"
        )
    )
    d = Declarations.from_schemas(f.schemas)
    assert d.related("point", "styled")  # ANDOR by default
    assert not d.related("point", "curve")  # ONEOF in SUPERTYPE OF
    assert not d.related("line", "styled")  # ONEOF in a SUBTYPE_CONSTRAINT
    assert d.related("root2", "point")  # a common subtype
    assert d.related("root2", "styled")  # connected through bridge
    assert not d.related("alone", "point")  # nothing connects them
    assert d.related("item", "line")
    assert d.attribute_owner("line", "name") == "ITEM"
    assert d.attribute_owner("line", "nope") is None
    assert d.describe(None) == "?"


def test_semantics_runs_both_levels() -> None:
    f = parse_express(
        _schema("FUNCTION f : INTEGER; ESCAPE; RETURN ('x'); END_FUNCTION;")
    )
    assert [i.code for i in check_semantics(f)] == ["illegal", "type"]
    schema = Schema.from_express(
        _schema("FUNCTION f : INTEGER; ESCAPE; RETURN ('x'); END_FUNCTION;")
    )
    assert [i.code for i in schema.check()] == ["illegal", "type"]
    assert str(schema.check()[0]).endswith("(in function f) (illegal)")


# --------------------------------------------------------------------------
# The interpreter resolves ambiguous attribute names by static type
# --------------------------------------------------------------------------
AMBIGUOUS = _schema("""
ENTITY named; name : STRING; WHERE wr1 : SELF.name <> 'bad'; END_ENTITY;
ENTITY titled; name : STRING; END_ENTITY;
ENTITY holder; ref : named; WHERE wr1 : ref.name <> 'bad'; END_ENTITY;
FUNCTION title_of (t : titled) : STRING; RETURN (t.name); END_FUNCTION;
FUNCTION any_name (g : GENERIC) : STRING; RETURN (g.name); END_FUNCTION;
FUNCTION via_alias (t : titled) : STRING;
  ALIAS a FOR t; RETURN (a.name); END_ALIAS;
END_FUNCTION;
RULE unnamed FOR (named);
WHERE
  wr1 : SIZEOF(QUERY(n <* named | n.name = 'x')) = 0;
  wr2 : SIZEOF(QUERY(n <* named | NOT (n.name IN ['x', 'z']))) = 0;
END_RULE;
""")


def test_static_types_resolve_ambiguous_attributes() -> None:
    schema = Schema.from_express(AMBIGUOUS)
    data = "#1=(NAMED('x')TITLED('bad'));#2=HOLDER(#1);"
    model = model_of(data, schema="S")
    interp = Interpreter(model, schema)
    assert interp.evaluate("title_of(SELF)", self_id=1) == "bad"
    assert interp.evaluate("via_alias(SELF)", self_id=1) == "bad"
    with pytest.raises(EvalError, match="ambiguous"):
        interp.evaluate("any_name(SELF)", self_id=1)  # GENERIC: no static type
    r = validate(model, schema, check_where=True)
    stats = r.where_stats
    assert stats is not None
    # SELF.name in NAMED's rule and ref.name (a NAMED) both mean NAMED.name,
    # which is 'x' - not TITLED's 'bad'
    assert (stats.rules_supported, stats.errors) == (4, 0)
    assert [i.message for i in r if i.code in ("rule", "where")] == [
        "global rule unnamed.wr1 is not satisfied"
    ]


def test_programmatic_schema_has_no_static_types() -> None:
    schema = Schema.from_express(AMBIGUOUS)
    bare = Schema(schema.entities, schema.types, functions=schema.functions)
    interp = Interpreter(model_of("#1=(NAMED('x')TITLED('y'));", schema="S"), bare)
    with pytest.raises(EvalError, match="ambiguous"):
        interp.evaluate("title_of(SELF)", self_id=1)


def test_generic_entity_select_of_entity_selects() -> None:
    """How the modular APs extend GENERIC_ENTITY selects: legal."""
    base = """
        ENTITY a; END_ENTITY;
        TYPE kind = ENUMERATION OF (x); END_TYPE;
        TYPE inner = EXTENSIBLE GENERIC_ENTITY SELECT; END_TYPE;
        TYPE entities = SELECT (a); END_TYPE;
        TYPE kinds = SELECT (a, kind); END_TYPE;
    """

    def g(items: str) -> list[str]:
        text = base + f"TYPE g = EXTENSIBLE GENERIC_ENTITY SELECT ({items}); END_TYPE;"
        assert parse_express(_schema(text)).issues == []
        return _illegal(text)

    assert g("a, inner, entities") == []
    _one(g("a, kind"), "kind is not an entity type, but g is a GENERIC_ENTITY SELECT")
    _one(g("kinds"), "kinds is not an entity type")  # a nested non-entity
    assert g("nope") == []  # an unknown item is not judged


def test_enumeration_reference_shadowed_by_an_attribute() -> None:
    """`area_unit_type.rectangular` with an attribute `area_unit_type` of that
    enumeration type (AP242's ARM): a `type.item` reference, not an error."""
    body = """
        TYPE kind = ENUMERATION OF (round, square); END_TYPE;
        ENTITY e;
          kind : kind;
        WHERE
          wr1 : kind <> kind.round;
          wr2 : kind IN [kind.round, kind.square];
        END_ENTITY;
    """
    assert _types(body) == []
    _one(  # not an item of the type: still an attribute of an enumeration
        _types(body.replace("kind.square]", "kind.oval]")),
        "attribute 'oval' of kind",
    )


def test_generic_results_are_shown_bound() -> None:
    messages = _types("""
        ENTITY app; END_ENTITY;
        ENTITY port; target : holder; END_ENTITY;
        ENTITY holder;
        DERIVE x : SET OF app := bag_to_set(USEDIN(SELF, 'S.PORT.TARGET'));
        END_ENTITY;
        FUNCTION bag_to_set (b : BAG OF GENERIC : t) : SET OF GENERIC : t;
          RETURN ([]);
        END_FUNCTION;
    """)  # fmt: skip
    assert messages == ["DERIVE x: SET OF PORT is not compatible with SET OF app"]


# --------------------------------------------------------------------------
# The real AP242 schemas: every finding below was checked by hand
# --------------------------------------------------------------------------
_GENUINE = {
    # manifold_/non_manifold_surface_shape_representation WHERE rules write
    # `fb\path.edge_list` / `fb\vertex_loop` for a face_bound `fb` (meaning
    # `fb.bound\path`); topological_representation_item's ONEOF makes a
    # face_bound that is also a path impossible
    "FACE_BOUND can never be a path": 10,
    "FACE_BOUND can never be a vertex_loop": 4,
    # its recursive calls pass boolean_operand_2d values; ONEOF(boolean_result,
    # solid_model) of geometric_representation_item excludes csg_solid_2d
    "argument 1 of valid_csg_2d_primitives is boolean_operand_2d, not "
    "compatible with csg_solid_2d": 2,
    # USEDIN finds the users of an entity instance (15.26 a); uuid is a
    # STRING type, so the function's recursion never runs (a QUERY over the
    # relationships with uuid_2 = relation.uuid_1 was meant)
    "argument 1 of USEDIN needs ENTITY, not uuid (STRING(36) FIXED)": 1,
}


_LINE_AND_POINT = (
    "line_and_point_on_plane can never be instantiated: "
    "geometric_representation_item declares ONEOF(curve, point, ...) for its "
    "subtypes, which excludes combining curve, point"
)


# zone_structural_makeup SUPERTYPE OF (ONEOF((thickness_laminate_table AND
# smeared_material_definition), (percentage_laminate_table AND smeared_...),
# thickness_laminate_table, percentage_laminate_table, smeared_...)): each AND
# says its populations are identical (9.2.5.4) and the ONEOF that they are
# disjoint from the bare operands (9.2.5.2), so no subtype is left (Annex B
# steps j and k). The intent was evidently "smeared alone or with one table".
_ZONE = [
    f"{sub} can never be instantiated: zone_structural_makeup declares "
    f"ONEOF({table} AND smeared_material_definition, {table}, "
    f"smeared_material_definition, ...) for its subtypes, which excludes "
    f"{sub} altogether"
    for sub, table in [
        ("percentage_laminate_table", "percentage_laminate_table"),
        ("smeared_material_definition", "percentage_laminate_table"),
        ("thickness_laminate_table", "thickness_laminate_table"),
    ]
]


# Its CASE actions read `'angularity' : IF ... IN v THEN RETURN(TRUE); END_IF;`:
# when the tolerance type does not match, control leaves the CASE and reaches
# END_FUNCTION, so the function yields ? instead of FALSE (9.5.1 a).
_MD_PMI = "function md_pmi_name_and_type_correlation can end without a RETURN (9.5.1 a)"

# The rule declares `previous_in_chain : LIST OF GENERIC` and `all_instances :
# SET OF GENERIC` locals; GENERIC belongs to functions and procedures only
# (9.5.3.2 a). AP242's own MIM long form does not have the rule.
_DEPENDENTLY = [
    f"local {local} of rule validate_dependently_instantiable_entity_data_types "
    "is of a generalized type: only functions and procedures have those (9.5.3)"
    for local in ("previous_in_chain", "all_instances")
]


def _read(path: Path) -> str:
    if not path.exists():  # pragma: no cover - reference data is in the repo
        pytest.skip(f"{path.name} not present")
    return path.read_text(encoding="utf-8")


def test_ap242_mim_long_form() -> None:
    f = parse_express(_read(DOCS / "mim_lf.exp"))
    assert f.issues == []
    assert step21.check_references(f) == []
    # line_and_point_on_plane is a curve (line_on_plane_pcurve) and a point
    # (point_on_plane), which geometric_representation_item's ONEOFs exclude
    assert [i.message for i in check_legality(f)] == [_LINE_AND_POINT, *_ZONE, _MD_PMI]
    assert Counter(i.message for i in check_types(f)) == _GENUINE


def test_merged_schema_version_mixes() -> None:
    f = parse_express(_read(DOCS / "ISO 10303-21" / "step_merged_ap_schema.exp"))
    # the AP214 declaration of motion_link_relationship, merged with a later
    # resulting_path that is a link_motion_representation_along_path
    assert [i.message for i in check_legality(f)] == [
        # rh_set + x\round_hole adds a partial value, not the instance: a bare
        # group reference outside = and || (12.7.4)
        "a group reference (\\round_hole) not qualified by an attribute may "
        "only be an operand of = or || (12.7.4)",
        _LINE_AND_POINT,
        "make_from_usage_option_with_reference_designator can never be "
        "instantiated: product_definition_usage declares "
        "ONEOF(make_from_usage_option, assembly_component_usage) for its "
        "subtypes, which excludes combining assembly_component_usage, "
        "make_from_usage_option",
        _MD_PMI,
        "SUPERTYPE OF names resulting_path, which is not a subtype of "
        "motion_link_relationship",
        *_ZONE,
        *_DEPENDENTLY,
    ]
    # AP214 functions and rules use attributes the merged (later) entities
    # dropped: kinematic_joint is edge-based, multi-language assignments have
    # translation_language
    # the merged schema declares uuid as a plain STRING
    genuine = Counter(_GENUINE)
    del genuine["argument 1 of USEDIN needs ENTITY, not uuid (STRING(36) FIXED)"]
    genuine["argument 1 of USEDIN needs ENTITY, not uuid (STRING)"] = 1
    assert Counter(i.message for i in check_types(f)) == genuine | {
        "KINEMATIC_JOINT has no attribute 'first_link'": 2,
        "KINEMATIC_JOINT has no attribute 'second_link'": 1,
        "KINEMATIC_JOINT has no attribute 'structure'": 3,
        "KINEMATIC_LINK_REPRESENTATION has no attribute "
        "'link_representation_relation'": 1,
        "ATTRIBUTE_LANGUAGE_ASSIGNMENT has no attribute 'language'": 139,
        "MULTI_LANGUAGE_ATTRIBUTE_ASSIGNMENT has no attribute 'language'": 138,
    }
