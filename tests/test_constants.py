"""ISO 10303-11 clause 14 (built-in constants) across every layer.

Each rule is checked where it can be broken:

- in a schema (`check_semantics`): what the constants are compatible with
  (14.2 `?` with every type, 14.3/14.6 TRUE and FALSE with BOOLEAN and
  LOGICAL, 14.7 UNKNOWN with LOGICAL only, 14.1/14.4 CONST_E and PI are
  REAL), that none of them can be assigned, and where SELF may appear (14.5:
  an entity, a type, an entity constructor);
- at run time (`Interpreter`): their values (14.1's series for e), how `?`
  and UNKNOWN behave, UNKNOWN refused where a BOOLEAN is declared, SELF as
  the instance an entity constructor builds;
- in instance data (`validate`): `.U.` for a BOOLEAN attribute, PI in a
  WHERE rule, an UNKNOWN WHERE result.

Rules come in pairs - a violation and the nearest legal text.

Readings adopted:

- Static types do not tell BOOLEAN from LOGICAL (a comparison is LOGICAL
  but usually BOOLEAN-valued), so 14.7 is judged statically only for the
  literal UNKNOWN or a constant whose value is UNKNOWN; anything else is
  judged at run time, where an UNKNOWN in a BOOLEAN is an `EvalError`.
- "Exact values" (clause 14 NOTE) are represented by the nearest float:
  PI is `math.pi`, CONST_E is `math.e`.
- A REAL constant folding to a fraction cannot be an INTEGER value (8.1.3);
  REAL to INTEGER is otherwise "not invalid" (13.3.2), so `n := 3.0` stays
  legal.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import UNKNOWN, EvalError, Interpreter, NameSet, Typed

from support import model_of

# -- schema (static) ---------------------------------------------------------------

HEAD = r"""
CONSTANT u : LOGICAL := UNKNOWN; t : BOOLEAN := TRUE; uu : LOGICAL := u;
END_CONSTANT;
TYPE flag = BOOLEAN; END_TYPE;
ENTITY point; x : REAL; END_ENTITY;
ENTITY switch; on : BOOLEAN; END_ENTITY;
ENTITY loop_of_integer; int : INTEGER; next : loop_of_integer; END_ENTITY;
FUNCTION fb (b : BOOLEAN) : BOOLEAN; RETURN (b); END_FUNCTION;
FUNCTION fl (l : LOGICAL) : LOGICAL; RETURN (l); END_FUNCTION;
"""

#: The parameters every static case may use.
PARAMS = (
    "b : BOOLEAN; l : LOGICAL; f : flag; n : INTEGER; r : REAL; s : STRING;"
    " p : point; w : switch; lb : LIST OF BOOLEAN; q : loop_of_integer"
)


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _in(body: str, kind: str = "FUNCTION") -> list[tuple[str, str]]:
    """Findings of statements in a function or a rule."""
    if kind == "FUNCTION":
        algorithm = (
            f"FUNCTION t1 ({PARAMS}) : INTEGER; {body} RETURN (0); END_FUNCTION;"
        )
    else:
        algorithm = f"RULE t1 FOR (point); {body} WHERE wr1 : TRUE; END_RULE;"
    return _findings(f"SCHEMA s;{HEAD}{algorithm} END_SCHEMA;")


def _schema(declarations: str) -> list[tuple[str, str]]:
    """Findings of schema-level declarations after HEAD.

    A leading CONSTANT block joins HEAD's: a schema has one (rule 295).
    """
    head = HEAD
    if declarations.startswith("CONSTANT "):
        constants, declarations = declarations.split("END_CONSTANT;", 1)
        head = HEAD.replace("END_CONSTANT;", constants[9:] + " END_CONSTANT;", 1)
    return _findings(f"SCHEMA s;{head}{declarations} END_SCHEMA;")


def test_head_is_clean() -> None:
    """The fixture itself: constants of LOGICAL type may be UNKNOWN."""
    assert _schema("") == []


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # 14.7: UNKNOWN is compatible with LOGICAL, not with BOOLEAN ...
        ("b := UNKNOWN;", "type", "assignment: UNKNOWN is not a BOOLEAN value (14.7)"),
        ("b := (UNKNOWN);", "type", "assignment: UNKNOWN is not a BOOLEAN value"),
        # ... nor with a type defined as BOOLEAN
        ("f := UNKNOWN;", "type", "assignment: UNKNOWN is not a BOOLEAN value"),
        # ... nor through a constant whose value is UNKNOWN
        ("b := u;", "type", "assignment: UNKNOWN is not a BOOLEAN value"),
        ("b := uu;", "type", "assignment: UNKNOWN is not a BOOLEAN value"),
        # ... as an argument, an aggregate element, a constructor argument
        ("b := fb(UNKNOWN);", "type", "argument 1 of fb: UNKNOWN is not a BOOLEAN"),
        ("lb := [TRUE, UNKNOWN];", "type", "assignment (an element): UNKNOWN is"),
        (
            "w := switch(UNKNOWN);",
            "type",
            "argument 1 of entity constructor switch: UNKNOWN is not a BOOLEAN",
        ),
        # 14.3, 14.6: TRUE and FALSE are LOGICAL values, not numbers or strings
        ("n := TRUE;", "type", "assignment: LOGICAL is not compatible with INTEGER"),
        ("s := FALSE;", "type", "assignment: LOGICAL is not compatible with STRING"),
        # 14.1, 14.4: CONST_E and PI are REAL ...
        ("s := PI;", "type", "assignment: REAL is not compatible with STRING"),
        ("b := CONST_E;", "type", "assignment: REAL is not compatible with BOOLEAN"),
        # ... with a fractional value: no INTEGER (8.1.3)
        ("n := PI;", "value", "assignment: 3.141592653589793 is not an INTEGER"),
        ("n := 2 * CONST_E;", "value", "is not an INTEGER value (8.1.3)"),
        # the constants cannot be assigned (SELF "behaves as" a constant, 14.5)
        ("PI := 3.0;", "illegal", "cannot assign to PI"),
        ("CONST_E := 1.0;", "illegal", "cannot assign to CONST_E"),
        ("TRUE := FALSE;", "illegal", "cannot assign to TRUE"),
        ("FALSE := TRUE;", "illegal", "cannot assign to FALSE"),
        ("UNKNOWN := TRUE;", "illegal", "cannot assign to UNKNOWN"),
        ("SELF := p;", "illegal", "cannot assign to SELF"),
        ("? := 1;", "syntax", "expected a reference, found '?'"),
        # 14.5: SELF only within an entity, a type or an entity constructor
        ("p := SELF;", "illegal", "SELF outside an entity, a type or an entity"),
        ("n := SIZEOF(SELF);", "illegal", "SELF outside an entity, a type"),
        ("IF SELF = p THEN n := 1; END_IF;", "illegal", "SELF outside an entity"),
    ],
)
def test_constant_violations(body: str, code: str, fragment: str) -> None:
    """Each rule broken once, in a function: exactly one finding."""
    found = _in(body)
    assert len(found) == 1, found
    assert found[0][0] == code
    assert fragment in found[0][1]


@pytest.mark.parametrize(
    "body",
    [
        # 14.3, 14.6, 14.7: TRUE/FALSE fit BOOLEAN and LOGICAL, UNKNOWN LOGICAL
        "b := TRUE; b := FALSE; l := TRUE; l := FALSE; l := UNKNOWN; f := FALSE;",
        "l := u; l := uu; b := t; lb := [TRUE, FALSE]; l := fl(UNKNOWN);",
        "w := switch(TRUE); b := fb(FALSE);",
        # a LOGICAL variable or expression may hold a BOOLEAN value: judged
        # at run time only
        "b := l; b := n > 1; b := fb(l);",
        # 14.2: ? is compatible with every data type
        "b := ?; l := ?; n := ?; r := ?; s := ?; p := ?; lb := [?, TRUE];",
        "b := fb(?); w := switch(?);",
        # 14.1, 14.4: REAL; an integral value is an INTEGER (13.3.2)
        "r := PI * CONST_E; r := PI; r := CONST_E; n := 3.0; n := 2 * 1.5;",
        # 14.5: SELF in an entity constructor is the instance being built
        "q := loop_of_integer(1, SELF);",
    ],
)
def test_constants_legal(body: str) -> None:
    """The nearest legal text of each violation checks clean."""
    assert _in(body) == []


def test_constants_in_a_rule() -> None:
    """A RULE is no entity: SELF is illegal in it, the others behave alike."""
    assert _in("LOCAL v : point; END_LOCAL; v := SELF;", "RULE") == [
        ("illegal", "SELF outside an entity, a type or an entity constructor (14.5)")
    ]
    found = _in("LOCAL v : BOOLEAN; END_LOCAL; v := UNKNOWN;", "RULE")
    assert found == [("type", "assignment: UNKNOWN is not a BOOLEAN value (14.7)")]
    assert (
        _in(
            "LOCAL v : loop_of_integer; END_LOCAL; v := loop_of_integer(1, SELF);",
            "RULE",
        )
        == []
    )
    global_rule = "RULE r2 FOR (point); WHERE wr1 : SELF.x > 0.0; END_RULE;"
    assert _schema(global_rule) == [
        ("illegal", "SELF outside an entity, a type or an entity constructor (14.5)")
    ]


@pytest.mark.parametrize(
    ("declarations", "expected"),
    [
        # every place a value meets a declared type
        (
            "CONSTANT c : BOOLEAN := UNKNOWN; END_CONSTANT;",
            [("type", "constant value: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        (
            "CONSTANT c : flag := u; END_CONSTANT;",
            [("type", "constant value: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        (
            "CONSTANT c : INTEGER := PI; END_CONSTANT;",
            [
                (
                    "value",
                    "constant value: 3.141592653589793 is not an INTEGER value (8.1.3)",
                )
            ],
        ),
        (
            "ENTITY e; a : BOOLEAN; DERIVE d : BOOLEAN := UNKNOWN; END_ENTITY;",
            [("type", "DERIVE d: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        (
            "FUNCTION g : BOOLEAN; RETURN (UNKNOWN); END_FUNCTION;",
            [("type", "RETURN value: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        (
            "FUNCTION g : BOOLEAN; LOCAL v : BOOLEAN := UNKNOWN; END_LOCAL;"
            " RETURN (v); END_FUNCTION;",
            [("type", "initial value of v: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        (
            "FUNCTION g : BOOLEAN; CONSTANT c : BOOLEAN := UNKNOWN; END_CONSTANT;"
            " RETURN (c); END_FUNCTION;",
            [("type", "constant c: UNKNOWN is not a BOOLEAN value (14.7)")],
        ),
        # 14.5: a schema constant is no entity or type
        (
            "CONSTANT c : INTEGER := SIZEOF(SELF); END_CONSTANT;",
            [
                (
                    "illegal",
                    "SELF outside an entity, a type or an entity constructor (14.5)",
                )
            ],
        ),
        # ... nor is a function, even one called from a WHERE rule
        (
            "FUNCTION g : REAL; RETURN (SELF.x); END_FUNCTION;",
            [
                (
                    "illegal",
                    "SELF outside an entity, a type or an entity constructor (14.5)",
                )
            ],
        ),
        # the legal counterparts
        ("CONSTANT c : LOGICAL := UNKNOWN; d : INTEGER := 3.0; END_CONSTANT;", []),
        # 12.1: INTEGER ** INTEGER is an INTEGER, so 2 ** -1 is not folded to
        # the fraction 0.5 (nor a negative base's fractional power at all)
        ("CONSTANT c : INTEGER := 2 ** -1; END_CONSTANT;", []),
        ("CONSTANT c : INTEGER := (-1) ** -3; END_CONSTANT;", []),
        ("CONSTANT c : REAL := (-8.0) ** (1.0 / 3.0); END_CONSTANT;", []),
        ("ENTITY e; a : BOOLEAN; DERIVE d : LOGICAL := UNKNOWN; END_ENTITY;", []),
        ("FUNCTION g : LOGICAL; RETURN (UNKNOWN); END_FUNCTION;", []),
        ("FUNCTION g : BOOLEAN; RETURN (?); END_FUNCTION;", []),
        # a parameter hides the constant u: its value is not known statically
        ("FUNCTION g (u : LOGICAL) : BOOLEAN; RETURN (u); END_FUNCTION;", []),
        (
            "CONSTANT c : loop_of_integer := loop_of_integer(1, SELF); END_CONSTANT;",
            [],
        ),
        # 14.5: SELF in an entity (attributes' bounds, DERIVE, WHERE) ...
        (
            "ENTITY e; n : INTEGER; v : LIST [1:SELF.n] OF INTEGER;"
            " DERIVE d : INTEGER := SELF.n; WHERE wr1 : SELF.n > 0; END_ENTITY;",
            [],
        ),
        # ... and in a type's domain rules
        (
            "TYPE pos = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
            " TYPE nonempty = LIST OF INTEGER; WHERE wr1 : SIZEOF(SELF) > 0; END_TYPE;",
            [],
        ),
    ],
)
def test_constants_in_declarations(
    declarations: str, expected: list[tuple[str, str]]
) -> None:
    """Constants, DERIVE, RETURN, locals: the same rules in every place."""
    assert _schema(declarations) == expected


def test_indeterminate_bounds() -> None:
    """14.2 NOTE: `?` as an upper bound means unbounded (but not for ARRAY)."""
    assert _schema("TYPE b = BAG [0:?] OF INTEGER; END_TYPE;") == []
    assert _schema("TYPE b = SET [1:?] OF INTEGER; END_TYPE;") == []
    assert _schema("TYPE b = LIST [0:?] OF INTEGER; END_TYPE;") == []
    assert _schema("TYPE b = ARRAY [1:?] OF INTEGER; END_TYPE;") == [
        ("value", "ARRAY bounds: the upper bound shall not be indeterminate (?)")
    ]


# -- run time -----------------------------------------------------------------------

INTERP = r"""
SCHEMA d;
CONSTANT u : LOGICAL := UNKNOWN; END_CONSTANT;
TYPE flag = BOOLEAN; END_TYPE;
ENTITY switch; on : BOOLEAN; END_ENTITY;
ENTITY loop_of_integer; int : INTEGER; next : loop_of_integer; END_ENTITY;
FUNCTION fb (b : BOOLEAN) : BOOLEAN; RETURN (b); END_FUNCTION;
FUNCTION ff (b : flag) : flag; RETURN (b); END_FUNCTION;
FUNCTION fl (l : LOGICAL) : LOGICAL; RETURN (l); END_FUNCTION;
FUNCTION as_boolean (l : LOGICAL) : BOOLEAN; RETURN (l); END_FUNCTION;
FUNCTION booleans (l : LIST OF LOGICAL) : LIST OF BOOLEAN; RETURN (l); END_FUNCTION;
FUNCTION switched (l : LOGICAL) : switch; RETURN (switch(l)); END_FUNCTION;
FUNCTION loop_value (n : INTEGER) : INTEGER;
LOCAL x : loop_of_integer; END_LOCAL;
x := loop_of_integer(7, SELF);
REPEAT i := 1 TO n; x := x.next; END_REPEAT;
RETURN (x.int);
END_FUNCTION;
FUNCTION loops : LOGICAL;
LOCAL x : loop_of_integer; END_LOCAL;
x := loop_of_integer(7, SELF);
RETURN (x :=: x.next);
END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    """An interpreter over the fixture schema (which checks clean)."""
    schema = Schema.from_express(INTERP)
    assert schema.check() == []
    return Interpreter(model_of("", schema="D"), schema)


def _e_series(terms: int) -> float:
    """14.1: e = sum over i >= 0 of 1/i!, exactly, then rounded once."""
    return float(sum(Fraction(1, math.factorial(i)) for i in range(terms)))


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # 14.1, 14.4: the nearest REAL to the exact value
        ("CONST_E", _e_series(30)),
        ("PI", math.pi),
        ("CONST_E = EXP(1.0)", True),
        ("LOG(CONST_E)", 1.0),
        ("COS(PI)", -1.0),
        ("PI * 2.0", 2 * math.pi),
        # 14.3, 14.6, 14.7: three LOGICAL values, ordered FALSE < UNKNOWN < TRUE
        ("TRUE = TRUE", True),
        ("UNKNOWN = UNKNOWN", True),
        ("FALSE < UNKNOWN", True),
        ("UNKNOWN < TRUE", True),
        ("NOT UNKNOWN", UNKNOWN),
        ("UNKNOWN AND FALSE", False),
        ("UNKNOWN OR TRUE", True),
        ("fl(UNKNOWN)", UNKNOWN),
        ("fl(u)", UNKNOWN),
        ("fb(TRUE)", True),
        ("ff(FALSE)", False),
        ("as_boolean(TRUE)", True),
        # 14.2: ? is compatible with every type, and equal to nothing known
        ("fb(?)", None),
        ("fl(?)", None),
        ("? = ?", UNKNOWN),
        ("? = 1", UNKNOWN),
        ("EXISTS(?)", False),
        ("EXISTS(UNKNOWN)", True),
        ("EXISTS(FALSE)", True),
        ("NVL(?, PI)", math.pi),
        ("switched(TRUE).on", True),
        # 14.5: SELF in an entity constructor is the instance it builds
        ("loop_value(0)", 7),
        ("loop_value(3)", 7),
        ("loops()", True),
    ],
)
def test_runtime_values(it: Interpreter, expression: str, expected: object) -> None:
    """What each constant evaluates to and how it combines."""
    value = it.evaluate(expression)
    while isinstance(value, Typed):  # ff's result is a flag (15.25 a)
        value = value.value
    assert value == expected


def test_constant_types(it: Interpreter) -> None:
    """TYPEOF: TRUE/FALSE are BOOLEAN and LOGICAL, UNKNOWN only LOGICAL."""

    def names(expression: str) -> set[str]:
        value = it.evaluate(expression)
        assert isinstance(value, NameSet)
        return {str(n) for n in value.items}

    assert names("TYPEOF(TRUE)") == {"BOOLEAN", "LOGICAL"}
    assert names("TYPEOF(FALSE)") == {"BOOLEAN", "LOGICAL"}
    assert names("TYPEOF(UNKNOWN)") == {"LOGICAL"}
    assert names("TYPEOF(PI)") == {"REAL", "NUMBER"}
    assert names("TYPEOF(CONST_E)") == {"REAL", "NUMBER"}


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        # 14.7: UNKNOWN wherever a BOOLEAN is declared
        ("fb(UNKNOWN)", "UNKNOWN is not a BOOLEAN value"),
        ("fb(u)", "UNKNOWN is not a BOOLEAN value"),
        ("ff(UNKNOWN)", "UNKNOWN is not a BOOLEAN value"),
        ("as_boolean(UNKNOWN)", "UNKNOWN is not a BOOLEAN value"),
        ("booleans([TRUE, UNKNOWN])", "UNKNOWN is not a BOOLEAN value"),
        ("switched(UNKNOWN)", "UNKNOWN is not a BOOLEAN value"),
        # 14.5: SELF outside an entity, a type or a constructor
        ("SELF", "SELF outside an entity or type"),
    ],
)
def test_runtime_errors(it: Interpreter, expression: str, message: str) -> None:
    """Values the constants' types cannot hold stop the evaluation."""
    with pytest.raises(EvalError, match=message):
        it.evaluate(expression)


# -- instance data ---------------------------------------------------------------------

DATA = """
SCHEMA d;
TYPE flag = BOOLEAN; END_TYPE;
ENTITY switch; on : BOOLEAN; state : LOGICAL; f : flag;
WHERE wr1 : state;
END_ENTITY;
ENTITY angle; radians : REAL;
WHERE wr1 : {-PI <= radians <= PI};
END_ENTITY;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def data_schema() -> Schema:
    """A schema whose attributes and rules use the constants."""
    schema = Schema.from_express(DATA)
    assert schema.check() == []
    return schema


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        # 14.7: .U. is a LOGICAL value, no BOOLEAN one
        ("#1=SWITCH(.T.,.U.,.F.);", []),
        (
            "#1=SWITCH(.U.,.T.,.F.);",
            [("type", "attribute 'on' expects BOOLEAN but has .U.")],
        ),
        (
            "#1=SWITCH(.T.,.T.,.U.);",
            [("type", "attribute 'f' expects BOOLEAN but has .U.")],
        ),
        # a WHERE rule that is UNKNOWN is not violated (9.2.2.2)
        ("#1=SWITCH(.F.,.U.,.T.);", []),
        (
            "#1=SWITCH(.F.,.F.,.T.);",
            [("where", "WHERE rule SWITCH.wr1 is not satisfied")],
        ),
        # 14.4: PI in a domain rule
        ("#1=ANGLE(3.14159);", []),
        ("#1=ANGLE(-3.14159);", []),
        ("#1=ANGLE(3.1416);", [("where", "WHERE rule ANGLE.wr1 is not satisfied")]),
        ("#1=ANGLE(-3.1416);", [("where", "WHERE rule ANGLE.wr1 is not satisfied")]),
    ],
)
def test_constants_in_instance_data(
    data_schema: Schema, record: str, expected: list[tuple[str, str]]
) -> None:
    """Attribute values and WHERE rules on instance data."""
    found = validate(model_of(record, schema="D"), data_schema, check_where=True)
    assert [(i.code, i.message) for i in found] == expected
