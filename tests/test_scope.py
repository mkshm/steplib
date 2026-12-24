"""ISO 10303-11 clause 10 (scope and visibility) across every layer.

Each rule is checked where it can be broken: in a schema (the parser's
`duplicate` issues, `check_references` and `check_semantics`), at run time
(`Interpreter`) and in instance data (`validate` with WHERE rules). As in
`test_declarations.py`, rules come in pairs: a violation and the nearest legal
text, so a check that fires too eagerly fails as surely as one that never
fires. The clause's examples are run as written, their `...` filled in.

What clause 10 asks, and where it is enforced:

- 10.1 b, one declaration per identifier per scope: schema items of any kind
  and schema names (parser), names interfaced into a schema (reference
  checker), algorithm and rule scopes - parameters, type labels, constants,
  locals, nested declarations, a rule's FOR variables and labels - and entity
  and type scopes (`check_semantics`).
- 10.2 a-c, visibility within the declaring scope and inner ones only:
  reference checking (`unresolved`).
- 10.2 d, an inner declaration hides an outer one, unless the outer one names
  a data type and the inner one does not: both the static checker and the
  interpreter resolve the innermost declaration; calling a function or
  procedure a variable hides is illegal; an entity or type declared in an
  algorithm hides the schema's one in its scope.
- 10.2 e, built-ins visible everywhere; 10.2 f / 10.3.4, enumeration items
  visible with their type unless hidden, then reachable as `type.item`.
"""

from __future__ import annotations

import pytest

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import EvalError, Interpreter

from support import model_of


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes, warnings too."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _body(body: str) -> list[tuple[str, str]]:
    return [
        (c, m)
        for c, m in _findings(f"SCHEMA s;\n{body}\nEND_SCHEMA;")
        if c != "grammar"
    ]


_G = "FUNCTION g (x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;"
_ENUM = "TYPE enum = ENUMERATION OF (e, f, g); END_TYPE;"

# -- schema (static) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # 10.1 b, 10.3.13: one identifier per schema, whatever the kinds
        (
            "FUNCTION fdef(parm : NUMBER) : INTEGER; RETURN (1); END_FUNCTION;"
            " ENTITY fdef; END_ENTITY;",
            "duplicate",
            "'fdef' is declared as a function and as an entity in one schema (10.1 b)",
        ),
        (
            "CONSTANT a : INTEGER := 1; END_CONSTANT; TYPE a = INTEGER; END_TYPE;",
            "duplicate",
            "'a' is declared as a constant and as a type in one schema",
        ),
        (
            "ENTITY p; END_ENTITY; RULE p FOR (p); WHERE wr1 : TRUE; END_RULE;",
            "duplicate",
            "'p' is declared as an entity and as a rule",
        ),
        (
            "ENTITY p; END_ENTITY; ENTITY q SUBTYPE OF (p); END_ENTITY;"
            " SUBTYPE_CONSTRAINT q FOR p; q; END_SUBTYPE_CONSTRAINT;",
            "duplicate",
            "'q' is declared as an entity and as a subtype constraint",
        ),
        (
            "PROCEDURE p; END_PROCEDURE; FUNCTION p : INTEGER; RETURN (1);"
            " END_FUNCTION;",
            "duplicate",
            "'p' is declared as a procedure and as a function",
        ),
        (
            "ENTITY e; END_ENTITY; ENTITY e; END_ENTITY;",
            "duplicate",
            "'e' is declared more than once",
        ),
        # 10.3.6 Example: a parameter and a local of the same name
        (
            "FUNCTION illegal(parm : REAL) : LOGICAL; LOCAL parm : STRING;"
            " END_LOCAL; RETURN (TRUE); END_FUNCTION;",
            "illegal",
            "PARM is declared twice in function illegal",
        ),
        # ... any two of parameters, constants, locals, nested declarations
        (
            "FUNCTION f(parm : REAL) : LOGICAL; CONSTANT parm : INTEGER := 1;"
            " END_CONSTANT; RETURN (TRUE); END_FUNCTION;",
            "illegal",
            "PARM is declared twice in function f",
        ),
        (
            "FUNCTION f(parm : REAL) : LOGICAL; FUNCTION parm : INTEGER;"
            " RETURN (1); END_FUNCTION; RETURN (TRUE); END_FUNCTION;",
            "illegal",
            "PARM is declared twice in function f",
        ),
        (
            "FUNCTION f : LOGICAL; ENTITY v; END_ENTITY; LOCAL v : INTEGER;"
            " END_LOCAL; RETURN (TRUE); END_FUNCTION;",
            "illegal",
            "V is declared twice in function f",
        ),
        (
            "PROCEDURE p(a : INTEGER); TYPE a = STRING; END_TYPE; END_PROCEDURE;",
            "illegal",
            "A is declared twice in procedure p",
        ),
        # ... and type labels (Table 9: a type label is an identifier)
        (
            "FUNCTION f(a : GENERIC:a) : INTEGER; RETURN (1); END_FUNCTION;",
            "illegal",
            "A is declared twice in function f",
        ),
        (
            "FUNCTION f(a : GENERIC:t) : INTEGER; LOCAL t : INTEGER; END_LOCAL;"
            " RETURN (1); END_FUNCTION;",
            "illegal",
            "T is declared twice in function f",
        ),
        # 10.3.11 Example: the FOR list declares a variable of the rule
        (
            "ENTITY point; END_ENTITY; RULE illegal FOR (point); LOCAL point :"
            " STRING; END_LOCAL; WHERE wr1 : TRUE; END_RULE;",
            "illegal",
            "POINT is declared twice in rule illegal",
        ),
        # ... and its rule labels are in its scope too
        (
            "ENTITY point; END_ENTITY; RULE r FOR (point); LOCAL lab : STRING;"
            " END_LOCAL; WHERE lab : TRUE; END_RULE;",
            "illegal",
            "LAB is declared twice in rule r",
        ),
        # 10.3.5: entity scope - attributes and rule labels
        (
            "ENTITY q; r : e; END_ENTITY; ENTITY e; i : INTEGER; INVERSE i : q"
            " FOR r; END_ENTITY;",
            "illegal",
            "attribute I is declared twice",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE a : a > 0; END_ENTITY;",
            "illegal",
            "rule label a is also an attribute of e",
        ),
        # 10.3.15: type scope - enumeration items and domain rule labels
        (
            "TYPE en = ENUMERATION OF (p, p); END_TYPE;",
            "illegal",
            "enumeration item P is listed twice",
        ),
        (
            "TYPE t = INTEGER; WHERE r : SELF > 0; r : SELF < 9; END_TYPE;",
            "illegal",
            "rule label R is used twice",
        ),
        # 10.2 c: not visible outside the local scope
        (
            "FUNCTION f : INTEGER; LOCAL v : INTEGER := 1; END_LOCAL; RETURN (v);"
            " END_FUNCTION; FUNCTION h : INTEGER; RETURN (v); END_FUNCTION;",
            "unresolved",
            "unresolved name 'v'",
        ),
        (
            "FUNCTION f(p : INTEGER) : INTEGER; RETURN (p); END_FUNCTION;"
            " FUNCTION h : INTEGER; RETURN (p); END_FUNCTION;",
            "unresolved",
            "unresolved name 'p'",
        ),
        (
            "ENTITY a; x : INTEGER; END_ENTITY;"
            " ENTITY b; y : INTEGER; WHERE wr1 : SELF.y > x; END_ENTITY;",
            "unresolved",
            "unresolved name 'x'",
        ),
        (
            "ENTITY p; END_ENTITY; RULE r FOR (p); LOCAL v : INTEGER := 1;"
            " END_LOCAL; WHERE wr1 : v = 1; END_RULE;"
            " FUNCTION h : INTEGER; RETURN (v); END_FUNCTION;",
            "unresolved",
            "unresolved name 'v'",
        ),
        (
            "FUNCTION f : INTEGER; FUNCTION n : INTEGER; RETURN (1); END_FUNCTION;"
            " RETURN (n); END_FUNCTION;"
            " FUNCTION h : INTEGER; RETURN (n(1)); END_FUNCTION;",
            "unresolved",
            "unknown function or entity 'n'",
        ),
        (
            "FUNCTION f : INTEGER; ENTITY ne; END_ENTITY; RETURN (1); END_FUNCTION;"
            " ENTITY e; a : ne; END_ENTITY;",
            "unresolved",
            "unknown type 'ne'",
        ),
        (
            "FUNCTION f : INTEGER; TYPE nt = INTEGER; END_TYPE; RETURN (1);"
            " END_FUNCTION; ENTITY e; a : nt; END_ENTITY;",
            "unresolved",
            "unknown type 'nt'",
        ),
        (
            "FUNCTION fx : INTEGER; TYPE en = ENUMERATION OF (zz); END_TYPE;"
            " RETURN (1); END_FUNCTION;"
            " ENTITY d; a : INTEGER; WHERE wr1 : a = zz; END_ENTITY;",
            "unresolved",
            "unresolved name 'zz'",
        ),
        # 10.3.9, 10.3.10, 10.3.1: QUERY, REPEAT and ALIAS variables
        (
            "FUNCTION f(l : LIST OF INTEGER) : INTEGER; LOCAL n : INTEGER;"
            " END_LOCAL; n := SIZEOF(QUERY(q <* l | q > 0)); RETURN (q);"
            " END_FUNCTION;",
            "unresolved",
            "unresolved name 'q'",
        ),
        (
            "FUNCTION f : INTEGER; LOCAL s : INTEGER := 0; END_LOCAL;"
            " REPEAT i := 1 TO 3; s := s + i; END_REPEAT; RETURN (i); END_FUNCTION;",
            "unresolved",
            "unresolved name 'i'",
        ),
        (
            "FUNCTION f(l : LIST OF INTEGER) : INTEGER; LOCAL n : INTEGER;"
            " END_LOCAL; ALIAS x FOR l; n := SIZEOF(x); END_ALIAS; RETURN (x);"
            " END_FUNCTION;",
            "unresolved",
            "unresolved name 'x'",
        ),
        # 10.3.16: a type label is declared by its first appearance, which is
        # in the formal parameters
        (
            "FUNCTION f(a : INTEGER) : INTEGER; LOCAL r : GENERIC:t; END_LOCAL;"
            " RETURN (1); END_FUNCTION;",
            "illegal",
            "local r: type label t is not declared by a formal parameter",
        ),
        (
            "FUNCTION f(a : GENERIC:t) : INTEGER; RETURN (1); END_FUNCTION;"
            " FUNCTION h(a : GENERIC:u) : GENERIC:t; RETURN (a); END_FUNCTION;",
            "illegal",
            "the result of h: type label t is not declared by a formal parameter",
        ),
        # 10.2 d: a variable hides an outer function or procedure of its name
        (
            f"{_G} FUNCTION f(g : STRING) : INTEGER; RETURN (g(1)); END_FUNCTION;",
            "illegal",
            "g cannot be called here: a variable of that name hides the function "
            "(10.2 d)",
        ),
        (
            f"{_G} FUNCTION f : INTEGER; LOCAL g : STRING; END_LOCAL;"
            " RETURN (g(1)); END_FUNCTION;",
            "illegal",
            "g cannot be called here",
        ),
        (
            f"{_G} ENTITY e; g : INTEGER;"
            " WHERE wr1 : EXISTS(SELF) AND (g(1) > 0); END_ENTITY;",
            "illegal",
            "g cannot be called here",
        ),
        (
            "PROCEDURE p(VAR x : INTEGER); x := 1; END_PROCEDURE;"
            " FUNCTION f(p : INTEGER) : INTEGER; LOCAL n : INTEGER; END_LOCAL;"
            " p(n); RETURN (n); END_FUNCTION;",
            "illegal",
            "p cannot be called here: a variable of that name hides the procedure",
        ),
        # ... an inner declaration is the one used: here, wrongly typed
        (
            "CONSTANT c : INTEGER := 1; END_CONSTANT; FUNCTION f : INTEGER;"
            " LOCAL c : STRING := 'x'; END_LOCAL; RETURN (c); END_FUNCTION;",
            "type",
            "RETURN value: STRING is not compatible with INTEGER",
        ),
        (
            "FUNCTION f(l : LIST OF STRING) : INTEGER; LOCAL q : INTEGER := 1;"
            " END_LOCAL; RETURN (SIZEOF(QUERY(q <* l | q > 0))); END_FUNCTION;",
            "type",
            "operator > cannot combine STRING and INTEGER",
        ),
        (
            "FUNCTION f(l : LIST OF STRING) : INTEGER; LOCAL x : INTEGER := 1;"
            " END_LOCAL; ALIAS x FOR l; RETURN (x); END_ALIAS; END_FUNCTION;",
            "type",
            "RETURN value: LIST OF STRING is not compatible with INTEGER",
        ),
        # ... an entity or type of the algorithm hides the schema's, also for
        # the parameters and result (10.3.6: the scope starts at FUNCTION)
        (
            "ENTITY e; a : INTEGER; END_ENTITY; FUNCTION f(x : e) : INTEGER;"
            " ENTITY e; b : STRING; END_ENTITY; RETURN (x.a); END_FUNCTION;",
            "type",
            "E has no attribute 'a'",
        ),
        (
            "ENTITY e; a : INTEGER; END_ENTITY; FUNCTION f : INTEGER;"
            " ENTITY e; b : STRING; END_ENTITY; LOCAL x : e; END_LOCAL;"
            " RETURN (x.a); END_FUNCTION;",
            "type",
            "E has no attribute 'a'",
        ),
        (
            "TYPE t = INTEGER; END_TYPE; FUNCTION f : t; TYPE t = STRING;"
            " END_TYPE; RETURN (1); END_FUNCTION;",
            "type",
            "RETURN value: INTEGER is not compatible with t (STRING)",
        ),
        # 10.2 f: an attribute, constant or local hides an enumeration item
        (
            f"{_ENUM} ENTITY d; attr2 : enum; e : INTEGER;"
            " WHERE wr2 : attr2 <> e; END_ENTITY;",
            "type",
            "operator <> cannot combine enum and INTEGER",
        ),
        (
            f"{_ENUM} FUNCTION fx(a : enum) : BOOLEAN; LOCAL e : INTEGER := 1;"
            " END_LOCAL; RETURN (a = e); END_FUNCTION;",
            "type",
            "operator = cannot combine enum and INTEGER",
        ),
        (
            f"CONSTANT e : INTEGER := 1; END_CONSTANT; {_ENUM}"
            " ENTITY d; attr2 : enum; WHERE wr2 : attr2 <> e; END_ENTITY;",
            "type",
            "operator <> cannot combine enum and INTEGER",
        ),
    ],
)
def test_scope_violations(body: str, code: str, fragment: str) -> None:
    found = _body(body)
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][1], found


@pytest.mark.parametrize(
    "body",
    [
        # 10.3.5 Example 1: one attribute name in two entities
        "ENTITY entity1; aatt : INTEGER; batt : INTEGER; END_ENTITY;"
        " ENTITY entity2; a : entity1; batt : INTEGER; END_ENTITY;",
        # 10.3.5 Example 2 without aatt: the label lab in both entities
        "ENTITY may_be_ok; quantity : REAL; aatt : REAL;"
        " WHERE lab : quantity >= 0.0; END_ENTITY;"
        " ENTITY legal SUBTYPE OF (may_be_ok); batt : INTEGER;"
        " WHERE lab : batt < 0; END_ENTITY;",
        # 10.1 b: items of different scopes may share a name: an enumeration
        # item and an entity, a type's rule label and an entity, a rule label
        # and an attribute of a FOR entity, two algorithms' locals
        f"{_ENUM} ENTITY e; END_ENTITY;",
        "TYPE t = INTEGER; WHERE pos : SELF > 0; END_TYPE; ENTITY pos; END_ENTITY;",
        "ENTITY p; x : INTEGER; END_ENTITY;"
        " RULE r FOR (p); WHERE x : SIZEOF(p) >= 0; END_RULE;",
        "FUNCTION f : INTEGER; LOCAL v : INTEGER := 1; END_LOCAL; RETURN (v);"
        " END_FUNCTION; FUNCTION h : STRING; LOCAL v : STRING := 'a'; END_LOCAL;"
        " RETURN (v); END_FUNCTION;",
        # a rule label repeating its rule's or entity's name
        "ENTITY p; x : INTEGER; WHERE p : x > 0; END_ENTITY;",
        # 10.2 b: outer names are visible in inner scopes
        "CONSTANT k : INTEGER := 1; END_CONSTANT;"
        " ENTITY e; a : INTEGER; WHERE wr1 : a > k; END_ENTITY;",
        "FUNCTION f(n : INTEGER) : INTEGER; FUNCTION h : INTEGER; RETURN (n);"
        " END_FUNCTION; RETURN (h); END_FUNCTION;",
        "FUNCTION f(l : LIST OF LIST OF INTEGER; n : INTEGER) : INTEGER;"
        " RETURN (SIZEOF(QUERY(q <* l | SIZEOF(QUERY(r <* q | r > n)) > 0)));"
        " END_FUNCTION;",
        # 10.2 d: an inner declaration hides an outer one, consistently used
        "CONSTANT c : INTEGER := 1; END_CONSTANT; FUNCTION f : STRING;"
        " LOCAL c : STRING := 'x'; END_LOCAL; RETURN (c); END_FUNCTION;",
        f"{_G} FUNCTION f(g : STRING) : STRING; RETURN (g); END_FUNCTION;",
        f"{_G} FUNCTION f : STRING; FUNCTION g : STRING; RETURN ('a');"
        " END_FUNCTION; RETURN (g); END_FUNCTION;",
        "FUNCTION f : INTEGER; FUNCTION h : STRING; LOCAL v : STRING := 'a';"
        " END_LOCAL; RETURN (v); END_FUNCTION; LOCAL v : INTEGER := 1;"
        " END_LOCAL; RETURN (v); END_FUNCTION;",
        "CONSTANT k : INTEGER := 1; END_CONSTANT; FUNCTION f : STRING;"
        " CONSTANT k : STRING := 'a'; END_CONSTANT; RETURN (k); END_FUNCTION;",
        "FUNCTION f(l : LIST OF STRING) : INTEGER; LOCAL q : INTEGER := 1;"
        " END_LOCAL; RETURN (SIZEOF(QUERY(q <* l | q <> 'a')) + q); END_FUNCTION;",
        "FUNCTION f(l : LIST OF LIST OF INTEGER) : INTEGER;"
        " RETURN (SIZEOF(QUERY(q <* l | SIZEOF(QUERY(q <* q | q > 0)) > 0)));"
        " END_FUNCTION;",
        "FUNCTION f : INTEGER; LOCAL i : STRING := 'a'; END_LOCAL;"
        " REPEAT i := 1 TO 3; RETURN (i + 1); END_REPEAT; RETURN (0); END_FUNCTION;",
        "ENTITY e; a : LIST OF INTEGER; q : STRING;"
        " WHERE wr1 : SIZEOF(QUERY(q <* a | q > 0)) = 0; END_ENTITY;",
        "ENTITY e; a : INTEGER; END_ENTITY; FUNCTION f(x : e) : STRING;"
        " ENTITY e; b : STRING; END_ENTITY; RETURN (x.b); END_FUNCTION;",
        # ... except where the outer name is a data type and the inner one is
        # not: both stay visible (an attribute typed by its namesake; a local
        # named like the entity it holds, built with that entity's constructor)
        "TYPE label = STRING; END_TYPE; ENTITY e; label : label; END_ENTITY;",
        "ENTITY pt; x : REAL; END_ENTITY; FUNCTION f : REAL;"
        " LOCAL pt : pt := pt(1.0); END_LOCAL; RETURN (pt.x); END_FUNCTION;",
        "TYPE label = STRING; END_TYPE; FUNCTION f(label : label) : label;"
        " RETURN (label); END_FUNCTION;",
        # 10.2 e: built-ins everywhere, also beside a namesake attribute
        "ENTITY d; attr1 : INTEGER; WHERE wr1 : ODD(attr1); END_ENTITY;",
        "ENTITY d; sizeof : INTEGER; l : LIST OF INTEGER;"
        " WHERE wr1 : SIZEOF(l) > 0; END_ENTITY;",
        # 10.2 f: enumeration items visible with their type; prefixed when hidden
        f"{_ENUM} ENTITY d; attr2 : enum; WHERE wr2 : attr2 <> e; END_ENTITY;",
        f"{_ENUM} ENTITY d; attr2 : enum; e : INTEGER;"
        " WHERE wr2 : attr2 <> enum.e; END_ENTITY;",
        f"{_ENUM} FUNCTION fx(a : enum) : BOOLEAN; LOCAL e : INTEGER := 1;"
        " END_LOCAL; RETURN (a = enum.e); END_FUNCTION;",
        # 10.3.16: type labels in parameters, locals and result; procedures;
        # entities (redeclared in subtypes)
        "FUNCTION f(a : AGGREGATE:t OF INTEGER) : AGGREGATE:t OF INTEGER;"
        " LOCAL r : AGGREGATE:t OF INTEGER := a; END_LOCAL; RETURN (r);"
        " END_FUNCTION;",
        "PROCEDURE p(a : GENERIC:t; VAR b : GENERIC:t); LOCAL c : GENERIC:t;"
        " END_LOCAL; c := a; b := c; END_PROCEDURE;",
        "ENTITY l ABSTRACT; a : AGGREGATE:t OF INTEGER; b : AGGREGATE:t OF"
        " INTEGER; END_ENTITY; ENTITY m SUBTYPE OF (l); SELF\\l.a : LIST OF"
        " INTEGER; SELF\\l.b : LIST OF INTEGER; END_ENTITY;",
        # 10.3.11: the rule's FOR variable is its entity's population
        "ENTITY point; x : REAL; END_ENTITY; RULE r FOR (point);"
        " WHERE wr1 : SIZEOF(QUERY(p <* point | p.x > 0.0)) >= 0; END_RULE;",
        # 10.3.14: a subtype constraint names subtypes in its entity's scope
        "ENTITY p; a : INTEGER; END_ENTITY; ENTITY q SUBTYPE OF (p); END_ENTITY;"
        " ENTITY r SUBTYPE OF (p); END_ENTITY;"
        " SUBTYPE_CONSTRAINT sc FOR p; ONEOF(q, r); END_SUBTYPE_CONSTRAINT;",
        # the 9.6 Example 2 entity of a rule, used only there
        "ENTITY c; END_ENTITY; ENTITY b; a1 : c; END_ENTITY; RULE vu FOR (b);"
        " ENTITY temp; a1 : c; END_ENTITY; LOCAL s : SET OF temp := []; END_LOCAL;"
        " REPEAT i := 1 TO SIZEOF(b); s := s + temp(b[i].a1); END_REPEAT;"
        " WHERE wr1 : VALUE_UNIQUE(s); END_RULE;",
    ],
)
def test_scope_legal(body: str) -> None:
    assert _body(body) == []


_EXAMPLE_10_2 = """
SCHEMA example;

CONSTANT
  b : INTEGER := 1 ;
  c : BOOLEAN := TRUE ;
END_CONSTANT;

TYPE enum = ENUMERATION OF ( e, f, g );
END_TYPE;

ENTITY entity1;
 a : INTEGER;
WHERE
  wr1: a > 0 ; --"entity1.wr1" obeys rule (a): a is visible in local scope
  wr2: a <> b ; --"entity1.wr2" obeys rule (b): b is visible from outer scope
END_ENTITY;

ENTITY entity2;
  c : REAL; --"entity2.c" obeys rule (c) constant c invisible here
END_ENTITY;

ENTITY d;
  attr1 : INTEGER;
  attr2 : enum;
WHERE
  wr1: ODD(attr1); --"d.wr1" obeys rule (d) ODD is visible anywhere
  wr2: attr2 <> e; --"d.wr2" obeys rule (e) e is visible outside the scope
END_ENTITY; --"d.wr2" defined by the type enum

END_SCHEMA;
"""


def test_example_10_2() -> None:
    """10.2's example, verbatim, checks clean."""
    assert _findings(_EXAMPLE_10_2) == []


def test_example_10_3_5_2() -> None:
    """10.3.5 Example 2: illegal only for aatt; the two labels lab do not clash."""
    assert _body(
        "ENTITY may_be_ok; quantity : REAL; aatt : REAL;"
        " WHERE lab : quantity >= 0.0; END_ENTITY;"
        " ENTITY illegal SUBTYPE OF (may_be_ok); aatt : INTEGER; batt : INTEGER;"
        " WHERE lab : batt < 0; END_ENTITY;"
    ) == [
        (
            "illegal",
            "attribute AATT is already inherited; a subtype can only redeclare it "
            "(SELF\\supertype.aatt)",
        )
    ]


def test_example_10_3_13() -> None:
    """10.3.13 Example: illegal "on two counts", as the standard says."""
    found = _findings(
        "SCHEMA another_schema; ENTITY adef; END_ENTITY; END_SCHEMA;"
        " SCHEMA incorrect; USE FROM another_schema (adef);"
        " FUNCTION fdef(parm : NUMBER) : INTEGER; RETURN (1); END_FUNCTION;"
        " TYPE adef = STRING; END_TYPE; ENTITY fdef; END_ENTITY; END_SCHEMA;"
    )
    assert sorted(found) == [
        (
            "duplicate",
            "'adef' is interfaced from another_schema and also declared as a type "
            "in incorrect (10.1 b)",
        ),
        (
            "duplicate",
            "'fdef' is declared as a function and as an entity in one schema (10.1 b)",
        ),
    ]


_A = "SCHEMA a; ENTITY x; END_ENTITY; ENTITY z; r : x; END_ENTITY; END_SCHEMA;"
_B = "SCHEMA b; ENTITY x; END_ENTITY; END_SCHEMA;"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 10.1 b: two routes to one initial declaration count once (11.3)
        (
            f"{_A} SCHEMA m; USE FROM a (x); END_SCHEMA;"
            " SCHEMA c; USE FROM a (x); USE FROM m (x); END_SCHEMA;",
            [],
        ),
        (f"{_A} SCHEMA c; USE FROM a (x); REFERENCE FROM a (x); END_SCHEMA;", []),
        # ... two declarations under one name do not
        (
            f"{_A} {_B} SCHEMA c; USE FROM a (x); REFERENCE FROM b (x); END_SCHEMA;",
            ["'x' is interfaced from a and from b as two different declarations"],
        ),
        # ... unless renamed apart
        (f"{_A} {_B} SCHEMA c; USE FROM a (x); USE FROM b (x AS bx); END_SCHEMA;", []),
        (
            f"{_A} {_B} SCHEMA c; USE FROM a (x AS y); USE FROM b (x AS y);"
            " END_SCHEMA;",
            ["'y' is interfaced from a and from b as two different declarations"],
        ),
        # an interfaced name is not declared again, also after AS
        (
            f"{_A} SCHEMA c; REFERENCE FROM a (x); ENTITY x; END_ENTITY; END_SCHEMA;",
            ["'x' is interfaced from a and also declared as an entity in c"],
        ),
        (
            f"{_A} SCHEMA c; USE FROM a (x AS w); FUNCTION w : INTEGER; RETURN (1);"
            " END_FUNCTION; END_SCHEMA;",
            ["'w' is interfaced from a and also declared as a function in c"],
        ),
        (f"{_A} SCHEMA c; USE FROM a (x AS w); ENTITY x; END_ENTITY; END_SCHEMA;", []),
        # an implicitly interfaced item is not visible (11.4): no clash
        (f"{_A} SCHEMA c; USE FROM a (z); ENTITY x; END_ENTITY; END_SCHEMA;", []),
        # 10.3.13: schema identifiers share one scope
        (
            "SCHEMA s; END_SCHEMA; SCHEMA s; END_SCHEMA;",
            ["schema 's' is declared twice"],
        ),
    ],
)
def test_interfaced_names(text: str, expected: list[str]) -> None:
    found = [m for _, m in _findings(text)]
    assert len(found) == len(expected), found
    for message, fragment in zip(found, expected, strict=True):
        assert fragment in message, found


# -- run time (interpreter) ----------------------------------------------------------

INTERP = """
SCHEMA d;
CONSTANT k : INTEGER := 1; END_CONSTANT;
TYPE enum = ENUMERATION OF (e, f); END_TYPE;
ENTITY pt; x : REAL; END_ENTITY;
FUNCTION g (x : INTEGER) : INTEGER; RETURN (x * 100); END_FUNCTION;
FUNCTION local_k : STRING; LOCAL k : STRING := 'local'; END_LOCAL; RETURN (k);
END_FUNCTION;
FUNCTION param_k (k : INTEGER) : INTEGER; RETURN (k); END_FUNCTION;
FUNCTION outer_k : INTEGER; RETURN (k); END_FUNCTION;
FUNCTION nested_g (n : INTEGER) : INTEGER;
  FUNCTION g (x : INTEGER) : INTEGER; RETURN (x + n); END_FUNCTION;
  RETURN (g(1)); END_FUNCTION;
FUNCTION nested_k : STRING; CONSTANT k : STRING := 'inner'; END_CONSTANT;
  RETURN (k); END_FUNCTION;
FUNCTION query_q (l : LIST OF INTEGER) : INTEGER; LOCAL q : INTEGER := 100;
  END_LOCAL; RETURN (SIZEOF(QUERY(q <* l | q > 1)) + q); END_FUNCTION;
FUNCTION repeat_i : INTEGER; LOCAL i : INTEGER := 100; s : INTEGER := 0;
  END_LOCAL; REPEAT i := 1 TO 3; s := s + i; END_REPEAT;
  RETURN (s * 1000 + i); END_FUNCTION;
FUNCTION alias_x (l : LIST OF INTEGER) : INTEGER;
  LOCAL x : INTEGER := 7; y : INTEGER; END_LOCAL;
  ALIAS x FOR l; y := SIZEOF(x); END_ALIAS; RETURN (y * 10 + x); END_FUNCTION;
FUNCTION is_e (a : enum) : LOGICAL; RETURN (a = e); END_FUNCTION;
FUNCTION hidden_e (a : enum) : LOGICAL; LOCAL e : enum := f; END_LOCAL;
  RETURN (a = e); END_FUNCTION;
FUNCTION prefixed_e (a : enum) : LOGICAL; LOCAL e : enum := f; END_LOCAL;
  RETURN (a = enum.e); END_FUNCTION;
FUNCTION pt_local : REAL; LOCAL pt : pt := pt(2.5); END_LOCAL; RETURN (pt.x);
END_FUNCTION;
FUNCTION nested_query (l : LIST OF LIST OF INTEGER) : INTEGER;
  RETURN (SIZEOF(QUERY(q <* l | SIZEOF(QUERY(q <* q | q > 0)) > 1)));
END_FUNCTION;
FUNCTION local_entity : INTEGER;
  ENTITY loc; x : INTEGER; END_ENTITY;
  RETURN (loc(3).x + SIZEOF(TYPEOF(loc(1)))); END_FUNCTION;
FUNCTION hiding_entity : STRING;
  ENTITY pt; s : STRING; END_ENTITY;
  RETURN (pt('inner').s); END_FUNCTION;
FUNCTION local_type : INTEGER;
  TYPE small = INTEGER; END_TYPE;
  LOCAL v : small := 2; END_LOCAL; RETURN (v); END_FUNCTION;
FUNCTION local_subtype : REAL;
  ENTITY sub SUBTYPE OF (pt); END_ENTITY;
  LOCAL v : pt; END_LOCAL; v := pt(1.0) || sub(); RETURN (v.x); END_FUNCTION;
FUNCTION hiding_type : INTEGER;
  TYPE enum = INTEGER; END_TYPE;
  LOCAL v : enum := 1; END_LOCAL; RETURN (v); END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(INTERP)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of("", schema="D"), schema)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # 10.2 b, d: outer names unless redeclared inside
        ("outer_k()", 1),
        ("local_k()", "local"),
        ("param_k(5)", 5),
        ("nested_k()", "inner"),
        ("g(1)", 100),
        ("nested_g(5)", 6),
        # 10.3.9, 10.3.10, 10.3.1: the implicit variables live in their
        # statement or expression only; the hidden local is untouched
        ("query_q([1, 2, 3])", 102),
        ("repeat_i()", 6100),
        ("alias_x([1, 2])", 27),
        ("nested_query([[1, 2], [0, 1], [3, 4]])", 2),
        # 10.2 f: an enumeration item, unless a local hides it
        ("is_e(e)", True),
        ("is_e(f)", False),
        ("hidden_e(f)", True),
        ("hidden_e(e)", False),
        ("prefixed_e(e)", True),
        # 10.2 d: an entity and a local of its name are both visible
        ("pt_local()", 2.5),
        # 10.3.6: an entity declared in a function
        ("local_entity()", 4),
        # ... and a type
        ("local_type()", 2),
    ],
)
def test_resolution_at_run_time(it: Interpreter, expr: str, expected: object) -> None:
    value = it.evaluate(expr)
    assert getattr(value, "name", value) == expected or value == expected


@pytest.mark.parametrize(
    ("expr", "reason"),
    [
        ("hiding_entity()", "hides another entity"),
        ("hiding_type()", "hides a schema type"),
        ("local_subtype()", "has supertypes"),
    ],
)
def test_unsupported_local_declarations(
    it: Interpreter, expr: str, reason: str
) -> None:
    """What would be confused with a schema declaration is refused instead.

    Entity values and declared types are looked up by name, so an
    algorithm's entity or type hiding the schema's (10.2 d), or an entity of
    the algorithm inheriting from the schema's, is not evaluated: never
    evaluated wrongly.
    """
    with pytest.raises(EvalError, match=reason):
        it.evaluate(expr)


def test_two_algorithms_one_local_entity_name() -> None:
    """The same name for two algorithm-local entities: the second is refused."""
    schema = Schema.from_express(
        "SCHEMA d; FUNCTION f1 : INTEGER; ENTITY t; a : INTEGER; END_ENTITY;"
        " RETURN (t(1).a); END_FUNCTION;"
        " FUNCTION f2 : STRING; ENTITY t; b : STRING; END_ENTITY;"
        " RETURN (t('x').b); END_FUNCTION; END_SCHEMA;"
    )
    interp = Interpreter(model_of("", schema="D"), schema)
    assert interp.evaluate("f1()") == 1
    assert interp.evaluate("f1()") == 1  # the same declaration again: fine
    with pytest.raises(EvalError, match="hides another entity"):
        interp.evaluate("f2()")


# -- instance data (validate) --------------------------------------------------------

DATA = _EXAMPLE_10_2.replace(
    "END_SCHEMA;",
    """
ENTITY may_be_ok; quantity : REAL; aatt : REAL;
WHERE lab : quantity >= 0.0; END_ENTITY;
ENTITY legal SUBTYPE OF (may_be_ok); batt : INTEGER;
WHERE lab : batt < 0; END_ENTITY;
ENTITY hides; attr2 : enum; e : INTEGER;
WHERE wr1 : attr2 <> enum.e; wr2 : e > 0; END_ENTITY;
ENTITY c1; n : INTEGER; END_ENTITY;
ENTITY d1; END_ENTITY;
ENTITY b1; a1 : c1; a2 : d1; END_ENTITY;
RULE vu FOR (b1);
  ENTITY temp; a1 : c1; a2 : d1; END_ENTITY;
  LOCAL s : SET OF temp := []; END_LOCAL;
  REPEAT i := 1 TO SIZEOF(b1); s := s + temp(b1[i].a1, b1[i].a2); END_REPEAT;
WHERE wr1 : VALUE_UNIQUE(s);
END_RULE;
RULE ordered FOR (b1);
  FUNCTION twice (x : INTEGER) : INTEGER; RETURN (2 * x); END_FUNCTION;
  CONSTANT k : INTEGER := m + 1; m : INTEGER := 1; END_CONSTANT;
  LOCAL n : INTEGER := twice(k); END_LOCAL;
WHERE wr1 : n = 4;
END_RULE;
END_SCHEMA;""",
)


@pytest.fixture(scope="module")
def data() -> Schema:
    s = Schema.from_express(DATA)
    assert s.check() == [], [str(i) for i in s.check()]
    return s


def _issues(schema: Schema, records: str) -> list[tuple[str, str]]:
    result = validate(model_of(records, schema="EXAMPLE"), schema, check_where=True)
    assert result.where_stats is not None
    assert result.where_stats.errors == 0, result.where_stats  # all evaluated
    return [(i.code, i.message) for i in result]


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        # 10.2's example: a local (a), outer (b), built-in (ODD) and
        # enumeration item (e) names, each deciding one rule
        ("#1=ENTITY1(2);", []),
        ("#1=ENTITY1(0);", ["ENTITY1.wr1"]),
        ("#1=ENTITY1(1);", ["ENTITY1.wr2"]),
        ("#1=ENTITY2(1.5);", []),
        ("#1=D(3,.F.);", []),
        ("#1=D(2,.F.);", ["D.wr1"]),
        ("#1=D(3,.E.);", ["D.wr2"]),
        # 10.3.5 Example 2: the two labels lab are separate rules, both checked
        ("#1=(LEGAL(-1)MAY_BE_OK(1.,0.));", []),
        ("#1=(LEGAL(-1)MAY_BE_OK(-1.,0.));", ["MAY_BE_OK.lab"]),
        ("#1=(LEGAL(1)MAY_BE_OK(1.,0.));", ["LEGAL.lab"]),
        ("#1=(LEGAL(1)MAY_BE_OK(-1.,0.));", ["LEGAL.lab", "MAY_BE_OK.lab"]),
        # 10.2 f: the attribute e hides the item, reached as enum.e
        ("#1=HIDES(.F.,1);", []),
        ("#1=HIDES(.E.,1);", ["HIDES.wr1"]),
        ("#1=HIDES(.F.,0);", ["HIDES.wr2"]),
        # 10.3.11: a rule's own entity (9.6 Example 2) and its functions and
        # constants, initialised in dependency order
        ("#1=C1(1);#2=D1();#3=B1(#1,#2);#4=C1(2);#5=B1(#4,#2);", []),
        ("#1=C1(1);#2=D1();#3=B1(#1,#2);#4=C1(1);#5=B1(#4,#2);", ["vu.wr1"]),
    ],
)
def test_rules_see_their_scopes(
    data: Schema, records: str, expected: list[str]
) -> None:
    found = _issues(data, records)
    assert len(found) == len(expected), found
    for (_, message), fragment in zip(
        sorted(found, key=lambda x: x[1]), expected, strict=True
    ):
        assert fragment in message, found
