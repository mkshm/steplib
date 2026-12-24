r"""ISO 10303-11 clause 9 (declarations) across every layer.

Each rule of clause 9 is checked where it can be broken: in a schema
(`check_semantics`), at run time (`Interpreter`) and in instance data
(`validate`). As in `test_data_types.py`, rules come in pairs - a violation and
the nearest legal text - so that a check that fires too eagerly fails as
surely as one that never fires. The standard's own examples are run as
written, except for their `...` elisions and five errors in them, each noted
where it is corrected (`test_errors_in_the_standards_examples` pins them).

Two oracles are written from the clause's wording alone: 9.2.7's rules for
aggregate bounds and BINARY/STRING/REAL widths (against attribute
redeclaration), and 9.2.5's reading of ONEOF, AND and ANDOR as constraints on
populations (against `validate`, on random supertype expressions).

Deliberate leniency, not tested as violations: a value of a supertype passed
or assigned where a subtype is declared (9.5.3.4's example calls
`test(v_b, v_a)` invalid) may hold a subtype instance at run time, so it is
not judged statically; neither is REAL to INTEGER (an integral REAL fits).
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21 import express as ex
from step21.interpreter import Agg, EvalError, Interpreter

from support import model_of

# -- schema (static) -------------------------------------------------------------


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


_PT = "ENTITY pt; x, y, z : REAL; END_ENTITY;"
_SUB = "ENTITY s; a : NUMBER; END_ENTITY; ENTITY t SUBTYPE OF (s); "


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # 9.1 a, b, e: domain rules are LOGICAL, mention SELF, have unique labels
        (
            "TYPE t = INTEGER; WHERE wr1 : SELF + 1; END_TYPE;",
            "type",
            "WHERE rule wr1 must be LOGICAL, not INTEGER",
        ),
        (
            "TYPE t = INTEGER; WHERE wr1 : 1 > 0; END_TYPE;",
            "illegal",
            "domain rule t.wr1 does not refer to SELF (9.1 b)",
        ),
        (
            "TYPE t = INTEGER; WHERE r : SELF > 0; r : SELF < 9; END_TYPE;",
            "illegal",
            "rule label R is used twice",
        ),
        # 9.2 a: attribute names and rule labels are unique in an entity
        ("ENTITY e; a : INTEGER; a : REAL; END_ENTITY;", "illegal", "A is declared"),
        ("ENTITY e; a, a : INTEGER; END_ENTITY;", "illegal", "attribute A is declared"),
        (
            "ENTITY e; a : INTEGER; DERIVE a : INTEGER := 1; END_ENTITY;",
            "illegal",
            "attribute A is declared twice",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE a : a > 0; END_ENTITY;",
            "illegal",
            "rule label a is also an attribute of e (9.2 a)",
        ),
        (
            "ENTITY e; a, b : INTEGER; UNIQUE r : a; WHERE r : b > 0; END_ENTITY;",
            "illegal",
            "rule label R is used twice",
        ),
        # 9.2 b, 9.2.3.3 a: an inherited name is only redeclared, never declared
        (
            _SUB + "a : INTEGER; END_ENTITY;",
            "illegal",
            "attribute A is already inherited; a subtype can only redeclare it",
        ),
        (
            "ENTITY s; a : INTEGER; END_ENTITY; ENTITY m SUBTYPE OF (s); END_ENTITY;"
            " ENTITY t SUBTYPE OF (m); DERIVE a : INTEGER := 1; END_ENTITY;",
            "illegal",
            "attribute A is already inherited",
        ),
        # 9.2.1.1 c, 9.2.1.2 c: no GENERIC explicit or derived attribute
        (
            "ENTITY e; a : LIST OF GENERIC; END_ENTITY;",
            "illegal",
            "attribute a is of the generalized type LIST OF GENERIC",
        ),
        (
            "ENTITY e; DERIVE a : GENERIC := 1; END_ENTITY;",
            "illegal",
            "attribute a is of the generalized type GENERIC",
        ),
        # 9.2.1.2 a: the expression is assignment compatible
        (
            "ENTITY e; a : INTEGER; DERIVE d : STRING := a + 1; END_ENTITY;",
            "type",
            "DERIVE d: INTEGER is not compatible with STRING",
        ),
        # 9.2.1.3 a: FOR names an explicit attribute
        (
            "ENTITY q; DERIVE r : e := ?; END_ENTITY; ENTITY e; INVERSE i : q FOR r;"
            " END_ENTITY;",
            "illegal",
            "INVERSE i: q.r is a derived attribute, not an explicit attribute "
            "(9.2.1.3 a)",
        ),
        (
            "ENTITY q; INVERSE r : e FOR x; END_ENTITY;"
            " ENTITY e; x : q; INVERSE i : q FOR r; END_ENTITY;",
            "illegal",
            "INVERSE i: q.r is an inverse attribute, not an explicit attribute",
        ),
        # 9.2.1.3 b: ... whose type can refer to the entity
        (
            "ENTITY p; END_ENTITY; ENTITY q; r : p; END_ENTITY;"
            " ENTITY e; INVERSE i : q FOR r; END_ENTITY;",
            "illegal",
            "INVERSE i: q.r (p) can never refer to a e",
        ),
        # 9.2.1.3 c: a subtype named in INVERSE does not derive the attribute
        (
            "ENTITY q; r : e; END_ENTITY;"
            " ENTITY qs SUBTYPE OF (q); DERIVE SELF\\q.r : e := ?; END_ENTITY;"
            " ENTITY e; INVERSE i : qs FOR r; END_ENTITY;",
            "illegal",
            "INVERSE i: qs redeclares r as a derived attribute (9.2.1.3 c)",
        ),
        # 9.2.1.3 d: an attribute name ambiguous in the graph is qualified
        (
            "ENTITY q1; r : e; END_ENTITY; ENTITY q2; r : e; END_ENTITY;"
            " ENTITY q SUBTYPE OF (q1, q2); END_ENTITY;"
            " ENTITY e; INVERSE i : q FOR r; END_ENTITY;",
            "illegal",
            "INVERSE i: q.r is inherited from q1 and q2: qualify it",
        ),
        # 9.2.2.1: UNIQUE names attributes
        (
            "ENTITY e; a : INTEGER; UNIQUE ur1 : zz; END_ENTITY;",
            "unresolved",
            "UNIQUE names unknown attribute 'zz'",
        ),
        # 9.2.2.2 a, b: LOGICAL; refers to SELF or an attribute
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : a + 1; END_ENTITY;",
            "type",
            "WHERE rule wr1 must be LOGICAL, not INTEGER",
        ),
        (
            "ENTITY e; a : INTEGER; WHERE wr1 : 1 > 0; END_ENTITY;",
            "illegal",
            "WHERE rule wr1 refers neither to SELF nor to an attribute (9.2.2.2 b)",
        ),
        # 9.2.3 f: the graph is acyclic
        (
            "ENTITY a SUBTYPE OF (a); END_ENTITY;",
            "illegal",
            "a is its own supertype (cyclic SUBTYPE OF)",
        ),
        # 9.2.3.2: a supertype expression names subtypes that name the entity
        (
            "ENTITY a SUPERTYPE OF (ONEOF(b, c)); END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); END_ENTITY; ENTITY c; END_ENTITY;",
            "illegal",
            "SUPERTYPE OF names c, which is not a subtype of a",
        ),
        (
            "ENTITY a SUPERTYPE OF (b ANDOR c); END_ENTITY;"
            " ENTITY b SUBTYPE OF (a); END_ENTITY; ENTITY c SUBTYPE OF (b);"
            " END_ENTITY;",
            "illegal",
            "SUPERTYPE OF names c, which does not declare SUBTYPE OF (a) (9.2.3.2)",
        ),
        # 9.2.3.3 b: a name two supertypes declare is prefixed
        (
            "ENTITY e1; attr : REAL; END_ENTITY; ENTITY e2; attr : BINARY;"
            " END_ENTITY; ENTITY e12 SUBTYPE OF (e1, e2); WHERE positive :"
            " attr > 0.0; END_ENTITY;",
            "illegal",
            "attr is inherited from e1 and e2: qualify it (SELF\\e1.attr, 9.2.3.3 b)",
        ),
        # 9.2.3.4 a: the new type specializes the old (more in test_9_2_7_*)
        (
            _SUB + "SELF\\s.a : STRING; END_ENTITY;",
            "illegal",
            "redeclared s.a : STRING is not a specialization of NUMBER",
        ),
        # 9.2.3.4: OPTIONAL may become mandatory, not the reverse
        (
            "ENTITY s; a : INTEGER; END_ENTITY; ENTITY t SUBTYPE OF (s);"
            " SELF\\s.a : OPTIONAL INTEGER; END_ENTITY;",
            "illegal",
            "redeclaration makes the mandatory s.a OPTIONAL",
        ),
        # 9.2.3.4: explicit may become derived, not the reverse
        (
            "ENTITY s; DERIVE a : INTEGER := 1; END_ENTITY;"
            " ENTITY t SUBTYPE OF (s); SELF\\s.a : INTEGER; END_ENTITY;",
            "illegal",
            "s.a is a derived attribute; a subtype cannot redeclare it as an "
            "explicit attribute (9.2.3.4)",
        ),
        # 9.2.3.4 b, d: SELF\entity.attr, entity the declarer or a redeclarer
        (
            "ENTITY s; a : INTEGER; END_ENTITY; ENTITY t; SELF\\s.a : INTEGER;"
            " END_ENTITY;",
            "unresolved",
            "'s' is not a supertype here",
        ),
        (
            "ENTITY s; a : NUMBER; END_ENTITY; ENTITY m SUBTYPE OF (s); END_ENTITY;"
            " ENTITY t SUBTYPE OF (m); SELF\\m.a : INTEGER; END_ENTITY;",
            "illegal",
            "SELF\\m.a: m neither declares nor redeclares a (9.2.3.4 d)",
        ),
        # 9.2.3.4 f: RENAMED does not reuse a supertype's attribute name
        (
            "ENTITY s; a, b : NUMBER; END_ENTITY; ENTITY t SUBTYPE OF (s);"
            " SELF\\s.a RENAMED b : INTEGER; END_ENTITY;",
            "illegal",
            "s.a RENAMED b: a supertype already has an attribute b (9.2.3.4 f)",
        ),
        # 9.2.4: a non-abstract subtype redeclares generalized attributes
        (
            "ENTITY l ABSTRACT; st : GENERIC_ENTITY; END_ENTITY;"
            " ENTITY m SUBTYPE OF (l); END_ENTITY;",
            "illegal",
            "attribute st, inherited from l, is of the generalized type GENERIC_ENTITY",
        ),
        (
            "ENTITY l ABSTRACT; st : GENERIC_ENTITY; END_ENTITY;"
            " ENTITY m SUBTYPE OF (l); SELF\\l.st : INTEGER; END_ENTITY;",
            "illegal",
            "redeclared l.st : INTEGER is not a specialization of GENERIC_ENTITY",
        ),
        # 9.2.6 a, c: one argument per own explicit attribute, of its type;
        # a redeclared inherited attribute is not a parameter
        (
            f"CONSTANT o : pt := pt(0.0, 0.0); END_CONSTANT; {_PT}",
            "illegal",
            "entity constructor pt takes 3 argument(s), not 2 (9.2.6 a)",
        ),
        (
            f"CONSTANT o : pt := pt('a', 0.0, 0.0); END_CONSTANT; {_PT}",
            "type",
            "argument 1 of entity constructor pt is STRING, not compatible with "
            "REAL (9.2.6 c)",
        ),
        (
            "CONSTANT o : t := s(1) || t(1, 2); END_CONSTANT;"
            f" {_SUB} SELF\\s.a : INTEGER; b : INTEGER; END_ENTITY;",
            "illegal",
            "entity constructor t takes 1 argument(s), not 2",
        ),
        # 9.4: acyclic, assignment compatible, never modified
        (
            "CONSTANT a : INTEGER := a + 1; END_CONSTANT;",
            "illegal",
            "constant a is initialised in terms of itself (9.4)",
        ),
        (
            "CONSTANT a : INTEGER := 'x'; END_CONSTANT;",
            "type",
            "constant value: STRING is not compatible with INTEGER",
        ),
        (
            "CONSTANT a : INTEGER := 1; END_CONSTANT;"
            " FUNCTION f : INTEGER; a := 2; RETURN (a); END_FUNCTION;",
            "illegal",
            "cannot assign to the constant a",
        ),
        # 9.5.1 a-d: RETURN on every path, with a compatible value; no VAR
        (
            "FUNCTION f (b : BOOLEAN) : INTEGER; IF b THEN RETURN (1); END_IF;"
            " END_FUNCTION;",
            "illegal",
            "function f can end without a RETURN (9.5.1 a)",
        ),
        (
            "FUNCTION f (n : INTEGER) : INTEGER; CASE n OF 1 : RETURN (1);"
            " OTHERWISE : n := 0; END_CASE; END_FUNCTION;",
            "illegal",
            "function f can end without a RETURN",
        ),
        (
            "FUNCTION f : INTEGER; REPEAT UNTIL FALSE; ESCAPE; END_REPEAT;"
            " END_FUNCTION;",
            "illegal",
            "function f can end without a RETURN",
        ),
        (
            "FUNCTION f : INTEGER; RETURN; END_FUNCTION;",
            "illegal",
            "RETURN in a function needs a value",
        ),
        (
            "FUNCTION f : INTEGER; RETURN ('x'); END_FUNCTION;",
            "type",
            "RETURN value: STRING is not compatible with INTEGER",
        ),
        # 9.5.2: a procedure returns no value
        (
            "PROCEDURE p; RETURN (1); END_PROCEDURE;",
            "illegal",
            "RETURN with a value in a procedure",
        ),
        # 9.5.3: parameter names are unique in the algorithm
        (
            "FUNCTION f (a : INTEGER; a : REAL) : INTEGER; RETURN (1); END_FUNCTION;",
            "illegal",
            "A is declared twice in function f",
        ),
        # 9.5.3.1-9.5.3.3 b: a generalized result or local has a parameter's label
        (
            "FUNCTION f (a : GENERIC) : GENERIC; RETURN (a); END_FUNCTION;",
            "illegal",
            "the result of f is of type GENERIC without a type label (9.5.3)",
        ),
        (
            "FUNCTION f (a : AGGREGATE OF INTEGER) : AGGREGATE OF INTEGER;"
            " RETURN (a); END_FUNCTION;",
            "illegal",
            "the result of f is of type AGGREGATE without a type label",
        ),
        (
            "FUNCTION f (a : GENERIC_ENTITY:t) : INTEGER;"
            " LOCAL x : SET OF GENERIC_ENTITY; END_LOCAL; RETURN (1); END_FUNCTION;",
            "illegal",
            "local x is of type GENERIC_ENTITY without a type label",
        ),
        (
            "FUNCTION f (a : GENERIC:t) : GENERIC:u; RETURN (a); END_FUNCTION;",
            "illegal",
            "the result of f: type label u is not declared by a formal parameter "
            "(9.5.3.4)",
        ),
        # 9.5.3.2 a: GENERIC only in functions and procedures
        (
            "ENTITY p; END_ENTITY; RULE r FOR (p);"
            " LOCAL x : LIST OF GENERIC; END_LOCAL;"
            " WHERE wr1 : SIZEOF(p) >= 0; END_RULE;",
            "illegal",
            "local x of rule r is of a generalized type",
        ),
        # 9.5.3.4 b: arguments sharing a label have compatible types
        (
            "FUNCTION test (p1 : GENERIC:x; p2 : GENERIC:x) : GENERIC:x;"
            " RETURN (p1); END_FUNCTION;"
            " FUNCTION u : INTEGER; RETURN (test(1, 'x')); END_FUNCTION;",
            "type",
            "argument 2 of test is STRING, but its type label x stands for "
            "INTEGER (9.5.3.4 b)",
        ),
        # 9.5.4: acyclic initialisation
        (
            "FUNCTION f : INTEGER; LOCAL a : INTEGER := a + 1; END_LOCAL;"
            " RETURN (a); END_FUNCTION;",
            "illegal",
            "local a is initialised in terms of itself (9.5.4)",
        ),
        (
            "FUNCTION f : INTEGER; LOCAL a : INTEGER := 'x'; END_LOCAL;"
            " RETURN (a); END_FUNCTION;",
            "type",
            "initial value of a: STRING is not compatible with INTEGER",
        ),
        # 9.6 a: LOGICAL rules; implicit declaration: FOR populations only
        (
            "ENTITY p; END_ENTITY; RULE r FOR (p); WHERE wr1 : SIZEOF(p); END_RULE;",
            "type",
            "WHERE rule wr1 must be LOGICAL, not INTEGER",
        ),
        (
            "ENTITY p; END_ENTITY; ENTITY q; END_ENTITY;"
            " RULE r FOR (p); WHERE wr1 : SIZEOF(q) = 0; END_RULE;",
            "illegal",
            "the population of q is not in the RULE's FOR list (9.6)",
        ),
        (
            "ENTITY p; END_ENTITY; FUNCTION f : INTEGER; RETURN (SIZEOF(p));"
            " END_FUNCTION;",
            "illegal",
            "the population of p can only be referred to in a RULE (9.6)",
        ),
        # 9.7: constraints name subtypes; TOTAL_OVER direct ones (9.7.2 a)
        (
            "ENTITY a; END_ENTITY; ENTITY b; END_ENTITY;"
            " SUBTYPE_CONSTRAINT sc FOR a; TOTAL_OVER (b); END_SUBTYPE_CONSTRAINT;",
            "illegal",
            "b is not a subtype of a",
        ),
        (
            "ENTITY a; END_ENTITY; ENTITY b SUBTYPE OF (a); END_ENTITY;"
            " ENTITY c SUBTYPE OF (b); END_ENTITY;"
            " SUBTYPE_CONSTRAINT sc FOR a; TOTAL_OVER (c); END_SUBTYPE_CONSTRAINT;",
            "illegal",
            "TOTAL_OVER names c, which is not a direct subtype of a (9.7.2 a)",
        ),
        (
            "ENTITY a; END_ENTITY; ENTITY b SUBTYPE OF (a); END_ENTITY;"
            " ENTITY c; END_ENTITY;"
            " SUBTYPE_CONSTRAINT sc FOR a; ONEOF(b, c); END_SUBTYPE_CONSTRAINT;",
            "illegal",
            "c is not a subtype of a",
        ),
    ],
)
def test_illegal_declarations(body: str, code: str, fragment: str) -> None:
    found = _body(body)
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][1], found


@pytest.mark.parametrize(
    "body",
    [
        # 9.1: SELF anywhere in the rule
        "TYPE t = INTEGER; WHERE wr1 : {0 <= SELF <= 9}; END_TYPE;",
        "TYPE t = LIST OF INTEGER; WHERE wr1 : SIZEOF(QUERY(i <* SELF | i < 0)) = 0;"
        " END_TYPE;",
        # 9.2 a: an unlabelled rule (WR1) beside an attribute named wr1
        "ENTITY e; wr1 : INTEGER; WHERE wr1 > 0; END_ENTITY;",
        # 9.2.2.2 b: SELF, own, inherited, qualified and RENAMED attributes, and
        # attributes inside calls and queries
        "ENTITY e; a : INTEGER; WHERE wr1 : EXISTS(SELF); END_ENTITY;",
        "ENTITY e; a : LIST OF INTEGER; WHERE wr1 : SIZEOF(QUERY(i <* a | i > 0))"
        " = 0; END_ENTITY;",
        "ENTITY s; a : INTEGER; END_ENTITY; ENTITY t SUBTYPE OF (s);"
        " WHERE wr1 : a > 0; END_ENTITY;",
        "ENTITY s; a : NUMBER; END_ENTITY; ENTITY t SUBTYPE OF (s);"
        " SELF\\s.a RENAMED n : INTEGER; WHERE wr1 : n > 0; END_ENTITY;",
        # 9.2.1.3: the attribute typed by a supertype, a select, nested
        # aggregates; an ambiguous one qualified (d)
        "ENTITY sup; END_ENTITY; ENTITY e SUBTYPE OF (sup); INVERSE i : q FOR r;"
        " END_ENTITY; ENTITY q; r : sup; END_ENTITY;",
        "ENTITY p; END_ENTITY; TYPE sel = SELECT (e, p); END_TYPE;"
        " ENTITY q; r : sel; END_ENTITY; ENTITY e; INVERSE i : q FOR r; END_ENTITY;",
        "ENTITY q; r : LIST OF SET OF e; END_ENTITY;"
        " ENTITY e; INVERSE i : BAG OF q FOR r; END_ENTITY;",
        "ENTITY q1; r : e; END_ENTITY; ENTITY q2; r : e; END_ENTITY;"
        " ENTITY q SUBTYPE OF (q1, q2); END_ENTITY;"
        " ENTITY e; INVERSE i : SET OF q FOR q1.r; END_ENTITY;",
        # c: a subtype of the referencing entity, not deriving the attribute
        "ENTITY q; r : e; END_ENTITY; ENTITY qs SUBTYPE OF (q); END_ENTITY;"
        " ENTITY e; INVERSE i : SET OF qs FOR r; END_ENTITY;",
        # 9.2.3.3: repeated inheritance is inheritance once; prefixed names
        "ENTITY a; x : INTEGER; END_ENTITY; ENTITY b SUBTYPE OF (a); END_ENTITY;"
        " ENTITY c SUBTYPE OF (a); END_ENTITY; ENTITY d SUBTYPE OF (b, c);"
        " WHERE wr1 : x > 0; END_ENTITY;",
        "ENTITY e1; attr : REAL; END_ENTITY; ENTITY e2; attr : BINARY;"
        " END_ENTITY; ENTITY e12 SUBTYPE OF (e1, e2); WHERE positive :"
        " SELF\\e1.attr > 0.0; END_ENTITY;",
        # 9.2.3.4: each allowed change; d: the qualifier may be a redeclarer
        _SUB + "SELF\\s.a RENAMED b : NUMBER; END_ENTITY;",
        _SUB + "SELF\\s.a : INTEGER; END_ENTITY;",
        "ENTITY s; a : OPTIONAL INTEGER; END_ENTITY; ENTITY t SUBTYPE OF (s);"
        " SELF\\s.a : INTEGER; END_ENTITY;",
        _SUB + "DERIVE SELF\\s.a : INTEGER := 1; END_ENTITY;",
        "ENTITY s; a : NUMBER; END_ENTITY; ENTITY m SUBTYPE OF (s);"
        " SELF\\s.a : REAL; END_ENTITY; ENTITY t SUBTYPE OF (m);"
        " SELF\\m.a : INTEGER; END_ENTITY;",
        # 9.2.4: an abstract subtype need not redeclare
        "ENTITY l ABSTRACT; st : GENERIC_ENTITY; END_ENTITY;"
        " ENTITY m ABSTRACT SUBTYPE OF (l); END_ENTITY;"
        " ENTITY p; END_ENTITY; ENTITY n SUBTYPE OF (m); SELF\\l.st : p; END_ENTITY;",
        # 9.2.6 d, e: an empty constructor keeps its parentheses; ? for OPTIONAL
        "CONSTANT o : e := e(); END_CONSTANT; ENTITY e; END_ENTITY;",
        "CONSTANT o : e := e(?); END_CONSTANT; ENTITY e; a : OPTIONAL INTEGER;"
        " END_ENTITY;",
        "CONSTANT o : t := s(1) || t(2); END_CONSTANT;"
        f" {_SUB} SELF\\s.a : INTEGER; b : INTEGER; END_ENTITY;",
        # 9.4: a constant may name one declared after it
        "CONSTANT million : NUMBER := thousand**2; thousand : NUMBER := 1000;"
        " END_CONSTANT;",
        # 9.5.1 a: every path returns
        "FUNCTION f (b : BOOLEAN) : INTEGER; IF b THEN RETURN (1); ELSE"
        " RETURN (2); END_IF; END_FUNCTION;",
        "FUNCTION f (n : INTEGER) : INTEGER; CASE n OF 1 : RETURN (1);"
        " OTHERWISE : BEGIN n := 0; RETURN (n); END; END_CASE; END_FUNCTION;",
        # ... a CASE without OTHERWISE may cover its selector's domain
        "FUNCTION f (b : BOOLEAN) : INTEGER; CASE b OF TRUE : RETURN (1);"
        " FALSE : RETURN (0); END_CASE; END_FUNCTION;",
        # ... a loop left only by RETURN never falls through
        "FUNCTION f : INTEGER; LOCAL i : INTEGER := 0; END_LOCAL;"
        " REPEAT WHILE TRUE; i := i + 1; IF i > 3 THEN RETURN (i); END_IF;"
        " END_REPEAT; END_FUNCTION;",
        "FUNCTION f (l : LIST OF INTEGER) : INTEGER;"
        " ALIAS x FOR l; RETURN (SIZEOF(x)); END_ALIAS; END_FUNCTION;",
        # 9.5.3: labels declared by parameters, also inside aggregates
        "FUNCTION f (a : AGGREGATE:t OF GENERIC:e) : AGGREGATE:t OF GENERIC:e;"
        " LOCAL r : AGGREGATE:t OF GENERIC:e := a; x : GENERIC:e; END_LOCAL;"
        " RETURN (r); END_FUNCTION;",
        "FUNCTION f (a : LIST OF GENERIC_ENTITY:g) : SET OF GENERIC_ENTITY:g;"
        " RETURN ([]); END_FUNCTION;",
        # 9.5.4: a local may name one declared after it
        "FUNCTION f : INTEGER; LOCAL b : INTEGER := a * 3; a : INTEGER := 2;"
        " END_LOCAL; RETURN (b); END_FUNCTION;",
        # 9.6: populations of the FOR list
        "ENTITY p; END_ENTITY; ENTITY q; END_ENTITY;"
        " RULE r FOR (p, q); WHERE wr1 : SIZEOF(p) = SIZEOF(q); END_RULE;",
        # 9.7.2 a: direct subtypes; more than one TOTAL_OVER (c)
        "ENTITY a; END_ENTITY; ENTITY b SUBTYPE OF (a); END_ENTITY;"
        " ENTITY c SUBTYPE OF (a); END_ENTITY;"
        " SUBTYPE_CONSTRAINT s1 FOR a; TOTAL_OVER (b); END_SUBTYPE_CONSTRAINT;"
        " SUBTYPE_CONSTRAINT s2 FOR a; TOTAL_OVER (b, c); END_SUBTYPE_CONSTRAINT;",
    ],
)
def test_legal_declarations(body: str) -> None:
    assert _body(body) == []


def test_cyclic_types() -> None:
    """9.1: no cyclic type definitions; each member of the cycle says so."""
    assert _body("TYPE a = b; END_TYPE; TYPE b = a; END_TYPE;") == [
        ("illegal", "type a is defined in terms of itself"),
        ("illegal", "type b is defined in terms of itself"),
    ]


def test_cyclic_constants() -> None:
    """9.4: the declaration of constants shall be acyclic."""
    assert _body("CONSTANT a : INTEGER := b; b : INTEGER := a; END_CONSTANT;") == [
        ("illegal", "constant a is initialised in terms of itself (9.4)"),
        ("illegal", "constant b is initialised in terms of itself (9.4)"),
    ]


# -- 9.2.7 specialization, against redeclaration ------------------------------------


def _redeclared(old: str, new: str) -> list[tuple[str, str]]:
    return _body(
        "ENTITY w; END_ENTITY;"
        f" ENTITY s; a : {old}; END_ENTITY;"
        f" ENTITY t SUBTYPE OF (s); SELF\\s.a : {new}; END_ENTITY;"
    )


_ENTITIES = (
    "ENTITY x; END_ENTITY; ENTITY y SUBTYPE OF (x); END_ENTITY;"
    " ENTITY z SUBTYPE OF (x); END_ENTITY; ENTITY o; END_ENTITY;"
    " TYPE xs = SELECT (x, o); END_TYPE; TYPE yz = SELECT (y, z); END_TYPE;"
    " TYPE yo = SELECT (y, o); END_TYPE;"
    " TYPE colour = EXTENSIBLE ENUMERATION OF (red); END_TYPE;"
    " TYPE light = ENUMERATION BASED_ON colour WITH (green); END_TYPE;"
    " TYPE positive = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;"
)

#: (original, specialization) for every line of 9.2.7 that applies to an
#: attribute (GENERIC_ENTITY and AGGREGATE only in ABSTRACT entities: below).
_SPECIALIZATIONS = [
    ("x", "y"),  # a subtype entity of its supertype
    ("xs", "yo"),  # a SELECT of specializations of the items
    ("x", "yz"),  # a SELECT of subtypes of a supertype
    ("NUMBER", "INTEGER"),
    ("NUMBER", "REAL"),
    ("REAL", "INTEGER"),
    ("LOGICAL", "BOOLEAN"),
    ("LIST OF x", "LIST OF UNIQUE x"),
    ("ARRAY [1:2] OF x", "ARRAY [1:2] OF UNIQUE x"),
    ("ARRAY [1:2] OF OPTIONAL x", "ARRAY [1:2] OF x"),
    ("BAG OF x", "SET OF x"),
    ("SET OF x", "SET OF y"),  # AGG OF item of AGG OF original
    ("LIST [0:9] OF x", "LIST [2:5] OF x"),  # within the bounds
    ("BAG [1:?] OF x", "BAG [1:5] OF x"),
    ("STRING", "STRING(8)"),  # BSR (length) of BSR
    ("BINARY(8)", "BINARY(4)"),  # BSR (short) of BSR (long)
    ("REAL(6)", "REAL(3)"),
    ("STRING(8)", "STRING(8) FIXED"),  # FIXED of variable length
    ("BINARY(8)", "BINARY(4) FIXED"),
    ("colour", "light"),  # BASED_ON an extensible type
    ("INTEGER", "positive"),  # a defined type of its underlying type
]


@pytest.mark.parametrize(("old", "new"), _SPECIALIZATIONS)
def test_9_2_7_specializations(old: str, new: str) -> None:
    assert (
        _body(
            f"{_ENTITIES} ENTITY s; a : {old}; END_ENTITY;"
            f" ENTITY t SUBTYPE OF (s); SELF\\s.a : {new}; END_ENTITY;"
        )
        == []
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (n, o)
        for o, n in _SPECIALIZATIONS
        # the reverse of these is not judged: a select or defined type whose
        # domain is not known to be wider (a domain rule; an open type)
        if (o, n) not in {("INTEGER", "positive"), ("colour", "light")}
    ]
    + [
        ("x", "o"),  # unrelated
        ("LIST OF x", "SET OF x"),  # another aggregation kind
        ("STRING(8) FIXED", "STRING(4) FIXED"),
    ],
)
def test_9_2_7_generalizations_are_not_redeclarations(old: str, new: str) -> None:
    found = _body(
        f"{_ENTITIES} ENTITY s; a : {old}; END_ENTITY;"
        f" ENTITY t SUBTYPE OF (s); SELF\\s.a : {new}; END_ENTITY;"
    )
    assert len(found) == 1 and "is not a specialization of" in found[0][1], found


def test_9_2_7_generalized_attributes_of_abstract_entities() -> None:
    """An entity specializes GENERIC_ENTITY, an aggregate AGGREGATE (9.2.4)."""
    assert (
        _body(
            "ENTITY p; END_ENTITY; TYPE ps = SELECT (p); END_TYPE;"
            " ENTITY l ABSTRACT; g : GENERIC_ENTITY; h : GENERIC_ENTITY;"
            " k : AGGREGATE OF p; END_ENTITY;"
            " ENTITY m SUBTYPE OF (l); SELF\\l.g : p; SELF\\l.h : ps;"
            " SELF\\l.k : LIST OF p; END_ENTITY;"
        )
        == []
    )


_B = st.one_of(st.integers(0, 6), st.just("?"))


def _bounds(lo: int, hi: int | str) -> str:
    return f"[{lo}:{hi}]"


@settings(max_examples=200, deadline=None)
@given(
    st.sampled_from(["LIST", "BAG", "SET"]),
    st.sampled_from(["LIST", "BAG", "SET"]),
    st.integers(0, 5),
    _B,
    st.integers(0, 5),
    _B,
)
def test_9_2_7_aggregate_bounds(
    old_kind: str, new_kind: str, lo: int, hi: int | str, b: int, t: int | str
) -> None:
    """`AGG [b:t]` specializes `AGG [l:u]` iff l <= b <= u and l <= t <= u.

    Kinds: the same, or SET for BAG. `?` is above every integer.
    """
    inf = float("inf")
    u = inf if isinstance(hi, str) else hi
    tt = inf if isinstance(t, str) else t
    if lo > u or b > tt:  # not types at all (8.2): not this test's business
        return
    kind_ok = new_kind == old_kind or (new_kind, old_kind) == ("SET", "BAG")
    expected = kind_ok and lo <= b <= u and lo <= tt <= u
    found = _redeclared(
        f"{old_kind} {_bounds(lo, hi)} OF w", f"{new_kind} {_bounds(b, t)} OF w"
    )
    assert (found == []) is expected, found
    assert all("is not a specialization" in m for _, m in found), found


@settings(max_examples=200, deadline=None)
@given(
    st.sampled_from(["STRING", "BINARY", "REAL"]),
    st.one_of(st.none(), st.integers(1, 6)),
    st.booleans(),
    st.one_of(st.none(), st.integers(1, 6)),
    st.booleans(),
)
def test_9_2_7_widths(
    name: str, old_w: int | None, old_fixed: bool, new_w: int | None, new_fixed: bool
) -> None:
    """BSR, BSR (length), BSR (short) of BSR (long), FIXED of variable."""
    old_fixed = old_fixed and old_w is not None and name != "REAL"
    new_fixed = new_fixed and new_w is not None and name != "REAL"

    def text(w: int | None, fixed: bool) -> str:
        return name + ("" if w is None else f"({w})") + (" FIXED" if fixed else "")

    if old_w is None:
        expected = True
    elif old_fixed:
        expected = new_fixed and new_w == old_w
    else:
        expected = new_w is not None and new_w <= old_w
    found = _redeclared(text(old_w, old_fixed), text(new_w, new_fixed))
    assert (found == []) is expected, found


# -- the standard's examples ---------------------------------------------------------

#: Each example as written, its `...` elisions filled in, wrapped in a schema.
_EXAMPLES = {
    "9.1 Example 1": "TYPE person_name = STRING; END_TYPE;",
    "9.1 Example 2": "TYPE positive = INTEGER; WHERE notnegative : SELF > 0; END_TYPE;",
    "9.2.1.2": f"{_PT} ENTITY vector; END_ENTITY; ENTITY circle; centre : pt;"
    " radius : REAL; axis : vector; DERIVE area : REAL := PI*radius**2;"
    " perimeter : REAL := 2.0*PI*radius; END_ENTITY;",
    "9.2.1.3": "ENTITY hinge; END_ENTITY; ENTITY door; handle : knob;"
    " hinges : SET [1:?] OF hinge; END_ENTITY;"
    " ENTITY knob; INVERSE opens : door FOR handle; END_ENTITY;",
    "9.2.1.3 (0 or 1)": "ENTITY hinge; END_ENTITY; ENTITY door; handle : knob;"
    " hinges : SET [1:?] OF hinge; END_ENTITY;"
    " ENTITY knob; INVERSE opens : SET [0:1] OF door FOR handle; END_ENTITY;",
    "9.2.2.1 Example 1": "ENTITY e; a,b,c : INTEGER ; UNIQUE ur1 : a; ur2 : b;"
    " ur3 : c; END_ENTITY;",
    "9.2.2.1 Example 2": "ENTITY person_name; last : STRING; first : STRING;"
    " middle : STRING; nickname : STRING; END_ENTITY;"
    " ENTITY employee; badge : NUMBER; name : person_name;"
    " UNIQUE ur1: badge, name; END_ENTITY;",
    "9.2.2.2 Example 1": "ENTITY unit_vector; a, b, c : REAL;"
    " WHERE length_1 : a**2 + b**2 + c**2 = 1.0; END_ENTITY;",
    "9.2.2.2 Example 2": "ENTITY unit_vector; a, b : REAL; c : OPTIONAL REAL;"
    " WHERE length_1 : a**2 + b**2 + NVL(c, 0.0)**2 = 1.0; END_ENTITY;",
    "9.2.3.2": "ENTITY integer_number; val : INTEGER; END_ENTITY;"
    " ENTITY odd_number SUBTYPE OF (integer_number);"
    " WHERE not_even : ODD(val); END_ENTITY;",
    "9.2.3.3": "ENTITY e1; attr : REAL; END_ENTITY; ENTITY e2; attr : BINARY;"
    " END_ENTITY; ENTITY e12 SUBTYPE OF (e1,e2);"
    " WHERE positive : SELF\\e1.attr > 0.0 ; END_ENTITY;",
    # 9.2.3.4 Example 2, with two errors of the standard's corrected (see
    # test_errors_in_the_standards_examples): `end` -> `finish`, and no `;`
    # after `ENTITY integer_point_line`
    "9.2.3.4 Example 2": "ENTITY point; x : NUMBER; y : NUMBER; END_ENTITY;"
    " ENTITY integer_point SUBTYPE OF (point);"
    " SELF\\point.x RENAMED integer_x : INTEGER;"
    " SELF\\point.y RENAMED integer_y : INTEGER; END_ENTITY;"
    " ENTITY line ABSTRACT; start : GENERIC_ENTITY; finish : GENERIC_ENTITY;"
    " END_ENTITY; ENTITY integer_point_line SUBTYPE OF (line);"
    " SELF\\line.start RENAMED integer_start : integer_point;"
    " SELF\\line.finish RENAMED integer_end : integer_point; END_ENTITY;",
    "9.2.3.4 Example 3": "ENTITY thing; END_ENTITY; ENTITY widget; END_ENTITY;"
    " ENTITY stuff; END_ENTITY;"
    " ENTITY super; things : LIST [3:?] OF thing; items : BAG [0:?] OF widget;"
    " may_be : OPTIONAL stuff; END_ENTITY; ENTITY sub SUBTYPE OF (super);"
    " SELF\\super.things : LIST [3:?] OF UNIQUE thing;"
    " SELF\\super.items : SET [1:10] OF widget; SELF\\super.may_be : stuff;"
    " END_ENTITY;",
    # 9.2.3.4 Example 4: the functions' bodies are elided in the standard
    "9.2.3.4 Example 4": f"{_PT} ENTITY vector; END_ENTITY;"
    " FUNCTION distance(p1, p2 : pt) : REAL; RETURN (0.0); END_FUNCTION;"
    " FUNCTION normal(p1, p2, p3 : pt) : vector; RETURN (?); END_FUNCTION;"
    " ENTITY circle; centre : pt; radius : REAL; axis : vector;"
    " DERIVE area : REAL := PI*radius**2; END_ENTITY;"
    " ENTITY circle_by_points SUBTYPE OF (circle); p2 : pt; p3 : pt;"
    " DERIVE SELF\\circle.radius : REAL := distance(centre,p2);"
    " SELF\\circle.axis : vector := normal(centre, p2, p3);"
    " WHERE not_coincident : (centre <> p2) AND (p2 <> p3) AND (p3 <> centre);"
    " is_circle : distance(centre,p3) = distance(centre,p2); END_ENTITY;",
    "9.2.3.5": "TYPE date = INTEGER; END_TYPE;"
    " FUNCTION years_since(d : date) : INTEGER; RETURN (2026 - d); END_FUNCTION;"
    " ENTITY person; ss_no : INTEGER; born : date;"
    " DERIVE age : INTEGER := years_since(born); UNIQUE un1 : ss_no; END_ENTITY;"
    " ENTITY teacher SUBTYPE OF (person); teaches : SET [1:?] OF course;"
    " WHERE old : age >= 21; END_ENTITY;"
    " ENTITY student SUBTYPE OF (person); takes : SET [1:?] OF course;"
    " WHERE young : age >= 5; END_ENTITY;"
    " ENTITY graduate SUBTYPE OF (student, teacher);"
    " WHERE limited : NOT (GRAD_LEVEL IN teaches); END_ENTITY;"
    " TYPE course = ENUMERATION OF (undergrad_level, grad_level); END_TYPE;",
    "9.2.4": "TYPE approval_status = STRING; END_TYPE;"
    " ENTITY general_approval ABSTRACT; approved_items : BAG OF GENERIC_ENTITY;"
    " status : approval_status; END_ENTITY;",
    "9.2.5.1": "ENTITY vehicle ABSTRACT SUPERTYPE; END_ENTITY;"
    " ENTITY land_based SUBTYPE OF (vehicle); END_ENTITY;"
    " ENTITY water_based SUBTYPE OF (vehicle); END_ENTITY;",
    "9.2.5.2": "TYPE pet_name = STRING; END_TYPE;"
    " ENTITY pet ABSTRACT SUPERTYPE OF (ONEOF(cat, rabbit, dog));"
    " name : pet_name; END_ENTITY; ENTITY cat SUBTYPE OF (pet); END_ENTITY;"
    " ENTITY rabbit SUBTYPE OF (pet); END_ENTITY;"
    " ENTITY dog SUBTYPE OF (pet); END_ENTITY;",
    "9.2.5.3": "ENTITY person SUPERTYPE OF (employee ANDOR student); END_ENTITY;"
    " ENTITY employee SUBTYPE OF (person); END_ENTITY;"
    " ENTITY student SUBTYPE OF (person); END_ENTITY;",
    "9.2.5.4": "ENTITY person SUPERTYPE OF (ONEOF(male,female) AND"
    " ONEOF(citizen,alien)); END_ENTITY;"
    " ENTITY male SUBTYPE OF (person); END_ENTITY;"
    " ENTITY female SUBTYPE OF (person); END_ENTITY;"
    " ENTITY citizen SUBTYPE OF (person); END_ENTITY;"
    " ENTITY alien SUBTYPE OF (person); END_ENTITY;",
    "9.2.6": f"CONSTANT origin : pt := pt(0.0, 0.0, 0.0); END_CONSTANT; {_PT}",
    "9.4": "CONSTANT thousand : NUMBER := 1000; million : NUMBER := thousand**2;"
    f" origin : pt := pt(0.0, 0.0, 0.0); END_CONSTANT; {_PT}",
    # 9.5.3.1 Example 1, the standard's ['BAG,'SET'] corrected to ['BAG','SET']
    "9.5.3.1": "FUNCTION scale(input : AGGREGATE:intype OF REAL; scalar: REAL):"
    " AGGREGATE:intype OF REAL; LOCAL result : AGGREGATE:intype OF REAL :="
    " input; END_LOCAL; IF SIZEOF(['BAG','SET'] * TYPEOF(input)) > 0 THEN"
    " REPEAT i := LOINDEX(input) TO HIINDEX(input);"
    " result := result - input[i]; result := result + scalar*input[i];"
    " END_REPEAT; ELSE REPEAT i := LOINDEX(input) TO HIINDEX(input);"
    " result[i] := scalar*input[i]; END_REPEAT; END_IF; RETURN(result);"
    " END_FUNCTION;",
    "9.5.3.3": "ENTITY instance_of_type_1; END_ENTITY;"
    " ENTITY instance_of_type_2; END_ENTITY;"
    " FUNCTION check_relating (type1 : instance_of_type_1;"
    " type2 : instance_of_type_2; sample : GENERIC_ENTITY): BOOLEAN;"
    " RETURN ((type1 IN USEDIN(sample, '')) AND (type2 IN USEDIN(sample, '')));"
    " END_FUNCTION;",
    "9.5.3.5": "FUNCTION dimensions(input: SET [2:3] OF GENERIC): INTEGER;"
    " RETURN (SIZEOF(input)); END_FUNCTION;",
    # 9.6 Example 1, with the `;` the standard leaves out after END_LOCAL
    "9.6 Example 1": f"{_PT} RULE point_match FOR (pt); LOCAL first_oct ,"
    " seventh_oct : SET OF pt := []; END_LOCAL;"
    " first_oct := QUERY(temp <* pt | (temp.x > 0) AND (temp.y > 0) AND"
    " (temp.z > 0) ); seventh_oct := QUERY(temp <* pt | (temp.x < 0) AND"
    " (temp.y < 0) AND (temp.z < 0) );"
    " WHERE SIZEOF(first_oct) = SIZEOF(seventh_oct); END_RULE;",
    "9.6 Example 2": "ENTITY c; END_ENTITY; ENTITY d; END_ENTITY;"
    " ENTITY f; END_ENTITY; ENTITY b; a1 : c; a2 : d; a3 : f;"
    " UNIQUE ur1 : a1, a2; END_ENTITY; RULE vu FOR (b);"
    " ENTITY temp; a1 : c; a2 : d; END_ENTITY;"
    " LOCAL s : SET OF temp := []; END_LOCAL; REPEAT i := 1 TO SIZEOF(b);"
    " s := s + temp(b[i].a1, b[i].a2); END_REPEAT;"
    " WHERE wr1 : VALUE_UNIQUE(s); END_RULE;",
    "9.7.2 Example 2": "TYPE personal_name = STRING; END_TYPE;"
    " ENTITY person; name : personal_name; END_ENTITY;"
    " ENTITY male SUBTYPE OF (person); END_ENTITY;"
    " ENTITY female SUBTYPE OF (person); END_ENTITY;"
    " ENTITY employee SUBTYPE OF (person); END_ENTITY;"
    " SUBTYPE_CONSTRAINT person_sex FOR person; ABSTRACT SUPERTYPE;"
    " TOTAL_OVER (male, female); END_SUBTYPE_CONSTRAINT;",
    # 9.7.3.1, the standard's `ENTITY pet` given its `;`
    "9.7.3.1": "TYPE pet_name = STRING; END_TYPE;"
    " ENTITY pet; name : pet_name; END_ENTITY;"
    " SUBTYPE_CONSTRAINT separate_species FOR pet; ABSTRACT SUPERTYPE;"
    " ONEOF(cat, rabbit, dog); END_SUBTYPE_CONSTRAINT;"
    " ENTITY cat SUBTYPE OF (pet); END_ENTITY;"
    " ENTITY rabbit SUBTYPE OF (pet); END_ENTITY;"
    " ENTITY dog SUBTYPE OF (pet); END_ENTITY;",
    "9.7.3.2": "ENTITY person; END_ENTITY;"
    " SUBTYPE_CONSTRAINT employee_may_be_student FOR person;"
    " employee ANDOR student; END_SUBTYPE_CONSTRAINT;"
    " ENTITY employee SUBTYPE OF (person); END_ENTITY;"
    " ENTITY student SUBTYPE OF (person); END_ENTITY;",
    # 9.7.3.3 without the SUPERTYPE OF rule 314 does not allow there
    "9.7.3.3": "ENTITY person; END_ENTITY;"
    " SUBTYPE_CONSTRAINT no_mixing FOR person;"
    " ONEOF(male, female) AND ONEOF(citizen, alien); END_SUBTYPE_CONSTRAINT;"
    " ENTITY male SUBTYPE OF (person); END_ENTITY;"
    " ENTITY female SUBTYPE OF (person); END_ENTITY;"
    " ENTITY citizen SUBTYPE OF (person); END_ENTITY;"
    " ENTITY alien SUBTYPE OF (person); END_ENTITY;",
}


@pytest.mark.parametrize("name", sorted(_EXAMPLES))
def test_standards_examples_check_clean(name: str) -> None:
    assert _findings(f"SCHEMA s;\n{_EXAMPLES[name]}\nEND_SCHEMA;") == [], name


_GENERIC_ADD = """
SCHEMA this_schema;
ENTITY vector; i, j, k : REAL; END_ENTITY;
FUNCTION add(a,b: GENERIC:intype): GENERIC:intype;
  LOCAL
    nr : NUMBER; -- integer or real
    vr : vector;
  END_LOCAL;
  IF ('NUMBER' IN TYPEOF(a)) AND ('NUMBER' IN TYPEOF(b)) THEN
    nr := a+b;
    RETURN(nr);
  ELSE
    IF ('THIS_SCHEMA.VECTOR' IN TYPEOF(a)) AND
       ('THIS_SCHEMA.VECTOR' IN TYPEOF(b)) THEN
      vr := vector(a.i + b.i,
                   a.j + b.j,
                   a.k + b.k);
      RETURN(vr);
    END_IF;
  END_IF;
  RETURN (?); --"add" if we receive input that is invalid, return a no-value
END_FUNCTION;
END_SCHEMA;
"""

#: 9.7.1's two schemas: `class` instantiable in one, abstract in the other.
_CLASSIFICATION = """
SCHEMA general_classification_model;
TYPE class_name = STRING; END_TYPE;
ENTITY class;
  name : class_name;
END_ENTITY;
END_SCHEMA;

SCHEMA specific_classification_model;
USE FROM general_classification_model;
ENTITY class_of_facility
  SUBTYPE OF (class);
END_ENTITY;
ENTITY class_of_organization
  SUBTYPE OF (class);
END_ENTITY;
SUBTYPE_CONSTRAINT independent_classification FOR class;
  ABSTRACT SUPERTYPE;
  ONEOF(class_of_facility, class_of_organization);
END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""


def test_multi_schema_examples_check_clean() -> None:
    """9.5.3.2 Example 1 (verbatim) and 9.7.1 (its END_ENTIY corrected)."""
    assert _findings(_GENERIC_ADD) == []
    assert _findings(_CLASSIFICATION) == []


@pytest.mark.parametrize(
    ("text", "error"),
    [
        # 9.2.3.4 Example 2: `end` is a reserved word (7.2), and `;` before
        # SUBTYPE OF ends the entity head (rule 207)
        (
            "ENTITY line ABSTRACT; start : GENERIC_ENTITY; end : GENERIC_ENTITY;"
            " END_ENTITY;",
            "expected an identifier, found 'end'",
        ),
        (
            "ENTITY line ABSTRACT; END_ENTITY; ENTITY integer_point_line;"
            " SUBTYPE OF (line); END_ENTITY;",
            "expected an identifier, found 'SUBTYPE'",
        ),
        # 9.5.3.1 Example 1: an unterminated string literal
        (
            "FUNCTION f (input : AGGREGATE OF REAL) : INTEGER;"
            " RETURN (SIZEOF(['BAG,'SET'] * TYPEOF(input))); END_FUNCTION;",
            "",
        ),
        # 9.6 Example 1: END_LOCAL without its `;`
        (
            "ENTITY point; END_ENTITY; RULE r FOR (point); LOCAL a : INTEGER;"
            " END_LOCAL a := 1; WHERE wr1 : a = 1; END_RULE;",
            "expected ';'",
        ),
        # 9.7.1: END_ENTIY
        (
            "ENTITY class; END_ENTITY; ENTITY class_of_facility SUBTYPE OF (class);"
            " END_ENTIY;",
            "",
        ),
        # 9.7.3.3: SUPERTYPE OF in a SUBTYPE_CONSTRAINT body (rule 314 takes a
        # bare supertype_expression)
        (
            "ENTITY person; END_ENTITY; ENTITY male SUBTYPE OF (person); END_ENTITY;"
            " SUBTYPE_CONSTRAINT no_mixing FOR person; SUPERTYPE OF (male);"
            " END_SUBTYPE_CONSTRAINT;",
            "expected an identifier, found 'SUPERTYPE'",
        ),
    ],
)
def test_errors_in_the_standards_examples(text: str, error: str) -> None:
    """Errors in clause 9's examples, as written: Annex A is authoritative."""
    f = parse_express(f"SCHEMA s; {text} END_SCHEMA;")
    syntax = [i.message for i in f.issues if i.code == "syntax"]
    assert syntax, f.issues
    assert any(error in m for m in syntax), syntax


def test_equivalent_attribute_declarations() -> None:
    """9.2.1.1 Example: `x, y, z : REAL` is `x : REAL; y : REAL; z : REAL`."""
    a = Schema.from_express(f"SCHEMA s; {_PT} END_SCHEMA;").entity("pt")
    b = Schema.from_express(
        "SCHEMA s; ENTITY pt; x : REAL; y : REAL; z : REAL; END_ENTITY; END_SCHEMA;"
    ).entity("pt")
    assert a is not None and b is not None
    assert [(x.name, x.type.text) for x in a.attributes] == [
        (x.name, x.type.text) for x in b.attributes
    ]


def test_schema_version_identifiers() -> None:
    """9.3 Example 2: a version string; not significant for the name."""
    f = parse_express(
        "SCHEMA geometry_schema 'version_1'; END_SCHEMA;"
        " SCHEMA support_resource_schema"
        " '{ISO standard 10303 part(41) object(1) version(8)}'; END_SCHEMA;"
    )
    assert f.issues == []
    assert [(s.name, s.version) for s in f.schemas] == [
        ("geometry_schema", "version_1"),
        (
            "support_resource_schema",
            "{ISO standard 10303 part(41) object(1) version(8)}",
        ),
    ]


def test_declaration_order_is_not_significant() -> None:
    """9.3: a declaration may be used before it is declared."""
    late = "ENTITY a; b : later; END_ENTITY; TYPE later = INTEGER; END_TYPE;"
    early = "TYPE later = INTEGER; END_TYPE; ENTITY a; b : later; END_ENTITY;"
    assert _body(late) == _body(early) == []


def _shape(node: ex.SupertypeExpr) -> str:
    """A supertype expression fully parenthesised by its parsed structure."""
    match node:
        case ex.SupertypeRef(name=name):
            return name
        case ex.OneOf(operands=operands):
            return f"ONEOF({', '.join(_shape(i) for i in operands)})"
        case ex.AndExpr(left=left, right=right):
            return f"({_shape(left)} AND {_shape(right)})"
        case ex.AndOrExpr(left=left, right=right):
            return f"({_shape(left)} ANDOR {_shape(right)})"
    raise AssertionError(node)  # pragma: no cover - a closed union


@pytest.mark.parametrize(
    ("written", "parsed"),
    [
        # 9.2.5.5 Example: AND binds tighter than ANDOR
        ("a ANDOR b AND c", "(a ANDOR (b AND c))"),
        ("(a ANDOR b) AND c", "((a ANDOR b) AND c)"),
        ("a AND b ANDOR c", "((a AND b) ANDOR c)"),
        ("ONEOF(a, b) AND c", "(ONEOF(a, b) AND c)"),
        ("ONEOF(a ANDOR b, c AND a)", "ONEOF((a ANDOR b), (c AND a))"),
        ("a ANDOR b ANDOR c", "((a ANDOR b) ANDOR c)"),
        ("a AND b AND c", "((a AND b) AND c)"),
    ],
)
def test_supertype_operator_precedence(written: str, parsed: str) -> None:
    """Table 8: ( ) ONEOF, then AND, then ANDOR; left to right."""
    f = parse_express(
        f"SCHEMA s; ENTITY x SUPERTYPE OF ({written}); END_ENTITY;"
        " ENTITY a SUBTYPE OF (x); END_ENTITY; ENTITY b SUBTYPE OF (x); END_ENTITY;"
        " ENTITY c SUBTYPE OF (x); END_ENTITY; END_SCHEMA;"
    )
    expr = f.schemas[0].entities["X"].supertype_of
    assert expr is not None
    assert _shape(expr) == parsed


# -- run time (interpreter) ----------------------------------------------------------

INTERP = r"""
SCHEMA d;
TYPE positive = INTEGER; WHERE notnegative : SELF > 0; END_TYPE;
ENTITY pt; x, y, z : REAL; END_ENTITY;
ENTITY e0; END_ENTITY;
ENTITY opt; a : INTEGER; b : OPTIONAL INTEGER; END_ENTITY;
ENTITY s; a : NUMBER; END_ENTITY;
ENTITY t SUBTYPE OF (s); SELF\s.a : INTEGER; b : INTEGER; END_ENTITY;
ENTITY circle; centre : pt; radius : REAL;
DERIVE area : REAL := PI*radius**2; perimeter : REAL := 2.0*PI*radius; END_ENTITY;
ENTITY circle_by_points SUBTYPE OF (circle); p2 : pt;
DERIVE SELF\circle.radius : REAL := distance(centre, p2); END_ENTITY;
ENTITY vector; i, j, k : REAL; END_ENTITY;
FUNCTION distance (p1, p2 : pt) : REAL;
  RETURN (SQRT((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2));
END_FUNCTION;
FUNCTION bump (a : INTEGER) : INTEGER; a := a + 1; RETURN (a); END_FUNCTION;
FUNCTION keeps (n : INTEGER) : INTEGER; LOCAL k : INTEGER := bump(n); END_LOCAL;
  RETURN (n); END_FUNCTION;
PROCEDURE incr (VAR a : INTEGER; b : INTEGER); a := a + 1; b := b + 1; END_PROCEDURE;
FUNCTION use_incr (n, m : INTEGER) : LIST OF INTEGER;
  incr(n, m); RETURN ([n, m]); END_FUNCTION;
FUNCTION counter (n : INTEGER) : INTEGER;
  PROCEDURE add (k : INTEGER); total := total + k * n; END_PROCEDURE;
  FUNCTION times (m : INTEGER) : INTEGER; RETURN (m * n); END_FUNCTION;
  LOCAL total : INTEGER := 0; END_LOCAL;
  add(1); add(2);
  RETURN (total + times(100));
END_FUNCTION;
FUNCTION uninit : LOGICAL;
  LOCAL r_result : REAL := 0.0; i_result : INTEGER; END_LOCAL;
  RETURN (EXISTS(r_result) AND NOT EXISTS(i_result)); END_FUNCTION;
FUNCTION late_local : INTEGER;
  LOCAL b : INTEGER := a * 3; a : INTEGER := 2; END_LOCAL; RETURN (b); END_FUNCTION;
FUNCTION late_constant : NUMBER;
  CONSTANT million : NUMBER := thousand**2; thousand : NUMBER := 1000; END_CONSTANT;
  RETURN (million); END_FUNCTION;
FUNCTION add(a,b: GENERIC:intype): GENERIC:intype;
  LOCAL nr : NUMBER; vr : vector; END_LOCAL;
  IF ('NUMBER' IN TYPEOF(a)) AND ('NUMBER' IN TYPEOF(b)) THEN
    nr := a+b; RETURN(nr);
  ELSE
    IF ('D.VECTOR' IN TYPEOF(a)) AND ('D.VECTOR' IN TYPEOF(b)) THEN
      vr := vector(a.i + b.i, a.j + b.j, a.k + b.k); RETURN(vr);
    END_IF;
  END_IF;
  RETURN (?);
END_FUNCTION;
FUNCTION scale(input : AGGREGATE:intype OF REAL; scalar: REAL):
  AGGREGATE:intype OF REAL;
  LOCAL result : AGGREGATE:intype OF REAL := input; END_LOCAL;
  IF SIZEOF(['BAG','SET'] * TYPEOF(input)) > 0 THEN
    REPEAT i := LOINDEX(input) TO HIINDEX(input);
      result := result - input[i]; result := result + scalar*input[i];
    END_REPEAT;
  ELSE
    REPEAT i := LOINDEX(input) TO HIINDEX(input); result[i] := scalar*input[i];
    END_REPEAT;
  END_IF;
  RETURN(result);
END_FUNCTION;
FUNCTION to_bag (l : BAG OF REAL) : BAG OF REAL; RETURN (l); END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(INTERP)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of("#1=PT(1.,2.,3.);", schema="D"), schema)


def _run(it: Interpreter, expr: str) -> object:
    v = it.evaluate(expr)
    return v.items if isinstance(v, Agg) else v


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # 9.2.6: the constructor returns a partial entity value, attributes in
        # declaration order; an empty one keeps its parentheses (d); OPTIONAL
        # attributes may be ? (e)
        ("pt(1.0, 2.0, 3.0).y", 2.0),
        ("pt(1.0, 2.0, 3.0).z", 3.0),
        ("'D.E0' IN TYPEOF(e0())", True),
        ("EXISTS(opt(1, ?).b)", False),
        ("opt(1, 2).b", 2),
        # ... the components combine with || (12.10); a redeclared inherited
        # attribute is the supertype's parameter, not the subtype's (a)
        ("(s(1) || t(2)).a", 1),
        ("(s(1) || t(2)).b", 2),
        ("SIZEOF(TYPEOF(s(1) || t(2)) * ['D.S', 'D.T'])", 2),
        # 9.2.1.2: derived attributes evaluate with SELF's attribute values
        ("circle(pt(0.0, 0.0, 0.0), 2.0).perimeter", 4.0 * 3.141592653589793),
        # 9.2.3.4 Example 4, 9.2.6 f: the derived redeclaration wins over the
        # value the supertype constructor was given
        (
            "(circle(pt(0.0, 0.0, 0.0), 99.0) ||"
            " circle_by_points(pt(3.0, 4.0, 0.0))).radius",
            5.0,
        ),
        (
            "(circle(pt(0.0, 0.0, 0.0), 99.0) ||"
            " circle_by_points(pt(0.0, 1.0, 0.0))).area",
            3.141592653589793,
        ),
        # 9.5.1 d: changing a parameter is not seen by the caller
        ("bump(5)", 6),
        ("keeps(5)", 5),
        # 9.5.2: ... unless it is a VAR parameter of a procedure
        ("use_incr(5, 7)", [6, 7]),
        # 9.5.1 e, 9.5.2: a nested algorithm reads and changes its outer scope
        ("counter(10)", 1030),
        ("counter(1)", 103),
        # 9.5.4: no initialiser, no value; dependent initialisers, any order
        ("uninit()", True),
        ("late_local()", 6),
        # 9.4: constants likewise
        ("late_constant()", 1000000),
        # 9.5.3.2 Example 1 (TYPEOF names this schema, D)
        ("add(1, 2)", 3),
        ("add(1.5, 2)", 3.5),
        ("add(vector(1.0, 2.0, 3.0), vector(1.0, 1.0, 1.0)).k", 4.0),
        ("add('a', 'b')", None),
        # 9.5.3.1 Example 1: the result has the input's aggregation type
        ("scale([1.0, 2.0], 3.0)", [3.0, 6.0]),
        ("TYPEOF(scale(to_bag([1.0, 2.0]), 2.0)) * ['BAG', 'LIST']", ["BAG"]),
        ("SIZEOF(scale(to_bag([1.0, 2.0]), 2.0) * to_bag([2.0, 4.0]))", 2),
    ],
)
def test_algorithms_and_constructors(
    it: Interpreter, expr: str, expected: object
) -> None:
    assert (
        _run(it, expr) == pytest.approx(expected)
        if isinstance(expected, float)
        else _run(it, expr) == expected
    )


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        # 9.2.6 a: one argument per own explicit attribute
        ("pt(1.0, 2.0)", "entity constructor pt takes 3 argument(s), got 2"),
        ("t(1, 2)", "entity constructor t takes 1 argument(s), got 2"),
        ("e0(1)", "entity constructor e0 takes 0 argument(s), got 1"),
        # 9.5.3: actual parameters agree in number with the formal ones
        ("bump(1, 2)", "bump takes 1 argument(s), got 2"),
    ],
)
def test_algorithm_errors(it: Interpreter, expr: str, message: str) -> None:
    with pytest.raises(EvalError, match=re.escape(message)):
        it.evaluate(expr)


# -- instance data (validate) --------------------------------------------------------

DATA = r"""
SCHEMA d;
TYPE positive = INTEGER; WHERE notnegative : SELF > 0; END_TYPE;
TYPE course = ENUMERATION OF (undergrad_level, grad_level); END_TYPE;
ENTITY tp; v : positive; END_ENTITY;
ENTITY opt; a : INTEGER; b : OPTIONAL INTEGER; END_ENTITY;
ENTITY knob; INVERSE opens : door FOR handle; END_ENTITY;
ENTITY door; handle : knob; END_ENTITY;
ENTITY knob2; INVERSE opens : SET [0:1] OF door2 FOR handle; END_ENTITY;
ENTITY door2; handle : knob2; END_ENTITY;
ENTITY e; a, b, c : INTEGER; UNIQUE ur1 : a; ur2 : b; ur3 : c; END_ENTITY;
ENTITY u; a : INTEGER; b : OPTIONAL INTEGER; UNIQUE ur1 : b; END_ENTITY;
ENTITY person_name; last, first : STRING; END_ENTITY;
ENTITY employee; badge : INTEGER; name : person_name; UNIQUE ur1 : badge, name;
END_ENTITY;
ENTITY unit_vector; a, b : REAL; c : OPTIONAL REAL;
WHERE length_1 : a**2 + b**2 + c**2 = 1.0; END_ENTITY;
ENTITY unit_vector_nvl; a, b : REAL; c : OPTIONAL REAL;
WHERE length_1 : a**2 + b**2 + NVL(c, 0.0)**2 = 1.0; END_ENTITY;
ENTITY person; ss_no : INTEGER; age : INTEGER; UNIQUE un1 : ss_no; END_ENTITY;
ENTITY teacher SUBTYPE OF (person); teaches : SET [1:?] OF course;
WHERE old : age >= 21; END_ENTITY;
ENTITY student SUBTYPE OF (person); takes : SET [1:?] OF course;
WHERE young : age >= 5; END_ENTITY;
ENTITY graduate SUBTYPE OF (student, teacher);
WHERE limited : NOT (grad_level IN teaches); END_ENTITY;
ENTITY super; things : LIST [3:?] OF INTEGER; items : BAG [0:?] OF INTEGER;
  may_be : OPTIONAL INTEGER; END_ENTITY;
ENTITY sub SUBTYPE OF (super); SELF\super.things : LIST [3:?] OF UNIQUE INTEGER;
  SELF\super.items : SET [1:10] OF INTEGER; SELF\super.may_be : INTEGER; END_ENTITY;
ENTITY circle; radius : REAL; END_ENTITY;
ENTITY circle_by_points SUBTYPE OF (circle); d : REAL;
DERIVE SELF\circle.radius : REAL := d / 2.0; WHERE big : radius > 1.0; END_ENTITY;
ENTITY general_approval ABSTRACT; approved_items : BAG OF GENERIC_ENTITY; END_ENTITY;
ENTITY circle_approval SUBTYPE OF (general_approval);
  SELF\general_approval.approved_items : BAG OF circle; END_ENTITY;
ENTITY vehicle ABSTRACT SUPERTYPE; END_ENTITY;
ENTITY land_based SUBTYPE OF (vehicle); END_ENTITY;
ENTITY pet ABSTRACT SUPERTYPE OF (ONEOF(cat, rabbit, dog)); END_ENTITY;
ENTITY cat SUBTYPE OF (pet); END_ENTITY;
ENTITY rabbit SUBTYPE OF (pet); END_ENTITY;
ENTITY dog SUBTYPE OF (pet); END_ENTITY;
ENTITY being SUPERTYPE OF (ONEOF(male, female) AND ONEOF(citizen, alien)); END_ENTITY;
ENTITY male SUBTYPE OF (being); END_ENTITY;
ENTITY female SUBTYPE OF (being); END_ENTITY;
ENTITY citizen SUBTYPE OF (being); END_ENTITY;
ENTITY alien SUBTYPE OF (being); END_ENTITY;
ENTITY worker SUPERTYPE OF (staff ANDOR pupil); END_ENTITY;
ENTITY staff SUBTYPE OF (worker); END_ENTITY;
ENTITY pupil SUBTYPE OF (worker); END_ENTITY;
ENTITY intern SUBTYPE OF (worker); END_ENTITY;
ENTITY human; END_ENTITY;
ENTITY man SUBTYPE OF (human); END_ENTITY;
ENTITY woman SUBTYPE OF (human); END_ENTITY;
ENTITY clerk SUBTYPE OF (human); END_ENTITY;
SUBTYPE_CONSTRAINT human_sex FOR human; ABSTRACT SUPERTYPE; TOTAL_OVER (man, woman);
END_SUBTYPE_CONSTRAINT;
ENTITY pt; x, y, z : REAL; END_ENTITY;
RULE point_match FOR (pt);
LOCAL first_oct, seventh_oct : SET OF pt := []; END_LOCAL;
  first_oct := QUERY(temp <* pt | (temp.x > 0) AND (temp.y > 0) AND (temp.z > 0));
  seventh_oct := QUERY(temp <* pt | (temp.x < 0) AND (temp.y < 0) AND (temp.z < 0));
WHERE wr1 : SIZEOF(first_oct) = SIZEOF(seventh_oct);
END_RULE;
ENTITY tag; END_ENTITY;
RULE at_least_one_tag FOR (tag); WHERE wr1 : SIZEOF(tag) > 0; END_RULE;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def data() -> Schema:
    s = Schema.from_express(DATA)
    assert s.check() == [], [str(i) for i in s.check()]
    return s


def _issues(schema: Schema, records: str) -> list[tuple[str, int | None, str]]:
    """Issues of `records` (plus one TAG, for the rule needing one)."""
    model = model_of(records + "#999=TAG();", schema="D")
    return [
        (i.code, i.instance_id, i.message)
        for i in validate(model, schema, check_where=True)
        if i.code != "complex-order"
    ]


@pytest.mark.parametrize(
    "records",
    [
        # 9.2.1.1 b: an OPTIONAL attribute may have no value
        "#1=OPT(1,$);",
        # 9.2.1.3: exactly one door per knob; zero or one
        "#1=KNOB();#2=DOOR(#1);",
        "#1=KNOB2();",
        "#1=KNOB2();#2=DOOR2(#1);",
        # 9.2.2.1: unique per attribute; an absent OPTIONAL value is neither
        # violated nor asserted; joint uniqueness is by instance, not value
        "#1=E(1,2,3);#2=E(4,5,6);",
        "#1=U(1,$);#2=U(2,$);",
        "#1=PERSON_NAME('a','b');#2=PERSON_NAME('a','b');"
        "#3=EMPLOYEE(7,#1);#4=EMPLOYEE(7,#2);",
        # 9.2.2.2: TRUE asserts; ? (an absent OPTIONAL) makes it UNKNOWN
        "#1=UNIT_VECTOR(1.,0.,0.);",
        "#1=UNIT_VECTOR(1.,1.,$);",
        "#1=UNIT_VECTOR_NVL(0.6,0.8,$);",
        # 9.2.3.5: rules of every supertype hold, and are satisfied
        "#1=(GRADUATE()PERSON(1,30)STUDENT((.UNDERGRAD_LEVEL.))"
        "TEACHER((.UNDERGRAD_LEVEL.)));",
        # 9.2.3.4 Example 3: the subtype's narrower domain
        "#1=(SUB()SUPER((1,2,3),(4),5));",
        # 9.2.3.4 Example 4, 9.2.6 f: `*` for a derived redeclaration
        "#1=(CIRCLE(*)CIRCLE_BY_POINTS(3.));",
        # 9.2.4: an ABSTRACT entity through a subtype that redeclares
        "#1=CIRCLE(1.);#2=(CIRCLE_APPROVAL()GENERAL_APPROVAL((#1)));",
        # 9.2.5.1: an ABSTRACT SUPERTYPE through a subtype
        "#1=(LAND_BASED()VEHICLE());",
        # 9.2.5.2-9.2.5.4: ONEOF one of; AND both factors; ANDOR either or both
        "#1=(CAT()PET());",
        "#1=(BEING()CITIZEN()MALE());",
        "#1=BEING();",
        "#1=(PUPIL()STAFF()WORKER());",
        # 9.2.5.6: subtypes not in the expression combine freely (ANDOR)
        "#1=(INTERN()PUPIL()STAFF()WORKER());",
        # 9.7.2: one or more of the TOTAL_OVER subtypes, both included
        "#1=(HUMAN()MAN());",
        "#1=(CLERK()HUMAN()WOMAN());",
        "#1=(HUMAN()MAN()WOMAN());",
        # 9.6: a rule holds for its population
        "#1=PT(1.,1.,1.);#2=PT(-1.,-1.,-1.);",
        # 9.1: a value in a defined type's domain
        "#1=TP(3);",
    ],
)
def test_valid_instances(data: Schema, records: str) -> None:
    assert _issues(data, records) == []


@pytest.mark.parametrize(
    ("records", "code", "fragment"),
    [
        # 9.2.1.1 a: a mandatory attribute has a value
        ("#1=OPT($,1);", "required", "'a'"),
        # 9.2.1.3: the cardinality of the inverse
        ("#1=KNOB();", "inverse", "requires exactly 1 DOOR"),
        ("#1=KNOB();#2=DOOR(#1);#3=DOOR(#1);", "inverse", "found 2"),
        ("#1=KNOB2();#2=DOOR2(#1);#3=DOOR2(#1);", "inverse", "SET [0:1]"),
        # 9.2.2.1 Example 1, Example 2
        ("#1=E(1,2,3);#2=E(4,2,6);", "unique", "UNIQUE rule E.ur2 (b)"),
        ("#1=U(1,5);#2=U(2,5);", "unique", "UNIQUE rule U.ur1 (b)"),
        (
            "#1=PERSON_NAME('a','b');#3=EMPLOYEE(7,#1);#4=EMPLOYEE(7,#1);",
            "unique",
            "UNIQUE rule EMPLOYEE.ur1 (badge, name)",
        ),
        # 9.2.2.2: FALSE violates
        ("#1=UNIT_VECTOR(1.,1.,0.);", "where", "UNIT_VECTOR.length_1"),
        ("#1=UNIT_VECTOR_NVL(1.,1.,$);", "where", "UNIT_VECTOR_NVL.length_1"),
        # 9.2.3.5: a supertype's rules bind the subtype; UNIQUE across subtypes
        (
            "#1=(GRADUATE()PERSON(1,18)STUDENT((.UNDERGRAD_LEVEL.))"
            "TEACHER((.UNDERGRAD_LEVEL.)));",
            "where",
            "TEACHER.old",
        ),
        (
            "#1=(GRADUATE()PERSON(1,30)STUDENT((.UNDERGRAD_LEVEL.))"
            "TEACHER((.GRAD_LEVEL.)));",
            "where",
            "GRADUATE.limited",
        ),
        (
            "#1=(PERSON(1,30)STUDENT((.GRAD_LEVEL.)));"
            "#2=(PERSON(1,40)TEACHER((.GRAD_LEVEL.)));",
            "unique",
            "UNIQUE rule PERSON.un1 (ss_no)",
        ),
        # 9.2.3.4: the redeclared domain governs (Example 3)
        ("#1=(SUB()SUPER((1,2,2),(4),5));", "uniqueness", "LIST UNIQUE"),
        ("#1=(SUB()SUPER((1,2,3),(),5));", "cardinality", "SET [1:10]"),
        ("#1=(SUB()SUPER((1,2,3),(4),$));", "required", "'may_be'"),
        ("#1=SUB((1,2,3),(4),$);", "required", "'may_be'"),
        # ... and a derived redeclaration is written `*` and is computed
        ("#1=(CIRCLE(5.)CIRCLE_BY_POINTS(3.));", "derived", "'radius'"),
        ("#1=(CIRCLE(*)CIRCLE_BY_POINTS(1.));", "where", "CIRCLE_BY_POINTS.big"),
        # 9.2.4, 9.2.5.1: not instantiated on their own
        ("#1=CIRCLE(1.);#2=GENERAL_APPROVAL((#1));", "abstract", "GENERAL_APPROVAL"),
        ("#1=VEHICLE();", "abstract", "VEHICLE is ABSTRACT"),
        ("#1=PET();", "abstract", "PET is ABSTRACT"),
        # 9.2.5.2: at most one of a ONEOF
        ("#1=(CAT()DOG()PET());", "oneof", "combines CAT, DOG"),
        # 9.2.5.4: AND: both factors or neither
        ("#1=(BEING()MALE());", "supertype", "an AND operand is missing"),
        ("#1=(ALIEN()BEING()CITIZEN()MALE());", "oneof", "ONEOF(citizen, alien)"),
        # 9.7.2: at least one of the TOTAL_OVER subtypes
        ("#1=(CLERK()HUMAN());", "total-over", "HUMAN must be one of man, woman"),
        # 9.6: a rule over the population; c, d: also over an empty one
        ("#1=PT(1.,1.,1.);", "rule", "point_match.wr1"),
        # 9.1: a value outside a defined type's domain
        ("#1=TP(0);", "where", "domain rule POSITIVE.notnegative"),
    ],
)
def test_invalid_instances(
    data: Schema, records: str, code: str, fragment: str
) -> None:
    found = _issues(data, records)
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][2], found


def test_rules_are_checked_on_empty_populations(data: Schema) -> None:
    """9.6 d: a rule is asserted even with no instance of its entities."""
    model = model_of("", schema="D")
    found = [i.message for i in validate(model, data, check_where=True)]
    assert found == ["global rule at_least_one_tag.wr1 is not satisfied"]


# -- 9.2.5 as a constraint on populations, against validate -------------------------

_SUBTYPES = ("a", "b", "c", "d")


@st.composite
def _supertype_exprs(draw: st.DrawFn, depth: int = 0) -> str:
    """Supertype expressions over a-d, fully parenthesised."""
    if depth >= 2 or draw(st.integers(0, 2)) == 0:
        return draw(st.sampled_from(_SUBTYPES))
    op = draw(st.sampled_from(["ONEOF", "AND", "ANDOR"]))
    n = draw(st.integers(2, 3)) if op == "ONEOF" else 2
    items = [draw(_supertype_exprs(depth + 1)) for _ in range(n)]
    if op == "ONEOF":
        return f"ONEOF({', '.join(items)})"
    return f"({f' {op} '.join(items)})"


def _constraints(node: ex.SupertypeExpr, s: frozenset[str]) -> Iterator[bool]:
    """Whether each constraint of 9.2.5 holds for an instance of types `s`.

    ONEOF: the operands' populations are disjoint (at most one has the
    instance); AND: the operands' populations are identical; ANDOR: none.
    Every one of them, however nested, is a separate constraint (9.2.5).
    """
    match node:
        case ex.SupertypeRef():
            return
        case ex.OneOf(operands=operands):
            yield sum(_member(i, s) for i in operands) <= 1
            children: tuple[ex.SupertypeExpr, ...] = operands
        case ex.AndExpr(left=left, right=right):
            yield _member(left, s) == _member(right, s)
            children = (left, right)
        case ex.AndOrExpr(left=left, right=right):
            children = (left, right)
    for child in children:
        yield from _constraints(child, s)


def _member(node: ex.SupertypeExpr, s: frozenset[str]) -> bool:
    """Whether the instance is in the population an expression denotes.

    A name: its entity's population; ONEOF and ANDOR: the union of their
    operands' (9.2.5.2, 9.2.5.3); AND: either operand's - they are identical
    (9.2.5.4), and when they are not, an AND constraint fails anyway.
    """
    match node:
        case ex.SupertypeRef(name=name):
            return name.lower() in s
        case ex.AndExpr(left=left):
            return _member(left, s)
        case ex.OneOf(operands=operands):
            return any(_member(i, s) for i in operands)
        case ex.AndOrExpr(left=left, right=right):
            return _member(left, s) or _member(right, s)
    raise AssertionError(node)  # pragma: no cover - a closed union


@settings(max_examples=150, deadline=None)
@given(_supertype_exprs())
def test_supertype_constraints_read_literally(expr: str) -> None:
    """Every combination of subtypes is valid exactly when 9.2.5 allows it.

    9.2.5.6: subtypes the expression does not name are free (ANDOR); the
    supertype alone is an instance of no subtype population.
    """
    text = (
        f"SCHEMA d; ENTITY x SUPERTYPE OF ({expr}); END_ENTITY;"
        + "".join(f" ENTITY {n} SUBTYPE OF (x); END_ENTITY;" for n in _SUBTYPES)
        + " END_SCHEMA;"
    )
    schema = Schema.from_express(text)
    tree = schema.entities["X"].supertype_expr
    assert tree is not None
    for r in range(len(_SUBTYPES) + 1):
        for combo in itertools.combinations(_SUBTYPES, r):
            s = frozenset(combo)
            records = "".join(f"{n.upper()}()" for n in sorted({*combo, "x"}))
            model = model_of(f"#1=({records});", schema="D")
            found = [
                i.message
                for i in validate(model, schema)
                if i.code in ("oneof", "supertype")
            ]
            expected = all(_constraints(tree, s))
            assert (found == []) is expected, (expr, sorted(s), found)


def test_supertype_precedence_example(data: Schema) -> None:
    """9.2.5.5 Example: the two expressions admit different instances."""
    head = (
        "SCHEMA d; ENTITY x SUPERTYPE OF ({}); END_ENTITY;"
        " ENTITY a SUBTYPE OF (x); END_ENTITY; ENTITY b SUBTYPE OF (x); END_ENTITY;"
        " ENTITY c SUBTYPE OF (x); END_ENTITY; END_SCHEMA;"
    )
    low = Schema.from_express(head.format("a ANDOR b AND c"))
    high = Schema.from_express(head.format("(a ANDOR b) AND c"))
    only_a = model_of("#1=(A()X());", schema="D")
    # a ANDOR (b AND c): `a` alone is fine; (a ANDOR b) AND c: `a` needs `c`
    assert [i.code for i in validate(only_a, low)] == []
    assert [i.code for i in validate(only_a, high)] == ["supertype"]
