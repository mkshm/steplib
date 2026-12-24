r"""ISO 10303-11 clause 13 (executable statements) across every layer.

Each rule is checked where it can be broken:

- in a schema (`check_semantics`): where a statement may occur (ESCAPE,
  SKIP, RETURN), what may be assigned to or aliased (13.2, 13.3.1),
  assignment compatibility (13.3.2: aggregate kinds, qualified targets,
  invalid complex entity values), CASE labels (13.4), IF/WHILE/UNTIL
  conditions, procedure calls (13.8, 16.1, 16.2), increment controls and
  the loop variable (13.9.1);
- at run time (`Interpreter`): what every statement does, on the clause's
  examples and on Hypothesis oracles (increment controls, CASE, STRING and
  BINARY element and range assignment);
- in instance data (`validate`): global rules whose statements do the work.

Rules come in pairs - a violation and the nearest legal text. The errors in
the clause's examples are pinned in `test_errors_in_the_standards_examples`.

Readings adopted where the clause is open or self-contradictory:

- 13.3.1 says changes through an entity reference "are reflected in the
  original instance", clause 13 that statements "do not affect the entity
  instances within the domain": a constructed entity is shared by reference;
  assigning to an attribute of a model instance is an `EvalError` (so the
  rule is not evaluated, never misjudged).
- Element assignment to a STRING or BINARY with a longer value replaces the
  one character or bit (as `[i:i]` would; NOTEs 2-3 allow a change of
  length for ranges).
- An ALIAS of an aggregate or entity names the same value (13.2: "a local
  renaming capability"); whether assigning to the alias variable itself
  changes what it renames is not said, and is not tested.
- 13.3.2 b (the value satisfies the variable type's constraints) is checked
  at run time with the type's domain rules: a definite FALSE is an
  `EvalError`, a rule that cannot be evaluated is not held against it.
- In a RULE, populations are local variables (9.6): they may be aliased and
  assigned.
"""

from __future__ import annotations

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_references, check_semantics, parse_express, validate
from step21.interpreter import Agg, Bits, EvalError, Interpreter, Typed

from support import model_of

# -- schema (static) ---------------------------------------------------------------

HEAD = r"""
CONSTANT k : INTEGER := 1; END_CONSTANT;
TYPE label = STRING; END_TYPE;
TYPE colour = ENUMERATION OF (red, green); END_TYPE;
TYPE sel = SELECT (point, label); END_TYPE;
ENTITY point; x : REAL; END_ENTITY;
ENTITY cpoint SUBTYPE OF (point); c : INTEGER; END_ENTITY;
ENTITY other; y : REAL; END_ENTITY;
ENTITY ab ABSTRACT SUPERTYPE OF (ONEOF(bb, cb)); a1 : INTEGER; END_ENTITY;
ENTITY bb SUBTYPE OF (ab); b1 : INTEGER; END_ENTITY;
ENTITY cb SUBTYPE OF (ab); c1 : INTEGER; END_ENTITY;
FUNCTION f1 (x : INTEGER) : INTEGER; RETURN (x); END_FUNCTION;
FUNCTION g (x : ab) : INTEGER; RETURN (1); END_FUNCTION;
PROCEDURE pr (a : INTEGER; VAR b : INTEGER); b := a; END_PROCEDURE;
"""

#: The parameters every static case may use.
PARAMS = (
    "p : point; o : other; s : SET OF INTEGER; b : BAG OF INTEGER;"
    " l : LIST OF INTEGER; a : ARRAY [1:2] OF INTEGER; st : STRING; bn : BINARY;"
    " sl : sel; r : REAL; n : INTEGER; lg : LOGICAL; v : ab; c : colour"
)


def _findings(text: str) -> list[tuple[str, str]]:
    """(code, message) of every issue of a file, all passes."""
    f = parse_express(text)
    issues = [*f.issues, *check_references(f), *check_semantics(f)]
    return [(i.code, i.message) for i in issues if i.code != "reserved"]


def _in(body: str, kind: str = "FUNCTION") -> list[tuple[str, str]]:
    """Findings of statements in a function, procedure or rule."""
    if kind == "FUNCTION":
        algorithm = f"FUNCTION t ({PARAMS}) : INTEGER; {body} RETURN (0); END_FUNCTION;"
    elif kind == "PROCEDURE":
        algorithm = f"PROCEDURE t ({PARAMS}); {body} END_PROCEDURE;"
    else:
        algorithm = f"RULE t FOR (point); {body} WHERE wr1 : TRUE; END_RULE;"
    return _findings(f"SCHEMA s;{HEAD}{algorithm} END_SCHEMA;")


@pytest.mark.parametrize(
    ("body", "code", "fragment"),
    [
        # 13.2, rule 174: ALIAS renames a parameter or a variable
        ("ALIAS q FOR k; n := q; END_ALIAS;", "illegal", "ALIAS FOR the constant k"),
        ("ALIAS q FOR f1; n := 1; END_ALIAS;", "illegal", "ALIAS FOR the function f1"),
        # 13.3.1, rule 176: the target is a parameter or a variable ...
        ("k := 2;", "illegal", "cannot assign to the constant k"),
        ("f1 := 2;", "illegal", "cannot assign to the function f1: only a"),
        ("t := 3;", "illegal", "cannot assign to the function t: only a"),
        ("label := 'x';", "illegal", "cannot assign to the type label: only"),
        ("red := c;", "illegal", "cannot assign to the enumeration item red"),
        ("SELF := p;", "illegal", "cannot assign to SELF"),
        ("PI := 3.0;", "illegal", "cannot assign to PI"),
        # ... and the loop variable is not modified (13.9.1 f)
        ("REPEAT i := 1 TO 3; i := 2; END_REPEAT;", "illegal", "REPEAT loop variable"),
        ("REPEAT i := 1 TO 3; pr(1, i); END_REPEAT;", "illegal", "loop variable"),
        # 13.3.2: assignment compatible ...
        ("n := 'a';", "type", "assignment: STRING is not compatible with INTEGER"),
        ("p := o;", "type", "assignment: other is not compatible with point"),
        ("sl := 1;", "type", "assignment: INTEGER is not compatible with sel"),
        ("l := s;", "type", "SET OF INTEGER is not compatible with LIST OF"),
        ("s := l;", "type", "LIST OF INTEGER is not compatible with SET OF"),
        ("a := l;", "type", "LIST OF INTEGER is not compatible with ARRAY [1:2]"),
        ("l := a;", "type", "ARRAY [1:2] OF INTEGER is not compatible with LIST"),
        ("b := l;", "type", "LIST OF INTEGER is not compatible with BAG OF"),
        ("s := [p];", "type", "AGGREGATE OF point is not compatible with SET OF"),
        # ... "Attribute qualified": an attribute of the entity's graph
        ("o.x := 1.0;", "type", "OTHER has no attribute 'x'"),
        ("n.x := 1;", "type", "attribute 'x' of INTEGER"),
        ("p.x := 'a';", "type", "assignment: STRING is not compatible with REAL"),
        # ... "Group qualified": an entity of the same graph
        (r"p\other.y := 1.0;", "type", "POINT can never be a other"),
        (r"p\point := 1;", "type", "assignment: INTEGER is not compatible with POINT"),
        (r"v\ab.b1 := 3;", "type", r"\ab.b1: ab neither declares nor inherits"),
        (r"v := v\ab;", "illegal", r"a group reference (\ab) not qualified by"),
        # ... "Element qualified": ARRAY, BINARY, LIST or STRING; an integer
        ("s[1] := 2;", "illegal", "cannot assign to an element of SET OF INTEGER"),
        ("b[1] := 2;", "illegal", "cannot assign to an element of BAG OF INTEGER"),
        ("n[1] := 2;", "type", "indexing needs AGGREGATE or BINARY or STRING"),
        ("l[1.5] := 1;", "value", "index 1.5 is not an integer (12.6.1 b)"),
        ("st['a'] := 'x';", "type", "an index needs NUMBER, not STRING"),
        ("l[1] := 'x';", "type", "assignment: STRING is not compatible with INTEGER"),
        # ... "Range qualified": BINARY or STRING
        ("l[1:2] := [1];", "illegal", "is indexed by a range: an aggregate index"),
        ("a[1:2] := [1, 2];", "illegal", "is indexed by a range: an aggregate"),
        ("st[0:2] := 'x';", "value", "index 0 is not a positive integer (12.5.1"),
        # ... and no invalid partial complex entity value (Annex B)
        ("v := ab(1);", "illegal", "ab is ABSTRACT and none of its subtypes is"),
        ("v := bb(2);", "illegal", "bb needs the partial value of its supertype ab"),
        ("v := ab(1) || bb(2) || cb(3);", "illegal", "ab declares ONEOF(bb, cb)"),
        ("n := g(ab(1));", "illegal", "argument 1 of g: not a valid complex entity"),
        ("p := cpoint(1);", "illegal", "cpoint needs the partial value of its"),
        # 13.4: labels compatible with the selector
        ("CASE n OF 'a' : ; END_CASE;", "type", "CASE label of type STRING cannot"),
        ("CASE p OF o : ; END_CASE;", "type", "CASE label of type other cannot"),
        ("CASE l OF s : ; END_CASE;", "type", "CASE label of type SET OF INTEGER"),
        # 13.6 / 13.11: ESCAPE and SKIP only within a REPEAT
        ("ESCAPE;", "illegal", "ESCAPE outside a REPEAT statement"),
        ("IF TRUE THEN SKIP; END_IF;", "illegal", "SKIP outside a REPEAT statement"),
        # 13.7, 13.9.2, 13.9.3: LOGICAL conditions
        ("IF n THEN ; END_IF;", "type", "IF condition must be LOGICAL, not INTEGER"),
        ("REPEAT WHILE st; ; END_REPEAT;", "type", "WHILE condition must be LOGICAL"),
        ("REPEAT UNTIL 1; ; END_REPEAT;", "type", "UNTIL condition must be LOGICAL"),
        # 13.8: number, order and type of the parameters; VAR needs a variable
        ("pr(1);", "illegal", "pr takes 2 argument(s), not 1"),
        ("pr('a', n);", "type", "argument 1 of pr: STRING is not compatible"),
        ("pr(1, 2);", "illegal", "argument 2 of pr is a VAR parameter and needs"),
        ("pr(1, k);", "illegal", "argument 2 of pr is a VAR parameter and needs"),
        ("f1(2);", "unresolved", "unknown procedure 'f1'"),
        # 16.1 / 16.2: INSERT and REMOVE take a LIST (and its element)
        ("INSERT(s, 1, 0);", "type", "argument 1 of INSERT needs a LIST, not SET"),
        ("REMOVE(a, 1);", "type", "argument 1 of REMOVE needs a LIST, not ARRAY"),
        ("INSERT(l, 'a', 0);", "type", "argument 2 of INSERT: STRING is not"),
        ("INSERT(l, 1, 'a');", "type", "argument 3 of INSERT needs NUMBER"),
        ("REMOVE(l);", "illegal", "REMOVE takes 2 argument(s), not 1"),
        # 13.9.1 a: numeric bounds and increment; g: the variable's scope
        ("REPEAT i := 'a' TO 2; ; END_REPEAT;", "type", "REPEAT bound must be a"),
        ("REPEAT i := 1 TO 2 BY 'x'; ; END_REPEAT;", "type", "REPEAT bound must"),
        ("REPEAT i := 1 TO 2; ; END_REPEAT; n := i;", "unresolved", "name 'i'"),
        # 13.9.1 d: BY 0 never runs
        ("REPEAT i := 1 TO 3 BY 0; ; END_REPEAT;", "value", "BY 0 is never executed"),
        # 13.10: a function returns a value
        ("RETURN;", "illegal", "RETURN in a function needs a value"),
        ("RETURN ('a');", "type", "RETURN value: STRING is not compatible with"),
        ("RETURN (l);", "type", "RETURN value: LIST OF INTEGER is not compatible"),
    ],
)
def test_statement_violations(body: str, code: str, fragment: str) -> None:
    found = [f for f in _in(body) if "Annex A rule 286" not in f[1]]
    assert len(found) == 1, found
    assert found[0][0] == code and fragment in found[0][1], found


@pytest.mark.parametrize(
    "body",
    [
        # 13.1
        "; ;",
        # 13.2: a parameter, a variable, qualified; nested; an alias of an alias
        "ALIAS q FOR p; q.x := 1.0; END_ALIAS;",
        "ALIAS e FOR a[1]; n := e; END_ALIAS;",
        "ALIAS q FOR p.x; r := q; END_ALIAS;",
        "ALIAS q FOR p; ALIAS z FOR q; z.x := 2.0; END_ALIAS; END_ALIAS;",
        "REPEAT i := 1 TO 2; ALIAS j FOR i; n := j; END_ALIAS; END_REPEAT;",
        # 13.3: same types, subtypes, select members, initializers, generalizations
        "n := 1; r := n; r := 2.5 * r; p.x := r; p := cpoint(1) || point(2.0);",
        "sl := p; sl := 'x'; p := sl; st := sl;",
        "s := b; b := s; s := [1, 2]; l := []; a := [1, ?]; l := [n:2];",
        "s := QUERY(z <* b | z > 0); l := QUERY(z <* l | TRUE) + 1;",
        "l[1] := 2; a[2] := 3; st[1] := 'x'; bn[1] := %1; st[1:2] := 'xyz';",
        "bn[1:2] := %0; n := l[1]; p\\point.x := 1.0; p\\point := point(1.0);",
        r"p\cpoint := cpoint(2); p\cpoint.c := 3;",
        "v := ab(1) || bb(2); v := cb(3) || ab(4); n := g(bb(1) || ab(2));",
        "v := v || bb(2); v := v\\ab || cb(1);",
        # 13.4, 13.5, 13.7
        "CASE n OF 1 : n := 2; 2, 3 : r := 1.0; OTHERWISE : ; END_CASE;",
        "CASE c OF red : ; green : ; END_CASE; CASE p OF cpoint(1) || point(1.0) : ;"
        " END_CASE; CASE sl OF 'x' : ; p : ; END_CASE; CASE r OF 1 : ; END_CASE;",
        "BEGIN n := n + 1; IF n > 100 THEN n := 0; END_IF; END;",
        "IF lg THEN ; ELSE ; END_IF; IF ? THEN ; END_IF; IF UNKNOWN THEN ; END_IF;",
        # 13.6, 13.9, 13.11: every control, REAL bounds, nested loops
        "REPEAT i := 1 TO 10 BY 2 WHILE n < 5 UNTIL n > 3; n := n + i;"
        " IF n > 1 THEN SKIP; END_IF; ESCAPE; END_REPEAT;",
        "REPEAT i := 0.5 TO 2.5 BY 0.5; r := r + i; END_REPEAT;",
        "REPEAT i := 3 TO 1 BY -1; REPEAT j := i TO 3; n := i * j; SKIP;"
        " END_REPEAT; ESCAPE; END_REPEAT;",
        "REPEAT UNTIL lg; n := n + 1; END_REPEAT; REPEAT; ESCAPE; END_REPEAT;",
        # 13.8 and the built-in procedures
        "pr(1, n); pr(n, l[1]); INSERT(l, 1, 0); REMOVE(l, 1); INSERT(l, n, n);",
        # 13.10
        "IF n > 0 THEN RETURN (n); END_IF;",
    ],
)
def test_statements_legal(body: str) -> None:
    assert _in(body) == []


def test_statements_by_kind_of_algorithm() -> None:
    """13.10: RETURN with a value in a function, without in a procedure,
    nowhere in a rule; 9.6: a rule's populations are local variables."""
    assert _in("RETURN;", "PROCEDURE") == []
    assert _in("n := 1; RETURN; n := 2;", "PROCEDURE") == []
    assert _in("RETURN (1);", "PROCEDURE") == [
        ("illegal", "RETURN with a value in a procedure")
    ]
    message = "RETURN in a rule: only a FUNCTION or PROCEDURE (13.10)"
    assert _in("RETURN;", "RULE") == [("illegal", message)]
    assert _in("RETURN (1);", "RULE") == [("illegal", message)]
    assert _in("t := 1;", "PROCEDURE") == [
        (
            "illegal",
            "cannot assign to the procedure t: only a variable or parameter "
            "can be assigned (13.3.1)",
        )
    ]
    rule = (
        "LOCAL n : INTEGER; END_LOCAL; n := SIZEOF(point);"
        " ALIAS all FOR point; n := SIZEOF(all); END_ALIAS;"
        " point := QUERY(q <* point | q.x > 0.0);"
        " REPEAT i := 1 TO n; ESCAPE; END_REPEAT;"
    )
    assert _in(rule, "RULE") == []


# -- the standard's examples (static) ---------------------------------------------

_EX_13_2 = """
ENTITY point; x, y, z : REAL; END_ENTITY;
ENTITY line;
  start_point,
  end_point : point;
END_ENTITY;

FUNCTION calculate_length (the_line : line) : real;
ALIAS s FOR the_line.start_point;
  ALIAS e FOR the_line.end_point;
    RETURN (SQRT((s.x - e.x)**2 + (s.y - e.y)**2 + (s.z - e.z)**2)) ;
  END_ALIAS;
END_ALIAS;
END_FUNCTION;
"""

_EX_13_4 = """
FUNCTION example_13_4 (a : INTEGER) : REAL;
LOCAL
  x : REAL ;
END_LOCAL ;
x := 34.97 ;
CASE a OF
  1    : x := SIN(x) ;
  2    : x := EXP(x) ;
  3    : x := SQRT(x) ; -- This is executed!
  4, 5 : x := LOG(x) ;
OTHERWISE : x := 0.0 ;
END_CASE ;
RETURN (x);
END_FUNCTION;
"""

_EX_13_5 = """
FUNCTION example_13_5 (start : INTEGER) : INTEGER;
LOCAL a : INTEGER; END_LOCAL;
a := start;
BEGIN
  a = a+1 ;
  IF a > 100 THEN
    a := 0 ;
  END_IF;
END ;
RETURN (a);
END_FUNCTION;
"""

#: 13.5's example with its error corrected.
EX_13_5 = _EX_13_5.replace("a = a+1", "a := a+1")

_EX_13_8_AND_13_10 = """
ENTITY point; x : REAL; END_ENTITY;
PROCEDURE add_point (VAR point_list : LIST OF point; this_point : point;
                     here : INTEGER);
INSERT (point_list, this_point, here );
RETURN ; (* from a procedure *)
END_PROCEDURE;
FUNCTION fifty : INTEGER; RETURN(50) ; (* from a function *) END_FUNCTION;
FUNCTION same (work_point : point) : point;
RETURN(work_point) ; (* from a function *)
END_FUNCTION;
"""


@pytest.mark.parametrize(
    "text",
    [_EX_13_2, _EX_13_4, EX_13_5, _EX_13_8_AND_13_10],
    ids=["13.2", "13.4", "13.5", "13.8/13.10"],
)
def test_examples_check_clean(text: str) -> None:
    assert _findings(f"SCHEMA s;{text}END_SCHEMA;") == []


def test_errors_in_the_standards_examples() -> None:
    """13.5's compound statement writes `a = a+1 ;`, an expression, which is
    no statement (rule 309): `a := a+1` is meant."""
    found = _findings(f"SCHEMA s;{_EX_13_5}END_SCHEMA;")
    assert found[0] == ("syntax", "expected ';', found '='")


# -- run time ----------------------------------------------------------------------

INTERP = r"""
SCHEMA d;
TYPE pos = INTEGER; WHERE wr1 : SELF > 0; END_TYPE;
TYPE small_pos = pos; WHERE wr1 : SELF < 10; END_TYPE;
TYPE code = STRING(3) FIXED; END_TYPE;
ENTITY point; x, y, z : REAL; END_ENTITY;
ENTITY line; start_point, end_point : point; END_ENTITY;
ENTITY opt; v : OPTIONAL point; END_ENTITY;
ENTITY ab ABSTRACT SUPERTYPE OF (ONEOF(bb, cb)); a1 : INTEGER; END_ENTITY;
ENTITY bb SUBTYPE OF (ab); b1 : INTEGER; END_ENTITY;
ENTITY cb SUBTYPE OF (ab); c1 : INTEGER; END_ENTITY;

FUNCTION calculate_length (the_line : line) : real;
ALIAS s FOR the_line.start_point;
  ALIAS e FOR the_line.end_point;
    RETURN (SQRT((s.x - e.x)**2 + (s.y - e.y)**2 + (s.z - e.z)**2)) ;
  END_ALIAS;
END_ALIAS;
END_FUNCTION;

FUNCTION length_3_4 : REAL;
RETURN (calculate_length(line(point(0.0,0.0,0.0), point(3.0,4.0,0.0))));
END_FUNCTION;

FUNCTION example_13_3_1 : REAL;
LOCAL
  a, b : REAL ;
  p : point;
END_LOCAL ;
  p := point(0.0, 0.0, 0.0);
  a := 1.1 ;
  b := 2.5 * a;
  p.x := b ;
RETURN (p.x);
END_FUNCTION;

FUNCTION references (n : INTEGER) : REAL;
LOCAL p1, p2 : point; l : line; END_LOCAL;
p1 := point(1.0, 2.0, 3.0);
p2 := p1;
IF n = 1 THEN p2.x := 9.0; END_IF;
IF n = 2 THEN ALIAS q FOR p1; q.y := 9.0; END_ALIAS; RETURN (p1.y); END_IF;
IF n = 3 THEN l := line(p1, p1); l.start_point.z := 9.0; RETURN (p1.z); END_IF;
IF n = 4 THEN p2 := point(5.0, 0.0, 0.0); END_IF;
RETURN (p1.x);
END_FUNCTION;

FUNCTION copies (n : INTEGER) : INTEGER;
LOCAL l1, l2 : LIST OF INTEGER; s : STRING; t : STRING; END_LOCAL;
l1 := [1, 2]; l2 := l1; l2[1] := 9;
IF n = 1 THEN RETURN (l1[1]); END_IF;
s := 'ab'; t := s; t[1] := 'x';
RETURN (LENGTH(s + t));
END_FUNCTION;

FUNCTION modify (l : LIST OF INTEGER) : INTEGER;
l[1] := 0;
RETURN (l[1]);
END_FUNCTION;

FUNCTION caller : INTEGER;
LOCAL l : LIST OF INTEGER := [5]; z : INTEGER; END_LOCAL;
z := modify(l);
RETURN (l[1] * 10 + z);
END_FUNCTION;

FUNCTION an_array (i : INTEGER; v : GENERIC:g) : ARRAY [1:3] OF OPTIONAL GENERIC:g;
LOCAL a : ARRAY [1:3] OF OPTIONAL GENERIC:g; END_LOCAL;
a[i] := v;
RETURN (a);
END_FUNCTION;

FUNCTION a_list (i : INTEGER) : LIST OF INTEGER;
LOCAL l : LIST OF INTEGER := [1, 2, 3]; END_LOCAL;
l[i] := 7;
RETURN (l);
END_FUNCTION;

FUNCTION nested : LIST OF STRING;
LOCAL l : LIST OF STRING := ['abc', 'def']; END_LOCAL;
l[2][1:2] := 'XYZ';
RETURN (l);
END_FUNCTION;

FUNCTION string_at (s : STRING; i, j : INTEGER; v : STRING) : STRING;
LOCAL t : STRING; END_LOCAL;
t := s;
IF i = j THEN t[i] := v; ELSE t[i:j] := v; END_IF;
RETURN (t);
END_FUNCTION;

FUNCTION binary_at (b : BINARY; i, j : INTEGER; v : BINARY) : BINARY;
LOCAL t : BINARY; END_LOCAL;
t := b;
IF i = j THEN t[i] := v; ELSE t[i:j] := v; END_IF;
RETURN (t);
END_FUNCTION;

FUNCTION fixed_code (v : STRING) : code;
LOCAL c : code := 'abc'; END_LOCAL;
c[1:1] := v;
RETURN (c);
END_FUNCTION;

FUNCTION uninitialised (n : INTEGER) : INTEGER;
LOCAL l : LIST OF INTEGER; s : STRING; o : opt; END_LOCAL;
IF n = 1 THEN l[1] := 1; END_IF;
IF n = 2 THEN s[1] := 'x'; END_IF;
o := opt(?);
IF n = 3 THEN o.v.x := 1.0; END_IF;
o.v := point(1.0, 2.0, 3.0);
RETURN (1);
END_FUNCTION;

FUNCTION set_element (s : AGGREGATE OF INTEGER) : INTEGER;
s[1] := 5;
RETURN (1);
END_FUNCTION;

FUNCTION a_set (s : SET OF INTEGER) : SET OF INTEGER; RETURN (s); END_FUNCTION;

FUNCTION groups (n : INTEGER) : INTEGER;
LOCAL v : ab; END_LOCAL;
v := ab(1) || bb(2);
IF n = 1 THEN v\ab := ab(5); RETURN (v.a1); END_IF;
IF n = 2 THEN v\bb.b1 := 7; RETURN (v.b1 * 10 + v.a1); END_IF;
IF n = 3 THEN v\bb := ab(5); END_IF;
RETURN (0);
END_FUNCTION;

FUNCTION complex_values (n : INTEGER) : INTEGER;
LOCAL v, w : ab; END_LOCAL;
v := ab(1) || bb(2);
IF n = 1 THEN w := v || cb(3); END_IF;
IF n = 2 THEN RETURN (g(v || cb(9))); END_IF;
IF n = 3 THEN w := v\ab || cb(3); RETURN (w.a1); END_IF;
RETURN (0);
END_FUNCTION;

FUNCTION g (x : ab) : INTEGER; RETURN (x.a1); END_FUNCTION;

FUNCTION domain (n : INTEGER; v : INTEGER) : INTEGER;
LOCAL p : pos; q : small_pos; END_LOCAL;
IF n = 1 THEN p := v; RETURN (p); END_IF;
IF n = 2 THEN q := v; RETURN (q); END_IF;
IF n = 3 THEN RETURN (positive(v)); END_IF;
RETURN (as_pos(v));
END_FUNCTION;

FUNCTION positive (p : pos) : INTEGER; RETURN (p); END_FUNCTION;
FUNCTION as_pos (v : INTEGER) : pos; RETURN (v); END_FUNCTION;

FUNCTION example_13_4 (a : INTEGER) : REAL;
LOCAL
  x : REAL ;
END_LOCAL ;
x := 34.97 ;
CASE a OF
  1    : x := SIN(x) ;
  2    : x := EXP(x) ;
  3    : x := SQRT(x) ; -- This is executed!
  4, 5 : x := LOG(x) ;
OTHERWISE : x := 0.0 ;
END_CASE ;
RETURN (x);
END_FUNCTION;

FUNCTION choose (a : GENERIC; labels : LIST OF GENERIC) : INTEGER;
CASE a OF
  labels[1] : RETURN (1);
  labels[2], labels[3] : RETURN (2);
  labels[3] : RETURN (3);
END_CASE;
RETURN (0);
END_FUNCTION;

FUNCTION choose_otherwise (a : GENERIC) : INTEGER;
CASE a OF 1 : RETURN (1); OTHERWISE : RETURN (9); END_CASE;
RETURN (0);
END_FUNCTION;

FUNCTION example_13_5 (start : INTEGER) : INTEGER;
LOCAL a : INTEGER; END_LOCAL;
a := start;
BEGIN
  a := a+1 ;
  IF a > 100 THEN
    a := 0 ;
  END_IF;
END ;
RETURN (a);
END_FUNCTION;

FUNCTION example_13_6 (start : INTEGER) : INTEGER;
LOCAL a, n : INTEGER; END_LOCAL;
a := start; n := 0;
REPEAT UNTIL (a=1);
  a := a - 3; n := n + 1;
  IF (a < 0) THEN
    ESCAPE;
  END_IF;
  n := n + 100;
END_REPEAT; -- control transferred to here, after END_REPEAT
RETURN (n);
END_FUNCTION;

FUNCTION example_13_11 (start : INTEGER) : INTEGER;
LOCAL a, n : INTEGER; END_LOCAL;
a := start; n := 0;
REPEAT UNTIL (a=1);
  a := a - 1;
  IF (a < 3) THEN
    SKIP;
  END_IF;
  n := n + 100; -- statements here are missed if a < 3
END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION if_else (c : LOGICAL) : INTEGER;
IF c THEN RETURN (1); ELSE RETURN (2); END_IF;
END_FUNCTION;

FUNCTION if_only (c : LOGICAL) : INTEGER;
IF c THEN RETURN (1); END_IF;
RETURN (2);
END_FUNCTION;

FUNCTION null_stmt (a : INTEGER) : INTEGER;
LOCAL b : INTEGER := 0; END_LOCAL;
IF a = 13 THEN
  ; -- this is a null statement.
ELSE
  b := 5 ;
END_IF ;
RETURN (b);
END_FUNCTION;

PROCEDURE incr (VAR v : INTEGER; amount : INTEGER);
v := v + amount; RETURN; v := 0;
END_PROCEDURE;

PROCEDURE add_point (VAR point_list : LIST OF INTEGER; this_point : INTEGER;
                     here : INTEGER);
INSERT (point_list, this_point, here );
END_PROCEDURE;

FUNCTION procedures (here : INTEGER) : LIST OF INTEGER;
LOCAL n : INTEGER := 1; l : LIST OF INTEGER := [1, 3]; END_LOCAL;
incr(n, 4);
add_point(l, n, here);
REMOVE(l, SIZEOF(l));
RETURN (l);
END_FUNCTION;

FUNCTION values (lo, hi, inc : GENERIC) : LIST OF NUMBER;
LOCAL r : LIST OF NUMBER := []; END_LOCAL;
REPEAT i := lo TO hi BY inc; r := r + i; END_REPEAT;
RETURN (r);
END_FUNCTION;

FUNCTION ascending (lo, hi : GENERIC) : LIST OF NUMBER;
LOCAL r : LIST OF NUMBER := []; END_LOCAL;
REPEAT i := lo TO hi; r := r + i; END_REPEAT;
RETURN (r);
END_FUNCTION;

FUNCTION evaluated_once : INTEGER;
LOCAL hi, inc, n : INTEGER; END_LOCAL;
hi := 3; inc := 1; n := 0;
REPEAT i := 1 TO hi BY inc; hi := 10; inc := 5; n := n + 1; END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION hidden : INTEGER;
LOCAL i : INTEGER := 42; END_LOCAL;
REPEAT i := 1 TO 3; ; END_REPEAT;
RETURN (i);
END_FUNCTION;

FUNCTION while_control (c : LOGICAL; limit : INTEGER) : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT WHILE c AND (n < limit); n := n + 1; END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION until_control (c : LOGICAL) : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT i := 1 TO 5 UNTIL c; n := n + 1; END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION until_only : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT UNTIL TRUE; n := n + 1; END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION example_13_9 : INTEGER;
LOCAL epsilon : REAL := 1.0; n : INTEGER := 0; END_LOCAL;
REPEAT i:=1 TO 100 UNTIL epsilon < 1.E-6;
  epsilon := epsilon / 10.0; n := i;
END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION all_controls (limit : INTEGER) : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT i := 1 TO 10 WHILE n < limit UNTIL i >= 4; n := n + i; END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION skip_and_until : INTEGER;
LOCAL n, seen : INTEGER := 0; END_LOCAL;
REPEAT i := 1 TO 10 UNTIL n >= 3;
  seen := seen + 1;
  IF ODD(i) THEN SKIP; END_IF;
  n := n + 1;
END_REPEAT;
RETURN (seen);
END_FUNCTION;

FUNCTION inner_escape : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT i := 1 TO 3;
  REPEAT j := 1 TO 3; IF j = 2 THEN ESCAPE; END_IF; n := n + 1; END_REPEAT;
  n := n + 10;
END_REPEAT;
RETURN (n);
END_FUNCTION;

FUNCTION returns_early : INTEGER;
REPEAT i := 1 TO 10; IF i = 4 THEN RETURN (i); END_IF; END_REPEAT;
RETURN (0);
END_FUNCTION;
END_SCHEMA;
"""


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(INTERP)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of("#1=POINT(1.,2.,3.);", schema="D"), schema)


def _run(it: Interpreter, expr: str) -> object:
    v = it.evaluate(expr)
    while isinstance(v, Typed):  # a value of a defined type (15.25 a)
        v = v.value
    return v.items if isinstance(v, Agg) else v


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # 13.1
        ("null_stmt(13)", 0),
        ("null_stmt(1)", 5),
        # 13.2: its example; the alias names the same instance
        ("length_3_4()", 5.0),
        # 13.3.1: its example; an entity is assigned by reference ...
        ("example_13_3_1()", 2.75),
        ("references(1)", 9.0),
        ("references(2)", 9.0),
        ("references(3)", 9.0),
        ("references(4)", 1.0),
        # ... other values are copied (a parameter too: 9.5.3)
        ("copies(1)", 1),
        ("copies(2)", 4),
        ("caller()", 50),
        # 13.3.2 "Element qualified": an ARRAY's ? filled, a LIST's replaced
        ("an_array(2, 'x')", [None, "x", None]),
        ("an_array(3, 7)", [None, None, 7]),
        ("a_list(1)", [7, 2, 3]),
        ("a_list(3)", [1, 2, 7]),
        # ... of a STRING or BINARY; "Range qualified": its length may change
        ("string_at('abcde', 2, 2, 'X')", "aXcde"),
        ("string_at('abcde', 2, 3, 'XYZ')", "aXYZde"),
        ("string_at('abcde', 1, 5, '')", ""),
        ("string_at('abcde', 4, 5, 'Q')", "abcQ"),
        ("binary_at(%10101, 1, 1, %0)", Bits("00101")),
        ("binary_at(%10101, 2, 4, %1)", Bits("111")),
        ("binary_at(%10101, 5, 5, %00)", Bits("101000")),
        ("nested()", ["abc", "XYZf"]),
        ("fixed_code('X')", "Xbc"),
        # ... "Attribute qualified" of an unset OPTIONAL attribute; "Group"
        ("uninitialised(0)", 1),
        ("groups(1)", 5),
        ("groups(2)", 71),
        # 13.3.2: a valid complex value may be assigned and passed
        ("complex_values(0)", 0),
        ("complex_values(3)", 1),
        # 13.3.2 b: constraints of the variable's type
        ("domain(1, 3)", 3),
        ("domain(2, 9)", 9),
        ("domain(3, 1)", 1),
        ("domain(4, 2)", 2),
        # 13.4: its example; the first label equal to the selector
        ("example_13_4(1)", pytest.approx(-0.4008833020247922)),
        ("example_13_4(3)", pytest.approx(34.97**0.5)),
        ("example_13_4(4)", pytest.approx(3.5544905510752844)),
        ("example_13_4(5)", pytest.approx(3.5544905510752844)),
        ("example_13_4(6)", 0.0),
        ("choose(1, [1, 1, 1])", 1),
        ("choose(2, [1, 2, 2])", 2),
        ("choose(3, [1, 2, 3])", 2),
        ("choose(4, [1, 2, 3])", 0),
        # ... ? never equals: a ? label is skipped, a ? selector takes OTHERWISE
        ("choose(?, [?, ?, ?])", 0),
        ("choose(2, [?, 2, 3])", 2),
        ("choose([1, ?], [[1, 2], [1, ?], [1, 3]])", 0),
        ("choose_otherwise(?)", 9),
        ("choose_otherwise(1)", 1),
        ("choose_otherwise(2)", 9),
        # 13.5: its example (corrected)
        ("example_13_5(5)", 6),
        ("example_13_5(100)", 0),
        # 13.6: its example (`...` filled in); 13.11's
        ("example_13_6(7)", 202),
        ("example_13_6(4)", 101),
        ("example_13_11(4)", 100),
        ("example_13_11(2)", 0),
        ("inner_escape()", 33),
        # 13.7: FALSE, UNKNOWN and ? take ELSE
        ("if_else(TRUE)", 1),
        ("if_else(FALSE)", 2),
        ("if_else(UNKNOWN)", 2),
        ("if_else(?)", 2),
        ("if_only(UNKNOWN)", 2),
        ("if_only(?)", 2),
        # 13.8: in order, VAR changes the caller's variable; 16.1/16.2
        ("procedures(0)", [5, 1]),
        ("procedures(1)", [1, 5]),
        ("procedures(2)", [1, 3]),
        # 13.9.1: the values of the loop variable (a NUMBER)
        ("values(1, 5, 2)", [1, 3, 5]),
        ("values(5, 1, -2)", [5, 3, 1]),
        ("values(1, 1, 1)", [1]),
        ("values(0.5, 2.0, 0.5)", [0.5, 1.0, 1.5, 2.0]),
        ("values(3, 1, -0.5)", [3, 2.5, 2.0, 1.5, 1.0]),
        ("values(1.5, 4, 1)", [1.5, 2.5, 3.5]),
        ("ascending(1, 3)", [1, 2, 3]),
        # ... d: never when the increment is 0 or points away
        ("values(1, 5, 0)", []),
        ("values(5, 1, 1)", []),
        ("values(1, 5, -1)", []),
        ("ascending(3, 1)", []),
        # ... c: never when a bound or the increment is ?
        ("values(?, 5, 1)", []),
        ("values(1, ?, 1)", []),
        ("values(1, 5, ?)", []),
        # ... b: evaluated once; g: the variable hides another, then is gone
        ("evaluated_once()", 3),
        ("hidden()", 42),
        # 13.9.2: tested before each iteration; FALSE, UNKNOWN and ? stop it
        ("while_control(TRUE, 3)", 3),
        ("while_control(FALSE, 3)", 0),
        ("while_control(UNKNOWN, 3)", 0),
        ("while_control(?, 3)", 0),
        # 13.9.3: tested after each iteration; FALSE and UNKNOWN go on
        ("until_control(TRUE)", 1),
        ("until_control(FALSE)", 5),
        ("until_control(UNKNOWN)", 5),
        ("until_only()", 1),
        # 13.9: its example; every control together; SKIP then UNTIL
        ("example_13_9()", 7),
        ("all_controls(100)", 10),
        ("all_controls(5)", 6),
        ("skip_and_until()", 6),
        # 13.10: RETURN ends the function at once
        ("returns_early()", 4),
    ],
)
def test_runtime_values(it: Interpreter, expr: str, expected: object) -> None:
    assert _run(it, expr) == expected, expr


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        # 13.3.2 "Element qualified": initialized, in range, no BAG/SET
        ("uninitialised(1)", "an element of an indeterminate value cannot"),
        ("uninitialised(2)", "an element of an indeterminate value cannot"),
        ("a_list(4)", "index 4 is outside the LIST (13.3.2)"),
        ("a_list(0)", "index 0 is outside the LIST (13.3.2)"),
        ("an_array(4, 1)", "index 4 is outside the ARRAY (13.3.2)"),
        ("set_element(a_set([1, 2]))", "an element of a SET cannot be assigned"),
        ("string_at('abc', 4, 4, 'x')", "[4:4] is outside the STRING (13.3.2)"),
        ("string_at('abc', 3, 2, 'x')", "[3:2] is outside the STRING (13.3.2)"),
        ("binary_at(%101, 0, 0, %1)", "[0:0] is outside the BINARY (13.3.2)"),
        ("string_at('abc', 1, 1, ?)", "cannot put ? into STRING"),
        # ... and the variable keeps its type (8.1.6: FIXED width)
        ("fixed_code('XY')", "a value of 4 characters is not a STRING(3) FIXED"),
        # ... "Attribute qualified": "in error" when the attribute is unset
        ("uninitialised(3)", "an attribute of an indeterminate value cannot"),
        # ... "Group qualified": the partial value of that entity
        ("groups(3)", "group assignment needs a BB partial value"),
        # ... no partial complex value that is no valid complex instance (one
        # built from variables: from constructors, the schema check sees it)
        ("complex_values(1)", "AB declares SUPERTYPE OF (ONEOF(bb, cb)), which"),
        ("complex_values(2)", "AB declares SUPERTYPE OF (ONEOF(bb, cb)), which"),
        # 13.3.2 b: the domain rules of the variable's type and its bases
        ("domain(1, 0)", "violates the domain rule POS.wr1 of the variable's"),
        ("domain(2, 10)", "violates the domain rule SMALL_POS.wr1 of the"),
        ("domain(2, -1)", "violates the domain rule POS.wr1 of the variable's"),
        ("domain(3, 0)", "violates the domain rule POS.wr1 of the variable's"),
        ("domain(4, 0)", "violates the domain rule POS.wr1 of the variable's"),
    ],
)
def test_runtime_errors(it: Interpreter, expr: str, message: str) -> None:
    with pytest.raises(EvalError, match=re.escape(message)):
        it.evaluate(expr)


def test_model_instances_are_not_changed() -> None:
    """Clause 13: statements do not affect the instances in the domain.

    Assigning to an attribute of a model instance stops the evaluation, so
    the rule is not judged (never misjudged) and the model is untouched.
    """
    schema = Schema.from_express(
        """
        SCHEMA s;
        ENTITY point; x : REAL; END_ENTITY;
        FUNCTION move (p : point) : REAL; p.x := 9.0; RETURN (p.x); END_FUNCTION;
        RULE moved FOR (point);
        WHERE wr1 : SIZEOF(QUERY(q <* point | move(q) = 9.0)) = 0;
        END_RULE;
        END_SCHEMA;
        """
    )
    assert schema.check() == []
    model = model_of("#1=POINT(1.);", schema="S")
    found = validate(model, schema, check_where=True)
    assert [i for i in found if i.code == "rule"] == []
    assert model[1].parameters[0] == 1.0
    interp = Interpreter(model, schema)
    with pytest.raises(EvalError, match="statements do not change the instances"):
        interp.evaluate("move(p)", variables={"P": interp.entity(1)})


# -- Hypothesis oracles ------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    st.integers(min_value=-6, max_value=6),
    st.integers(min_value=-6, max_value=6),
    st.integers(min_value=-3, max_value=3),
)
def test_increment_control(lo: int, hi: int, inc: int) -> None:
    """13.9.1 d/e: `lo`, then plus `inc` while between the bounds."""
    expected: list[int] = []
    if inc != 0 and not (inc > 0 and lo > hi) and not (inc < 0 and lo < hi):
        v = lo
        while min(lo, hi) <= v <= max(lo, hi):
            expected.append(v)
            v += inc
    got = _interpreter().evaluate(f"values({lo}, {hi}, {inc})")
    assert isinstance(got, Agg) and got.items == expected


@settings(max_examples=150, deadline=None)
@given(
    st.one_of(st.none(), st.integers(min_value=0, max_value=3)),
    st.lists(
        st.one_of(st.none(), st.integers(min_value=0, max_value=3)),
        min_size=3,
        max_size=3,
    ),
)
def test_case_selects_the_first_equal_label(
    selector: int | None, labels: list[int | None]
) -> None:
    """13.4: the first label value equal to the selector; ? equals nothing."""

    def show(v: int | None) -> str:
        return "?" if v is None else str(v)

    group = {0: 1, 1: 2, 2: 2}
    expected = next(
        (group[i] for i, lb in enumerate(labels) if None not in (lb, selector)
         and lb == selector),
        0,
    )  # fmt: skip
    text = f"choose({show(selector)}, [{', '.join(show(x) for x in labels)}])"
    assert _interpreter().evaluate(text) == expected


_text = st.text(alphabet="ab", max_size=5)


@settings(max_examples=150, deadline=None)
@given(_text, st.integers(min_value=0, max_value=6), st.integers(0, 6), _text)
def test_string_and_binary_ranges(text: str, i: int, j: int, part: str) -> None:
    """13.3.2: a range or element of a STRING or BINARY is replaced in place."""
    it = _interpreter()
    bits, new_bits = (
        text.replace("a", "0").replace("b", "1"),
        part.replace("a", "0").replace("b", "1"),
    )
    if not 1 <= i <= j <= len(text):
        with pytest.raises(EvalError, match="is outside the STRING"):
            it.evaluate(f"string_at('{text}', {i}, {j}, '{part}')")
        return
    expected = text[: i - 1] + part + text[j:]
    assert it.evaluate(f"string_at('{text}', {i}, {j}, '{part}')") == expected
    if bits:
        got = it.evaluate(f"binary_at(%{bits}, {i}, {j}, %{new_bits or 0})")
        want = bits[: i - 1] + (new_bits or "0") + bits[j:]
        assert got == Bits(want)


_IT: list[Interpreter] = []


def _interpreter() -> Interpreter:
    if not _IT:
        _IT.append(Interpreter(model_of("", schema="D"), Schema.from_express(INTERP)))
    return _IT[0]


# -- instance data (validate) ------------------------------------------------------

_RULES = """
SCHEMA s;
TYPE pos = INTEGER; WHERE SELF > 0; END_TYPE;
ENTITY item; size : INTEGER; kind : STRING; END_ENTITY;
FUNCTION total (s : SET OF item) : INTEGER;
LOCAL n : INTEGER := 0; END_LOCAL;
REPEAT i := 1 TO SIZEOF(s);
  CASE s[i].kind OF
    'big' : n := n + 10 * s[i].size;
    'none' : SKIP;
  OTHERWISE : n := n + s[i].size;
  END_CASE;
END_REPEAT;
RETURN (n);
END_FUNCTION;
FUNCTION smallest (s : SET OF item) : pos;
LOCAL p : pos := 1000; END_LOCAL;
REPEAT i := 1 TO SIZEOF(s);
  IF s[i].size < p THEN p := s[i].size; END_IF;
END_REPEAT;
RETURN (p);
END_FUNCTION;
RULE bounded FOR (item);
LOCAL t : INTEGER; END_LOCAL;
  t := total(item);
WHERE
  wr1 : t <= 100;
  wr2 : smallest(item) < 1000;
END_RULE;
END_SCHEMA;
"""


@pytest.mark.parametrize(
    ("records", "violated"),
    [
        ("#1=ITEM(5,'big');#2=ITEM(7,'small');#3=ITEM(99,'none');", []),
        ("#1=ITEM(5,'big');#2=ITEM(51,'small');", ["bounded.wr1"]),
        ("#1=ITEM(11,'big');", ["bounded.wr1"]),
        # 13.3.2 b: a size of 0 breaks pos inside smallest: not evaluated
        ("#1=ITEM(0,'small');#2=ITEM(1,'small');", []),
    ],
)
def test_statements_in_a_global_rule(records: str, violated: list[str]) -> None:
    schema = Schema.from_express(_RULES)
    assert schema.check() == []
    result = validate(model_of(records, schema="S"), schema, check_where=True)
    found = [i.message for i in result if i.code == "rule"]
    assert found == [f"global rule {v} is not satisfied" for v in violated]
