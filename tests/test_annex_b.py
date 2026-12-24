"""Supertype expressions (ISO 10303-11 Annex B): combinations and instances."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema, check_legality, parse_express, validate
from step21 import express as ex
from step21.annex_b import (
    EvaluatedSet,
    complex_entity_types,
    conflict,
    evaluate,
    extendable,
    interfaced_entity_types,
    legal,
    names,
    prune,
    supertype_text,
)
from step21.express_longform import long_form
from step21.express_writer import write_express

from support import model_of


def _expr(text: str) -> ex.SupertypeExpr:
    f = parse_express(
        f"SCHEMA s; ENTITY p SUPERTYPE OF ({text}); END_ENTITY; END_SCHEMA;"
    )
    expr = f.schemas[0].entities["P"].supertype_of
    assert expr is not None
    return expr


def _s(*items: str) -> frozenset[str]:
    return frozenset(i.upper() for i in items)


# The combinations each expression allows, by enumeration (Annex B).
@pytest.mark.parametrize(
    ("text", "allowed"),
    [
        ("a", [{"a"}]),
        ("ONEOF(a, b, c)", [{"a"}, {"b"}, {"c"}]),
        ("a AND b", [{"a", "b"}]),
        ("a ANDOR b", [{"a"}, {"b"}, {"a", "b"}]),
        ("ONEOF(a, b) AND c", [{"a", "c"}, {"b", "c"}]),
        ("ONEOF(a, b) ANDOR c", [{"a"}, {"b"}, {"c"}, {"a", "c"}, {"b", "c"}]),
        (
            "(ONEOF(a, b)) AND (ONEOF(c, d))",  # solid_with_slot
            [{"a", "c"}, {"a", "d"}, {"b", "c"}, {"b", "d"}],
        ),
        # zone_structural_makeup: operands share a name. AND is a global
        # constraint (9.2.5.4, step k: every t is an s) and so is ONEOF
        # (9.2.5.2, step j: no t AND s is a t), so no subtype is possible.
        ("ONEOF((t AND s), (p AND s), t, p, s)", []),
        ("ONEOF(a, a AND b)", []),
        ("ONEOF(a, b) AND b", [{"b"}]),  # [a&b, b]: every a is a b, so none
        ("a AND (a ANDOR b)", [{"a"}, {"a", "b"}]),
        # every b is both an a and a c: AND binds wherever it occurs
        ("(a AND b) ANDOR (b AND c)", [{"a", "b", "c"}]),
        ("ONEOF(a, b ANDOR c)", [{"a"}, {"b"}, {"c"}, {"b", "c"}]),
        ("a ANDOR b AND c", [{"a"}, {"b", "c"}, {"a", "b", "c"}]),  # B.2.4
        ("(a ANDOR b) AND c", [{"a", "c"}, {"b", "c"}, {"a", "b", "c"}]),
    ],
)
def test_combinations(text: str, allowed: list[set[str]]) -> None:
    expr = _expr(text)
    universe = sorted(names(expr))
    ok = {frozenset(x.upper() for x in combo) for combo in allowed}
    for mask in range(1, 1 << len(universe)):
        s = frozenset(n for i, n in enumerate(universe) if mask >> i & 1)
        assert legal(expr, s) is (s in ok), (text, sorted(s))
        # extendable: some allowed combination contains s
        assert extendable(expr, s) is any(s <= c for c in ok), (text, sorted(s))
    assert extendable(expr, frozenset())
    assert not legal(expr, frozenset())
    assert not legal(expr, _s("other"))
    assert not extendable(expr, _s("other"))


def test_texts() -> None:
    assert supertype_text(_expr("ONEOF(a, b) AND (c ANDOR d)")) == (
        "ONEOF(a, b) AND (c ANDOR d)"
    )
    expr = _expr("ONEOF(a, b, c) ANDOR d")
    assert conflict(expr, _s("a", "b")) == "ONEOF(a, b, ...)"
    assert conflict(expr, _s("a", "d")) is None
    nested = _expr("ONEOF(x, ONEOF(a, b) AND c)")
    assert conflict(nested, _s("a", "b")) == "ONEOF(a, b)"
    # no conflict yet, but the AND forces one in: a needs b, b excludes a
    forced = _expr("ONEOF(a, a AND b)")
    assert conflict(forced, _s("a")) == "ONEOF(a, a AND b)"
    assert conflict(forced, _s("b")) == "ONEOF(a, a AND b)"
    zone = _expr("ONEOF((t AND s), (p AND s), t, p, s)")
    assert conflict(zone, _s("t")) == "ONEOF(t AND s, t, s, ...)"


SCHEMA = """
SCHEMA d;
ENTITY p SUPERTYPE OF (ONEOF(a, b) AND c); END_ENTITY;
ENTITY a SUBTYPE OF (p); END_ENTITY;
ENTITY b SUBTYPE OF (p); END_ENTITY;
ENTITY c SUBTYPE OF (p); END_ENTITY;
ENTITY free SUBTYPE OF (p); END_ENTITY;
ENTITY q ABSTRACT SUPERTYPE; END_ENTITY;
ENTITY q1 SUBTYPE OF (q); END_ENTITY;
SUBTYPE_CONSTRAINT q_kinds FOR q; ONEOF(q1, q2) ANDOR q3; END_SUBTYPE_CONSTRAINT;
ENTITY q2 SUBTYPE OF (q); END_ENTITY;
ENTITY q3 SUBTYPE OF (q); END_ENTITY;
END_SCHEMA;
"""


@pytest.mark.parametrize(
    ("data", "codes"),
    [
        ("#1=P();", []),
        ("#1=(A()C()P());", []),
        ("#1=(A()P());", ["supertype"]),  # AND needs c
        ("#1=(C()P());", ["supertype"]),  # ... and one of a, b
        ("#1=(A()B()C()P());", ["oneof"]),
        ("#1=(FREE()P());", []),  # not named: combined freely (implicit ANDOR)
        ("#1=(A()C()FREE()P());", []),
        ("#1=(Q()Q1()Q3());", []),
        ("#1=(Q()Q1()Q2());", ["oneof"]),  # via the SUBTYPE_CONSTRAINT
        ("#1=Q();", ["abstract"]),
    ],
)
def test_instances(data: str, codes: list[str]) -> None:
    schema = Schema.from_express(SCHEMA)
    found = [i.code for i in validate(model_of(data, schema="D"), schema)]
    assert [c for c in found if c != "complex-order"] == codes


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # a subtype of two ONEOF alternatives
        (
            "ENTITY p SUPERTYPE OF (ONEOF(a, b)); END_ENTITY;"
            " ENTITY a SUBTYPE OF (p); END_ENTITY; ENTITY b SUBTYPE OF (p); END_ENTITY;"
            " ENTITY ab SUBTYPE OF (a, b); END_ENTITY;"
            " ENTITY ab2 SUBTYPE OF (ab); END_ENTITY;",
            [
                "ab can never be instantiated: p declares ONEOF(a, b) for its "
                "subtypes, which excludes combining a, b",
                "ab2 can never be instantiated: p declares ONEOF(a, b) for its "
                "subtypes, which excludes combining a, b",
            ],
        ),
        # an ABSTRACT entity whose only subtype is impossible
        (
            "ENTITY p SUPERTYPE OF (ONEOF(a, b)); END_ENTITY;"
            " ENTITY a SUBTYPE OF (p); END_ENTITY; ENTITY b SUBTYPE OF (p); END_ENTITY;"
            " ENTITY h ABSTRACT; END_ENTITY;"
            " ENTITY hab SUBTYPE OF (h, a, b); END_ENTITY;",
            [
                "h can never be instantiated: it is ABSTRACT and none of its "
                "subtypes can be instantiated",
                "hab can never be instantiated: p declares ONEOF(a, b) for its "
                "subtypes, which excludes combining a, b",
            ],
        ),
        # AND partners can be added: still instantiable
        (
            "ENTITY p SUPERTYPE OF (a AND b); END_ENTITY;"
            " ENTITY a SUBTYPE OF (p); END_ENTITY; ENTITY b SUBTYPE OF (p); END_ENTITY;"
            " ENTITY h ABSTRACT; END_ENTITY;",  # no subtypes: maybe in another schema
            [],
        ),
    ],
)
def test_uninstantiable(body: str, expected: list[str]) -> None:
    issues = check_legality(parse_express(f"SCHEMA s; {body} END_SCHEMA;"))
    assert [i.message for i in issues] == expected
    assert all(i.severity == "warning" for i in issues)


# -- B.1: evaluated sets -------------------------------------------------------

E = EvaluatedSet.of


def test_partial_identities() -> None:
    """A&A = A, A&B = B&A, A&(B&C) = (A&B)&C = A&B&C."""
    assert E("a") & "a" == E("a")
    assert E("a") & "b" == E("b") & "a" == E("a&b")
    assert E("a") & (E("b") & "c") == (E("a") & "b") & "c" == E("a&b&c")
    assert E("A&b") == E("b&a")  # case-insensitive


def test_evaluated_set_operators() -> None:
    b = E("b1", "b2")
    # + adds a partial (once) or unions two sets
    assert "a" + b == b + "a" == E("a", "b1", "b2")
    assert E("a1", "a2") + b == E("a1", "a2", "b1", "b2")
    assert E("a") + "a" == E("a")
    # & distributes
    assert "a" & b == b & "a" == E("a&b1", "a&b2")
    assert E("a1", "a2") & b == E("a1&b1", "a1&b2", "a2&b1", "a2&b2")
    # - is set difference
    assert E("a1", "a2", "b1", "b2") - E("a2", "b1") == E("a1", "b2")
    # order-independent, no duplicates, nesting flattens
    assert E("a", "b") == E("b", "a") == E("a", "a", "b")
    assert "a" + E("b", "c") == E("a", "b", "c")
    assert E() == EvaluatedSet() and len(E()) == 0 and str(E()) == "[]"


def test_filter_operator() -> None:
    """`/` keeps the members containing a partial, or any of a set's."""
    r = E("a", "a&b", "a&c", "a&b&d", "b&c", "d")
    assert r / "a" == E("a", "a&b", "a&c", "a&b&d")
    assert r / E("b", "d") == E("a&b", "a&b&d", "b&c", "d")
    assert r / E("b", "d") == (r / "b") + (r / "d")
    assert r / "a&b" == E("a&b", "a&b&d")  # a partial: all of its entities
    assert r / "a" / "b" == r / "a&b"  # R/m/s of step (i)
    assert r / "x" == E() and r / E() == E() and E() / "a" == E()
    assert "a&b" in r and frozenset({"B", "A"}) in r and "b" not in r
    assert str(r / "a") == "[a, a&b, a&b&d, a&c]"
    assert sorted(len(m) for m in r) == [1, 1, 2, 2, 2, 3]


# -- B.2: reductions -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ONEOF(a, b, c)", ["a", "b", "c"]),
        ("a AND b", ["a&b"]),
        ("a AND ONEOF(b1, b2)", ["a&b1", "a&b2"]),
        ("ONEOF(a1, a2) AND ONEOF(b1, b2)", ["a1&b1", "a1&b2", "a2&b1", "a2&b2"]),
        ("a ANDOR b", ["a", "b", "a&b"]),
        ("a ANDOR ONEOF(b1, b2)", ["a", "b1", "b2", "a&b1", "a&b2"]),
        (
            "ONEOF(a1, a2) ANDOR ONEOF(b1, b2)",
            ["a1", "a2", "b1", "b2", "a1&b1", "a1&b2", "a2&b1", "a2&b2"],
        ),
        ("a ANDOR b AND c", ["a", "b&c", "a&b&c"]),  # B.2.4
    ],
)
def test_reductions(text: str, expected: list[str]) -> None:
    assert evaluate(_expr(text)) == E(*expected)


# -- B.3: the three examples ----------------------------------------------------

EXAMPLE_1 = """
SCHEMA example;
ENTITY p; END_ENTITY;
SUBTYPE_CONSTRAINT p_subs FOR p;
  TOTAL_OVER(m, f);
  ONEOF(m, f) AND ONEOF(c, a);
END_SUBTYPE_CONSTRAINT;
ENTITY m SUBTYPE OF (p); END_ENTITY;
ENTITY f SUBTYPE OF (p); END_ENTITY;
ENTITY c SUBTYPE OF (p); END_ENTITY;
ENTITY a SUBTYPE OF (p); END_ENTITY;
SUBTYPE_CONSTRAINT no_li FOR a;
  ABSTRACT SUPERTYPE;
  ONEOF(l, i);
END_SUBTYPE_CONSTRAINT;
ENTITY l SUBTYPE OF (a); END_ENTITY;
ENTITY i SUBTYPE OF (a); END_ENTITY;
END_SCHEMA;
"""

EXAMPLE_2 = """
SCHEMA diamond;
ENTITY a; END_ENTITY;
SUBTYPE_CONSTRAINT a_subs FOR a;
  ONEOF(b, c);
END_SUBTYPE_CONSTRAINT;
ENTITY b SUBTYPE OF (a); END_ENTITY;
ENTITY c SUBTYPE OF (a); END_ENTITY;
ENTITY d SUBTYPE OF (b, c); END_ENTITY;
END_SCHEMA;
"""

EXAMPLE_3 = """
SCHEMA complex;
ENTITY a; END_ENTITY;
ENTITY b SUBTYPE OF (a); END_ENTITY;
ENTITY c SUBTYPE OF (a); END_ENTITY;
ENTITY d SUBTYPE OF (a); END_ENTITY;
ENTITY f SUBTYPE OF (a, z); END_ENTITY;
ENTITY k SUBTYPE OF (d); END_ENTITY;
ENTITY l SUBTYPE OF (d, y); END_ENTITY;
ENTITY x SUBTYPE OF (z); END_ENTITY;
ENTITY y SUBTYPE OF (z); END_ENTITY;
ENTITY z; END_ENTITY;
SUBTYPE_CONSTRAINT a_subs FOR a;
  ONEOF(b, c) AND d ANDOR f;
END_SUBTYPE_CONSTRAINT;
SUBTYPE_CONSTRAINT d_subs FOR d;
  ABSTRACT;
  ONEOF(k, l);
END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""


def _run(text: str) -> tuple[EvaluatedSet, dict[str, EvaluatedSet]]:
    f = parse_express(text)
    steps: dict[str, EvaluatedSet] = {}
    return complex_entity_types(f.schemas[0], steps), steps


def _annex(text: str) -> EvaluatedSet:
    """A set as the annex prints it: `[p&m&c, p&m&a&l, ...]`."""
    return E(*(m.strip() for m in text.strip("[] \n").split(",")))


def test_example_1() -> None:
    r, steps = _run(EXAMPLE_1)
    assert steps["e.P"] == _annex("[p&m&c, p&m&a, p&f&c, p&f&a, p]")
    assert steps["e.A"] == _annex("[a&l, a&i]")
    # The annex also lists p&f&a here, but E_a has no bare a (ABSTRACT
    # SUPERTYPE) and its own step (h) result has no p&f&a either.
    after_f = _annex("[p&m&c, p&m&a&l, p&m&a&i, p&f&c, p&f&a&l, p&f&a&i, p]")
    assert steps["f.P"] == steps["g"] == after_f
    # TOTAL_OVER(m, f) puts m ANDOR f into the bare p; the annex writes only
    # [p&m, p&f], p&m&f being removed by ONEOF(m, f) in step (j) anyway.
    after_h = _annex("[p&m&c, p&m&a&l, p&m&a&i, p&f&c, p&f&a&l, p&f&a&i, p&m, p&f]")
    assert steps["h"] == after_h + "p&m&f"
    assert steps["j"] == after_h
    assert (
        r == steps["k"] == _annex("[p&m&c, p&m&a&l, p&m&a&i, p&f&c, p&f&a&l, p&f&a&i]")
    )


def test_example_2() -> None:
    """ONEOF is global: multiple inheritance cannot override it."""
    r, steps = _run(EXAMPLE_2)
    assert steps["e.A"] == _annex("[a&b, a&c, a]")
    assert steps["e.B"] == _annex("[b&d, b]")
    assert steps["e.C"] == _annex("[c&d, c]")
    assert steps["g"] == _annex("[a&b&d, a&b, a&c&d, a&c, a]")
    # printed [a&b, a&c, a, c&b&d&c]: P_d = [a&b&d]&[a&c&d] = [a&b&c&d]
    assert steps["i.D"] == _annex("[a&b, a&c, a, a&b&c&d]")
    assert r == _annex("[a&b, a&c, a]")
    assert legal(_expr("ONEOF(b, c)"), _s("b", "c")) is False


def test_example_3() -> None:
    f = parse_express(EXAMPLE_3)
    # `ABSTRACT;` in a SUBTYPE_CONSTRAINT is not Annex A's ABSTRACT SUPERTYPE
    assert [i.code for i in f.issues] == ["grammar"]
    assert f.schemas[0].subtype_constraints["D_SUBS"].abstract
    r, steps = _run(EXAMPLE_3)
    assert steps["e.A"] == _annex("[a, a&b&d, a&b&d&f, a&c&d, a&c&d&f, a&f]")
    assert steps["e.D"] == _annex("[d&k, d&l]")
    assert steps["e.Y"] == _annex("[l&y, y]")
    assert steps["e.Z"] == _annex("[f&x&y&z, f&x&z, f&y&z, f&z, x&y&z, x&z, y&z, z]")
    assert steps["f.A"] == _annex(
        "[a, a&b&d&k, a&b&d&l, a&b&d&f&k, a&b&d&f&l, a&c&d&k, a&c&d&l, "
        "a&c&d&f&k, a&c&d&f&l, a&f]"
    )
    assert steps["f.Z"] == _annex(
        "[f&l&x&y&z, f&l&y&z, f&x&y&z, f&x&z, f&y&z, f&z, l&x&y&z, l&y&z, "
        "x&y&z, x&z, y&z, z]"
    )
    assert steps["g"] == steps["h"] == steps["f.A"] + steps["f.Z"]
    assert steps["i.F"] == _annex(
        "[a, a&b&d&f&k&z, a&b&d&f&k&x&z, a&b&d&f&k&l&y&z, a&b&d&f&k&y&z, "
        "a&b&d&f&k&l&x&y&z, a&b&d&f&k&x&y&z, a&b&d&f&l&z, a&b&d&f&l&x&z, "
        "a&b&d&f&l&y&z, a&b&d&f&l&x&y&z, a&b&d&k, a&b&d&l, a&c&d&f&k&z, "
        "a&c&d&f&k&x&z, a&c&d&f&k&l&y&z, a&c&d&f&k&y&z, a&c&d&f&k&l&x&y&z, "
        "a&c&d&f&k&x&y&z, a&c&d&f&l&z, a&c&d&f&l&x&z, a&c&d&f&l&y&z, "
        "a&c&d&f&l&x&y&z, a&c&d&k, a&c&d&l, a&f&z, a&f&x&z, a&f&l&y&z, "
        "a&f&y&z, a&f&l&x&y&z, a&f&x&y&z, l&x&y&z, l&y&z, x&y&z, x&z, y&z, z]"
    )
    # The printed standard drops d from a&b&c&d&f&l&y&z and a&b&c&d&f&l&x&y&z
    # in P_l, in this set and in step (j)'s ONEOF(b, c) removals: every member
    # of C^d_l = R/d/l holds d, so every member of P_l = C^d_l & C^y_l does.
    assert steps["i.L"] == _annex(
        "[a, a&b&c&d&f&k&l&y&z, a&b&c&d&f&k&l&x&y&z, a&b&c&d&f&l&y&z, "
        "a&b&c&d&f&l&x&y&z, a&b&d&f&k&l&y&z, a&b&d&f&k&l&x&y&z, a&b&d&f&k&x&z, "
        "a&b&d&f&k&y&z, a&b&d&f&k&x&y&z, a&b&d&f&k&z, a&b&d&f&l&y&z, "
        "a&b&d&f&l&x&y&z, a&b&d&k, a&b&d&l&x&y&z, a&b&d&l&y&z, "
        "a&c&d&f&k&l&x&y&z, a&c&d&f&k&l&y&z, a&c&d&f&l&y&z, a&c&d&f&l&x&y&z, "
        "a&c&d&f&k&x&z, a&c&d&f&k&y&z, a&c&d&f&k&x&y&z, a&c&d&f&k&z, a&c&d&k, "
        "a&c&d&l&x&y&z, a&c&d&l&y&z, a&f&z, a&f&x&z, a&f&y&z, a&f&x&y&z, "
        "x&y&z, x&z, y&z, z]"
    )
    final = _annex(
        "[a, a&b&d&f&k&x&z, a&b&d&f&k&y&z, a&b&d&f&k&x&y&z, a&b&d&f&k&z, "
        "a&b&d&f&l&y&z, a&b&d&f&l&x&y&z, a&b&d&k, a&b&d&l&x&y&z, a&b&d&l&y&z, "
        "a&c&d&f&l&y&z, a&c&d&f&l&x&y&z, a&c&d&f&k&x&z, a&c&d&f&k&y&z, "
        "a&c&d&f&k&x&y&z, a&c&d&f&k&z, a&c&d&k, a&c&d&l&x&y&z, a&c&d&l&y&z, "
        "a&f&z, a&f&x&z, a&f&y&z, a&f&x&y&z, x&y&z, x&z, y&z, z]"
    )
    assert steps["j"] == steps["k"] == r == final
    # removed by ONEOF(b, c), then by ONEOF(k, l)
    assert steps["i.L"] - steps["j"] == _annex(
        "[a&b&c&d&f&k&l&y&z, a&b&c&d&f&k&l&x&y&z, a&b&c&d&f&l&y&z, "
        "a&b&c&d&f&l&x&y&z, a&b&d&f&k&l&y&z, a&b&d&f&k&l&x&y&z, "
        "a&c&d&f&k&l&y&z, a&c&d&f&k&l&x&y&z]"
    )


def test_lone_and_abstract_entities() -> None:
    r, _ = _run(
        "SCHEMA s; ENTITY lone; END_ENTITY; ENTITY gone ABSTRACT; END_ENTITY;"
        " ENTITY q ABSTRACT SUPERTYPE; END_ENTITY; ENTITY q1 SUBTYPE OF (q);"
        " END_ENTITY; ENTITY q2 SUBTYPE OF (q, elsewhere); END_ENTITY;"
        " SUBTYPE_CONSTRAINT x FOR elsewhere; ONEOF(q1); END_SUBTYPE_CONSTRAINT;"
        " END_SCHEMA;"
    )
    # unnamed subtypes are combined by ANDOR (step c); entities outside the
    # schema are ignored
    assert r == E("lone", "q&q1", "q&q2", "q&q1&q2")
    # an abstract supertype with no subtypes (here, or once Annex C has
    # pruned them) cannot be instantiated, nor can its supertypes with it
    r, _ = _run(
        "SCHEMA s; ENTITY p; END_ENTITY; ENTITY q ABSTRACT SUPERTYPE SUBTYPE OF (p);"
        " END_ENTITY; ENTITY u ABSTRACT SUPERTYPE; END_ENTITY; END_SCHEMA;"
    )
    assert r == E("p")


def test_instances_agree_with_example_1() -> None:
    """The fast checks give step (l)'s answer for every combination."""
    f = parse_express(EXAMPLE_1)
    r = complex_entity_types(f.schemas[0])
    expr = f.schemas[0].subtype_constraints["P_SUBS"].expr
    assert expr is not None
    universe = sorted(names(expr))
    for mask in range(1, 1 << len(universe)):
        s = frozenset(n for i, n in enumerate(universe) if mask >> i & 1)
        in_r = any(m & names(expr) == s for m in r)
        assert legal(expr, s) is in_r, sorted(s)


# -- the fast checks against the algorithm -------------------------------------

_LEAVES = st.sampled_from(["a", "b", "c", "d"])
_EXPRS = st.recursive(
    _LEAVES,
    lambda inner: st.one_of(
        st.lists(inner, min_size=2, max_size=3).map(
            lambda ops: f"ONEOF({', '.join(ops)})"
        ),
        st.tuples(inner, inner).map(lambda lr: f"({lr[0]} AND {lr[1]})"),
        st.tuples(inner, inner).map(lambda lr: f"({lr[0]} ANDOR {lr[1]})"),
    ),
    max_leaves=6,
)


@settings(max_examples=300, deadline=None)
@given(_EXPRS)
def test_fast_checks_match_annex_b(text: str) -> None:
    """`legal`/`extendable` decide membership in B.3's final set R."""
    expr = _expr(text)
    universe = sorted(names(expr))
    subtypes = " ".join(f"ENTITY {n} SUBTYPE OF (p); END_ENTITY;" for n in universe)
    f = parse_express(
        f"SCHEMA s; ENTITY p SUPERTYPE OF ({text}); END_ENTITY; {subtypes} END_SCHEMA;"
    )
    r = [m - {"P"} for m in complex_entity_types(f.schemas[0])]
    for mask in range(1, 1 << len(universe)):
        s = frozenset(n for i, n in enumerate(universe) if mask >> i & 1)
        assert legal(expr, s) is (s in r), (text, sorted(s))
        possible = any(s <= m for m in r)
        assert extendable(expr, s) is possible, (text, sorted(s))
        assert (conflict(expr, s) is None) is possible, (text, sorted(s))


_FORCED = """
SCHEMA z;
ENTITY z SUPERTYPE OF (ONEOF(t AND s, t)); END_ENTITY;
ENTITY t SUBTYPE OF (z); END_ENTITY;
ENTITY s SUBTYPE OF (z); END_ENTITY;
END_SCHEMA;
"""


def test_forced_conflict_on_instances() -> None:
    """An AND that drags in a partner the ONEOF excludes (zone_structural_
    makeup's pattern): the instance is rejected, alone or completed."""
    schema = Schema.from_express(_FORCED)
    alone = validate(model_of("#1=(T()Z());", schema="Z"), schema)
    assert [(i.code, i.message) for i in alone if i.code != "complex-order"] == [
        ("oneof", "Z declares its subtypes ONEOF(t AND s, t), but this instance is a T")
    ]
    both = validate(model_of("#1=(S()T()Z());", schema="Z"), schema)
    assert [i.message for i in both if i.code == "oneof"] == [
        "Z declares its subtypes ONEOF(t AND s, t), but this instance combines S, T"
    ]
    assert [i.message for i in check_legality(parse_express(_FORCED))] == [
        "t can never be instantiated: z declares ONEOF(t AND s, t) for its "
        "subtypes, which excludes t altogether",
        "s can never be instantiated: z declares ONEOF(t AND s, t) for its "
        "subtypes, which excludes s altogether",
    ]


# -- Annex C: graphs pruned by the interface specification ----------------------


@pytest.mark.parametrize(
    ("text", "pool", "expected"),
    [
        # the annex's reductions, <> being an entity outside the pool
        ("ONEOF(a, x, b)", "ab", "ONEOF(a, b)"),
        ("ONEOF(x, y)", "", None),
        ("ONEOF(a, x)", "a", "a"),
        ("a AND x", "a", "ONEOF(a, a)"),
        ("x AND a", "a", "ONEOF(a, a)"),
        ("a ANDOR x", "a", "a"),
        ("x ANDOR a", "a", "a"),
        # and their consequences
        ("x", "", None),
        ("x AND y", "", None),  # nothing left to constrain
        ("x ANDOR y", "", None),
        ("a ANDOR b", "ab", "a ANDOR b"),  # nothing to prune
        ("ONEOF(a, b) AND x", "ab", "ONEOF(ONEOF(a, b), ONEOF(a, b))"),
        ("ONEOF(m, f) AND ONEOF(c, a)", "mca", "m AND ONEOF(c, a)"),  # C ex. 1
        ("ONEOF(l, i)", "l", "l"),
        ("(a AND x) ANDOR b", "ab", "ONEOF(a, a) ANDOR b"),
        ("ONEOF(a AND x, b)", "ab", "ONEOF(ONEOF(a, a), b)"),
        ("ONEOF(x AND y, b)", "b", "b"),
    ],
)
def test_prune(text: str, pool: str, expected: str | None) -> None:
    """The hole (<>) reductions at the start of Annex C."""
    expr = _expr(text)
    keep = set(pool.upper())
    pruned = prune(expr, lambda n: n.upper() in keep)
    assert (None if pruned is None else supertype_text(pruned)) == expected
    if pruned is not None and pruned == expr:
        assert pruned is expr  # unchanged subtrees are kept, not copied


def test_pruned_and_is_never_instantiable() -> None:
    """`A AND <>` is `ONEOF(A, A)`: A could only come with what is missing."""
    expr = prune(_expr("ONEOF(a, b) AND x"), lambda n: n != "x")
    assert expr is not None
    for s in (_s("a"), _s("b"), _s("a", "b")):
        assert not extendable(expr, s)
    assert conflict(expr, _s("a")) == "ONEOF(ONEOF(a, b), ONEOF(a, b))"


ANNEX_C_1 = (
    EXAMPLE_1
    + """
SCHEMA test;
USE FROM example (l);
REFERENCE FROM example (m, c);
END_SCHEMA;
"""
)


def test_annex_c_example_1() -> None:
    f = parse_express(ANNEX_C_1)
    lf = long_form(f, "test")
    # the pool is l, m, c and their supertypes a, p (f and i are holes)
    assert sorted(lf.entities) == ["A", "C", "L", "M", "P"]
    # step b, as the annex derives them: ONEOF(m, <>) AND ONEOF(c, a) is
    # m AND ONEOF(c, a); ONEOF(l, <>) is l. TOTAL_OVER(m, <>) is TOTAL_OVER(m).
    p_subs = lf.subtype_constraints["P_SUBS"]
    assert p_subs.expr is not None and p_subs.total_over == ("m",)
    assert supertype_text(p_subs.expr) == "m AND ONEOF(c, a)"
    a = lf.entities["A"]
    assert a.supertype_of is not None and supertype_text(a.supertype_of) == "l"
    steps: dict[str, EvaluatedSet] = {}
    r = interfaced_entity_types(f, "test", steps)
    assert r == E("c&m&p", "a&l&m&p")
    assert steps["h"] == r + "m&p"  # TOTAL_OVER(m); then m's AND partner
    # only a&l&m&p has an entity declared or USEd in test (l)
    schema = Schema.from_express(ANNEX_C_1)
    assert schema.independent == frozenset({"L"})
    assert [sorted(m) for m in r if m & schema.independent] == [["A", "L", "M", "P"]]
    found = validate(
        model_of("#1=(C()M()P());#2=(A()L()M()P());", schema="TEST"), schema
    )
    assert [(i.code, i.instance_id) for i in found] == [("interfaced-only", 1)]
    # the full graph's members within the pool: the same set (Annex B ex. 1)
    full = complex_entity_types(parse_express(EXAMPLE_1).schemas[0])
    assert E(*(m for m in full if m <= set(lf.entities))) == r


ANNEX_C_2 = """
SCHEMA s1;
ENTITY e1 SUPERTYPE OF (e11 ANDOR e12); END_ENTITY;
ENTITY e11 SUBTYPE OF (e1); END_ENTITY;
ENTITY e12 SUBTYPE OF (e1); END_ENTITY;
END_SCHEMA;
SCHEMA s2;
USE FROM s1 (e11 AS f);
ENTITY e211 SUBTYPE OF (f); END_ENTITY;
ENTITY e212 SUBTYPE OF (f); END_ENTITY;
END_SCHEMA;
SCHEMA s3;
USE FROM s1 (e12 as g);
ENTITY e321 SUBTYPE OF (g); END_ENTITY;
ENTITY e322 SUBTYPE OF (g); END_ENTITY;
END_SCHEMA;
SCHEMA test;
USE FROM s2 (e211);
USE FROM s3 (e322);
END_SCHEMA;
"""


def _renamed(r: EvaluatedSet) -> EvaluatedSet:
    """The annex names e11 and e12 by their aliases f and g."""
    alias = {"E11": "F", "E12": "G"}
    return EvaluatedSet(frozenset(frozenset(alias.get(n, n) for n in m) for m in r))


def _independent(r: EvaluatedSet, text: str, schema: str) -> EvaluatedSet:
    local = Schema.from_express(text, schema=schema).independent
    assert local is not None
    return EvaluatedSet(frozenset(m for m in r if m & local))


def test_annex_c_example_2() -> None:
    f = parse_express(ANNEX_C_2)
    assert interfaced_entity_types(f, "s1") == _annex(
        "[e1, e1&e11, e1&e12, e1&e11&e12]"
    )
    # The annex lists only the members s2 and s3 can instantiate on their
    # own: bare e1 is in their sets too, but only implicitly interfaced.
    for name, printed in [
        ("s2", "[e1&f, e1&f&e211, e1&f&e212, e1&f&e211&e212]"),
        ("s3", "[e1&g, e1&g&e321, e1&g&e322, e1&g&e321&e322]"),
    ]:
        r = _renamed(interfaced_entity_types(f, name))
        assert r == _annex(printed) + "e1"
        assert _renamed(
            _independent(interfaced_entity_types(f, name), ANNEX_C_2, name)
        ) == _annex(printed)
    # test: the pool is e211, e322, f, g, e1 (e212 and e321 are holes)
    r = interfaced_entity_types(f, "test")
    assert sorted(long_form(f, "test").entities) == ["E1", "E11", "E12", "E211", "E322"]
    assert _renamed(r) == _annex(
        "[e1, e1&f, e1&g, e1&f&g, e1&f&e211, e1&f&g&e211, e1&g&e322, e1&f&g&e322, "
        "e1&f&g&e211&e322]"
    )
    assert _renamed(_independent(r, ANNEX_C_2, "test")) == _annex(
        "[e1&f&e211, e1&f&g&e211, e1&g&e322, e1&f&g&e322, e1&f&g&e211&e322]"
    )


_TOTAL = """
SCHEMA lib;
ENTITY p; END_ENTITY;
ENTITY m SUBTYPE OF (p); END_ENTITY;
ENTITY f SUBTYPE OF (p); END_ENTITY;
SUBTYPE_CONSTRAINT p_cover FOR p; TOTAL_OVER(m, f); END_SUBTYPE_CONSTRAINT;
END_SCHEMA;
"""


@pytest.mark.parametrize(
    ("interface", "total", "types", "bare_p"),
    [
        # TOTAL_OVER(<>, <>) is <>: p may be instantiated on its own
        ("USE FROM lib (p);", None, ["p"], []),
        ("USE FROM lib (p, m);", ("m",), ["m&p"], ["total-over"]),
        ("USE FROM lib (m);", ("m",), ["m&p"], ["total-over", "interfaced-only"]),
        ("USE FROM lib;", ("m", "f"), ["m&p", "f&p", "f&m&p"], ["total-over"]),
    ],
)
def test_pruned_total_over(
    interface: str, total: tuple[str, ...] | None, types: list[str], bare_p: list[str]
) -> None:
    text = f"{_TOTAL} SCHEMA app; {interface} END_SCHEMA;"
    f = parse_express(text)
    lf = long_form(f, "app")
    kept = lf.subtype_constraints.get("P_COVER")
    assert (kept.total_over if kept else None) == total
    assert interfaced_entity_types(f, "app") == E(*types)
    schema = Schema.from_express(text)
    found = list(validate(model_of("#1=P();", schema="APP"), schema))
    assert [i.code for i in found] == bare_p
    if "total-over" in bare_p:  # the message lists the pool's subtypes
        assert found[0].message.startswith(
            f"P must be one of {', '.join(total or ())} "
        )


def test_long_form_keeps_pruned_and_unsatisfiable() -> None:
    """An AND partner outside the pool: the long form says ONEOF(a, a)."""
    text = (
        "SCHEMA lib; ENTITY p SUPERTYPE OF (a AND b); END_ENTITY;"
        " ENTITY a SUBTYPE OF (p); END_ENTITY; ENTITY b SUBTYPE OF (p); END_ENTITY;"
        " END_SCHEMA; SCHEMA app; USE FROM lib (a); END_SCHEMA;"
    )
    f = parse_express(text)
    lf = long_form(f, "app")
    assert "SUPERTYPE OF (ONEOF(a, a))" in write_express(lf)
    assert interfaced_entity_types(f, "app") == E("p")
    assert [i.message for i in check_legality(parse_express(write_express(lf)))] == [
        "a can never be instantiated: p declares ONEOF(a, a) for its subtypes, "
        "which excludes a altogether"
    ]
    # validated against the short forms, an a needs its b just the same
    schema = Schema.from_express(text)
    found = validate(model_of("#1=(A()P());", schema="APP"), schema)
    assert [i.code for i in found] == ["supertype"]


# Annex C against Annex B: pruning the graph to the pool is choosing the full
# graph's members within the pool - except that a TOTAL_OVER whose subtypes
# are all outside the pool is dropped (TOTAL_OVER(<>) is <>), which admits
# its bare supertype.


@st.composite
def _interfaced(draw: st.DrawFn) -> str:
    n = draw(st.integers(2, 6))
    ents = [f"e{i}" for i in range(n)]
    supers = {
        e: draw(st.lists(st.sampled_from(ents[:i]), max_size=2, unique=True))
        if i
        else []
        for i, e in enumerate(ents)
    }
    out = ["SCHEMA lib;"]
    for e in ents:
        of = f" SUBTYPE OF ({', '.join(supers[e])})" if supers[e] else ""
        out.append(f"ENTITY {e}{of}; END_ENTITY;")
    for e in ents:
        subs = [x for x in ents if e in supers[x]]
        if not subs:
            continue
        body = []
        if draw(st.integers(0, 3)) == 0:
            body.append("ABSTRACT SUPERTYPE;")
        if draw(st.integers(0, 3)) == 0:
            listed = draw(st.lists(st.sampled_from(subs), min_size=1, unique=True))
            body.append(f"TOTAL_OVER({', '.join(listed)});")
        if draw(st.booleans()):
            leaves = st.sampled_from(subs)
            expr = st.recursive(
                leaves,
                lambda inner: st.one_of(
                    st.lists(inner, min_size=2, max_size=3).map(
                        lambda ops: f"ONEOF({', '.join(ops)})"
                    ),
                    st.tuples(inner, inner).map(lambda lr: f"({lr[0]} AND {lr[1]})"),
                    st.tuples(inner, inner).map(lambda lr: f"({lr[0]} ANDOR {lr[1]})"),
                ),
                max_leaves=4,
            )
            body.append(f"{draw(expr)};")
        if body:
            out.append(f"SUBTYPE_CONSTRAINT c_{e} FOR {e}; {' '.join(body)}")
            out.append("END_SUBTYPE_CONSTRAINT;")
    out.append("END_SCHEMA; SCHEMA app;")
    for kind in ("USE", "REFERENCE"):
        chosen = draw(st.lists(st.sampled_from(ents), max_size=3, unique=True))
        if chosen:
            out.append(f"{kind} FROM lib ({', '.join(chosen)});")
    out.append("END_SCHEMA;")
    return "\n".join(out)


@settings(max_examples=200, deadline=None)
@given(_interfaced())
def test_annex_c_is_annex_b_within_the_pool(text: str) -> None:
    f = parse_express(text)
    assert not f.issues
    lib = f.schemas[0]
    pool = set(long_form(f, "app").entities)
    full = complex_entity_types(lib)
    within = E(*(m for m in full if m <= pool))
    pruned = interfaced_entity_types(f, "app")
    emptied = any(
        c.total_over and not any(t.upper() in pool for t in c.total_over)
        for c in lib.subtype_constraints.values()
        if c.entity.upper() in pool
    )
    if emptied:
        assert within.items <= pruned.items, text
    else:
        assert pruned == within, text
