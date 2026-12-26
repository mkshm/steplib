"""Set algebra in the EXPRESS interpreter, stress-tested.

ISO 10303-11 12.6 defines `+` (union), `*` (intersection), `-` (difference)
and the subset/superset operators `<=`/`>=` on SET and BAG values, and
12.2.2 the instance comparison that membership and SET de-duplication rest
on. These tests check the operators against Python's own `set`/`Counter`
(an independent oracle), then the classical laws (commutativity,
associativity, distributivity, absorption, De Morgan, complement,
inclusion-exclusion, ...) evaluated *as EXPRESS* on random sets, then the
same laws through schema functions, QUERY, entity instance sets, TYPEOF name
sets and three-valued logic.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Hashable, Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from step21 import Schema
from step21 import express as ex
from step21.interpreter import (
    UNKNOWN,
    Agg,
    EnumValue,
    EvalError,
    Interpreter,
    Logical,
    ModelEntity,
    NameSet,
    NewEntity,
    Typed,
)

from support import model_of

SCHEMA = """
SCHEMA set_laws;
TYPE colour = ENUMERATION OF (red, green, blue); END_TYPE;
ENTITY p; v : INTEGER; END_ENTITY;
ENTITY q SUBTYPE OF (p); END_ENTITY;

FUNCTION s (x : SET OF GENERIC:t) : SET OF GENERIC:t; RETURN (x); END_FUNCTION;
FUNCTION b (x : BAG OF GENERIC:t) : BAG OF GENERIC:t; RETURN (x); END_FUNCTION;
FUNCTION ss (x : SET OF SET OF INTEGER) : SET OF SET OF INTEGER;
  RETURN (x);
END_FUNCTION;

-- The operators rebuilt from REPEAT, IN and QUERY only.
FUNCTION manual_union (a, b : SET OF INTEGER) : SET OF INTEGER;
  LOCAL r : SET OF INTEGER := []; END_LOCAL;
  REPEAT i := 1 TO SIZEOF(a);
    IF NOT (a[i] IN r) THEN r := r + a[i]; END_IF;
  END_REPEAT;
  REPEAT i := 1 TO SIZEOF(b);
    IF NOT (b[i] IN r) THEN r := r + b[i]; END_IF;
  END_REPEAT;
  RETURN (r);
END_FUNCTION;
FUNCTION manual_intersection (a, b : SET OF INTEGER) : SET OF INTEGER;
  RETURN (QUERY(x <* a | x IN b));
END_FUNCTION;
FUNCTION manual_difference (a, b : SET OF INTEGER) : SET OF INTEGER;
  RETURN (QUERY(x <* a | NOT (x IN b)));
END_FUNCTION;
FUNCTION manual_subset (a, b : SET OF INTEGER) : BOOLEAN;
  RETURN (SIZEOF(QUERY(x <* a | NOT (x IN b))) = 0);
END_FUNCTION;

-- De Morgan in a function body, through locals of declared SET type.
FUNCTION de_morgan (u, a, b : SET OF INTEGER) : BOOLEAN;
  LOCAL l1, r1, l2, r2 : SET OF INTEGER; END_LOCAL;
  l1 := u - (a + b);
  r1 := (u - a) * (u - b);
  l2 := u - (a * b);
  r2 := (u - a) + (u - b);
  RETURN ((l1 = r1) AND (l2 = r2) AND (l1 <= r1) AND (r1 <= l1));
END_FUNCTION;

-- Subsets of `a`, built one element at a time ([..] wraps the new subset so
-- `+` adds it as an element rather than taking a union with it).
FUNCTION power_set (a : SET OF INTEGER) : SET OF SET OF INTEGER;
  LOCAL r, n : SET OF SET OF INTEGER := []; e : SET OF INTEGER := []; END_LOCAL;
  r := r + [e];
  REPEAT i := 1 TO SIZEOF(a);
    n := r;
    REPEAT j := 1 TO SIZEOF(r); n := n + [r[j] + a[i]]; END_REPEAT;
    r := n;
  END_REPEAT;
  RETURN (r);
END_FUNCTION;
END_SCHEMA;
"""

# Two P instances share v = 1: equal values, distinct instances.
DATA = "#1=P(1);#2=P(2);#3=P(3);#4=P(1);#5=Q(5);#6=Q(6);"

#: Small element domains, so random sets overlap often.
ints = st.integers(min_value=0, max_value=7)
mixed = st.one_of(ints, st.sampled_from(["a", "b", "c"]))
int_sets = st.lists(ints, unique=True, max_size=8)
mixed_sets = st.lists(mixed, unique=True, max_size=8)
int_bags = st.lists(st.integers(min_value=0, max_value=4), max_size=10)


@pytest.fixture(scope="module")
def it() -> Interpreter:
    schema = Schema.from_express(SCHEMA)
    assert schema.check() == [], [str(i) for i in schema.check()]
    return Interpreter(model_of(DATA, schema="SET_LAWS"), schema, budget=2_000_000)


def _set(items: Sequence[object]) -> Agg:
    return Agg(list(items), "SET")


def _bag(items: Sequence[object]) -> Agg:
    return Agg(list(items), "BAG")


def _agg(value: object) -> Agg:
    assert isinstance(value, Agg), value
    return value


def _as_set(value: object) -> frozenset[Hashable]:
    agg = _agg(value)
    assert agg.kind == "SET"
    items = frozenset(_key(x) for x in agg.items)
    assert len(items) == len(agg.items), f"duplicates in a SET: {agg.items}"
    return items


def _as_bag(value: object) -> Counter[Hashable]:
    agg = _agg(value)
    assert agg.kind == "BAG"
    return Counter(_key(x) for x in agg.items)


def _key(x: object) -> Hashable:
    if isinstance(x, ModelEntity):
        return ("#", x.inst.id)
    assert isinstance(x, Hashable)
    return x


# --------------------------------------------------------------------------
# The operators against a Python oracle
# --------------------------------------------------------------------------
@given(mixed_sets, mixed_sets)
def test_set_operators_match_python(
    it: Interpreter, a: list[object], b: list[object]
) -> None:
    env = {"A": _set(a), "B": _set(b)}
    pa, pb = frozenset(a), frozenset(b)
    assert _as_set(it.evaluate("A + B", variables=env)) == pa | pb
    assert _as_set(it.evaluate("A * B", variables=env)) == pa & pb
    assert _as_set(it.evaluate("A - B", variables=env)) == pa - pb
    assert it.evaluate("A <= B", variables=env) is (pa <= pb)
    assert it.evaluate("A >= B", variables=env) is (pa >= pb)
    assert it.evaluate("A = B", variables=env) is (pa == pb)
    assert it.evaluate("A <> B", variables=env) is (pa != pb)
    assert it.evaluate("SIZEOF(A + B)", variables=env) == len(pa | pb)


@given(int_bags, int_bags)
def test_bag_operators_match_counter(
    it: Interpreter, a: list[int], b: list[int]
) -> None:
    env = {"A": _bag(a), "B": _bag(b)}
    ca, cb = Counter(a), Counter(b)
    assert _as_bag(it.evaluate("A + B", variables=env)) == ca + cb  # sum
    assert _as_bag(it.evaluate("A * B", variables=env)) == ca & cb  # min
    assert _as_bag(it.evaluate("A - B", variables=env)) == ca - cb  # clipped
    assert it.evaluate("A = B", variables=env) is (ca == cb)
    # 12.6.5/12.6.6: each element occurs at least as often on the other side
    assert it.evaluate("A <= B", variables=env) is all(ca[k] <= cb[k] for k in ca)
    assert it.evaluate("A >= B", variables=env) is all(cb[k] <= ca[k] for k in cb)


@given(int_sets, int_bags)
def test_mixed_set_and_bag_operands(
    it: Interpreter, a: list[int], b: list[int]
) -> None:
    """The left operand decides the kind of `+` and `-` (Part 11 12.6.3/4)."""
    env = {"S": _set(a), "B": _bag(b)}
    sa, cb = frozenset(a), Counter(b)
    assert _as_set(it.evaluate("S + B", variables=env)) == sa | set(b)
    assert _as_set(it.evaluate("S - B", variables=env)) == sa - set(b)
    assert _as_bag(it.evaluate("B + S", variables=env)) == cb + Counter(a)
    assert _as_bag(it.evaluate("B - S", variables=env)) == cb - Counter(a)
    # Whatever kind `*` yields, its members are the common ones, once each.
    for expr in ("S * B", "B * S"):
        common = _agg(it.evaluate(expr, variables=env)).items
        assert Counter(common) == Counter(sa & set(b))


@given(mixed_sets, mixed)
def test_set_and_single_element(it: Interpreter, a: list[object], e: object) -> None:
    env = {"A": _set(a), "E": e}
    pa = frozenset(a)
    assert _as_set(it.evaluate("A + E", variables=env)) == pa | {e}
    assert _as_set(it.evaluate("E + A", variables=env)) == pa | {e}
    assert _as_set(it.evaluate("A - E", variables=env)) == pa - {e}
    assert it.evaluate("E IN A", variables=env) is (e in pa)
    assert it.evaluate("E IN A + E", variables=env) is True
    assert it.evaluate("E IN A - E", variables=env) is False


@given(int_bags, st.integers(min_value=0, max_value=4))
def test_bag_and_single_element(it: Interpreter, a: list[int], e: int) -> None:
    env = {"A": _bag(a), "E": e}
    ca = Counter(a)
    assert _as_bag(it.evaluate("A + E", variables=env)) == ca + Counter([e])
    assert _as_bag(it.evaluate("E + A", variables=env)) == ca + Counter([e])
    assert _as_bag(it.evaluate("A - E", variables=env)) == ca - Counter([e])


def test_operands_are_not_modified(it: Interpreter) -> None:
    a, b = _set([1, 2, 3]), _set([3, 4])
    for op in "+*-":
        it.evaluate(f"A {op} B", variables={"A": a, "B": b})
    assert (a.items, b.items) == ([1, 2, 3], [3, 4])


# --------------------------------------------------------------------------
# The laws of set algebra, written in EXPRESS
# --------------------------------------------------------------------------
#: Each holds for all sets A, B, C, with U a universe containing all three,
#: X any element, and Z the empty set.
SET_LAWS = [
    # commutative, associative, idempotent
    "A + B = B + A",
    "A * B = B * A",
    "(A + B) + C = A + (B + C)",
    "(A * B) * C = A * (B * C)",
    "A + A = A",
    "A * A = A",
    # distributive, both ways round
    "A * (B + C) = (A * B) + (A * C)",
    "A + (B * C) = (A + B) * (A + C)",
    "(A + B) * C = (A * C) + (B * C)",
    # absorption
    "A + (A * B) = A",
    "A * (A + B) = A",
    # identity and domination
    "A + Z = A",
    "A * Z = Z",
    "A - Z = A",
    "Z - A = Z",
    "A * U = A",
    "A + U = U",
    # De Morgan, relative to the universe
    "U - (A + B) = (U - A) * (U - B)",
    "U - (A * B) = (U - A) + (U - B)",
    "U - (A + B + C) = (U - A) * (U - B) * (U - C)",
    "U - (A * B * C) = (U - A) + (U - B) + (U - C)",
    "A - (B + C) = (A - B) * (A - C)",
    "A - (B * C) = (A - B) + (A - C)",
    # complement
    "U - (U - A) = A",
    "A * (U - A) = Z",
    "A + (U - A) = U",
    "U - U = Z",
    "U - Z = U",
    # difference
    "A - B = A * (U - B)",
    "A - A = Z",
    "(A - B) * B = Z",
    "(A - B) + (A * B) = A",
    "(A - B) * (A * B) = Z",
    "A - (A - B) = A * B",
    "(A + B) - B = A - B",
    "(A - B) - C = A - (B + C)",
    "A - (B - C) = (A - B) + (A * C)",
    # symmetric difference, two ways
    "(A - B) + (B - A) = (A + B) - (A * B)",
    "((A - B) + (B - A)) * (A * B) = Z",
    # subsets
    "A * B <= A",
    "A * B <= B",
    "A <= A + B",
    "A - B <= A",
    "Z <= A",
    "A <= U",
    "A >= A * B",
    "(A <= B) = (A * B = A)",
    "(A <= B) = (A + B = B)",
    "(A <= B) = (A - B = Z)",
    "(A <= B) = ((U - B) <= (U - A))",
    "((A <= B) AND (B <= A)) = (A = B)",
    "(A <= B) = (B >= A)",
    # membership
    "(X IN A + B) = ((X IN A) OR (X IN B))",
    "(X IN A * B) = ((X IN A) AND (X IN B))",
    "(X IN A - B) = ((X IN A) AND NOT (X IN B))",
    "(X IN U - (A + B)) = (NOT (X IN A) AND NOT (X IN B))",
    "(X IN U - (A * B)) = (NOT (X IN A) OR NOT (X IN B))",
    "NOT (X IN Z)",
    # cardinality (inclusion-exclusion)
    "SIZEOF(A + B) = SIZEOF(A) + SIZEOF(B) - SIZEOF(A * B)",
    "SIZEOF(A + B + C) = SIZEOF(A) + SIZEOF(B) + SIZEOF(C)"
    " - SIZEOF(A * B) - SIZEOF(A * C) - SIZEOF(B * C) + SIZEOF(A * B * C)",
    "SIZEOF(A - B) = SIZEOF(A) - SIZEOF(A * B)",
    "SIZEOF(U - A) = SIZEOF(U) - SIZEOF(A)",
    "SIZEOF(A * B) <= SIZEOF(A)",
    "SIZEOF(A) <= SIZEOF(A + B)",
]


@pytest.mark.parametrize("law", SET_LAWS)
@settings(max_examples=60)
@given(a=mixed_sets, b=mixed_sets, c=mixed_sets, extra=mixed_sets, x=mixed)
def test_set_laws(
    it: Interpreter,
    law: str,
    a: list[object],
    b: list[object],
    c: list[object],
    extra: list[object],
    x: object,
) -> None:
    universe = list(dict.fromkeys([*a, *b, *c, *extra, x]))
    env = {
        "A": _set(a),
        "B": _set(b),
        "C": _set(c),
        "U": _set(universe),
        "Z": _set([]),
        "X": x,
    }
    assert it.evaluate(law, variables=env) is True


#: Laws that hold for BAGs (multisets); A + A = A and distributivity do not.
BAG_LAWS = [
    "A + B = B + A",
    "A * B = B * A",
    "(A + B) + C = A + (B + C)",
    "(A * B) * C = A * (B * C)",
    "A * A = A",
    "(A + B) - B = A",
    "A - A = Z",
    "A + Z = A",
    "A * Z = Z",
    "(A - B) + (A * B) = A",
    "A * (A + B) = A",
    "SIZEOF(A + B) = SIZEOF(A) + SIZEOF(B)",
    "SIZEOF(A + A) = 2 * SIZEOF(A)",
    "SIZEOF(A * B) + SIZEOF(A - B) = SIZEOF(A)",
    "A * B <= A",
    "A - B <= A",
    "(A + B) * (A + C) = A + (B * C)",
]


@pytest.mark.parametrize("law", BAG_LAWS)
@settings(max_examples=60)
@given(a=int_bags, b=int_bags, c=int_bags)
def test_bag_laws(
    it: Interpreter, law: str, a: list[int], b: list[int], c: list[int]
) -> None:
    env = {"A": _bag(a), "B": _bag(b), "C": _bag(c), "Z": _bag([])}
    assert it.evaluate(law, variables=env) is True


def test_bag_union_is_not_a_set_union(it: Interpreter) -> None:
    """Counter-examples: the set-only laws really do fail for BAGs."""
    env = {"A": _bag([1, 1]), "B": _bag([1]), "C": _bag([2])}
    assert it.evaluate("A + A = A", variables=env) is False
    assert it.evaluate("A + (A * B) = A", variables=env) is False
    assert it.evaluate("SIZEOF(A + B) = 3", variables=env) is True


# --------------------------------------------------------------------------
# The same algebra through schema functions, locals and QUERY
# --------------------------------------------------------------------------
def _ints(xs: Sequence[int]) -> str:
    return "s([" + ", ".join(map(str, xs)) + "])"


@settings(max_examples=60)
@given(int_sets, int_sets)
def test_operators_agree_with_manual_definitions(
    it: Interpreter, a: list[int], b: list[int]
) -> None:
    sa, sb = _ints(a), _ints(b)
    assert it.evaluate(f"manual_union({sa}, {sb}) = {sa} + {sb}") is True
    assert it.evaluate(f"manual_intersection({sa}, {sb}) = {sa} * {sb}") is True
    assert it.evaluate(f"manual_difference({sa}, {sb}) = {sa} - {sb}") is True
    assert it.evaluate(f"manual_subset({sa}, {sb}) = ({sa} <= {sb})") is True
    assert _as_set(it.evaluate(f"manual_union({sa}, {sb})")) == set(a) | set(b)


@settings(max_examples=60)
@given(int_sets, int_sets, int_sets)
def test_de_morgan_inside_a_function(
    it: Interpreter, a: list[int], b: list[int], extra: list[int]
) -> None:
    u = _ints(sorted({*a, *b, *extra}))
    assert it.evaluate(f"de_morgan({u}, {_ints(a)}, {_ints(b)})") is True


@settings(max_examples=60)
@given(int_sets, st.integers(min_value=0, max_value=7), st.integers(0, 7))
def test_query_partitions_and_de_morgan(
    it: Interpreter, a: list[int], j: int, k: int
) -> None:
    """QUERY with P, NOT P, P OR Q, ... splits a set the way the laws say."""
    env = {"A": _set(a), "J": j, "K": k}
    laws = [
        "QUERY(x <* A | x > J) + QUERY(x <* A | NOT (x > J)) = A",
        "QUERY(x <* A | x > J) * QUERY(x <* A | NOT (x > J)) = []",
        "QUERY(x <* A | (x > J) OR (x < K))"
        " = QUERY(x <* A | x > J) + QUERY(x <* A | x < K)",
        "QUERY(x <* A | (x > J) AND (x < K))"
        " = QUERY(x <* A | x > J) * QUERY(x <* A | x < K)",
        "QUERY(x <* A | NOT ((x > J) OR (x < K)))"
        " = QUERY(x <* A | NOT (x > J)) * QUERY(x <* A | NOT (x < K))",
        "QUERY(x <* A | NOT ((x > J) AND (x < K)))"
        " = QUERY(x <* A | NOT (x > J)) + QUERY(x <* A | NOT (x < K))",
        "A - QUERY(x <* A | x > J) = QUERY(x <* A | NOT (x > J))",
        "QUERY(x <* A | x > J) <= A",
    ]
    for law in laws:
        assert it.evaluate(law, variables=env) is True, law


@pytest.mark.parametrize("n", range(6))
def test_power_set(it: Interpreter, n: int) -> None:
    """2**n subsets, all distinct, each a subset; nested SETs dedupe."""
    a = _ints(range(1, n + 1))
    assert it.evaluate(f"SIZEOF(power_set({a}))") == 2**n
    assert it.evaluate(f"SIZEOF(QUERY(t <* power_set({a}) | t <= {a}))") == 2**n
    assert it.evaluate(f"{a} IN power_set({a})") is True
    assert it.evaluate(f"s([]) IN power_set({a})") is True
    # Built from a reversed listing, the same subsets come out in other
    # orders: as SETs they are still the same.
    r = _ints(range(n, 0, -1))
    assert it.evaluate(f"SIZEOF(power_set({a}) * power_set({r}))") == 2**n
    assert it.evaluate(f"SIZEOF(power_set({a}) + power_set({r}))") == 2**n
    assert it.evaluate(f"power_set({a}) = power_set({r})") is True


def test_sets_of_sets_compare_without_order(it: Interpreter) -> None:
    assert it.evaluate("s([1, 2]) :=: s([2, 1])") is True
    assert it.evaluate("b([1, 2, 1]) :=: b([2, 1, 1])") is True
    assert it.evaluate("b([1, 2, 2]) :=: b([2, 1, 1])") is False
    assert it.evaluate("s([1, 2]) :=: s([1, 3])") is False
    assert it.evaluate("[1, 2] :=: [2, 1]") is False  # LISTs are ordered
    assert it.evaluate("SIZEOF(ss([s([1, 2]), s([2, 1])]))") == 1
    assert it.evaluate("SIZEOF(ss([s([1, 2])]) + [s([2, 1])])") == 1
    assert it.evaluate("s([1, 2]) IN ss([s([2, 1])])") is True
    assert it.evaluate("ss([s([1, 2])]) - [s([2, 1])] = ss([])") is True


# --------------------------------------------------------------------------
# Entity instances: instance equality, not value equality
# --------------------------------------------------------------------------
def test_entity_sets_use_instance_identity(it: Interpreter) -> None:
    # #1 and #4 have equal values but are different instances.
    assert it.evaluate("SIZEOF(QUERY(x <* p | x.v = 1))") == 2
    assert it.evaluate("SIZEOF(p)") == 6
    assert it.evaluate("SIZEOF(p + p)") == 6
    assert it.evaluate("SIZEOF(p * q)") == 2
    assert it.evaluate("SIZEOF(p - q)") == 4
    assert it.evaluate("q <= p") is True
    assert it.evaluate("p <= q") is False


@settings(max_examples=60)
@given(*(st.lists(st.integers(1, 6), unique=True, max_size=6) for _ in range(2)))
def test_de_morgan_on_entity_instances(
    it: Interpreter, ids_a: list[int], ids_b: list[int]
) -> None:
    def ents(ids: list[int]) -> Agg:
        return _set([it.entity(i) for i in ids])

    env = {"A": ents(ids_a), "B": ents(ids_b)}
    union = _as_set(it.evaluate("A + B", variables=env))
    assert union == {("#", i) for i in {*ids_a, *ids_b}}
    for law in (
        "p - (A + B) = (p - A) * (p - B)",
        "p - (A * B) = (p - A) + (p - B)",
        "SIZEOF(A + B) = SIZEOF(A) + SIZEOF(B) - SIZEOF(A * B)",
        "(A - B) + (A * B) = A",
    ):
        assert it.evaluate(law, variables=env) is True, law


# --------------------------------------------------------------------------
# TYPEOF name sets: members compare without their schema prefix
# --------------------------------------------------------------------------
def test_typeof_name_sets_obey_the_laws(it: Interpreter) -> None:
    other = "['X.P', 'Y.UNRELATED']"
    t = "TYPEOF(SELF)"
    assert it.evaluate(f"SIZEOF({t} * {other})", self_id=5) == 1
    assert it.evaluate(f"SIZEOF({t} + {other})", self_id=5) == 3  # P, Q, UNRELATED
    assert it.evaluate(f"SIZEOF({t} - {other})", self_id=5) == 1  # Q
    for law in (
        f"{t} * {other} = {other} * {t}",
        f"({t} - {other}) + ({t} * {other}) = {t}",
        f"SIZEOF({t} + {other}) = SIZEOF({t}) + 2 - SIZEOF({t} * {other})",
        f"{t} * {other} <= {t}",
        f"'Z.Q' IN ({t} - {other})",
        f"NOT ('SET_LAWS.P' IN ({t} - {other}))",
    ):
        assert it.evaluate(law, self_id=5) is True, law
    assert isinstance(it.evaluate(f"{t} + {other}", self_id=5), NameSet)


# --------------------------------------------------------------------------
# Indeterminate operands and three-valued logic
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "expr", ["A + ?", "? + A", "A * ?", "A - ?", "SIZEOF(?)", "? - A"]
)
def test_indeterminate_operand_gives_indeterminate(it: Interpreter, expr: str) -> None:
    assert it.evaluate(expr, variables={"A": _set([1, 2])}) is None


def test_indeterminate_membership_and_subset(it: Interpreter) -> None:
    env = {"A": _set([1, 2])}
    assert it.evaluate("? IN A", variables=env) is UNKNOWN
    assert it.evaluate("A <= ?", variables=env) is UNKNOWN
    assert it.evaluate("A = ?", variables=env) is UNKNOWN


LOGICALS = {"TRUE": True, "FALSE": False, "UNKNOWN": UNKNOWN}


@pytest.mark.parametrize(("p", "q"), list(itertools.product(LOGICALS, repeat=2)))
def test_de_morgan_for_three_valued_logic(it: Interpreter, p: str, q: str) -> None:
    """Kleene logic: De Morgan, double negation and XOR on all 9 pairs."""
    pairs = [
        (f"NOT ({p} AND {q})", f"(NOT {p}) OR (NOT {q})"),
        (f"NOT ({p} OR {q})", f"(NOT {p}) AND (NOT {q})"),
        (f"NOT (NOT {p})", p),
        (f"{p} AND {q}", f"{q} AND {p}"),
        (f"{p} OR ({p} AND {q})", p),  # absorption holds in Kleene logic
        (f"{p} AND ({p} OR {q})", p),
        (f"{p} XOR {q}", f"({p} OR {q}) AND NOT ({p} AND {q})"),
    ]
    for left, right in pairs:
        assert it.evaluate(left) is it.evaluate(right), (left, right)
    # And through sets: X IN A is the logical, De Morgan maps over.
    rank = {True: 2, UNKNOWN: 1, False: 0}
    lp, lq = LOGICALS[p], LOGICALS[q]
    assert it.evaluate(f"{p} AND {q}") is min(lp, lq, key=rank.__getitem__)
    assert it.evaluate(f"{p} OR {q}") is max(lp, lq, key=rank.__getitem__)


@given(int_sets, int_sets, ints)
def test_membership_with_an_unknown_member(
    it: Interpreter, a: list[int], b: list[int], x: int
) -> None:
    """De Morgan on IN results stays consistent when one side is UNKNOWN."""
    env = {"A": _set(a), "B": _set(b), "X": x}
    in_a = it.evaluate("X IN A", variables=env)
    assert in_a is (x in a)
    for left, right in (
        ("NOT ((X IN A) AND (? IN B))", "(NOT (X IN A)) OR (NOT (? IN B))"),
        ("NOT ((X IN A) OR (? IN B))", "(NOT (X IN A)) AND (NOT (? IN B))"),
    ):
        assert it.evaluate(left, variables=env) is it.evaluate(right, variables=env)


# --------------------------------------------------------------------------
# Bigger inputs: the quadratic operators stay correct at size
# --------------------------------------------------------------------------
def test_large_sets(it: Interpreter) -> None:
    a = _set(list(range(0, 600, 2)))  # evens
    b = _set(list(range(0, 600, 3)))  # multiples of 3
    u = _set(list(range(600)))
    env = {"A": a, "B": b, "U": u}
    assert it.evaluate("SIZEOF(A * B)", variables=env) == 100  # multiples of 6
    assert it.evaluate("SIZEOF(A + B)", variables=env) == 400
    assert it.evaluate("SIZEOF(U - (A + B))", variables=env) == 200
    assert it.evaluate("U - (A + B) = (U - A) * (U - B)", variables=env) is True


# --------------------------------------------------------------------------
# Indexed aggregate operators against the pairwise algorithm they replace
# --------------------------------------------------------------------------
def _pairwise(it: Interpreter, op: str, a: object, b: object) -> object:
    """`+ - *` and SET coercion as they were: every pair compared (2.12.0)."""
    pa = a.value if isinstance(a, Typed) else a
    pb = b.value if isinstance(b, Typed) else b
    keyed = next((x for x in (pa, pb) if isinstance(x, NameSet)), None)
    if isinstance(pa, Agg):
        right = pb.items if isinstance(pb, Agg) else [b]
        items = list(pa.items)
        if op == "+":
            for x in right:
                if pa.kind == "SET" and any(it._same(x, y, keyed) for y in items):
                    continue
                items.append(x)
        elif op == "-":
            for x in right:
                for i, y in enumerate(items):
                    if it._same(x, y, keyed):
                        del items[i]
                        if pa.kind != "BAG":
                            items = [z for z in items if not it._same(x, z, keyed)]
                        break
        elif op == "*":
            assert isinstance(pb, Agg)
            pool = list(pb.items)
            kept: list[object] = []
            for x in items:
                for i, y in enumerate(pool):
                    if it._same(x, y, keyed):
                        kept.append(x)
                        del pool[i]
                        break
            items = kept
        elif pa.kind != "SET" and not isinstance(pa, NameSet):
            # "SET": coercion of a BAG or LIST (a NameSet is kept as it is)
            unique: list[object] = []
            for x in items:
                if not any(it.instance_eq(x, y) is True for y in unique):
                    unique.append(x)
            items = unique
        return items
    assert isinstance(pb, Agg) and op == "+"
    if pb.kind == "SET" and any(it._same(a, y, keyed) for y in pb.items):
        return list(pb.items)
    return [a, *pb.items]


#: `SET OF GENERIC`: coercion to it only drops duplicates.
_ANY_SET = ex.AggregationType("SET", None, None, False, False, ex.GenericType(False))


def _elements(it: Interpreter) -> list[object]:
    """Values of every kind an aggregate holds, instances in several guises."""
    e1, e4 = it.entity(1), it.entity(4)  # equal values, distinct instances
    new = NewEntity({"P": [1]}, frozenset({"P"}))
    return [
        e1,
        e4,
        it.entity(5),
        new,
        Typed("WRAP", e1),  # malformed data can wrap an instance
        1,
        1.0,
        2,
        "a",
        "S.P",
        "P",
        None,
        True,
        UNKNOWN,
        EnumValue("RED", "COLOUR"),
        Agg([1, 2], "SET"),
        Agg([2, 1], "SET"),
        Agg([e1], "LIST"),
        Agg([e4], "LIST"),
    ]


@settings(max_examples=300, deadline=None)
@given(
    st.lists(st.integers(0, 18), max_size=12),
    st.lists(st.integers(0, 18), max_size=12),
    st.sampled_from(["SET", "BAG", "LIST"]),
    st.sampled_from(["SET", "BAG", "LIST"]),
    st.sampled_from(["+", "-", "*", "element +", "SET"]),
    st.booleans(),
)
def test_indexed_operators_equal_the_pairwise_ones(
    it: Interpreter,
    left: list[int],
    right: list[int],
    left_kind: str,
    right_kind: str,
    op: str,
    names: bool,
) -> None:
    """Same elements (the same objects, in the same order) and same errors."""
    pool = _elements(it)
    cls = NameSet if names else Agg
    a: object = cls([pool[i] for i in left], left_kind)
    b: object = cls([pool[i] for i in right], right_kind)
    if op == "element +":
        a, b, op = pool[right[0] if right else 0], b, "+"
    expected: object
    try:
        expected = _pairwise(it, op, a, b)
    except EvalError as exc:
        expected = str(exc)
    got: object
    try:
        if op == "SET":
            got = _agg(it.coerce(a, _ANY_SET)).items
        else:
            got = _agg(it._agg_op(op, a, b)).items
    except EvalError as exc:
        got = str(exc)
    if isinstance(expected, list) and isinstance(got, list):
        assert [id(x) for x in got] == [id(x) for x in expected], (got, expected)
    else:
        assert got == expected


def test_indexed_membership(it: Interpreter) -> None:
    """IN: an instance found by identity is TRUE, else UNKNOWN beside `?`."""
    e1, e4 = it.entity(1), it.entity(4)
    assert it.member(e1, Agg([2, e4, Typed("WRAP", e1)], "SET")) is True
    assert it.member(e1, Agg([None, e4], "SET")) is UNKNOWN
    assert it.member(e1, Agg([e4, Typed("WRAP", None)], "SET")) is UNKNOWN
    assert it.member(e1, Agg([2, e4], "SET")) is False
    assert it.member(e1, Agg([e4, e1], "BAG")) is True


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 18), st.lists(st.integers(0, 19), max_size=10))
def test_indexed_membership_equals_the_pairwise_one(
    it: Interpreter, item: int, members: list[int]
) -> None:
    pool = [*_elements(it), Typed("WRAP", None)]
    x, agg = pool[item], Agg([pool[i] for i in members], "BAG")
    expected: object = False
    for y in agg.items:  # IN as it was: the first TRUE, else any UNKNOWN
        r = it.instance_eq(x, y)
        if r is True:
            expected = True
            break
        if r is UNKNOWN:
            expected = UNKNOWN
    if x is None:
        expected = UNKNOWN
    assert it.member(x, agg) is expected


def test_sets_of_instances_are_linear(it: Interpreter) -> None:
    """Union, difference and intersection of instance sets compare no pairs."""
    calls = 0
    original = it.instance_eq

    def counting(x: object, y: object) -> Logical:
        nonlocal calls
        calls += 1
        return original(x, y)

    entities: list[object] = [it.entity(i) for i in range(1, 7)]
    a, b = Agg(entities[:4] * 50, "BAG"), Agg(entities[2:], "SET")
    it.instance_eq = counting  # type: ignore[method-assign, assignment]
    try:
        union = _agg(it._agg_op("+", Agg(entities[:4], "SET"), b))
        diff = _agg(it._agg_op("-", a, b))
        both = _agg(it._agg_op("*", a, b))
    finally:
        del it.instance_eq
    assert calls == 0
    assert [_key(x) for x in union.items] == [("#", i) for i in range(1, 7)]
    assert len(diff.items) == 198 and len(both.items) == 2
