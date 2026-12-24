"""Supertype expressions and instance structure (ISO 10303-11 Annex B).

A supertype expression (`SUPERTYPE OF (...)` or a 2004 `SUBTYPE_CONSTRAINT`)
says which combinations of an entity's subtypes one instance may have.
Annex B gives it a formal meaning with *evaluated sets*: sets of partial
complex entity data types (a partial is a set of entity names, written
`a&b`), combined by `+` (union), `&` (distributed join), `/` (filter: the
members containing a partial) and `-` (difference). `EvaluatedSet`
implements that algebra, `evaluate` the B.2 reductions of an expression:

- `a` is `[a]`;
- `ONEOF(x, y, ...)` is `[x, y, ...]` (the union of the operands' sets);
- `x AND y` is `x & y`;
- `x ANDOR y` is `[x, y, x & y]`.

The reductions alone are not the meaning: B.3 then removes every member
that combines two `ONEOF` operands (step j) and every member that has an
`AND`'s entity without the `AND`'s other operand (step k) - both are global
constraints, wherever the `ONEOF` or `AND` occurs. `complex_entity_types`
runs the whole B.3 algorithm on a small schema (supertypes, subtypes not
named in a constraint combined by `ANDOR`, abstract supertypes,
`TOTAL_OVER`, multiple inheritance).

For AP242 (`representation_item` alone has thousands of subtypes, joined by
`ANDOR`) the evaluated set is astronomically large, so validation never
builds it. Instead, for the set `s` of named subtypes an instance actually
has, `legal(expr, s)` decides whether `s` is exactly a member of the
expression's evaluated set after steps j and k, and `extendable(expr, s)`
whether some member contains `s`. The first failing means the instance is
incomplete (an `AND` partner is missing); the second failing means no
instance can ever combine those types (a `ONEOF` conflict, possibly one an
`AND` forces) - which, applied to an entity's own supertypes, means the
entity can never be instantiated. Both only look at the members within `s`
(or within `s` plus the names of the `AND`s it touches), so their cost
depends on the instance, not on the size of the expression's set.

Annex C extends this to a schema that interfaces only part of a graph (its
*entity pool*: its own entities, those it `USE`s or `REFERENCE`s, and their
implicitly interfaced supertypes). `prune` removes the entities outside the
pool from an expression and reduces the holes left (`<>` in the annex):
`ONEOF(A, <>)` is `ONEOF(A)` is `A`, `A ANDOR <>` is `A`, and `A AND <>` is
`ONEOF(A, A)` - `A` was required to come with an entity this schema cannot
have, so it cannot be instantiated here. `interfaced_entity_types` runs the
whole Annex C algorithm. Only the members that contain an entity declared
in or `USE`d into the schema can be instantiated independently (the others
only as attribute values, like `REFERENCE`d entities).
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from . import express as ex

__all__ = [
    "EvaluatedSet",
    "complex_entity_types",
    "conflict",
    "evaluate",
    "extendable",
    "interfaced_entity_types",
    "legal",
    "names",
    "prune",
    "supertype_text",
]

type Partial = frozenset[str]
"""A partial complex entity data type: upper-cased entity names."""

type Operand = EvaluatedSet | Partial | str
"""An evaluated set, or a partial (`frozenset` or text such as `a&b`)."""

# Beyond this many names, `legal`/`extendable` answer "allowed" rather than
# enumerate (an instance never has that many subtypes of one supertype).
_LIMIT = 14


@dataclass(frozen=True, slots=True)
class EvaluatedSet:
    """An Annex B evaluated set: a set of partial complex entity data types.

    `+` is union, `&` joins every member of one with every member of the
    other (B.1: `A&[B1, B2] = [A&B1, A&B2]`), `/` keeps the members that
    contain a partial (or, given a set, any of its members), `-` is set
    difference. A partial or its text (`"a&b"`) stands for the set holding
    just it, so `EvaluatedSet.of("a", "b") / "a"` is `[a]`. Names are
    case-insensitive (kept upper-cased); `str()` writes them lower-cased in
    the annex's notation, `[a, a&b]`.

    Attributes:
        items: The members.
    """

    items: frozenset[Partial] = frozenset()

    @classmethod
    def of(cls, *members: str | Iterable[str]) -> EvaluatedSet:
        """Build a set from members written `"a&b"` or given as name lists.

        Args:
            *members: The members.

        Returns:
            The evaluated set.
        """
        return cls(frozenset(_partial(m) for m in members))

    def __add__(self, other: Operand) -> EvaluatedSet:
        return EvaluatedSet(self.items | _lift(other).items)

    def __radd__(self, other: Operand) -> EvaluatedSet:
        return self + other

    def __and__(self, other: Operand) -> EvaluatedSet:
        right = _lift(other).items
        return EvaluatedSet(frozenset(a | b for a in self.items for b in right))

    def __rand__(self, other: Operand) -> EvaluatedSet:
        return self & other

    def __truediv__(self, other: Operand) -> EvaluatedSet:
        keys = _lift(other).items
        return EvaluatedSet(
            frozenset(m for m in self.items if any(k <= m for k in keys))
        )

    def __sub__(self, other: Operand) -> EvaluatedSet:
        return EvaluatedSet(self.items - _lift(other).items)

    def __iter__(self) -> Iterator[Partial]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, member: object) -> bool:
        if isinstance(member, str):
            member = _partial(member)
        return member in self.items

    def __str__(self) -> str:
        shown = sorted("&".join(sorted(m)).lower() for m in self.items)
        return f"[{', '.join(shown)}]"


def _partial(member: str | Iterable[str]) -> Partial:
    parts = member.split("&") if isinstance(member, str) else member
    return frozenset(p.strip().upper() for p in parts)


def _lift(x: Operand) -> EvaluatedSet:
    if isinstance(x, EvaluatedSet):
        return x
    return EvaluatedSet(frozenset({_partial(x)}))


def _andor(x: EvaluatedSet, y: EvaluatedSet) -> EvaluatedSet:
    return x + y + (x & y)


def evaluate(expr: ex.SupertypeExpr) -> EvaluatedSet:
    """Reduce a supertype expression to its evaluated set (B.2).

    This is the reduction only: the global `ONEOF` and `AND` constraints of
    B.3 steps j and k are not applied (`legal` applies them).

    Args:
        expr: The expression.

    Returns:
        E.g. `[a, b&c, a&b&c]` for `a ANDOR b AND c`.
    """
    match expr:
        case ex.SupertypeRef(name=name):
            return EvaluatedSet.of(name)
        case ex.OneOf(operands=operands):
            out = EvaluatedSet()
            for op in operands:
                out += evaluate(op)
            return out
        case ex.AndExpr(left=left, right=right):
            return evaluate(left) & evaluate(right)
        case ex.AndOrExpr(left=left, right=right):
            return _andor(evaluate(left), evaluate(right))
    return EvaluatedSet()  # pragma: no cover - SupertypeExpr is a closed union


@functools.cache
def names(expr: ex.SupertypeExpr) -> frozenset[str]:
    """The upper-cased entity names a supertype expression mentions.

    Args:
        expr: The expression.

    Returns:
        The names.
    """
    return frozenset(r.name.upper() for r in ex.supertype_names(expr))


type _Constraint = ex.OneOf | ex.AndExpr


@dataclass(slots=True)
class _Table:
    """An expression's evaluated sets within a universe of names.

    Attributes:
        members: For every node (by `id`), the members of its evaluated set
            (B.2) that lie within the universe.
        constraints: The `ONEOF` and `AND` nodes, innermost first.
    """

    members: dict[int, frozenset[Partial]]
    constraints: list[_Constraint]


def _members(expr: ex.SupertypeExpr, universe: frozenset[str]) -> _Table:
    """Reduce `expr` (B.2) keeping only the members within `universe`.

    So it costs at most the subsets of `universe`, not the whole evaluated
    set.
    """
    table = _Table({}, [])

    def walk(e: ex.SupertypeExpr) -> frozenset[Partial]:
        found: frozenset[Partial]
        match e:
            case ex.SupertypeRef(name=name):
                key = name.upper()
                found = (
                    frozenset({frozenset({key})}) if key in universe else frozenset()
                )
            case ex.OneOf(operands=operands):
                found = frozenset().union(*(walk(op) for op in operands))
                table.constraints.append(e)
            case ex.AndExpr(left=left, right=right):
                lt, rt = walk(left), walk(right)
                found = frozenset(a | b for a in lt for b in rt)
                table.constraints.append(e)
            case ex.AndOrExpr(left=left, right=right):
                lt, rt = walk(left), walk(right)
                found = lt | rt | frozenset(a | b for a in lt for b in rt)
            case _:  # pragma: no cover - SupertypeExpr is a closed union
                found = frozenset()
        table.members[id(e)] = found
        return found

    walk(expr)
    return table


def _within(table: _Table, node: ex.SupertypeExpr, t: Partial) -> list[Partial]:
    return [m for m in table.members[id(node)] if m <= t]


def _oneof_hits(table: _Table, node: ex.OneOf, t: Partial) -> list[ex.SupertypeExpr]:
    """The operands of `node` having a member inside `t` (2+: step j fails)."""
    return [op for op in node.operands if _within(table, op, t)]


def _violation(table: _Table, t: Partial, *, ands: bool = True) -> _Constraint | None:
    """The first `ONEOF` (step j), else `AND` (step k), that `t` breaks."""
    for node in table.constraints:
        if isinstance(node, ex.OneOf) and len(_oneof_hits(table, node, t)) > 1:
            return node
    for node in table.constraints if ands else ():
        if isinstance(node, ex.AndExpr):
            # Step k: every entity of the AND in t needs a member of
            # [S1&S2] inside t that contains it.
            joined = _within(table, node, t)
            if any(not any(i in q for q in joined) for i in t & names(node)):
                return node
    return None


def legal(expr: ex.SupertypeExpr, s: frozenset[str]) -> bool:
    """Whether `s` is exactly one combination `expr` allows.

    That is: `s` is a member of the expression's evaluated set (B.2) that
    breaks none of its `ONEOF` and `AND` constraints (B.3 steps j and k).

    Args:
        expr: The expression.
        s: Upper-cased names of the subtypes present (a subset of `names`).

    Returns:
        True if allowed. The empty set is never a combination; whether an
        instance may have none of the named subtypes depends on `ABSTRACT`.
    """
    if not s or not s <= names(expr):
        return False
    if len(s) > _LIMIT:  # pragma: no cover - not judged: no instance is that complex
        return True
    table = _members(expr, s)
    return s in table.members[id(expr)] and _violation(table, s) is None


def extendable(expr: ex.SupertypeExpr, s: frozenset[str]) -> bool:
    """Whether some allowed combination contains `s`.

    A `ONEOF` conflict cannot be undone by adding subtypes; a missing `AND`
    partner can, unless adding it brings a `ONEOF` conflict. So False means
    no instance can ever have all of `s`.

    Args:
        expr: The expression.
        s: Upper-cased names of the subtypes present (a subset of `names`).

    Returns:
        True if `s` can be completed to an allowed combination.
    """
    return _extension(expr, s) is True


def _extension(
    expr: ex.SupertypeExpr, s: frozenset[str]
) -> bool | tuple[ex.OneOf, Partial]:
    """True if `s` extends to an allowed combination, else False or the reason.

    The reason is a `ONEOF` and the combination breaking it: `s` itself, or
    the smallest completion of `s` that the `AND`s allow.
    """
    if not s:
        return True
    if not s <= names(expr):
        return False
    if len(s) > _LIMIT:  # pragma: no cover - not judged: no instance is that complex
        return True
    table = _members(expr, s)
    clash = _violation(table, s, ands=False)
    if isinstance(clash, ex.OneOf):
        return clash, s  # ONEOF only grows worse as names are added
    # A completion needs only names that the ANDs touching it force in: any
    # allowed t containing s stays allowed restricted to that closure.
    closure = set(s)
    grown = True
    while grown:
        grown = False
        for node in table.constraints:
            touched = isinstance(node, ex.AndExpr) and names(node) & closure
            if touched and not names(node) <= closure:
                closure |= names(node)
                grown = True
    if len(closure) > _LIMIT:  # pragma: no cover - not judged, as above
        return True
    table = _members(expr, frozenset(closure))
    reason: bool | tuple[ex.OneOf, Partial] = False
    for t in sorted(table.members[id(expr)], key=lambda m: (len(m), sorted(m))):
        if s <= t:
            broken = _violation(table, t)
            if broken is None:
                return True
            if reason is False and isinstance(broken, ex.OneOf):
                reason = broken, t
    return reason


def conflict(expr: ex.SupertypeExpr, s: frozenset[str]) -> str | None:
    """Describe the `ONEOF` that makes `s` impossible, or None if it is not.

    Args:
        expr: The expression.
        s: Upper-cased names of the subtypes present.

    Returns:
        E.g. `ONEOF(curve, point, ...)` - the alternatives involved (`...`
        when the ONEOF has others), or None when `extendable(expr, s)`. When
        no `ONEOF` is to blame, the whole expression.
    """
    found = _extension(expr, s)
    if found is True:
        return None
    if found is False:
        return supertype_text(expr)
    node, t = found
    hits = _oneof_hits(_members(expr, t), node, t)
    shown = [supertype_text(op) for op in hits]
    more = ", ..." if len(shown) < len(node.operands) else ""
    return f"ONEOF({', '.join(shown)}{more})"


def complex_entity_types(
    schema: ex.SchemaDecl, steps: dict[str, EvaluatedSet] | None = None
) -> EvaluatedSet:
    """The instantiable complex entity data types of a schema (Annex B.3).

    Runs the annex's algorithm (steps a to l) on the schema's entities and
    subtype constraints. The result enumerates every combination, so this
    is for small schemas (examples, tests): AP242's is astronomically large.
    Entities outside any subtype/supertype graph appear as themselves
    (unless `ABSTRACT`). Supertypes and subtypes outside `schema` are
    ignored.

    Args:
        schema: A parsed schema.
        steps: If given, filled with the intermediate sets, keyed like the
            annex: `e.P` and `f.P` (supertype `P`'s set after steps e and
            f), `g`, `h`, `i.M` (after multiply inheriting `M`), `j`, `k`.

    Returns:
        The evaluated set R of step l.
    """
    ents = schema.entities
    supers = {
        n: tuple(dict.fromkeys(s.upper() for s in e.subtype_of if s.upper() in ents))
        for n, e in ents.items()
    }
    subs: dict[str, list[str]] = {n: [] for n in ents}
    for n, ss in supers.items():
        for s in ss:
            subs[s].append(n)
    # (b) supertype constraints as subtype constraints
    exprs: dict[str, list[ex.SupertypeExpr]] = {n: [] for n in ents}
    abstract = {n: e.abstract for n, e in ents.items()}
    total: dict[str, list[tuple[str, ...]]] = {n: [] for n in ents}
    for n, e in ents.items():
        if e.supertype_of is not None:
            exprs[n].append(e.supertype_of)
    for sc in schema.subtype_constraints.values():
        f = sc.entity.upper()
        if f not in ents:
            continue
        if sc.expr is not None:
            exprs[f].append(sc.expr)
        abstract[f] = abstract[f] or sc.abstract
        if sc.total_over:
            total[f].append(tuple(t.upper() for t in sc.total_over))
    constraints = [x for n in ents for x in exprs[n]]
    # (c), (d), (e): one evaluated set per supertype
    found: dict[str, EvaluatedSet] = {}
    for i in ents:
        named = frozenset().union(*(names(x) for x in exprs[i]))
        sets = [evaluate(x) for x in exprs[i]]
        sets += [EvaluatedSet.of(j) for j in subs[i] if j not in named]
        if not sets:
            if abstract[i]:  # an abstract supertype without subtypes: never
                found[i] = EvaluatedSet()
            continue
        combined = sets[0]
        for more in sets[1:]:
            combined = _andor(combined, more)
        e_i = EvaluatedSet.of(i) & combined
        found[i] = e_i if abstract[i] else e_i + i
        _note(steps, f"e.{i}", found[i])
    # (f), (g): expand the roots' sets down to the leaves, then combine
    r = EvaluatedSet()
    for root in ents:
        if supers[root]:
            continue
        if root in found:
            expanded = _expand(found, found[root], root)
            _note(steps, f"f.{root}", expanded)
            r += expanded
        elif not subs[root] and not abstract[root]:
            r += root  # not in any subtype/supertype graph
    _note(steps, "g", r)
    # (h) TOTAL_OVER: a member with s but none of the listed subtypes
    for s, lists in total.items():
        for listed in lists:
            cover = EvaluatedSet()
            for t in listed:
                cover = (
                    _andor(cover, EvaluatedSet.of(t)) if cover else EvaluatedSet.of(t)
                )
            bare = EvaluatedSet(
                frozenset(m for m in r / s if not any(t in m for t in listed))
            )
            r = (r - bare) + (bare & cover)
    _note(steps, "h", r)
    # (i) multiple inheritance: a member must have all supertypes of m
    for m in ents:
        if len(supers[m]) < 2:
            continue
        parts = [r / m / s for s in supers[m]]
        permitted = parts[0]
        excluded = EvaluatedSet()
        for part in parts[1:]:
            permitted &= part
        for part in parts:
            excluded += part
        r = (r - excluded) + permitted
        _note(steps, f"i.{m}", r)
    nodes = [n for x in constraints for n in _members(x, frozenset()).constraints]
    # (j) ONEOF: no member combines two operands
    for node in nodes:
        if isinstance(node, ex.OneOf):
            disallowed = EvaluatedSet()
            ops = [evaluate(op) for op in node.operands]
            for a, b in itertools.combinations(ops, 2):
                disallowed += a & b
            r -= r / disallowed
    _note(steps, "j", r)
    # (k) AND: a member with an AND's entity has the AND's other operand
    for node in nodes:
        if isinstance(node, ex.AndExpr):
            required = evaluate(node)
            disallowed = EvaluatedSet()
            for i in sorted(names(node)):
                disallowed += (r / i) - (r / (required / i))
            r -= disallowed
    _note(steps, "k", r)
    return r


def _note(steps: dict[str, EvaluatedSet] | None, key: str, value: EvaluatedSet) -> None:
    if steps is not None:
        steps[key] = value


def _expand(
    found: dict[str, EvaluatedSet], start: EvaluatedSet, root: str
) -> EvaluatedSet:
    """Step f: replace each supertype in the members by its own set."""
    out: set[Partial] = set()
    work = [(m, frozenset({root})) for m in start]
    while work:
        m, done = work.pop()
        name = next((n for n in sorted(m) if n in found and n not in done), None)
        if name is None:
            out.add(m)
            continue
        for e in found[name]:
            work.append((m - {name} | e, done | {name}))
    return EvaluatedSet(frozenset(out))


# -- Annex C: pruned graphs --------------------------------------------------
def prune(
    expr: ex.SupertypeExpr | None, keep: Callable[[str], bool]
) -> ex.SupertypeExpr | None:
    """Remove the entities outside the pool and reduce the holes (Annex C).

    A removed entity leaves a hole (`<>`), reduced as the annex says:
    `ONEOF(A, <>, ...)` to `ONEOF(A, ...)`, `ONEOF(<>)` to `<>`, `ONEOF(A)`
    to `A`, `A ANDOR <>` to `A`, and `A AND <>` to `ONEOF(A, A)`: `A` had to
    come with an entity that is not in the pool, so it cannot be
    instantiated at all. `<> AND <>` (unspecified) is `<>`, there being no
    entity left to constrain. `TOTAL_OVER` lists are pruned alike (drop the
    holes; an empty list is no constraint).

    Args:
        expr: A supertype expression, or None.
        keep: Whether an entity name is in the pool.

    Returns:
        The reduced expression, or None for `<>` (nothing left).
    """
    match expr:
        case None:
            return None
        case ex.SupertypeRef(name=name):
            return expr if keep(name) else None
        case ex.OneOf(operands=operands):
            pruned = [prune(op, keep) for op in operands]
            kept = [x for x in pruned if x is not None]
            if len(kept) > 1:
                same = all(x is op for x, op in zip(pruned, operands, strict=True))
                return expr if same else ex.OneOf(tuple(kept))
            return kept[0] if kept else None
        case ex.AndExpr(left=left, right=right):
            lhs, rhs = prune(left, keep), prune(right, keep)
            if lhs is None or rhs is None:
                alone = lhs or rhs
                return None if alone is None else ex.OneOf((alone, alone))
            return expr if lhs is left and rhs is right else ex.AndExpr(lhs, rhs)
        case ex.AndOrExpr(left=left, right=right):
            lhs, rhs = prune(left, keep), prune(right, keep)
            if lhs is None or rhs is None:
                return lhs or rhs
            return expr if lhs is left and rhs is right else ex.AndOrExpr(lhs, rhs)
    return None  # pragma: no cover - SupertypeExpr is a closed union


def interfaced_entity_types(
    file: ex.ExpressFile,
    schema: str | None = None,
    steps: dict[str, EvaluatedSet] | None = None,
) -> EvaluatedSet:
    """The complex entity data types of an interfacing schema (Annex C).

    Step a's entity pool is the long form's entities (the schema's own,
    `USE`d, `REFERENCE`d and implicitly interfaced ones, Part 11 11.4, under
    their declared names); step b prunes the supertype expressions and
    `TOTAL_OVER` lists to it (`prune`); step c is Annex B's algorithm.
    Which members can be instantiated independently depends on the names
    the schema declares or `USE`s (`step21.Schema.independent`).

    Args:
        file: The parsed schemas.
        schema: The current schema; by default the one no other schema
            interfaces.
        steps: As for `complex_entity_types`.

    Returns:
        The evaluated set; like `complex_entity_types`, small schemas only.

    Raises:
        ValueError: `schema` is not in `file`, or no schema is the root.
    """
    from .express_longform import long_form  # here: import cycle

    return complex_entity_types(long_form(file, schema), steps)


def supertype_text(expr: ex.SupertypeExpr) -> str:
    """Render a supertype expression as EXPRESS source.

    Args:
        expr: The expression.

    Returns:
        E.g. `ONEOF(a, b) AND c`.
    """
    match expr:
        case ex.SupertypeRef(name=name):
            return name
        case ex.OneOf(operands=operands):
            return f"ONEOF({', '.join(supertype_text(op) for op in operands)})"
        case ex.AndExpr(left=left, right=right):
            return f"{_operand(left)} AND {_operand(right)}"
        case ex.AndOrExpr(left=left, right=right):
            return f"{_operand(left)} ANDOR {_operand(right)}"
    return "?"  # pragma: no cover - SupertypeExpr is a closed union


def _operand(expr: ex.SupertypeExpr) -> str:
    text = supertype_text(expr)
    return f"({text})" if isinstance(expr, ex.AndExpr | ex.AndOrExpr) else text
