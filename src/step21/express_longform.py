"""Short form to long form: one EXPRESS schema from an interfaced set.

A *short form* schema `USE`s and `REFERENCE`s items from other schemas (the
modular APs are hundreds of them); its *long form* is the one schema that
declares everything those interfaces make available, which tools reading a
single schema need. `long_form` builds it from a parsed file:

- **Contents** (ISO 10303-11 11.4, Annex G): the root schema's declarations
  and the items interfaced into it, explicitly or through other schemas'
  interfaces, plus what they depend on (implicit interfacing): supertypes,
  attribute and parameter types, select and enumeration items, called
  functions, named constants, the entities of `INVERSE` and group
  qualifiers. Subtypes are not dependencies of their supertypes, so
  supertype expressions lose the subtypes that are not included, reduced as
  Annex C says (`step21.annex_b.prune`: `A AND <missing>` becomes
  `ONEOF(A, A)`, as `A` cannot be instantiated without it). Global
  rules come in when interfaced or when every entity they are `FOR` is
  included; subtype constraints when their entity is.
  `everything=True` keeps every declaration of every schema instead.
- **Names**: an item interfaced `AS` an alias is declared under its own name,
  and references to the alias are renamed back (so are the
  `'schema.alias'` strings), as in ISO's published long forms. Declarations
  with the same name in two schemas: the root's side of the interface graph
  wins (`step21.Schema.from_express`'s order).
- **Strings** `'other_schema.item'` (`TYPEOF`/`USEDIN` names) name the long
  form schema instead.
- **Closing**: an extensible select and the types `BASED_ON` it become plain
  types listing their whole family's items; an enumeration family becomes
  one enumeration (its base) that the other members alias, each with
  `SELF <> base.item` rules for the items outside its own domain (a family
  with no items at all stays extensible); `SUBTYPE_CONSTRAINT`s fold into their
  entity (`ABSTRACT`, the expression `ANDOR`ed onto `SUPERTYPE OF`), except
  one with `TOTAL_OVER` (once pruned), which has no 1994 form, and one for an `ABSTRACT`
  entity (9.2.4), which `ABSTRACT SUPERTYPE OF` would turn into an abstract
  supertype (losing its generalized attributes): both are kept.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from typing import cast

from . import express as ex
from .annex_b import prune
from .schema import _roots, _schema_order

__all__ = ["long_form"]

type _Decl = (
    ex.EntityDecl
    | ex.TypeDecl
    | ex.FunctionDecl
    | ex.ProcedureDecl
    | ex.ConstantDecl
    | ex.RuleDecl
    | ex.SubtypeConstraintDecl
)
_DECLS = (
    ex.EntityDecl,
    ex.TypeDecl,
    ex.FunctionDecl,
    ex.ProcedureDecl,
    ex.ConstantDecl,
    ex.RuleDecl,
    ex.SubtypeConstraintDecl,
)
_TABLES = (
    "entities",
    "types",
    "functions",
    "procedures",
    "constants",
    "rules",
    "subtype_constraints",
)


# --------------------------------------------------------------------------
# Generic tree rewriting
# --------------------------------------------------------------------------
def _map[T](node: T, fn: Callable[[object], object]) -> T:
    """Apply `fn` bottom-up to every node of a syntax (sub)tree.

    `fn` returns a node of the type it was given, so the result is a `T`.
    """

    def walk(value: object) -> object:
        if isinstance(value, tuple):
            return fn(tuple(walk(v) for v in value))
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            changes = {
                f.name: walk(getattr(value, f.name))
                for f in dataclasses.fields(value)
                if not f.name.startswith("_")
            }
            return fn(dataclasses.replace(value, **changes))
        return value

    return cast("T", walk(node))


def _renamer(
    names: Mapping[str, str], schemas: Iterable[str], target: str
) -> Callable[[object], object]:
    """Rename declaration references and `'schema.item'` strings."""
    prefixes = {s.upper() for s in schemas}

    def name(n: str) -> str:
        return names.get(n.upper(), n)

    def string(s: str) -> str:
        head, dot, rest = s.partition(".")
        if not dot or head.upper() not in prefixes:
            return s
        item, dot2, tail = rest.partition(".")
        prefix = target.upper() if head.isupper() else target
        renamed = name(item).upper() if item.isupper() else name(item)
        return f"{prefix}.{renamed}{dot2}{tail}"

    def fn(node: object) -> object:
        match node:
            case ex.Name() | ex.Call() | ex.NamedType() | ex.SupertypeRef():
                return dataclasses.replace(node, name=name(node.name))
            case ex.Literal_(kind="str", value=str(v)):
                return dataclasses.replace(node, value=string(v))
            case ex.GroupQualifier():
                return dataclasses.replace(node, entity=name(node.entity))
            case ex.AttrRef(entity=str(e)):
                return dataclasses.replace(node, entity=name(e))
            case ex.SelectType() | ex.EnumerationType():
                return dataclasses.replace(
                    node,
                    items=tuple(name(i) for i in node.items),
                    based_on=None if node.based_on is None else name(node.based_on),
                )
            case ex.EntityDecl():
                return dataclasses.replace(
                    node, subtype_of=tuple(name(n) for n in node.subtype_of)
                )
            case ex.InverseAttr():
                owner = node.attribute_entity
                return dataclasses.replace(
                    node,
                    entity=name(node.entity),
                    attribute_entity=None if owner is None else name(owner),
                )
            case ex.RuleDecl():
                return dataclasses.replace(
                    node, entities=tuple(name(n) for n in node.entities)
                )
            case ex.SubtypeConstraintDecl():
                return dataclasses.replace(
                    node,
                    entity=name(node.entity),
                    total_over=tuple(name(n) for n in node.total_over),
                )
            case _:
                return node

    return fn


# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------
def _references(decl: object, enum_owner: Mapping[str, str]) -> set[str]:
    """Upper-cased names a declaration needs (not its subtypes)."""
    found: set[str] = set()

    def fn(node: object) -> object:
        match node:
            case ex.Name() | ex.Call() | ex.NamedType() | ex.ProcedureCall():
                # 11.4.4-11.4.6: procedures used are implicitly interfaced too
                key = node.name.upper()
                found.add(key)
                if key in enum_owner:  # a bare enumeration item
                    found.add(enum_owner[key])
            case ex.GroupQualifier():
                found.add(node.entity.upper())
            case ex.AttrRef(entity=str(e)):
                found.add(e.upper())
            case ex.SelectType() | ex.EnumerationType():
                if isinstance(node, ex.SelectType):
                    found.update(i.upper() for i in node.items)
                if node.based_on is not None:
                    found.add(node.based_on.upper())
            case ex.EntityDecl():
                found.update(n.upper() for n in node.subtype_of)
            case ex.InverseAttr():
                found.add(node.entity.upper())
                if node.attribute_entity is not None:
                    found.add(node.attribute_entity.upper())
            case ex.RuleDecl():
                found.update(n.upper() for n in node.entities)
        return node

    target = (
        dataclasses.replace(decl, supertype_of=None)
        if isinstance(decl, ex.EntityDecl)
        else decl
    )
    _map(target, fn)
    return found


# --------------------------------------------------------------------------
# Closing extensible types
# --------------------------------------------------------------------------
def _close_types(types: dict[str, ex.TypeDecl]) -> None:
    """Give every BASED_ON family of selects/enumerations its whole domain."""
    parent: dict[str, str] = {}
    for key, t in types.items():
        u = t.underlying
        if isinstance(u, ex.SelectType | ex.EnumerationType) and u.based_on:
            parent[key] = u.based_on.upper()

    def root(key: str) -> str:
        seen = {key}
        while key in parent and parent[key] not in seen and parent[key] in types:
            key = parent[key]
            seen.add(key)
        return key

    families: dict[str, list[str]] = {}
    for key, t in types.items():
        u = t.underlying
        if isinstance(u, ex.SelectType | ex.EnumerationType) and (
            u.extensible or u.based_on
        ):
            families.setdefault(root(key), []).append(key)
    for base, members in families.items():
        members.sort(key=lambda m: m != base)  # the base's own items first
        items: dict[str, str] = {}
        for key in members:
            u = types[key].underlying
            if isinstance(u, ex.SelectType | ex.EnumerationType):
                for item in u.items:
                    items.setdefault(item.upper(), item)
        for key in members:  # a member does not list a family member
            items.pop(key, None)
        if not items:
            continue  # nothing to close over: stays open
        if isinstance(types[base].underlying, ex.EnumerationType):
            _close_enumerations(types, base, members, parent, items)
            continue
        for key in members:  # one domain for the family (Part 11 8.4.2)
            u = types[key].underlying
            if isinstance(u, ex.SelectType):
                closed = dataclasses.replace(
                    u,
                    items=tuple(items.values()),
                    extensible=False,
                    based_on=None,
                    generic_entity=False,
                )
                types[key] = dataclasses.replace(types[key], underlying=closed)


def _close_enumerations(
    types: dict[str, ex.TypeDecl],
    base: str,
    members: list[str],
    parent: Mapping[str, str],
    items: Mapping[str, str],
) -> None:
    """One enumeration for the family; the other members alias it.

    The same item name in two enumerations that are not of one family is
    two values (8.4.1 h, i), so the family stays one type: the base lists
    every item, and each other member becomes `TYPE m = base;` with a rule
    `SELF <> base.item` for every item outside its own domain (its items,
    its bases' and, if extensible, its extensions'), as in ISO's long forms.
    """
    family = set(members)

    def up(key: str) -> list[str]:
        chain = [key]
        while chain[-1] in parent and parent[chain[-1]] in family:
            if parent[chain[-1]] in chain:
                break
            chain.append(parent[chain[-1]])
        return chain

    own: dict[str, set[str]] = {}
    for key in members:
        u = types[key].underlying
        if isinstance(u, ex.EnumerationType):
            own[key] = {i.upper() for i in u.items}
    domain: dict[str, set[str]] = {key: set() for key in members}
    for key in members:
        chain = up(key)
        for anc in chain:  # an item is in its type's domain, its bases' ...
            domain[key] |= own.get(anc, set())
        for anc in chain[1:]:  # ... and in that of every extensible base
            if getattr(types[anc].underlying, "extensible", False):
                domain[anc] |= own.get(key, set())
    base_decl = types[base]
    u = cast("ex.EnumerationType", base_decl.underlying)
    types[base] = dataclasses.replace(
        base_decl,
        underlying=dataclasses.replace(
            u, items=tuple(items.values()), extensible=False, based_on=None
        ),
    )
    for key in members:
        if key == base:
            continue
        decl = types[key]
        excluded = [shown for item, shown in items.items() if item not in domain[key]]
        rules = tuple(
            ex.DomainRule(
                f"wr{n}",
                ex.BinaryOp(
                    "<>",
                    ex.Name("SELF"),
                    ex.AttributeQualifier(ex.Name(base_decl.name), item),
                ),
                f"SELF <> {base_decl.name}.{item}",
            )
            for n, item in enumerate(excluded, 1)
        )
        types[key] = dataclasses.replace(
            decl,
            underlying=ex.NamedType(base_decl.name, base_decl.name),
            where=rules,
        )


# --------------------------------------------------------------------------
# The long form
# --------------------------------------------------------------------------
def long_form(
    file: ex.ExpressFile,
    schema: str | None = None,
    *,
    name: str | None = None,
    everything: bool = False,
) -> ex.SchemaDecl:
    """The long form of a short-form schema and the schemas it interfaces.

    Args:
        file: The parsed source holding the root schema and every schema
            its interfaces reach (e.g. an SMRL `*_concatenated.exp`).
        schema: The root schema; by default the one schema no other
            schema interfaces.
        name: The long form's name (default: the root's name + `_lf`).
        everything: Keep every declaration of the reachable schemas instead
            of the root's interfaced items and their dependencies.

    Returns:
        One schema without interfaces; print it with
        `step21.express_writer.write_express`.

    Raises:
        ValueError: `schema` is not in `file`, or no schema is the root.
    """
    roots = _roots(file, schema)
    if len(roots) != 1:
        which = repr(schema) if schema is not None else "a single root schema"
        raise ValueError(f"cannot choose the root: {which} not found")
    root = roots[0]
    lf_name = name or f"{root.name}_lf"
    order = _schema_order(file, root.name)
    visible = ex._visible(file)

    # Every declaration under its own name; first (root-most) wins.
    merged = ex.SchemaDecl(lf_name, root.version, pos=root.pos)
    for s in order:
        aliases = {
            alias: decl.name
            for table in visible[id(s)].tables()
            for alias, decl in table.items()
            if isinstance(decl, _DECLS) and alias != decl.name.upper()
        }
        rename = _renamer(aliases, (x.name for x in order), lf_name)
        for t in _TABLES:
            target = getattr(merged, t)
            for key, decl in getattr(s, t).items():
                if key not in target:
                    target[key] = _map(decl, rename)
    tables: tuple[Mapping[str, _Decl], ...] = tuple(getattr(merged, t) for t in _TABLES)

    # Close the extensible families first: the extensions themselves are not
    # referenced (so not kept), but their items are the base's domain.
    _close_types(merged.types)

    def find(key: str) -> _Decl | None:
        return next((tab[key] for tab in tables if key in tab), None)

    if everything:
        keep = {k for tab in tables for k in tab}
    else:
        enum_owner = {
            item.upper(): key
            for key, t in merged.types.items()
            if isinstance(t.underlying, ex.EnumerationType)
            for item in t.underlying.items
        }
        own = visible[id(root)]
        seeds = [
            decl.name.upper()
            for table in own.tables()
            for decl in table.values()
            if isinstance(decl, _DECLS)
            and not isinstance(decl, ex.SubtypeConstraintDecl)
        ]
        keep = set()
        while seeds:
            while seeds:
                key = seeds.pop()
                decl = find(key)
                if key in keep or decl is None:
                    continue
                keep.add(key)
                seeds.extend(_references(decl, enum_owner) - keep)
            seeds = [  # rules FOR included entities only
                key
                for key, r in merged.rules.items()
                if key not in keep and all(e.upper() in keep for e in r.entities)
            ]
        keep |= {
            key
            for key, c in merged.subtype_constraints.items()
            if c.entity.upper() in keep
        }

    def pick[T](table: dict[str, T]) -> dict[str, T]:
        return {k: v for k, v in table.items() if k in keep}

    entities = pick(merged.entities)
    included = set(entities)

    def kept(n: str) -> bool:
        return n.upper() in included

    for key, e in entities.items():
        entities[key] = dataclasses.replace(e, supertype_of=prune(e.supertype_of, kept))
    constraints: dict[str, ex.SubtypeConstraintDecl] = {}
    for key, c in pick(merged.subtype_constraints).items():
        if c.entity.upper() not in entities:
            continue
        expr = prune(c.expr, kept)
        total = tuple(t for t in c.total_over if kept(t))  # Annex C
        e = entities[c.entity.upper()]
        if total or e.abstract_entity:
            # TOTAL_OVER has no SUPERTYPE OF form; nor can an ABSTRACT entity
            # (9.2.4) take one: ABSTRACT SUPERTYPE OF would make it an
            # abstract supertype, whose generalized attributes are illegal
            # (8.6.1) - and Annex K deprecates that syntax anyway.
            constraints[key] = dataclasses.replace(c, expr=expr, total_over=total)
            continue
        combined = e.supertype_of
        if expr is not None:
            combined = expr if combined is None else ex.AndOrExpr(combined, expr)
        entities[c.entity.upper()] = dataclasses.replace(
            e, abstract=e.abstract or c.abstract, supertype_of=combined
        )
    return ex.SchemaDecl(
        lf_name,
        root.version,
        [],
        pick(merged.constants),
        entities,
        pick(merged.types),
        pick(merged.functions),
        pick(merged.procedures),
        pick(merged.rules),
        constraints,
        root.pos,
    )
