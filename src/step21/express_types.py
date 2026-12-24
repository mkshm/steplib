"""Static types of EXPRESS expressions (ISO 10303-11 type inference).

The types are the parser's own `TypeNode`s: `SimpleType("INTEGER")`,
`NamedType("point")` for an entity or defined type, `AggregationType` for
aggregates, `GenericType` for generic values. `None` means "not known
statically" — every check built on this module treats `None` as "could be
anything" and never reports it.

For checking, a type is reduced to the set of value *kinds* it can hold
(`kinds`): `NUMBER`, `STRING`, `BINARY`, `LOGICAL`, `ENUM`, `ENTITY`,
`AGGREGATE`. A SELECT holds the kinds of all its items. Two types are
incompatible only when no pair of possible kinds fits (`compatible`).

`Declarations` is the view of one schema's visible declarations the
inference runs against; `Inference.infer` types an expression, given a
callback resolving variable names. `express_check.check_types` uses it to
type-check a schema, and the interpreter uses it to resolve `x.attr` by the
static type of `x` when a complex instance has several attributes `attr`.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, cast

from . import annex_b
from . import express as ex

__all__ = [
    "BUILTIN_CONDITIONS",
    "NOVALUE",
    "UNBOUND",
    "AttrInfo",
    "Declarations",
    "Folder",
    "Inference",
    "Kind",
    "Lookup",
    "NoValue",
    "Report",
    "Unbound",
    "no_variables",
]

type Kind = Literal[
    "NUMBER", "STRING", "BINARY", "LOGICAL", "ENUM", "ENTITY", "AGGREGATE"
]  # fmt: skip


class Unbound:
    """Sentinel: the name is not a variable in this scope."""

    _instance: Unbound | None = None

    def __new__(cls) -> Unbound:
        """Return the single instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNBOUND"


UNBOUND: Final = Unbound()

#: Resolves a variable name (upper-cased) to its type, `None` (a variable of
#: unknown type) or `UNBOUND` (not a variable: try constants, items, ...).
type Lookup = Callable[[str], ex.TypeNode | Unbound | None]

#: Receives `(code, source offset, message)` for each problem found.
type Report = Callable[[str, int, str], None]


def _simple(name: str) -> ex.SimpleType:
    return ex.SimpleType(name, text=name)


INTEGER: Final = _simple("INTEGER")
REAL: Final = _simple("REAL")
NUMBER: Final = _simple("NUMBER")
STRING: Final = _simple("STRING")
BINARY: Final = _simple("BINARY")
LOGICAL: Final = _simple("LOGICAL")
BOOLEAN: Final = _simple("BOOLEAN")
ANY: Final = ex.GenericType(entity=False, text="GENERIC")
ANY_ENTITY: Final = ex.GenericType(entity=True, text="GENERIC_ENTITY")


def aggregate_of(
    element: ex.TypeNode, kind: Literal["ARRAY", "LIST", "SET", "BAG", "AGGREGATE"]
) -> ex.AggregationType:
    """`kind OF element` without bounds.

    Args:
        element: The element type.
        kind: The aggregation kind.

    Returns:
        The aggregate type.
    """
    return ex.AggregationType(kind, None, None, False, False, element)


_SIMPLE_KIND: Final[dict[str, Kind]] = {
    "INTEGER": "NUMBER",
    "REAL": "NUMBER",
    "NUMBER": "NUMBER",
    "STRING": "STRING",
    "BINARY": "BINARY",
    "BOOLEAN": "LOGICAL",
    "LOGICAL": "LOGICAL",
}

_N: Final = frozenset[Kind]({"NUMBER"})
_S: Final = frozenset[Kind]({"STRING"})
_B: Final = frozenset[Kind]({"BINARY"})
_A: Final = frozenset[Kind]({"AGGREGATE"})
_E: Final = frozenset[Kind]({"ENTITY"})

#: Built-in functions (clause 15): parameter kinds (None = any) and result.
BUILTIN_SIGNATURES: Final[
    dict[str, tuple[tuple[frozenset[Kind] | None, ...], ex.TypeNode | None]]
] = {
    "ABS": ((_N,), NUMBER),
    "ACOS": ((_N,), REAL),
    "ASIN": ((_N,), REAL),
    "ATAN": ((_N, _N), REAL),
    "BLENGTH": ((_B,), INTEGER),
    "COS": ((_N,), REAL),
    "EXISTS": ((None,), BOOLEAN),
    "EXP": ((_N,), REAL),
    "FORMAT": ((_N, _S), STRING),
    "HIBOUND": ((_A,), INTEGER),
    "HIINDEX": ((_A,), INTEGER),
    "LENGTH": ((_S,), INTEGER),
    "LOBOUND": ((_A,), INTEGER),
    "LOINDEX": ((_A,), INTEGER),
    "LOG": ((_N,), REAL),
    "LOG2": ((_N,), REAL),
    "LOG10": ((_N,), REAL),
    "NVL": ((None, None), None),
    "ODD": ((_N,), LOGICAL),
    "ROLESOF": ((_E,), aggregate_of(STRING, "SET")),
    "SIN": ((_N,), REAL),
    "SIZEOF": ((_A,), INTEGER),
    "SQRT": ((_N,), REAL),
    "TAN": ((_N,), REAL),
    "TYPEOF": ((None,), aggregate_of(STRING, "SET")),
    "USEDIN": ((_E, _S), aggregate_of(ANY_ENTITY, "BAG")),
    "VALUE": ((_S,), NUMBER),
    "VALUE_IN": ((_A, None), LOGICAL),
    "VALUE_UNIQUE": ((_A,), LOGICAL),
}

#: Clause 15 "Conditions" on numeric arguments: clause, test, wording.
BUILTIN_CONDITIONS: Final[dict[str, tuple[str, Callable[..., bool], str]]] = {
    "ACOS": ("15.2", lambda v: -1.0 <= v <= 1.0, "the cosine shall be in [-1.0, 1.0]"),
    "ASIN": ("15.3", lambda v: -1.0 <= v <= 1.0, "the sine shall be in [-1.0, 1.0]"),
    "ATAN": ("15.4", lambda a, b: a != 0 or b != 0, "V1 and V2 shall not both be zero"),
    "LOG": ("15.14", lambda v: v > 0, "the argument shall be greater than 0.0"),
    "LOG2": ("15.15", lambda v: v > 0, "the argument shall be greater than 0.0"),
    "LOG10": ("15.16", lambda v: v > 0, "the argument shall be greater than 0.0"),
    "SQRT": ("15.23", lambda v: v >= 0, "the argument shall not be negative"),
}


#: Aggregate kinds one may stand for the other (SET specializes BAG, 9.2.7).
_BAG_SET: Final = frozenset({"BAG", "SET"})

#: Built-in procedures: parameter kinds; the first one is a `VAR` parameter.
BUILTIN_PROCEDURE_SIGNATURES: Final[dict[str, tuple[frozenset[Kind] | None, ...]]] = {
    "INSERT": (_A, None, _N),
    "REMOVE": (_A, _N),
}


@dataclass(frozen=True, slots=True)
class AttrInfo:
    """An attribute as seen from an entity.

    Attributes:
        declaring: The upper-cased entity that declares it.
        name: The upper-cased name it is visible by.
        type: Its type (a redeclared one when a subtype narrows it).
    """

    declaring: str
    name: str
    type: ex.TypeNode | None


def _upper[T](table: Mapping[str, T] | Iterable[tuple[str, T]]) -> dict[str, T]:
    items = table.items() if isinstance(table, Mapping) else table
    out: dict[str, T] = {}
    for k, v in items:
        out.setdefault(k.upper(), v)
    return out


def _merged[T](tables: Iterable[Mapping[str, T]]) -> dict[str, T]:
    out: dict[str, T] = {}
    for table in tables:
        for k, v in table.items():
            out.setdefault(k.upper(), v)
    return out


def type_text(node: ex.TypeNode | None) -> str:
    """A readable rendering of a type (`?` when unknown).

    Args:
        node: The type.

    Returns:
        E.g. `SET OF shape_aspect_relationship`.
    """
    match node:
        case None:
            return "?"
        case ex.AggregationType(kind=kind, element=element, text=text):
            return text or f"{kind} OF {type_text(element)}"
        case ex.NamedType(name=name):
            return name
        case ex.SimpleType(name=name, text=text):
            return text or name
        case ex.GenericType(entity=entity):
            return "GENERIC_ENTITY" if entity else "GENERIC"
    return getattr(node, "text", "") or type(node).__name__


def _inverse_type(inv: ex.InverseAttr) -> ex.TypeNode:
    target = ex.NamedType(inv.entity, inv.entity)
    if inv.aggregate is None:
        return target
    return ex.AggregationType(inv.aggregate, inv.low, inv.high, False, False, target)


class Declarations:
    """The declarations visible in one schema, with type queries over them.

    Args:
        entities: Entity declarations by name.
        types: Type declarations by name.
        functions: Function declarations by name.
        procedures: Procedure declarations by name.
        constants: Constant declarations by name.
        constraints: `SUBTYPE_CONSTRAINT` declarations by name.
    """

    def __init__(
        self,
        entities: Mapping[str, ex.EntityDecl],
        types: Mapping[str, ex.TypeDecl],
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        procedures: Mapping[str, ex.ProcedureDecl] | None = None,
        constants: Mapping[str, ex.ConstantDecl] | None = None,
        constraints: Mapping[str, ex.SubtypeConstraintDecl] | None = None,
    ) -> None:
        """Index the declarations (names are upper-cased)."""
        self.entities = _upper(entities)
        self.types = _upper(types)
        self.functions = _upper(functions or {})
        self.procedures = _upper(procedures or {})
        self.constants = _upper(constants or {})
        self._expr_cache: dict[str, list[ex.SupertypeExpr]] = {}
        self._related: dict[tuple[str, str], bool] = {}
        self._components: dict[str, str] | None = None
        self._constraints: dict[str, list[ex.SubtypeConstraintDecl]] = {}
        for sc in (constraints or {}).values():
            self._constraints.setdefault(sc.entity.upper(), []).append(sc)
        self._subtypes: dict[str, set[str]] = {}
        for name, e in self.entities.items():
            for s in e.subtype_of:
                self._subtypes.setdefault(s.upper(), set()).add(name)
        owners: dict[str, str | None] = {}
        declaring: dict[str, set[str]] = {}
        for name, t in self.types.items():
            if isinstance(t.underlying, ex.EnumerationType):
                for item in t.underlying.items:
                    key = item.upper()
                    owners[key] = None if key in owners else name
                    declaring.setdefault(key, set()).add(name)
        #: Enumeration item -> its type (None when several types declare it).
        self.enum_owner = owners
        #: Items declared by enumerations of different families (8.4.1 h, i:
        #: within one extensible family the same name is the same value).
        self.ambiguous_items: dict[str, tuple[str, ...]] = {
            key: tuple(sorted(names))
            for key, names in declaring.items()
            if len({self._enum_root(n) for n in names}) > 1
        }
        self._sup: dict[str, frozenset[str]] = {}
        self._desc: dict[str, frozenset[str]] = {}
        self._own: dict[str, list[tuple[AttrInfo, tuple[str, str] | None]]] = {}
        self._attrs: dict[str, dict[str, list[AttrInfo]]] = {}
        self._below: dict[tuple[str, str], ex.TypeNode | Unbound | None] = {}
        self._kinds: dict[str, frozenset[Kind] | None] = {}
        self._select_entities: dict[str, frozenset[str] | None] = {}
        #: Folds constant expressions over these declarations.
        self.folder = Folder(self)

    @classmethod
    def from_schemas(cls, schemas: Iterable[ex.SchemaDecl]) -> Declarations:
        """Merge the declarations of several schemas (earlier ones win).

        Args:
            schemas: The schemas, most important first.

        Returns:
            The merged view.
        """
        schemas = list(schemas)
        return cls(
            _merged(s.entities for s in schemas),
            _merged(s.types for s in schemas),
            _merged(s.functions for s in schemas),
            _merged(s.procedures for s in schemas),
            _merged(s.constants for s in schemas),
            _merged(s.subtype_constraints for s in schemas),
        )

    # -- entity graph ------------------------------------------------------
    def supertypes(self, name: str) -> frozenset[str]:
        """An entity and all its supertypes (upper-cased; cycle safe).

        Args:
            name: The entity name.

        Returns:
            The names, the entity itself included.
        """
        key = name.upper()
        cached = self._sup.get(key)
        if cached is None:
            out: set[str] = set()
            stack = [key]
            while stack:
                k = stack.pop()
                if k not in out:
                    out.add(k)
                    decl = self.entities.get(k)
                    if decl is not None:
                        stack.extend(s.upper() for s in decl.subtype_of)
            cached = self._sup[key] = frozenset(out)
        return cached

    def descendants(self, name: str) -> frozenset[str]:
        """An entity and all its subtypes, at any depth.

        Args:
            name: The entity name.

        Returns:
            The names, the entity itself included.
        """
        key = name.upper()
        cached = self._desc.get(key)
        if cached is None:
            out: set[str] = set()
            stack = [key]
            while stack:
                k = stack.pop()
                if k not in out:
                    out.add(k)
                    stack.extend(self._subtypes.get(k, ()))
            cached = self._desc[key] = frozenset(out)
        return cached

    def direct_subtypes(self, name: str) -> frozenset[str]:
        """Entities declaring `SUBTYPE OF (name)`.

        Args:
            name: The entity name.

        Returns:
            Their upper-cased names.
        """
        return frozenset(self._subtypes.get(name.upper(), ()))

    def related(self, a: str, b: str) -> bool:
        """Whether one instance can be of both entity types (Annex B).

        True when they share a subtype (one may be a subtype of the other),
        or when they share a supertype and no `ONEOF` of a common supertype
        (in its `SUPERTYPE OF` or a `SUBTYPE_CONSTRAINT`) puts them in
        different branches — by default (`ANDOR`) subtypes of a common
        supertype may be combined in a complex instance.

        Args:
            a: An entity name.
            b: Another entity name.

        Returns:
            Whether an instance can have both types.
        """
        key = (a.upper(), b.upper())
        cached = self._related.get(key)
        if cached is None:
            cached = self._can_combine(*key)
            self._related[key] = self._related[(key[1], key[0])] = cached
        return cached

    def _can_combine(self, a: str, b: str) -> bool:
        if self.descendants(a) & self.descendants(b):
            return True
        common = self.supertypes(a) & self.supertypes(b)
        if not common:
            # No shared supertype: only an entity inheriting from both trees
            # (e.g. instanced_feature: shape_aspect + feature_definition) can
            # bring them together - possible within one inheritance component.
            return self._component(a) == self._component(b)
        both = self.supertypes(a) | self.supertypes(b)
        for x in common:
            for expr in self.supertype_exprs(x):
                if not annex_b.extendable(expr, both & annex_b.names(expr)):
                    return False
        return True

    def _component(self, name: str) -> str:
        """A representative of the entity's connected inheritance component."""
        if self._components is None:
            parent: dict[str, str] = {}

            def find(x: str) -> str:
                root = x
                while parent.get(root, root) != root:
                    root = parent[root]
                while parent.get(x, x) != root:  # path compression
                    parent[x], x = root, parent[x]
                return root

            for key, decl in self.entities.items():
                for sup in decl.subtype_of:
                    ra, rb = find(key), find(sup.upper())
                    if ra != rb:
                        parent[ra] = rb
            self._components = {key: find(key) for key in self.entities}
        return self._components.get(name.upper(), name.upper())

    def supertype_exprs(self, entity: str) -> list[ex.SupertypeExpr]:
        """The supertype expressions constraining an entity's subtypes.

        Args:
            entity: The supertype's name.

        Returns:
            Its `SUPERTYPE OF` expression and those of the
            `SUBTYPE_CONSTRAINT`s for it.
        """
        key = entity.upper()
        cached = self._expr_cache.get(key)
        if cached is None:
            cached = []
            decl = self.entities.get(key)
            if decl is not None and decl.supertype_of is not None:
                cached.append(decl.supertype_of)
            cached += [c.expr for c in self._constraints.get(key, []) if c.expr]
            self._expr_cache[key] = cached
        return cached

    def invalid_complex(self, names: Iterable[str]) -> str | None:
        """Why a value of exactly these partial entities is no instance.

        Annex B: every supertype's partial is present, an `ABSTRACT` entity
        comes with one of its subtypes, and the subtypes present are a
        combination each supertype expression allows. Unknown entities are
        not judged.

        Args:
            names: The partial entities' names.

        Returns:
            The reason, or None when the combination is valid (or unknown).
        """
        keys = [n.upper() for n in names]
        if not keys or not all(k in self.entities for k in keys):
            return None
        # `USE FROM s (e AS f)` names the same entity f: its own name counts
        s = frozenset(self.entities[k].name.upper() for k in keys)
        for n in sorted(s):
            missing = sorted(self.supertypes(n) - s)
            if missing:
                return f"{n.lower()} needs the partial value of its supertype " + (
                    missing[0].lower()
                )
        for n in sorted(s):
            if self.abstract(n) and not any(
                o != n and n in self.supertypes(o) for o in s
            ):
                return f"{n.lower()} is ABSTRACT and none of its subtypes is present"
            for expr in self.supertype_exprs(n):
                chosen = s & annex_b.names(expr)
                if not chosen:
                    continue
                shown = ", ".join(c.lower() for c in sorted(chosen))
                clash = annex_b.conflict(expr, chosen)
                if clash is not None:
                    return f"{n.lower()} declares {clash} for its subtypes ({shown})"
                if not annex_b.legal(expr, chosen):
                    return (
                        f"{n.lower()} declares SUPERTYPE OF "
                        f"({annex_b.supertype_text(expr)}), which does not allow "
                        f"only {shown}"
                    )
        return None

    def abstract(self, entity: str) -> bool:
        """Whether an entity is `ABSTRACT` (itself or by a SUBTYPE_CONSTRAINT).

        Args:
            entity: The entity name.

        Returns:
            True if it cannot be instantiated without a subtype.
        """
        key = entity.upper()
        decl = self.entities.get(key)
        return (decl is not None and decl.abstract) or any(
            c.abstract for c in self._constraints.get(key, [])
        )

    # -- attributes ----------------------------------------------------------
    def own_attributes(
        self, entity: str
    ) -> list[tuple[AttrInfo, tuple[str, str] | None]]:
        r"""The attributes an entity declares, with what each redeclares.

        Args:
            entity: The entity name.

        Returns:
            `(info, redeclares)` pairs, `redeclares` being `(ENTITY, NAME)`
            for `SELF\entity.name` redeclarations.
        """
        key = entity.upper()
        cached = self._own.get(key)
        if cached is None:
            cached = []
            decl = self.entities.get(key)
            if decl is not None:
                refs: list[tuple[ex.AttrRef, ex.TypeNode]] = [
                    (a, g.type) for g in decl.explicit for a in g.names
                ]
                refs += [(d.target, d.type) for d in decl.derived]
                refs += [(i.target, _inverse_type(i)) for i in decl.inverse]
                for ref, node in refs:
                    info = AttrInfo(key, ref.visible_name.upper(), node)
                    target = (
                        (ref.entity.upper(), ref.name.upper()) if ref.entity else None
                    )
                    cached.append((info, target))
            self._own[key] = cached
        return cached

    def attributes(self, entity: str) -> dict[str, list[AttrInfo]]:
        """Every attribute visible on an entity (inherited ones included).

        Redeclarations replace the inherited attribute's type; a `RENAMED`
        redeclaration also makes the attribute visible by its new name.

        Args:
            entity: The entity name.

        Returns:
            Visible upper-cased name -> one `AttrInfo` per declaring entity.
        """
        key = entity.upper()
        cached = self._attrs.get(key)
        if cached is not None:
            return cached
        closure = self.supertypes(key)
        base: dict[tuple[str, str], AttrInfo] = {}
        redeclared: dict[tuple[str, str], list[tuple[str, AttrInfo]]] = {}
        for name in closure:
            for info, target in self.own_attributes(name):
                if target is None:
                    base[(info.declaring, info.name)] = info
                else:
                    redeclared.setdefault(target, []).append((name, info))
        out: dict[str, list[AttrInfo]] = {}
        for (declaring, name), info in base.items():
            for (sup, attr), redecls in redeclared.items():
                if attr == name and declaring in self.supertypes(sup):
                    # the most specific redeclaration's type applies
                    new = max(redecls, key=lambda r: len(self.supertypes(r[0])))[1]
                    info = AttrInfo(declaring, name, new.type)
                    if new.name != name:
                        out.setdefault(new.name, []).append(
                            AttrInfo(declaring, new.name, new.type)
                        )
            out.setdefault(name, []).append(info)
        for (sup, attr), redecls in redeclared.items():
            if (sup, attr) in base:
                continue
            # a redeclaration of an attribute that is itself a RENAMED name
            # (`SELF\b.renamed RENAMED again`): the new name is visible too
            for _, info in redecls:
                if info.name != attr and info.name not in out:
                    out[info.name] = [AttrInfo(sup, info.name, info.type)]
        self._attrs[key] = out
        return out

    def attribute_owner(self, entity: str, name: str) -> str | None:
        """The one entity declaring attribute `name` as seen from `entity`.

        Args:
            entity: The entity name.
            name: The attribute name.

        Returns:
            The declaring entity, or None if absent or ambiguous.
        """
        infos = self.attributes(entity).get(name.upper(), [])
        owners = {i.declaring for i in infos}
        return owners.pop() if len(owners) == 1 else None

    def attribute_type(self, entity: str, name: str) -> ex.TypeNode | Unbound | None:
        """The type of `entity.name`, looking into subtypes if needed.

        A value declared as `entity` may be an instance of a subtype, so an
        attribute only a subtype declares is still accessible.

        Args:
            entity: The entity name.
            name: The attribute name.

        Returns:
            The type; None if it exists but the type is ambiguous; UNBOUND if
            neither the entity, its supertypes nor its subtypes declare it.
        """
        key = name.upper()
        infos = self.attributes(entity).get(key)
        if infos:
            return _common(i.type for i in infos)
        cache_key = (entity.upper(), key)
        if cache_key not in self._below:
            found = [
                info.type
                for sub in self.descendants(entity)
                for info, _ in self.own_attributes(sub)
                if info.name == key
            ]
            self._below[cache_key] = _common(found) if found else UNBOUND
        return self._below[cache_key]

    # -- types ---------------------------------------------------------------
    def _enum_root(self, name: str) -> str:
        """The topmost type an enumeration is (transitively) BASED_ON."""
        seen: set[str] = set()
        key = name.upper()
        while key not in seen:
            seen.add(key)
            decl = self.types.get(key)
            u = decl.underlying if decl is not None else None
            if not isinstance(u, ex.EnumerationType) or not u.based_on:
                break
            key = u.based_on.upper()
        return key

    def resolve(self, node: ex.TypeNode | None) -> ex.TypeNode | None:
        """Follow defined-type aliases to the underlying structure.

        Args:
            node: A type.

        Returns:
            A `SimpleType`, `AggregationType`, `GenericType`, or a `NamedType`
            naming an entity, a SELECT, an enumeration or an unknown name.
        """
        for _ in range(32):
            if not isinstance(node, ex.NamedType):
                return node
            decl = self.types.get(node.name.upper())
            if decl is None or isinstance(
                decl.underlying, ex.SelectType | ex.EnumerationType
            ):
                return node
            node = decl.underlying
        return None  # an alias cycle

    def kinds(self, node: ex.TypeNode | None) -> frozenset[Kind] | None:
        """The kinds of value a type can hold.

        Args:
            node: A type.

        Returns:
            The kinds, or None when unknown (generic, open select, unknown).
        """
        r = self.resolve(node)
        match r:
            case ex.SimpleType(name=name):
                return frozenset({_SIMPLE_KIND[name]})
            case ex.AggregationType():
                return _A
            case ex.GenericType(entity=True):
                return _E
            case ex.NamedType(name=name):
                key = name.upper()
                if key in self.entities:
                    return _E
                decl = self.types.get(key)
                if decl is None:
                    return None
                if isinstance(decl.underlying, ex.EnumerationType):
                    return frozenset({"ENUM"})
                return self._select_kinds(key)
        return None

    def _select(self, name: str) -> ex.SelectType | None:
        decl = self.types.get(name)
        if decl is not None and isinstance(decl.underlying, ex.SelectType):
            return decl.underlying
        return None

    def _open(self, sel: ex.SelectType) -> bool:
        return sel.extensible or sel.based_on is not None

    def _select_kinds(self, name: str) -> frozenset[Kind] | None:
        if name in self._kinds:
            return self._kinds[name]
        self._kinds[name] = None  # recursion guard
        sel = self._select(name)
        result: frozenset[Kind] | None = None
        if sel is not None and not self._open(sel):
            parts = [self.kinds(ex.NamedType(item, item)) for item in sel.items]
            known = [p for p in parts if p is not None]
            if len(known) == len(parts):
                result = frozenset().union(*known)
        self._kinds[name] = result
        return result

    def entities_of(self, node: ex.TypeNode | None) -> frozenset[str] | None:
        """The entity types a value of this type can be declared as.

        Args:
            node: A type.

        Returns:
            Upper-cased entity names (empty for non-entity types), or None
            when unknown (generic entity, open select, unknown type).
        """
        r = self.resolve(node)
        match r:
            case ex.GenericType():
                return None
            case ex.NamedType(name=name):
                key = name.upper()
                if key in self.entities:
                    return frozenset({key})
                if key in self.types:
                    return self._select_members(key)
                return None
            case None:
                return None
        return frozenset()

    def _select_members(self, name: str) -> frozenset[str] | None:
        if name in self._select_entities:
            return self._select_entities[name]
        self._select_entities[name] = None  # recursion guard
        sel = self._select(name)
        result: frozenset[str] | None = None
        if sel is None:
            result = frozenset()  # an enumeration
        elif not self._open(sel):
            parts = [self.entities_of(ex.NamedType(item, item)) for item in sel.items]
            known = [p for p in parts if p is not None]
            if len(known) == len(parts):
                result = frozenset().union(*known)
        self._select_entities[name] = result
        return result

    def describe(self, node: ex.TypeNode | None) -> str:
        """A type for messages: its name, plus what it resolves to if different.

        Args:
            node: The type.

        Returns:
            E.g. `label (STRING)` or `SET OF point`.
        """
        shown = type_text(node)
        resolved = type_text(self.resolve(node))
        return shown if resolved in (shown, "?") else f"{shown} ({resolved})"

    def element(self, node: ex.TypeNode | None) -> ex.TypeNode | None:
        """The element type of an aggregate type (None if not one / unknown).

        Args:
            node: A type.

        Returns:
            The element type.
        """
        r = self.resolve(node)
        if isinstance(r, ex.AggregationType):
            return None if isinstance(r.element, ex.GenericType) else r.element
        return None

    def compatible(
        self, actual: ex.TypeNode | None, formal: ex.TypeNode | None
    ) -> bool:
        """Whether a value of type `actual` may be used where `formal` is declared.

        Only a definite mismatch returns False: no kind `actual` can hold
        fits `formal`, unrelated entity types, or incompatible elements.

        Args:
            actual: The value's static type.
            formal: The declared type.

        Returns:
            False for a definite mismatch, else True.
        """
        return self._compatible(actual, formal, 0)

    def _compatible(
        self, actual: ex.TypeNode | None, formal: ex.TypeNode | None, depth: int
    ) -> bool:
        ka, kf = self.kinds(actual), self.kinds(formal)
        if ka is None or kf is None or depth > 8:
            return True
        common = ka & kf
        if not common:
            return False
        if common == _E:
            ea, ef = self.entities_of(actual), self.entities_of(formal)
            if ea is not None and ef is not None and ea and ef:
                return any(self.related(a, f) for a in ea for f in ef)
        if common == _A:
            # 13.3.2: the same kind, a specialization (SET of BAG, 9.2.7) or a
            # generalization ("not invalid"); an aggregate initializer is an
            # AGGREGATE, and fits any kind
            ra, rf = self.resolve(actual), self.resolve(formal)
            if isinstance(ra, ex.AggregationType) and isinstance(
                rf, ex.AggregationType
            ):
                pair = {ra.kind, rf.kind}
                if not ("AGGREGATE" in pair or len(pair) == 1 or pair == _BAG_SET):
                    return False
            return self._compatible(
                self.element(actual), self.element(formal), depth + 1
            )
        return True


class NoValue:
    """Sentinel: the expression has no value known without data."""

    _instance: NoValue | None = None

    def __new__(cls) -> NoValue:
        """Return the single instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NOVALUE"


NOVALUE: Final = NoValue()

#: Largest aggregate a constant fold builds (larger ones are not folded).
_FOLD_LIMIT: Final = 10_000


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


class Folder:
    """Evaluates constant expressions without data (ISO 10303-11 value checking).

    Only literals, schema constants, `PI`/`CONST_E`/`TRUE`/`FALSE`,
    operators, aggregate initialisers, indexing and a few pure built-ins are
    folded; anything else (variables, attributes, `?`, `UNKNOWN`, function
    calls, entities) has `NOVALUE`, and so does any expression containing
    one. Values are `int`, `float`, `str`, `bool` and `list` (aggregates).

    Args:
        decls: The declarations (for constants).
    """

    def __init__(self, decls: Declarations) -> None:
        """Bind to a declaration view."""
        self.d = decls
        self._constants: dict[str, object] = {}

    def constant(self, name: str) -> object:
        """The folded value of a schema constant (NOVALUE if not constant).

        Args:
            name: The constant's name.

        Returns:
            The value.
        """
        key = name.upper()
        if key not in self._constants:
            self._constants[key] = NOVALUE  # recursion guard
            decl = self.d.constants.get(key)
            if decl is not None:
                self._constants[key] = self.fold(decl.value, no_variables)
        return self._constants[key]

    def fold(
        self, node: ex.Expr, lookup: Lookup, self_value: object = NOVALUE
    ) -> object:
        """The value of `node` if it is constant.

        Args:
            node: The expression.
            lookup: Names it resolves to variables are not constant.
            self_value: The value of `SELF` (for type domain rules).

        Returns:
            The value, or NOVALUE.
        """
        match node:
            case ex.Literal_(kind=kind, value=value):
                if kind in ("int", "real", "str") or (
                    kind == "logical" and isinstance(value, bool)
                ):
                    return value
                return NOVALUE
            case ex.Name(name=name):
                key = name.upper()
                if key == "SELF":
                    return self_value
                if not isinstance(lookup(key), Unbound):
                    return NOVALUE  # a variable or attribute
                if key in ("TRUE", "FALSE"):
                    return key == "TRUE"
                if key == "PI":
                    return math.pi
                if key == "CONST_E":
                    return math.e
                return self.constant(key) if key in self.d.constants else NOVALUE
            case ex.UnaryOp(op=op, operand=operand):
                v = self.fold(operand, lookup, self_value)
                if op == "NOT":
                    return (not v) if isinstance(v, bool) else NOVALUE
                if _is_number(v):
                    number = cast("float", v)
                    return -number if op == "-" else number
                return NOVALUE
            case ex.BinaryOp(op=op, left=left, right=right):
                a = self.fold(left, lookup, self_value)
                if a is NOVALUE:
                    return NOVALUE
                b = self.fold(right, lookup, self_value)
                return NOVALUE if b is NOVALUE else _binary(op, a, b)
            case ex.AggregateInit(elements=elements):
                items: list[object] = []
                for element, repeat in elements:
                    item = self.fold(element, lookup, self_value)
                    count = (
                        1 if repeat is None else self.fold(repeat, lookup, self_value)
                    )
                    if (
                        item is NOVALUE
                        or not isinstance(count, int)
                        or isinstance(count, bool)
                        or count < 0
                        or len(items) + count > _FOLD_LIMIT
                    ):
                        return NOVALUE
                    items.extend([item] * count)
                return items
            case ex.IndexQualifier(base=base, low=low, high=None):
                agg = self.fold(base, lookup, self_value)
                i = self.fold(low, lookup, self_value)
                if (
                    isinstance(agg, list | str)
                    and isinstance(i, int)
                    and not isinstance(i, bool)
                    and 1 <= i <= len(agg)
                ):
                    return agg[i - 1]
                return NOVALUE
            case ex.Interval(low=low, op1=op1, item=item, op2=op2, high=high):
                lo, it, hi = (
                    self.fold(x, lookup, self_value) for x in (low, item, high)
                )
                first = _binary(op1, lo, it) if NOVALUE not in (lo, it) else NOVALUE
                second = _binary(op2, it, hi) if NOVALUE not in (it, hi) else NOVALUE
                if isinstance(first, bool) and isinstance(second, bool):
                    return first and second
                return NOVALUE
            case ex.Call(name=name, args=args) if len(args) == 1:
                return _builtin(name.upper(), self.fold(args[0], lookup, self_value))
        return NOVALUE


def no_variables(name: str) -> ex.TypeNode | Unbound | None:
    """A `Lookup` for a scope without variables (constants, domain rules).

    Args:
        name: The name.

    Returns:
        Always UNBOUND.
    """
    del name
    return UNBOUND


def _builtin(name: str, v: object) -> object:
    """A pure one-argument built-in on a folded value."""
    if v is NOVALUE:
        return NOVALUE
    match name:
        case "SIZEOF" | "HIINDEX" if isinstance(v, list):
            return len(v)
        case "LOINDEX" if isinstance(v, list):
            return 1
        case "LENGTH" if isinstance(v, str):
            return len(v)
        case "ABS" if _is_number(v):
            return abs(cast("float", v))
        case "ODD" if isinstance(v, int) and not isinstance(v, bool):
            return v % 2 == 1
    return NOVALUE


def _binary(op: str, a: object, b: object) -> object:
    """A binary operator on folded values (NOVALUE when not foldable)."""
    if _is_number(a) and _is_number(b):
        x, y = cast("float", a), cast("float", b)
        match op:
            case "+":
                return x + y
            case "-":
                return x - y
            case "*":
                return x * y
            case "/":
                return NOVALUE if y == 0 else x / y
            case "DIV" | "MOD" if (
                isinstance(a, int) and isinstance(b, int) and a >= 0 and b > 0
            ):
                return a // b if op == "DIV" else a % b
            case "**" if abs(y) <= 64 and not (x == 0 and y < 0):
                return x**y
            case "=" | "<>" | "<" | ">" | "<=" | ">=":
                return _compare(op, x, y)
        return NOVALUE
    if isinstance(a, str) and isinstance(b, str):
        if op == "+":
            return a + b
        if op in ("=", "<>", "<", ">", "<=", ">="):
            return _compare(op, a, b)
        return NOVALUE
    if isinstance(a, bool) and isinstance(b, bool):
        match op:
            case "AND":
                return a and b
            case "OR":
                return a or b
            case "XOR" | "<>":
                return a != b
            case "=":
                return a == b
    if op == "IN" and isinstance(b, list) and not isinstance(a, list):
        return a in b
    return NOVALUE


def _compare[T: (float, str)](op: str, x: T, y: T) -> bool:
    match op:
        case "=":
            return x == y
        case "<>":
            return x != y
        case "<":
            return x < y
        case ">":
            return x > y
        case "<=":
            return x <= y
    return x >= y


def _common(types: Iterable[ex.TypeNode | None]) -> ex.TypeNode | None:
    """The one type all of `types` are (by text), else None."""
    found: ex.TypeNode | None = None
    for t in types:
        if t is None:
            return None
        if found is None:
            found = t
        elif type_text(t) != type_text(found):
            return None
    return found


def _numeric_result(a: ex.TypeNode | None, b: ex.TypeNode | None) -> ex.TypeNode:
    names = {t.name for t in (a, b) if isinstance(t, ex.SimpleType)}
    if names == {"INTEGER"}:
        return INTEGER
    if "REAL" in names:
        return REAL
    return NUMBER


def _pair_ok(op: str, x: Kind, y: Kind) -> bool:
    """Whether operator `op` accepts operands of kinds `x` and `y`."""
    match op:
        case "+":
            return (x == y and x != "LOGICAL" and x != "ENUM" and x != "ENTITY") or (
                "AGGREGATE" in (x, y)
            )
        case "-":
            return (x == y == "NUMBER") or x == "AGGREGATE"
        case "*":
            return x == y and x in ("NUMBER", "AGGREGATE")
        case "/" | "**" | "DIV" | "MOD":
            return x == y == "NUMBER"
        case "||":
            return x == y == "ENTITY"
        case "=" | "<>" | ":=:" | ":<>:":
            return x == y
        case "<" | ">":
            return x == y and x not in ("ENTITY", "AGGREGATE")
        case "<=" | ">=":
            return x == y and x != "ENTITY"
        case "IN":
            return y == "AGGREGATE"
        case "LIKE":
            return x == y == "STRING"
        case "AND" | "OR" | "XOR":
            return x == y == "LOGICAL"
    return True  # pragma: no cover - the parser's operators are listed above


_LOGICAL_OPS: Final = frozenset({"AND", "OR", "XOR"})
_RELATIONAL: Final = frozenset(
    {"=", "<>", "<", ">", "<=", ">=", ":=:", ":<>:", "IN", "LIKE"}
)


class Inference:
    """Infers expression types; optionally reports type errors on the way.

    Args:
        decls: The declarations in scope.
    """

    def __init__(self, decls: Declarations) -> None:
        """Bind to a declaration view."""
        self.decls = decls

    def infer(
        self,
        node: ex.Expr,
        lookup: Lookup,
        report: Report | None = None,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        populations: frozenset[str] | None = None,
        *,
        target: bool = False,
    ) -> ex.TypeNode | None:
        """The static type of an expression.

        Args:
            node: The expression.
            lookup: Resolves variable names (see `Lookup`).
            report: When given, receives every definite type error (code
                `"type"`), wrong argument count (code `"illegal"`) and
                constant-value error (code `"value"`: division by zero,
                indexes outside known bounds, negative repetitions).
            functions: Functions declared locally (inside the enclosing
                algorithms), by upper-cased name; they hide global ones.
            populations: The entities whose population (a bare entity name,
                `SET OF entity`) may be referred to: those of the enclosing
                RULE's `FOR` list, none elsewhere (9.6). Referring to another
                is reported (code `"illegal"`); None checks nothing.
            target: `node` is an assignment's target, which may be a bare
                group reference (13.3.2 "Group qualified").

        Returns:
            The type, or None when it cannot be determined.
        """
        infer = _Infer(self.decls, report, functions or {}, populations)
        return infer.operand(node, lookup) if target else infer.expr(node, lookup)

    def value_into(
        self,
        node: ex.Expr,
        formal: ex.TypeNode | None,
        pos: int,
        what: str,
        report: Report,
        lookup: Lookup | None = None,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
    ) -> None:
        """Report a constant value its declared type cannot hold.

        UNKNOWN for a BOOLEAN (14.7), a fraction for an INTEGER (8.1.3);
        see `_Infer.into`.

        Args:
            node: The value being assigned, returned or passed.
            formal: The declared type receiving it.
            pos: Where to report.
            what: What receives it, for the message.
            report: Receives the issue.
            lookup: Resolves variable names (they are never folded); without
                it, only UNKNOWN is judged.
            functions: Functions declared locally.
        """
        _Infer(self.decls, report, functions or {}, None).into(
            node, formal, pos, what, lookup
        )

    def complex_value(
        self,
        node: ex.Expr,
        pos: int,
        what: str,
        report: Report,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
    ) -> None:
        """Report a constructed value that is no valid complex instance.

        13.3.2: such a value cannot be assigned or passed as a parameter.
        Only values built from entity constructors, group references and
        `||` are judged (Annex B, code `"illegal"`).

        Args:
            node: The value being assigned, returned or passed.
            pos: Where to report.
            what: What receives it, for the message.
            report: Receives the issue.
            functions: Functions declared locally (they hide constructors).
        """
        _Infer(self.decls, report, functions or {}, None).complex_value(node, pos, what)

    def query_lookup(
        self, variable: str, aggregate: ex.TypeNode | None, outer: Lookup
    ) -> Lookup:
        """The lookup inside `QUERY(variable <* aggregate | ...)`.

        Args:
            variable: The query variable.
            aggregate: The aggregate's type.
            outer: The enclosing lookup.

        Returns:
            A lookup binding `variable` to the aggregate's element type.
        """
        return _bind(variable, self.decls.element(aggregate), outer)


def _bind(name: str, node: ex.TypeNode | None, outer: Lookup) -> Lookup:
    key = name.upper()

    def lookup(n: str) -> ex.TypeNode | Unbound | None:
        return node if n == key else outer(n)

    return lookup


class _Infer:
    """One inference pass (holds the report callback)."""

    def __init__(
        self,
        decls: Declarations,
        report: Report | None,
        functions: Mapping[str, ex.FunctionDecl],
        populations: frozenset[str] | None = None,
    ) -> None:
        self.d = decls
        self.report = report
        self.local_functions = functions
        self.populations = populations
        self._in_concat = False
        #: entity constructors being inferred: SELF is allowed in their
        #: arguments (14.5)
        self._constructing = 0

    def error(self, pos: int, message: str, code: str = "type") -> None:
        if self.report is not None:
            self.report(code, pos, message)

    def kinds(self, node: ex.TypeNode | None) -> frozenset[Kind] | None:
        return self.d.kinds(node)

    def describe(self, node: ex.TypeNode | None) -> str:
        return self.d.describe(node)

    def require(
        self,
        node: ex.TypeNode | None,
        allowed: frozenset[Kind],
        pos: int,
        what: str,
    ) -> None:
        """Report when `node` can hold none of the `allowed` kinds."""
        k = self.kinds(node)
        if k is not None and not (k & allowed):
            wanted = " or ".join(sorted(allowed))
            self.error(pos, f"{what} needs {wanted}, not {self.describe(node)}")

    def logical(self, node: ex.TypeNode | None, pos: int, what: str) -> None:
        self.require(node, frozenset({"LOGICAL"}), pos, what)

    # -- expressions ---------------------------------------------------------
    def expr(self, node: ex.Expr, lookup: Lookup) -> ex.TypeNode | None:
        match node:
            case ex.Literal_(kind=kind):
                return {
                    "int": INTEGER,
                    "real": REAL,
                    "str": STRING,
                    "bin": BINARY,
                    "logical": LOGICAL,
                }.get(kind)
            case ex.Name(name=name, pos=pos):
                return self.name(name.upper(), lookup, pos)
            case ex.Call(name=name, args=args, pos=pos):
                return self.call(name.upper(), args, pos, lookup)
            case ex.AttributeQualifier(base=base, attribute=attribute, pos=pos):
                return self.attribute(base, attribute, pos, lookup)
            case ex.GroupQualifier(base=base, entity=entity, pos=pos):
                self.error(
                    pos,
                    f"a group reference (\\{entity}) not qualified by an "
                    "attribute may only be an operand of = or || (12.7.4)",
                    "illegal",
                )
                return self.group(base, entity, pos, lookup)
            case ex.IndexQualifier(base=base, low=low, high=high, pos=pos):
                return self.index(base, low, high, pos, lookup)
            case ex.UnaryOp(op=op, operand=operand, pos=pos):
                t = self.expr(operand, lookup)
                if op == "NOT":
                    self.logical(t, pos, "NOT")
                    return LOGICAL
                self.require(t, _N, pos, f"unary {op}")
                return t
            case ex.BinaryOp(op=op, left=left, right=right, pos=pos):
                return self.binary(op, left, right, pos, lookup)
            case ex.Interval(low=low, op1=op1, item=item, op2=op2, high=high, pos=pos):
                types = [self.expr(x, lookup) for x in (low, item, high)]
                # 12.2.4: ordered operands (simple, enumeration types), so
                # `<=` is never a subset test here; checked as two relations
                # (12.12.3)
                for shown, x, y in (
                    (op1, types[0], types[1]),
                    (op2, types[1], types[2]),
                ):
                    if self.pair("<", x, y, pos, shown):
                        self.compatibility(shown, x, y, pos)
                return LOGICAL
            case ex.Query(
                variable=variable, aggregate=aggregate, condition=cond, pos=pos
            ):
                source = self.expr(aggregate, lookup)
                self.require(source, _A, pos, "QUERY")
                inner = _bind(variable, self.d.element(source), lookup)
                self.logical(self.expr(cond, inner), pos, "QUERY condition")
                return source
            case ex.AggregateInit(elements=elements, pos=pos):
                found: list[ex.TypeNode | None] = []
                for value, repeat in elements:
                    found.append(self.expr(value, lookup))
                    if repeat is not None:
                        self.require(self.expr(repeat, lookup), _N, pos, "repetition")
                        count = self.d.folder.fold(repeat, lookup)
                        if _is_number(count) and cast("float", count) < 0:
                            self.error(
                                pos, f"repetition count {count} is negative", "value"
                            )
                element = _common(found) if found else None
                return aggregate_of(element or ANY, "AGGREGATE")
        return None  # pragma: no cover - Expr is a closed union

    def name(
        self, key: str, lookup: Lookup, pos: int | None = None
    ) -> ex.TypeNode | None:
        found = lookup(key)
        if not isinstance(found, Unbound):
            return found
        if key == "SELF":
            if pos is not None and not self._constructing:
                self.error(
                    pos,
                    "SELF outside an entity, a type or an entity constructor (14.5)",
                    "illegal",
                )
            return None
        if key in ("TRUE", "FALSE", "UNKNOWN"):
            return LOGICAL
        if key in ("PI", "CONST_E"):
            return REAL
        const = self.d.constants.get(key)
        if const is not None:
            return const.type
        if key in self.d.enum_owner:
            owner = self.d.enum_owner[key]
            clash = self.d.ambiguous_items.get(key)
            if clash is not None and pos is not None:
                self.error(
                    pos,
                    f"{key.lower()} is an item of the unrelated enumerations "
                    f"{', '.join(n.lower() for n in clash)}: qualify it "
                    "(type.item, 8.4.1 h)",
                )
            return ex.NamedType(owner, owner) if owner else None
        if key in self.d.entities:
            if (
                self.populations is not None
                and key not in self.populations
                and pos is not None
            ):
                where = (
                    "is not in the RULE's FOR list"
                    if self.populations
                    else "can only be referred to in a RULE"
                )
                self.error(
                    pos,
                    f"the population of {key.lower()} {where} (9.6)",
                    "illegal",
                )
            return aggregate_of(ex.NamedType(key, key), "SET")
        return None

    def call(
        self, key: str, args: tuple[ex.Expr, ...], pos: int, lookup: Lookup
    ) -> ex.TypeNode | None:
        constructing = (
            key not in self.local_functions
            and key not in self.d.functions
            and key in self.d.entities
        )
        self._constructing += constructing
        try:
            types = self.arguments(key, args, lookup)
        finally:
            self._constructing -= constructing
        return self.called(key, args, types, pos, lookup)

    def arguments(
        self, key: str, args: tuple[ex.Expr, ...], lookup: Lookup
    ) -> list[ex.TypeNode | None]:
        """The types of a call's arguments."""
        if key == "TYPEOF" and key not in self.local_functions:
            # 12.7.4 allows a bare group reference only beside = and ||, but
            # TYPEOF takes "a value of any type" (15.25) and ISO's modules
            # test `TYPEOF(SELF\e) <> TYPEOF(SELF)` throughout: tolerated
            return [self.operand(a, lookup) for a in args]
        return [self.expr(a, lookup) for a in args]

    def called(
        self,
        key: str,
        args: tuple[ex.Expr, ...],
        types: list[ex.TypeNode | None],
        pos: int,
        lookup: Lookup,
    ) -> ex.TypeNode | None:
        """The result of a call whose argument types are known."""
        fn = self.local_functions.get(key) or self.d.functions.get(key)
        if fn is not None and lookup(key) is not UNBOUND:
            # 10.2 d: a nearer variable, parameter or attribute hides the
            # function (an entity or type name stays visible: not here)
            self.error(
                pos,
                f"{fn.name} cannot be called here: a variable of that name "
                "hides the function (10.2 d)",
                "illegal",
            )
            return None
        if fn is not None:
            formals = [p.type for p in fn.params for _ in p.names]
            if len(formals) != len(types):
                self.error(
                    pos,
                    f"{fn.name} takes {len(formals)} argument(s), not {len(types)}",
                    "illegal",
                )
                return None
            for i, (actual, formal) in enumerate(zip(types, formals, strict=True)):
                if not self.d.compatible(actual, formal):
                    self.error(
                        pos,
                        f"argument {i + 1} of {fn.name} is {self.describe(actual)}, "
                        f"not compatible with {self.describe(formal)}",
                    )
                self.complex_value(args[i], pos, f"argument {i + 1} of {fn.name}")
                self.into(
                    args[i], formal, pos, f"argument {i + 1} of {fn.name}", lookup
                )
            self.labels_agree(fn.name, formals, types, pos)
            return _instantiate(fn.return_type, formals, types, self.d)
        signature = BUILTIN_SIGNATURES.get(key)
        if signature is not None:
            params, result = signature
            if len(params) != len(types):
                self.error(
                    pos,
                    f"{key} takes {len(params)} argument(s), not {len(types)}",
                    "illegal",
                )
                return result
            for i, (allowed, actual) in enumerate(zip(params, types, strict=True)):
                if allowed is not None:
                    self.require(actual, allowed, pos, f"argument {i + 1} of {key}")
            self.builtin_arguments(key, args, types, pos, lookup)
            if key == "ABS":
                return types[0] if self.kinds(types[0]) == _N else NUMBER
            if key == "NVL":
                return types[0] or types[1]
            if key == "USEDIN":
                return self.usedin(args[1]) or result
            return result
        decl = self.d.entities.get(key)
        if decl is not None:
            self.constructor(decl, types, pos, args, lookup)
            return ex.NamedType(key, key)
        return None

    def builtin_arguments(
        self,
        key: str,
        args: tuple[ex.Expr, ...],
        types: list[ex.TypeNode | None],
        pos: int,
        lookup: Lookup,
    ) -> None:
        """Clause 15's conditions and type labels on a built-in's arguments.

        Conditions are judged on constant arguments only (a definite error);
        `NVL`'s and `VALUE_IN`'s shared type label (`GEN1`, `GEN`) on the
        argument types, entity values aside (as for aggregate elements).
        """
        if key in BUILTIN_CONDITIONS:
            clause, holds, wording = BUILTIN_CONDITIONS[key]
            values = [self.d.folder.fold(a, lookup) for a in args]
            if all(_is_number(v) for v in values) and not holds(
                *(float(cast("float", v)) for v in values)
            ):
                shown = ", ".join(str(v) for v in values)
                self.error(pos, f"{key}({shown}): {wording} ({clause})", "value")
        if key == "ODD" and args:
            self.into(args[0], INTEGER, pos, "argument 1 of ODD", lookup)
        if key == "NVL" and len(args) == 2:
            if isinstance(args[1], ex.Literal_) and args[1].kind == "indeterminate":
                self.error(
                    pos,
                    "the SUBSTITUTE of NVL shall not be indeterminate (15.18 b)",
                    "value",
                )
            self.label_agrees(key, 2, types[1], types[0], "gen1", pos)
        if key == "VALUE_IN" and len(args) == 2:
            element = self.d.element(types[0])
            self.label_agrees(key, 2, types[1], element, "gen", pos, "15.28 b")

    def label_agrees(
        self,
        name: str,
        i: int,
        actual: ex.TypeNode | None,
        bound: ex.TypeNode | None,
        label: str,
        pos: int,
        clause: str = "9.5.3.4 b",
    ) -> None:
        """Argument `i` is compatible with the type its label stands for."""
        kinds = (self.kinds(actual) or frozenset()) | (self.kinds(bound) or frozenset())
        if actual is None or bound is None or "ENTITY" in kinds:
            return
        if not self.d.compatible(actual, bound):
            self.error(
                pos,
                f"argument {i} of {name} is {self.describe(actual)}, but its "
                f"type label {label} stands for {self.describe(bound)} ({clause})",
            )

    def labels_agree(
        self,
        name: str,
        formals: list[ex.TypeNode],
        types: list[ex.TypeNode | None],
        pos: int,
    ) -> None:
        """Arguments sharing a type label have compatible types (9.5.3.4 b).

        A label's first occurrence declares it: the type passed there is what
        later arguments using the label must be compatible with.
        """
        bound: dict[str, ex.TypeNode | None] = {}
        for i, (formal, actual) in enumerate(zip(formals, types, strict=True)):
            for label, t in _labels(formal, actual, self.d):
                if label not in bound:
                    bound[label] = t
                elif not self.d.compatible(t, bound[label]):
                    self.error(
                        pos,
                        f"argument {i + 1} of {name} is {self.describe(t)}, but "
                        f"its type label {label.lower()} stands for "
                        f"{self.describe(bound[label])} (9.5.3.4 b)",
                    )

    def constructor(
        self,
        decl: ex.EntityDecl,
        types: list[ex.TypeNode | None],
        pos: int,
        args: tuple[ex.Expr, ...] = (),
        lookup: Lookup | None = None,
    ) -> None:
        """An entity constructor's arguments (9.2.6 a-c).

        One per explicit attribute the entity itself declares, in order, of
        that attribute's type; redeclared inherited attributes are not
        parameters.
        """
        formals = [g.type for g in decl.explicit for a in g.names if a.entity is None]
        if len(formals) != len(types):
            self.error(
                pos,
                f"entity constructor {decl.name} takes {len(formals)} argument(s), "
                f"not {len(types)} (9.2.6 a)",
                "illegal",
            )
            return
        for i, (actual, formal) in enumerate(zip(types, formals, strict=True)):
            if not self.d.compatible(actual, formal):
                self.error(
                    pos,
                    f"argument {i + 1} of entity constructor {decl.name} is "
                    f"{self.describe(actual)}, not compatible with "
                    f"{self.describe(formal)} (9.2.6 c)",
                )
            if i < len(args):
                what = f"argument {i + 1} of entity constructor {decl.name}"
                self.into(args[i], formal, pos, what, lookup)

    def usedin(self, role: ex.Expr) -> ex.TypeNode | None:
        """`USEDIN(x, 'S.E.A')` holds only `E` instances: `BAG OF E`."""
        if isinstance(role, ex.Literal_) and isinstance(role.value, str):
            parts = role.value.upper().split(".")
            if len(parts) == 3 and parts[1] in self.d.entities:
                return aggregate_of(ex.NamedType(parts[1], parts[1]), "BAG")
        return None

    def attribute(
        self, base: ex.Expr, attribute: str, pos: int, lookup: Lookup
    ) -> ex.TypeNode | None:
        if isinstance(base, ex.Name):
            key = base.name.upper()
            if key in self.d.types and (
                isinstance(lookup(key), Unbound) or self._enum_has(key, attribute)
            ):
                # `type.item` enumeration reference. Also when an attribute
                # of the same name shadows the type, as long as the type has
                # that item: AP242's ARM writes `area_unit_type.rectangular`
                # in an entity whose attribute `area_unit_type` is of type
                # `area_unit_type` (the interpreter reads it the same way).
                u = self.d.types[key].underlying
                if isinstance(u, ex.SimpleType | ex.AggregationType | ex.SelectType):
                    self.error(
                        pos,
                        f"{base.name}.{attribute}: {base.name} is not an "
                        "enumeration type (8.4.1 h)",
                    )
                    return None
                if isinstance(u, ex.EnumerationType) and not self._enum_in_family(
                    key, attribute
                ):
                    self.error(
                        pos,
                        f"{attribute} is not an item of enumeration {base.name} "
                        "(8.4.1 h)",
                    )
                    return None
                return ex.NamedType(key, key)
        t = self.operand(base, lookup)
        if isinstance(base, ex.GroupQualifier):
            group = base.entity.upper()
            if group in self.d.entities and (
                attribute.upper() not in self.d.attributes(group)
            ):
                # 12.7.3: of a partial complex entity value, only what that
                # entity declares (or inherits) - not its subtypes'
                self.error(
                    pos,
                    f"\\{base.entity}.{attribute}: {base.entity} neither declares "
                    f"nor inherits {attribute!r} (12.7.3)",
                )
                return None
        kinds = self.kinds(t)
        if kinds is not None and "ENTITY" not in kinds:
            self.error(pos, f"attribute {attribute!r} of {self.describe(t)}")
            return None
        entities = self.d.entities_of(t)
        if not entities:
            return None
        found: list[ex.TypeNode | None] = []
        for e in entities:
            at = self.d.attribute_type(e, attribute)
            if not isinstance(at, Unbound):
                found.append(at)
        if not found:
            names = ", ".join(sorted(entities))
            self.error(pos, f"{names} has no attribute {attribute!r}")
            return None
        return _common(found)

    def _enum_in_family(self, type_name: str, item: str) -> bool:
        """Whether `item` is in an enumeration, its bases or its extensions.

        An extensible enumeration's domain includes its extensions' items
        (8.4.1 i), so `colour.red` may name an item an extension adds.
        """
        if self._enum_has(type_name, item):
            return True
        target = item.upper()
        seen = {type_name.upper()}
        todo = [type_name.upper()]
        while todo:  # extensions, transitively (a BASED_ON cycle ends here)
            base = todo.pop()
            for name, decl in self.d.types.items():
                u = decl.underlying
                if (
                    isinstance(u, ex.EnumerationType)
                    and u.based_on
                    and u.based_on.upper() == base
                    and name not in seen
                ):
                    if target in (i.upper() for i in u.items):
                        return True
                    seen.add(name)
                    todo.append(name)
        return False

    def _enum_has(self, type_name: str, item: str) -> bool:
        """Whether an enumeration type (or one it is BASED_ON) has `item`."""
        seen: set[str] = set()
        key: str | None = type_name.upper()
        while key is not None and key not in seen:
            seen.add(key)
            decl = self.d.types.get(key)
            if decl is None or not isinstance(decl.underlying, ex.EnumerationType):
                return False
            if item.upper() in (i.upper() for i in decl.underlying.items):
                return True
            based = decl.underlying.based_on
            key = based.upper() if based else None
        return False

    def group(
        self, base: ex.Expr, entity: str, pos: int, lookup: Lookup
    ) -> ex.TypeNode | None:
        t = self.operand(base, lookup)  # `x.attr` ends in an attribute
        key = entity.upper()
        kinds = self.kinds(t)
        if kinds is not None and "ENTITY" not in kinds:
            self.error(pos, f"group qualifier \\{entity} on {self.describe(t)}")
        elif key in self.d.entities:
            entities = self.d.entities_of(t)
            if entities and not any(self.d.related(e, key) for e in entities):
                names = ", ".join(sorted(entities))
                self.error(pos, f"{names} can never be a {entity}")
        return ex.NamedType(key, key)

    def index(
        self,
        base: ex.Expr,
        low: ex.Expr,
        high: ex.Expr | None,
        pos: int,
        lookup: Lookup,
    ) -> ex.TypeNode | None:
        t = self.expr(base, lookup)
        for bound in (low, high):
            if bound is not None:
                self.require(self.expr(bound, lookup), _N, pos, "an index")
        self.require(t, _A | _S | _B, pos, "indexing")
        if high is not None and self.agg_kind(t) is not None:
            self.error(
                pos,
                f"{self.describe(t)} is indexed by a range: an aggregate index "
                "selects one element (12.6.1 a)",
                "illegal",
            )
        r = self.d.resolve(t)
        self.index_value(base, t, (low, high), pos, lookup)
        if isinstance(r, ex.AggregationType):
            return None if high is not None else self.d.element(r)
        if isinstance(r, ex.SimpleType) and r.name in ("STRING", "BINARY"):
            return STRING if r.name == "STRING" else BINARY
        return None

    def index_value(
        self,
        base: ex.Expr,
        t: ex.TypeNode | None,
        indexes: tuple[ex.Expr, ex.Expr | None],
        pos: int,
        lookup: Lookup,
    ) -> None:
        """Report constant indexes outside the bounds known statically."""
        fold = self.d.folder.fold
        lo: object = NOVALUE
        hi: object = NOVALUE
        r = self.d.resolve(t)
        if isinstance(r, ex.AggregationType):
            if r.kind == "ARRAY":
                lo = fold(r.low, lookup) if r.low is not None else NOVALUE
            else:
                lo = 1
            hi = fold(r.high, lookup) if r.high is not None else NOVALUE
        literal = fold(base, lookup)
        if isinstance(literal, list | str):
            lo, hi = 1, len(literal)
        # 12.3.1 a/c, 12.5.1 a/c: a positive integer; 12.6.1 b: an integer
        name = r.name if isinstance(r, ex.SimpleType) else ""
        bits = name in ("STRING", "BINARY")
        clause = "12.3.1 a/c" if name == "BINARY" else "12.5.1 a/c"
        for index in indexes:
            i = fold(index, lookup) if index is not None else NOVALUE
            if isinstance(i, float) and not i.is_integer():
                kind = "a positive integer" if bits else "an integer"
                cited = clause if bits else "12.6.1 b"
                self.error(pos, f"index {i} is not {kind} ({cited})", "value")
                continue
            if not isinstance(i, int | float) or isinstance(i, bool):
                continue
            i = int(i)
            if bits and i < 1:
                self.error(
                    pos, f"index {i} is not a positive integer ({clause})", "value"
                )
                continue
            below = isinstance(lo, int) and i < lo
            above = isinstance(hi, int) and not isinstance(hi, bool) and i > hi
            if below or above:
                shown_lo = lo if isinstance(lo, int) else "?"
                shown_hi = hi if isinstance(hi, int) else "?"
                self.error(
                    pos,
                    f"index {i} is outside the bounds [{shown_lo}:{shown_hi}]",
                    "value",
                )

    def pair(
        self,
        op: str,
        a: ex.TypeNode | None,
        b: ex.TypeNode | None,
        pos: int,
        shown: str | None = None,
    ) -> bool:
        """Report operands of kinds `op` never accepts; False if reported."""
        ka, kb = self.kinds(a), self.kinds(b)
        if ka is None or kb is None:
            return True
        if not any(_pair_ok(op, x, y) for x in ka for y in kb):
            self.error(
                pos,
                f"operator {shown or op} cannot combine {self.describe(a)} and "
                f"{self.describe(b)}",
            )
            return False
        return True

    def operand(self, node: ex.Expr, lookup: Lookup) -> ex.TypeNode | None:
        """An operand's type; a bare group reference is allowed here."""
        if isinstance(node, ex.GroupQualifier):
            return self.group(node.base, node.entity, node.pos, lookup)
        return self.expr(node, lookup)

    def agg_kind(self, t: ex.TypeNode | None) -> str | None:
        """`ARRAY`/`LIST`/`SET`/`BAG`/`AGGREGATE` of a definite aggregate."""
        if self.kinds(t) != _A:
            return None
        r = self.d.resolve(t)
        return r.kind if isinstance(r, ex.AggregationType) else None

    def either(self, a: ex.TypeNode | None, b: ex.TypeNode | None) -> bool:
        """12.11: compatible unless definitely neither way round."""
        return self.d.compatible(a, b) or self.d.compatible(b, a)

    def enum_type(self, t: ex.TypeNode | None) -> ex.EnumerationType | None:
        r = self.d.resolve(t)
        if isinstance(r, ex.NamedType):
            decl = self.d.types.get(r.name.upper())
            if decl is not None and isinstance(decl.underlying, ex.EnumerationType):
                return decl.underlying
        return None

    def compatibility(
        self, op: str, a: ex.TypeNode | None, b: ex.TypeNode | None, pos: int
    ) -> None:
        """Comparison operands of compatible types (12.2, 12.11)."""
        ordering = op in ("<", ">", "<=", ">=")
        for t in (a, b):
            e = self.enum_type(t)
            if ordering and e is not None and (e.extensible or e.based_on):
                self.error(
                    pos,
                    f"operator {op} orders {self.describe(t)}, an extensible "
                    "enumeration, whose items have no order (12.2.1.5)",
                )
                return
        ea, eb = self.enum_type(a), self.enum_type(b)
        if ea is not None and eb is not None:
            ra = self.d._enum_root(type_text(self.d.resolve(a)))
            rb = self.d._enum_root(type_text(self.d.resolve(b)))
            if ra != rb:
                self.error(
                    pos,
                    f"operator {op} compares the unrelated enumerations "
                    f"{self.describe(a)} and {self.describe(b)} (12.11)",
                )
            return
        if self.kinds(a) == _E and self.kinds(b) == _E and not self.either(a, b):
            self.error(
                pos,
                f"operator {op} compares {self.describe(a)} and "
                f"{self.describe(b)}, which are not compatible (12.11)",
            )
            return
        ka, kb = self.agg_kind(a), self.agg_kind(b)
        if ka is None or kb is None:
            return
        same = "AGGREGATE" in (ka, kb) or ka == kb or {ka, kb} <= {"BAG", "SET"}
        if not same or not self.either(self.d.element(a), self.d.element(b)):
            self.error(
                pos,
                f"operator {op} compares {self.describe(a)} and "
                f"{self.describe(b)}, which are not compatible (12.11)",
            )

    def aggregates(
        self, op: str, a: ex.TypeNode | None, b: ex.TypeNode | None, pos: int
    ) -> None:
        """Aggregate operand and result kinds (12.6.2-12.6.6, Tables 16-19)."""
        ka, kb = self.agg_kind(a), self.agg_kind(b)
        if ka is None and kb is None:
            return
        bag_set = {"BAG", "SET", "AGGREGATE"}
        # Elements that are entities are not judged: ISO's MIMs collect the
        # populations of unrelated entities into one SET OF GENERIC with `+`
        # (rule validate_dependently_instantiable_entity_data_types), which
        # 12.6.3 a/b read literally forbid, in every AP.
        ea, eb = self.d.element(a), self.d.element(b)
        either_elements = (
            self.kinds(ea) == _E and self.kinds(eb) == _E
        ) or self.either(ea, eb)
        what = {
            "*": "intersection (12.6.2, Table 16)",
            "-": "difference (12.6.4, Table 18)",
            "<=": "subset (12.6.5, Table 19)",
            ">=": "superset (12.6.6, Table 19)",
            "+": "union (12.6.3, Table 17)",
        }.get(op)
        if what is None:
            return
        shown = f"{self.describe(a)} {op} {self.describe(b)}"
        if op in ("*", "<=", ">="):
            if ka is None or kb is None:
                return  # a non-aggregate operand: `pair` judged it
            if ka not in bag_set or kb not in bag_set:
                self.error(pos, f"{shown}: {what} takes BAG and SET operands")
            elif not either_elements:
                self.error(pos, f"{shown}: {what} needs compatible elements")
            return
        if op == "-":
            if ka is None:
                return
            if ka not in bag_set or (kb is not None and kb not in bag_set):
                self.error(pos, f"{shown}: {what} takes BAG and SET operands")
            elif kb is not None and not either_elements:
                self.error(pos, f"{shown}: {what} needs compatible elements")
            elif kb is None and not self.either(b, self.d.element(a)):
                self.error(pos, f"{shown}: {what}: not an element of the aggregate")
            return
        # union: 12.6.3 d, one operand an element of the other's collection
        collections = {"BAG", "SET", "LIST", "AGGREGATE"}
        if ka in collections and self._element_of(b, a):
            return
        if kb in collections and self._element_of(a, b):
            return
        if ka is None or kb is None:
            self.error(pos, f"{shown}: {what}: not an element of the aggregate")
        elif not (
            (ka in bag_set and kb in collections)
            or (ka in ("LIST", "AGGREGATE") and kb in ("LIST", "AGGREGATE"))
        ):
            self.error(pos, f"{shown}: {what} has no such operands")
        elif not either_elements:
            self.error(pos, f"{shown}: {what} needs compatible elements")

    def _partial_names(self, node: ex.Expr, names: list[str]) -> bool:
        r"""Append the partial entities `node` builds; True if all are known.

        Entity constructors and group references (`x\e` is `e`'s partial
        value alone, 12.7.4) name their partial; anything else (a variable,
        a function result) contributes partials not known statically.
        """
        match node:
            case ex.BinaryOp(op="||", left=lhs, right=rhs):
                known = self._partial_names(lhs, names)
                return self._partial_names(rhs, names) and known
            case ex.Call(name=name):
                key = name.upper()
                if key in self.d.entities and not (
                    key in self.local_functions or key in self.d.functions
                ):
                    names.append(key)
                    return True
            case ex.GroupQualifier(entity=entity):
                names.append(entity.upper())
                return True
        return False

    def into(
        self,
        node: ex.Expr,
        formal: ex.TypeNode | None,
        pos: int,
        what: str,
        lookup: Lookup | None,
    ) -> None:
        """A constant value its declared type cannot hold.

        14.7: UNKNOWN is compatible with LOGICAL, not BOOLEAN (static types
        do not tell them apart, so only `UNKNOWN` itself, or a constant
        that is UNKNOWN, is judged); 8.1.3: a number folding to a fraction
        is no INTEGER (REAL to INTEGER is otherwise "not invalid", 13.3.2).
        Elements of an aggregate initializer are judged against the
        aggregate's element type.
        """
        r = self.d.resolve(formal)
        if isinstance(r, ex.AggregationType):
            if isinstance(node, ex.AggregateInit):
                for element, _ in node.elements:
                    self.into(element, r.element, pos, f"{what} (an element)", lookup)
            return
        if not isinstance(r, ex.SimpleType):
            return
        if r.name == "BOOLEAN" and self._is_unknown(node, lookup):
            self.error(pos, f"{what}: UNKNOWN is not a BOOLEAN value (14.7)")
        elif r.name == "INTEGER" and lookup is not None:
            v = self.d.folder.fold(node, lookup)
            if isinstance(v, float) and not v.is_integer():
                self.error(
                    pos,
                    f"{what}: {v} is not an INTEGER value (8.1.3)",
                    "value",
                )

    def _is_unknown(self, node: ex.Expr, lookup: Lookup | None, depth: int = 0) -> bool:
        """`node` is UNKNOWN: the literal, or a schema constant that is."""
        if isinstance(node, ex.Literal_):
            return node.kind == "logical" and node.value is None
        if isinstance(node, ex.Name) and depth < 8:
            key = node.name.upper()
            if lookup is not None and not isinstance(lookup(key), Unbound):
                return False  # a variable or local constant of that name
            c = self.d.constants.get(key)
            return c is not None and self._is_unknown(c.value, None, depth + 1)
        return False

    def complex_value(self, node: ex.Expr, pos: int, what: str) -> None:
        """13.3.2: a constructed value that is no valid complex instance.

        Such a value (Annex B) "cannot be assigned to parameters or
        variables, nor can [it] be passed as actual parameters". Only values
        built entirely from constructors, group references and `||` are
        judged; a duplicate partial is 12.10's error, reported there.
        """
        if isinstance(node, ex.GroupQualifier):
            return  # a bare group reference: 12.7.4's error, reported there
        names: list[str] = []
        if not self._partial_names(node, names) or len(set(names)) < len(names):
            return
        why = self.d.invalid_complex(names)
        if why is not None:
            self.error(
                pos,
                f"{what}: not a valid complex entity instance ({why}; 13.3.2, Annex B)",
                "illegal",
            )

    def partials(self, left: ex.Expr, right: ex.Expr, pos: int) -> None:
        """12.10: a partial entity occurs once in one level of `||`."""
        if self._in_concat:
            return  # judged at the outermost `||`
        names: list[str] = []
        self._partial_names(left, names)
        self._partial_names(right, names)
        for key in sorted({n for n in names if names.count(n) > 1}):
            self.error(
                pos,
                f"{key.lower()} occurs twice in one complex entity instance "
                "construction (12.10)",
                "illegal",
            )

    def _element_of(self, e: ex.TypeNode | None, agg: ex.TypeNode | None) -> bool:
        """`e` may be an element of `agg` (12.6.3 d): unless definitely not."""
        element = self.d.element(agg)
        return element is None or self.either(e, element)

    def binary(
        self, op: str, left: ex.Expr, right: ex.Expr, pos: int, lookup: Lookup
    ) -> ex.TypeNode | None:
        if op == "||":
            outer, self._in_concat = self._in_concat, True
            try:
                a, b = self.operand(left, lookup), self.operand(right, lookup)
            finally:
                self._in_concat = outer
        elif op in ("=", "<>"):
            a, b = self.operand(left, lookup), self.operand(right, lookup)
        else:
            a, b = self.expr(left, lookup), self.expr(right, lookup)
        if self.pair(op, a, b, pos):
            if op in ("=", "<>", ":=:", ":<>:", "<", ">") or (
                op in ("<=", ">=") and self.agg_kind(a) is None
            ):
                self.compatibility(op, a, b, pos)
            elif op == "IN" and self.agg_kind(b) is not None:
                element = self.d.element(b)
                if not self.either(a, element):
                    self.error(
                        pos,
                        f"IN: {self.describe(a)} is not compatible with the "
                        f"elements of {self.describe(b)} (12.2.3)",
                    )
            self.aggregates(op, a, b, pos)
        if op == "||":
            self.partials(left, right, pos)
        if op in ("/", "DIV", "MOD"):
            divisor = self.d.folder.fold(right, lookup)
            if _is_number(divisor) and divisor == 0:
                self.error(pos, f"division by zero ({op} by a constant 0)", "value")
        if op in _LOGICAL_OPS or op in _RELATIONAL:
            return LOGICAL
        ka, kb = self.kinds(a), self.kinds(b)
        if op in ("DIV", "MOD"):
            return INTEGER
        if op == "/":
            return REAL
        if op == "||":
            return None
        if ka == _A:
            return a
        if kb == _A and op == "+":
            return b
        if ka == _N and kb == _N:
            return NUMBER if op == "**" else _numeric_result(a, b)
        if ka == kb == _S:
            return STRING
        if ka == kb == _B:
            return BINARY
        return None


def _labels(
    formal: ex.TypeNode, actual: ex.TypeNode | None, decls: Declarations
) -> Iterable[tuple[str, ex.TypeNode | None]]:
    """Generic labels bound by passing `actual` for `formal`."""
    if isinstance(formal, ex.GenericType) and formal.label:
        yield formal.label.upper(), actual
    elif isinstance(formal, ex.AggregationType):
        if formal.label:
            yield formal.label.upper(), actual
        yield from _labels(formal.element, decls.element(actual), decls)


def _instantiate(
    result: ex.TypeNode,
    formals: list[ex.TypeNode],
    actuals: list[ex.TypeNode | None],
    decls: Declarations,
) -> ex.TypeNode | None:
    """A function's result type with its generic labels bound by the call."""
    bound: dict[str, ex.TypeNode | None] = {}
    for f, a in zip(formals, actuals, strict=True):
        for label, t in _labels(f, a, decls):
            bound.setdefault(label, t)

    def subst(node: ex.TypeNode) -> ex.TypeNode | None:
        match node:
            case ex.GenericType(label=label):
                return bound.get(label.upper()) if label else None
            case ex.AggregationType(element=element, label=label):
                if label and label.upper() in bound:
                    return bound[label.upper()]
                inner = subst(element)
                # The source text names the unbound labels: drop it so that
                # messages show the bound type (`SET OF point`).
                return dataclasses.replace(
                    node, element=inner or ANY, label=None, text=""
                )
        return node

    return subst(result)
