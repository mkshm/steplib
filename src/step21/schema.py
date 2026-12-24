"""An EXPRESS (ISO 10303-11) schema model for validating Part 21 data.

`Schema.from_express` parses EXPRESS with `step21.express` (the full 2004
grammar) and exposes what Part 21 validation needs: entities (supertypes,
`ABSTRACT`, supertype expressions, explicit attributes with their types and
optionality, redeclarations, `DERIVE`, `INVERSE` and `UNIQUE` clauses, WHERE
rules), defined types (aliases, `SELECT` and `ENUMERATION` including the 2004
extensible/`BASED_ON` forms, domain rules), and the schema's constants,
functions, procedures, global rules and `SUBTYPE_CONSTRAINT`s as syntax trees.
`Schema.check` reports syntax and unresolved-reference problems.

Expressions are kept as text and trees; they are not evaluated here
(`step21.where` evaluates a subset of WHERE rules).

Build a schema programmatically with `Schema`, or read one from an EXPRESS file
with `load_express` / `Schema.from_express` (for example the AP242 long form).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from . import express as ex
from ._typing import StrPath, TextReader
from .express_check import check_semantics

__all__ = [
    "AggregateType",
    "AttributeDef",
    "Category",
    "DerivedAttribute",
    "EntityDef",
    "InverseAttribute",
    "Redeclaration",
    "Schema",
    "TypeDef",
    "TypeRef",
    "UniqueConstraint",
    "WhereRule",
    "load_express",
]

#: Coarse value category of an EXPRESS type, as used by the validator.
type Category = Literal[
    "int",
    "real",
    "str",
    "bool",
    "logical",
    "binary",
    "entity",
    "enum",
    "select",
    "aggregate",
    "unknown",
]

# Primitive EXPRESS types mapped to a coarse value category used by the
# validator.  Everything else resolves through named TYPE/ENTITY declarations.
_SIMPLE: dict[str, Category] = {
    "INTEGER": "int",
    "REAL": "real",
    "NUMBER": "real",
    "STRING": "str",
    "BOOLEAN": "bool",
    "LOGICAL": "logical",
    "BINARY": "binary",
}
# Parses one aggregate layer: kind, optional [lo:hi] bounds, UNIQUE / OPTIONAL
# element qualifiers, and the element type text (which may itself be aggregate).
_AGG_FULL = re.compile(
    r"^(LIST|SET|ARRAY|BAG)\s*"
    r"(?:\[\s*([^:\]]+?)\s*:\s*([^\]]+?)\s*\]\s*)?"
    r"OF\s+"
    r"(UNIQUE\s+)?"
    r"(OPTIONAL\s+)?"
    r"(.+)$",
    re.IGNORECASE | re.DOTALL,
)


class AggregateType(NamedTuple):
    """Parsed bounds and kind of one aggregate layer.

    Attributes:
        kind: `"LIST"`, `"SET"`, `"ARRAY"` or `"BAG"`.
        lo: Lower bound, or `None` when unbounded (`?`) or a non-numeric
            expression that cannot be evaluated.
        hi: Upper bound, with the same convention as `lo`.
        unique: Whether the aggregate is declared `UNIQUE`.
        element_optional: Whether elements are declared `OPTIONAL`.
        element_text: The raw element type text (may itself be aggregate).
    """

    kind: str
    lo: int | None
    hi: int | None
    unique: bool
    element_optional: bool
    element_text: str


def _parse_bound(text: str | None) -> int | None:
    if not text:
        return None
    text = text.strip()
    if text == "?":
        return None
    try:
        return int(text)
    except ValueError:
        return None  # an expression bound (e.g. a derived value)


@dataclass(frozen=True, slots=True)
class TypeRef:
    """A reference to an EXPRESS type as written in an attribute declaration.

    Attributes:
        text: The raw type text, e.g. `"LIST [1:?] OF point"`.
    """

    text: str

    def _agg(self) -> re.Match[str] | None:
        return _AGG_FULL.match(self.text.strip())

    @property
    def is_aggregate(self) -> bool:
        """Whether the outermost type is LIST/SET/ARRAY/BAG."""
        return self._agg() is not None

    @property
    def aggregate(self) -> AggregateType | None:
        """The parsed outermost aggregate (kind + bounds), or `None`."""
        m = self._agg()
        if not m:
            return None
        return AggregateType(
            kind=m.group(1).upper(),
            lo=_parse_bound(m.group(2)),
            hi=_parse_bound(m.group(3)),
            unique=bool(m.group(4)),
            element_optional=bool(m.group(5)),
            element_text=m.group(6).strip(),
        )

    @property
    def element(self) -> TypeRef | None:
        """The element type (for aggregates), possibly aggregate itself."""
        agg = self.aggregate
        return TypeRef(agg.element_text) if agg else None

    @property
    def name(self) -> str:
        """The leaf type name (aggregate layers unwrapped), upper-cased."""
        ref = self
        agg = ref.aggregate
        while agg is not None:
            ref = TypeRef(agg.element_text)
            agg = ref.aggregate
        inner = re.sub(r"^OPTIONAL\s+", "", ref.text.strip(), flags=re.IGNORECASE)
        return inner.split()[0].rstrip(";").upper() if inner else ""

    @property
    def node(self) -> ex.TypeNode | None:
        """The parsed type (`step21.express` syntax tree), or None if invalid."""
        return ex.parse_type(self.text)


@dataclass(frozen=True, slots=True)
class AttributeDef:
    """One explicit attribute of an entity.

    Attributes:
        name: The attribute name as declared.
        type: The declared type.
        optional: Whether the attribute is `OPTIONAL` (may be `$`).
        declaring: Upper-cased name of the entity that declares it.
    """

    name: str
    type: TypeRef
    optional: bool = False
    declaring: str = ""


#: A `SELF\super.attr : newtype;` redeclaration: (base attribute name, new
#: type, optional). Applied when attributes are flattened so the tighter
#: type/bounds take effect.
type Redeclaration = tuple[str, TypeRef, bool]

#: A WHERE rule as (label, expression text).
type WhereRule = tuple[str, str]


@dataclass(frozen=True, slots=True)
class DerivedAttribute:
    r"""An attribute in a `DERIVE` clause.

    Attributes:
        name: The attribute name (the new name for `RENAMED`).
        type: The declared type.
        expression: The derivation expression's text.
        redeclares: `(ENTITY, attr)` when this is `SELF\\entity.attr := ...`,
            i.e. an inherited explicit attribute redeclared as derived — its
            Part 21 value must then be written as `*`.
    """

    name: str
    type: TypeRef
    expression: str = ""
    redeclares: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class InverseAttribute:
    """An attribute in an `INVERSE` clause.

    `inv : SET [lo:hi] OF entity FOR attribute;` - the instances of `entity`
    referencing this one through `attribute` must number between `lo` and
    `hi`. Without `SET`/`BAG` exactly one is required.

    Attributes:
        name: The inverse attribute name.
        entity: Upper-cased referencing entity.
        attribute: The referencing attribute's name.
        aggregate: `"SET"`, `"BAG"` or None (exactly one).
        lo: Lower bound (0 when unbounded below).
        hi: Upper bound, or None for `?`/unknown.
        redeclares: `(ENTITY, inv)` when redeclaring an inherited inverse.
    """

    name: str
    entity: str
    attribute: str
    aggregate: Literal["SET", "BAG"] | None = None
    lo: int = 1
    hi: int | None = 1
    redeclares: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class UniqueConstraint:
    r"""A `UNIQUE` clause rule.

    Attributes:
        label: The rule label (`UR<n>` when not given).
        attributes: `(ENTITY or None, attr)` - the entity qualifies a
            `SELF\\entity.attr` reference.
    """

    label: str
    attributes: tuple[tuple[str | None, str], ...]


@dataclass(slots=True)
class EntityDef:
    r"""An ENTITY declaration.

    Attributes:
        name: The entity name, upper-cased.
        supertypes: Upper-cased names from `SUBTYPE OF (...)`.
        attributes: The entity's own explicit attributes, in order.
        abstract: Whether the entity is `ABSTRACT` (or `ABSTRACT SUPERTYPE`).
        redeclarations: Inherited attributes this entity retypes.
        where_rules: WHERE rules declared on this entity.
        derived: `DERIVE` clause attributes.
        inverses: `INVERSE` clause attributes.
        uniques: `UNIQUE` clause rules.
        supertype_expr: The `SUPERTYPE OF (...)` constraint, as a syntax tree.
        renames: `RENAMED` redeclarations: new upper-cased name ->
            `(SUPERTYPE, ORIGINAL)` from `SELF\supertype.original RENAMED new`.
    """

    name: str
    supertypes: list[str] = field(default_factory=list)
    attributes: list[AttributeDef] = field(default_factory=list)
    abstract: bool = False
    redeclarations: list[Redeclaration] = field(default_factory=list)
    where_rules: list[WhereRule] = field(default_factory=list)
    derived: list[DerivedAttribute] = field(default_factory=list)
    inverses: list[InverseAttribute] = field(default_factory=list)
    uniques: list[UniqueConstraint] = field(default_factory=list)
    supertype_expr: ex.SupertypeExpr | None = None
    renames: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(slots=True)
class TypeDef:
    """A TYPE declaration.

    Attributes:
        name: The type name, upper-cased.
        kind: `"select"`, `"enum"` or `"alias"`.
        members: Upper-cased SELECT items or enumeration items declared here
            (for `BASED_ON` types, the `WITH` additions).
        alias: The underlying type, for `"alias"` kinds.
        extensible: `EXTENSIBLE` select or enumeration.
        generic_entity: `GENERIC_ENTITY` select (entity items only).
        based_on: The extended type for `BASED_ON`, upper-cased.
        where_rules: The type's domain rules.
    """

    name: str
    kind: Literal["select", "enum", "alias"]
    members: list[str] = field(default_factory=list)
    alias: TypeRef | None = None
    extensible: bool = False
    generic_entity: bool = False
    based_on: str | None = None
    where_rules: list[WhereRule] = field(default_factory=list)


# --- building from the syntax tree ------------------------------------------


def _int_bound(expr: ex.Expr | None) -> int | None:
    """An integer literal bound, else None (`?` or an expression)."""
    if isinstance(expr, ex.Literal_) and expr.kind == "int":
        return int(expr.value) if isinstance(expr.value, int) else None
    if (
        isinstance(expr, ex.UnaryOp)
        and expr.op == "-"
        and isinstance(expr.operand, ex.Literal_)
        and isinstance(expr.operand.value, int)
        and not isinstance(expr.operand.value, bool)
    ):
        return -expr.operand.value
    return None


def _redeclares(ref: ex.AttrRef) -> tuple[str, str] | None:
    return (ref.entity.upper(), ref.name) if ref.entity else None


def _entity_def(decl: ex.EntityDecl) -> EntityDef:
    name = decl.name.upper()
    attributes: list[AttributeDef] = []
    redeclarations: list[Redeclaration] = []
    for group in decl.explicit:
        tref = TypeRef(group.type.text)
        for a in group.names:
            # "SELF\super.attr : type" retypes an inherited attribute rather
            # than adding a slot, so it is kept as an override.
            if a.entity is not None:
                redeclarations.append((a.name, tref, group.optional))
            else:
                attributes.append(AttributeDef(a.name, tref, group.optional, name))
    inverses = []
    for inv in decl.inverse:
        lo: int
        hi: int | None
        if inv.aggregate is None:
            lo, hi = 1, 1
        else:
            low = _int_bound(inv.low)
            lo, hi = (low if low is not None else 0), _int_bound(inv.high)
        inverses.append(
            InverseAttribute(
                inv.target.visible_name,
                inv.entity.upper(),
                inv.attribute,
                inv.aggregate,
                lo,
                hi,
                _redeclares(inv.target),
            )
        )
    return EntityDef(
        name=name,
        supertypes=[s.upper() for s in decl.subtype_of],
        attributes=attributes,
        abstract=decl.abstract,
        redeclarations=redeclarations,
        where_rules=[(r.label, r.text) for r in decl.where],
        derived=[
            DerivedAttribute(
                d.target.visible_name,
                TypeRef(d.type.text),
                d.text,
                _redeclares(d.target),
            )
            for d in decl.derived
        ],
        inverses=inverses,
        uniques=[
            UniqueConstraint(
                u.label,
                tuple(
                    (a.entity.upper() if a.entity else None, a.name)
                    for a in u.attributes
                ),
            )
            for u in decl.unique
        ],
        supertype_expr=decl.supertype_of,
        renames={
            ref.renamed.upper(): (ref.entity.upper(), ref.name.upper())
            for ref in (
                *(a for g in decl.explicit for a in g.names),
                *(d.target for d in decl.derived),
                *(i.target for i in decl.inverse),
            )
            if ref.renamed and ref.entity
        },
    )


def _type_def(decl: ex.TypeDecl) -> TypeDef:
    name = decl.name.upper()
    where = [(r.label, r.text) for r in decl.where]
    u = decl.underlying
    if isinstance(u, ex.SelectType):
        return TypeDef(
            name,
            "select",
            [i.upper() for i in u.items],
            extensible=u.extensible,
            generic_entity=u.generic_entity,
            based_on=u.based_on.upper() if u.based_on else None,
            where_rules=where,
        )
    if isinstance(u, ex.EnumerationType):
        return TypeDef(
            name,
            "enum",
            [i.upper() for i in u.items],
            extensible=u.extensible,
            based_on=u.based_on.upper() if u.based_on else None,
            where_rules=where,
        )
    return TypeDef(name, "alias", alias=TypeRef(u.text), where_rules=where)


def _roots(file: ex.ExpressFile, name: str | None) -> list[ex.SchemaDecl]:
    """The schema `name`, or the schemas no other schema interfaces.

    All schemas if every one is interfaced (a cycle): that is ambiguous.
    """
    if name is not None:
        chosen = file.schema(name)
        return [chosen] if chosen is not None else []
    used = {spec.schema.upper() for s in file.schemas for spec in s.interfaces}
    return [s for s in file.schemas if s.name.upper() not in used] or list(file.schemas)


def _interfaced(
    file: ex.ExpressFile, root: ex.SchemaDecl
) -> tuple[frozenset[str], frozenset[str]]:
    """The entities `root` declares or `USE`s, and those it only `REFERENCE`s.

    Declared or `USE`d entities can be instantiated independently (Part 11
    11.1, 11.3, Annex C); `REFERENCE`d (11.2) and implicitly interfaced ones
    (11.4) only to be used by another instance. The first set has both the
    `AS` aliases and the declared names; the second, the aliases.
    """
    visible = ex._exported(file)  # a source's REFERENCEs do not chain (11.3)
    used = set(root.entities)
    referenced: set[str] = set()
    for spec in root.interfaces:
        source = file.schema(spec.schema)
        if source is None:
            continue  # unknown source: what it brings is unknown
        available = visible[id(source)].entities
        pairs = (
            [(n.upper(), (a or n).upper()) for n, a in spec.items]
            if spec.items
            else [(key, key) for key in available]
        )
        for original, alias in pairs:
            decl = available.get(original)
            if decl is None:
                continue
            if spec.kind == "USE":
                used.update((alias, decl.name.upper()))
            else:
                referenced.add(alias)
    return frozenset(used), frozenset(referenced - used)


def _schema_order(file: ex.ExpressFile, name: str | None) -> list[ex.SchemaDecl]:
    """The schemas whose declarations make up the result, most important first.

    `name` selects a schema; otherwise the schemas no other schema interfaces
    are the roots (all of them if that is ambiguous). Interfaced schemas
    follow, so their declarations are reachable (implicit interfacing).
    """
    roots = _roots(file, name)
    order: list[ex.SchemaDecl] = []
    queue = list(roots)
    while queue:
        s = queue.pop(0)
        if any(s is o for o in order):
            continue
        order.append(s)
        for spec in s.interfaces:
            source = file.schema(spec.schema)
            if source is not None:
                queue.append(source)
    return order


def _merge[T](target: dict[str, T], source: Mapping[str, T]) -> None:
    for key, value in source.items():
        target.setdefault(key, value)


def _aliases(schemas: Iterable[ex.SchemaDecl]) -> dict[str, str]:
    """`USE/REFERENCE FROM s (x AS y)` renames: original name -> alias."""
    return {
        n.upper(): a.upper()
        for s in schemas
        for spec in s.interfaces
        for n, a in spec.items
        if a
    }


class Schema:
    """A collection of entity and type definitions used for validation.

    Attributes:
        name: The schema name (from `SCHEMA name;`), or `""`.
        entities: Entity definitions keyed by upper-cased name.
        types: Type definitions keyed by upper-cased name.
        constants: Constant declarations (syntax trees) by upper-cased name.
        functions: Function declarations by upper-cased name.
        procedures: Procedure declarations by upper-cased name.
        rules: Global rule declarations by upper-cased name.
        subtype_constraints: `SUBTYPE_CONSTRAINT` declarations by name.
        express: The parsed source, when built by `from_express`.
        issues: Syntax and duplicate-declaration problems found while
            parsing (each skipped one declaration); see also `check`.
        unloaded_extensions: Types extended (`BASED_ON`) by schemas of the
            source file that were not loaded (see `from_express`'s `schema`).
        reference_only: Entities the governing schema interfaces only by
            `REFERENCE FROM` (upper-cased, under their `AS` aliases): an
            instance of these alone must be used by another instance.
        independent: Entities the governing schema declares or `USE`s
            (upper-cased, aliases and declared names): an instance with none
            of them (only `REFERENCE`d or implicitly interfaced entities,
            Annex C) must be used by another instance. None when no single
            schema governs (or the schema was built programmatically).
    """

    def __init__(
        self,
        entities: Mapping[str, EntityDef] | None = None,
        types: Mapping[str, TypeDef] | None = None,
        name: str = "",
        *,
        constants: Mapping[str, ex.ConstantDecl] | None = None,
        functions: Mapping[str, ex.FunctionDecl] | None = None,
        procedures: Mapping[str, ex.ProcedureDecl] | None = None,
        rules: Mapping[str, ex.RuleDecl] | None = None,
        subtype_constraints: Mapping[str, ex.SubtypeConstraintDecl] | None = None,
        express: ex.ExpressFile | None = None,
    ) -> None:
        """Build a schema from definitions keyed by upper-cased name.

        Args:
            entities: Entity definitions.
            types: Type definitions.
            name: The schema name.
            constants: Constant declarations.
            functions: Function declarations.
            procedures: Procedure declarations.
            rules: Global rule declarations.
            subtype_constraints: `SUBTYPE_CONSTRAINT` declarations.
            express: The parsed source the schema came from.
        """
        self.name = name
        self.entities: dict[str, EntityDef] = dict(entities or {})
        self.types: dict[str, TypeDef] = dict(types or {})
        self.constants: dict[str, ex.ConstantDecl] = dict(constants or {})
        self.functions: dict[str, ex.FunctionDecl] = dict(functions or {})
        self.procedures: dict[str, ex.ProcedureDecl] = dict(procedures or {})
        self.rules: dict[str, ex.RuleDecl] = dict(rules or {})
        self.subtype_constraints: dict[str, ex.SubtypeConstraintDecl] = dict(
            subtype_constraints or {}
        )
        self.express = express
        self.issues: list[ex.ExpressIssue] = list(express.issues) if express else []
        self.unloaded_extensions: frozenset[str] = frozenset()
        self.reference_only: frozenset[str] = frozenset()
        self.independent: frozenset[str] | None = None
        self._root: str | None = None
        self._pool: frozenset[str] | None = None
        self._flat_cache: dict[str, list[AttributeDef] | None] = {}
        self._closure_cache: dict[str, frozenset[str]] = {}
        self._where_cache: dict[str, list[tuple[str, str, str]]] = {}
        self._select_entities: dict[str, frozenset[str]] | None = None
        self._membership_cache: dict[str, frozenset[str]] = {}
        self._domain_cache: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self._enum_cache: dict[str, frozenset[str]] = {}
        self._check_cache: list[ex.ExpressIssue] | None = None

    # -- construction ----------------------------------------------------
    @classmethod
    def from_express(cls, text: str, *, schema: str | None = None) -> Schema:
        """Parse EXPRESS source text.

        Parsing is tolerant: a declaration with a syntax error is skipped and
        reported in `issues`. Declarations outside any `SCHEMA` block are read
        as an unnamed schema.

        Args:
            text: EXPRESS source, e.g. the contents of a long-form `.exp`.
            schema: For a file with several schemas, the one to load (its
                `USE`/`REFERENCE FROM` sources are included). By default the
                schemas no other schema interfaces are loaded.

        Returns:
            The schema.
        """
        file = ex.parse_express(text)
        order = _schema_order(file, schema)
        entities: dict[str, EntityDef] = {}
        types: dict[str, TypeDef] = {}
        constants: dict[str, ex.ConstantDecl] = {}
        functions: dict[str, ex.FunctionDecl] = {}
        procedures: dict[str, ex.ProcedureDecl] = {}
        rules: dict[str, ex.RuleDecl] = {}
        constraints: dict[str, ex.SubtypeConstraintDecl] = {}
        for s in order:  # earlier (root) schemas win on name clashes
            for key, e in s.entities.items():
                entities.setdefault(key, _entity_def(e))
            for key, t in s.types.items():
                types.setdefault(key, _type_def(t))
            _merge(constants, s.constants)
            _merge(functions, s.functions)
            _merge(procedures, s.procedures)
            _merge(rules, s.rules)
            _merge(constraints, s.subtype_constraints)
        for original, alias in _aliases(order).items():  # USE FROM s (x AS y)
            if original in entities:
                entities.setdefault(alias, entities[original])
            if original in types:
                types.setdefault(alias, types[original])
        name = next((s.name for s in order if s.name), "")
        result = cls(
            entities=entities,
            types=types,
            name=name,
            constants=constants,
            functions=functions,
            procedures=procedures,
            rules=rules,
            subtype_constraints=constraints,
            express=file,
        )
        # Extensions declared in schemas of the file that were not loaded.
        loaded = {id(s) for s in order}
        result.unloaded_extensions = frozenset(
            u.based_on.upper()
            for s in file.schemas
            if id(s) not in loaded
            for t in s.types.values()
            if isinstance(u := t.underlying, ex.SelectType | ex.EnumerationType)
            and u.based_on
        )
        roots = _roots(file, schema)
        if len(roots) == 1:  # several roots: no governing schema to judge by
            result.independent, result.reference_only = _interfaced(file, roots[0])
            if roots[0].interfaces:
                result._root = roots[0].name
        return result

    def in_pool(self, entity: str) -> bool:
        """Report whether an entity is in the governing schema's entity pool.

        The pool (Annex C) is what the schema declares, interfaces, and
        interfaces implicitly (supertypes, attribute types and so on, Part 11
        11.4) - the long form's entities. Subtypes of interfaced entities are
        not in it unless interfaced themselves. Without a governing schema
        that has interfaces, every known entity is.

        Args:
            entity: An entity name (case-insensitive; an `AS` alias too).

        Returns:
            True if in the pool.
        """
        e = self.entities.get(entity.upper())
        if e is None:
            return False
        if self._root is None or self.express is None:
            return True
        if self._pool is None:
            from .express_longform import long_form  # here: import cycle

            self._pool = frozenset(long_form(self.express, self._root).entities)
        return e.name in self._pool

    def check(self) -> list[ex.ExpressIssue]:
        """Check the source: syntax, references, legality and types.

        Runs Part 11 *reference checking* (every type, entity, attribute,
        function, procedure and variable used must resolve), then the
        legality rules and *type checking* of `step21.express_check`
        (only definite errors; see `check_legality` / `check_types`).

        Returns:
            The issues (`code` `"syntax"`, `"duplicate"`, `"reserved"`,
            `"unresolved"`, `"illegal"` or `"type"`), in source order; empty
            for a schema built programmatically.
        """
        if self._check_cache is None:
            found: list[ex.ExpressIssue] = list(self.issues)
            if self.express is not None:
                found += ex.check_references(self.express)
                found += check_semantics(self.express)
            self._check_cache = sorted(found, key=lambda i: (i.line, i.column))
        return list(self._check_cache)

    # -- queries ---------------------------------------------------------
    def has_entity(self, keyword: str) -> bool:
        """Report whether the schema declares entity `keyword`.

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            True if declared.
        """
        return keyword.upper() in self.entities

    def entity(self, keyword: str) -> EntityDef | None:
        """Look up an entity definition.

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            The definition, or `None` if undeclared.
        """
        return self.entities.get(keyword.upper())

    def own_attributes(self, keyword: str) -> list[AttributeDef] | None:
        """Return an entity's own (non-inherited) explicit attributes.

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            The attributes, or `None` if the entity is undeclared.
        """
        ent = self.entity(keyword)
        return ent.attributes if ent else None

    def supertype_closure(self, keyword: str) -> frozenset[str]:
        """Return all type names `keyword` is a member of (itself + supertypes).

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            Upper-cased names, including `keyword` itself.
        """
        key = keyword.upper()
        if key in self._closure_cache:
            return self._closure_cache[key]
        out: set[str] = set()
        stack = [key]
        while stack:
            k = stack.pop()
            if k in out:
                continue
            out.add(k)
            ent = self.entities.get(k)
            if ent:
                stack.extend(ent.supertypes)
        frozen = frozenset(out)
        self._closure_cache[key] = frozen
        return frozen

    def _build_select_entities(self) -> dict[str, frozenset[str]]:
        """Map each SELECT type to the entity names it admits.

        Nested SELECTs are expanded, so TYPEOF can include SELECT memberships.
        """
        raw = {
            name: set(td.members)
            for name, td in self.types.items()
            if td.kind == "select"
        }
        result: dict[str, frozenset[str]] = {}
        for sel, members in raw.items():
            ents: set[str] = set()
            stack = list(members)
            seen: set[str] = set()
            while stack:
                m = stack.pop()
                if m in seen:
                    continue
                seen.add(m)
                if m in raw:  # nested SELECT
                    stack.extend(raw[m])
                elif m in self.entities:
                    ents.add(m)
            result[sel] = frozenset(ents)
        self._select_entities = result
        return result

    def type_memberships(self, keyword: str) -> frozenset[str]:
        """Return every type name an instance of `keyword` belongs to.

        This is its entity supertype closure plus every SELECT type that admits
        it — the set `TYPEOF` returns.

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            Upper-cased entity and SELECT type names.
        """
        key = keyword.upper()
        if key in self._membership_cache:
            return self._membership_cache[key]
        selects = self._select_entities
        if selects is None:
            selects = self._build_select_entities()
        closure = self.supertype_closure(key)
        names = set(closure)
        for sel, ents in selects.items():
            if ents & closure:
                names.add(sel)
        frozen = frozenset(names)
        self._membership_cache[key] = frozen
        return frozen

    def where_rules_for(self, keyword: str) -> list[tuple[str, str, str]]:
        """Return every WHERE rule applying to `keyword` (own + inherited).

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            `(owner_entity, label, expression_text)` tuples.
        """
        key = keyword.upper()
        if key in self._where_cache:
            return self._where_cache[key]
        rules: list[tuple[str, str, str]] = []
        for anc in self.supertype_closure(key):
            ent = self.entities.get(anc)
            if ent:
                rules.extend((anc, label, text) for label, text in ent.where_rules)
        self._where_cache[key] = rules
        return rules

    def flat_attributes(self, keyword: str) -> list[AttributeDef] | None:
        """Return all attributes of `keyword`, inherited included, in Part 21 order.

        Attributes are collected by a depth-first, left-to-right walk of the
        supertype DAG, listing each entity's own explicit attributes the first
        time that entity is reached (parents before children). Under multiple
        inheritance a shared ancestor therefore contributes its attributes once
        — the ordering STEP uses to lay out an instance's parameters.

        Args:
            keyword: Entity name (case-insensitive).

        Returns:
            The attributes, or `None` if the entity or any supertype is unknown
            (so arity cannot be trusted).
        """
        key = keyword.upper()
        if key in self._flat_cache:
            return self._flat_cache[key]
        overrides: list[Redeclaration] = []
        attrs = self._collect(key, set(), overrides)
        if attrs is not None and overrides:
            attrs = self._apply_overrides(attrs, overrides)
        self._flat_cache[key] = attrs
        return attrs

    def _collect(
        self, key: str, visited: set[str], overrides: list[Redeclaration]
    ) -> list[AttributeDef] | None:
        if key in visited:
            return []  # already contributed (diamond)
        visited.add(key)
        ent = self.entities.get(key)
        if ent is None:
            return None  # unknown supertype -> unresolvable
        attrs: list[AttributeDef] = []
        for sup in ent.supertypes:
            sub = self._collect(sup, visited, overrides)
            if sub is None:
                return None
            attrs.extend(sub)
        attrs.extend(ent.attributes)
        overrides.extend(ent.redeclarations)  # subtype overrides come later
        return attrs

    @staticmethod
    def _apply_overrides(
        attrs: list[AttributeDef], overrides: list[Redeclaration]
    ) -> list[AttributeDef]:
        """Replace inherited attributes' types with their redeclarations."""
        index = {a.name: i for i, a in enumerate(attrs)}
        out = list(attrs)
        for base, tref, optional in overrides:
            i = index.get(base)
            if i is not None:
                old = out[i]
                # 9.2.3.4: a redeclaration may make an OPTIONAL attribute
                # mandatory (never the reverse: express_check flags that)
                out[i] = AttributeDef(
                    old.name, tref, optional and old.optional, old.declaring
                )
        return out

    # -- type domains (used by value checking) -----------------------------
    def entity_closure(self, keywords: Iterable[str]) -> frozenset[str] | None:
        """The entity types an instance with these records belongs to.

        Args:
            keywords: The instance's record keywords (one for a simple
                instance, several for a complex one).

        Returns:
            The union of the supertype closures, or None if any keyword or
            any of their supertypes is not an entity of this schema (so the
            instance cannot be judged).
        """
        out: set[str] = set()
        for kw in keywords:
            key = kw.upper()
            if key not in self.entities:
                return None
            out |= self.supertype_closure(key)
        if not out <= self.entities.keys():
            return None
        return frozenset(out)

    def related_types(self, name: str) -> list[TypeDef]:
        """`name` plus the types it is BASED_ON and the types BASED_ON it.

        An extensible type's domain includes its extensions (transitively);
        an extension's domain includes its base.

        Args:
            name: A select or enumeration type's name (case-insensitive).

        Returns:
            The type itself first (if declared), then its bases, then its
            extensions.
        """
        name = name.upper()
        found: list[TypeDef] = []
        seen: set[str] = set()
        up: TypeDef | None = self.types.get(name)
        while up is not None and up.name not in seen:  # bases
            seen.add(up.name)
            found.append(up)
            up = self.types.get(up.based_on) if up.based_on else None
        down = [name]
        while down:  # extensions (transitively)
            base = down.pop()
            for td in self.types.values():
                if td.based_on == base and td.name not in seen:
                    seen.add(td.name)
                    found.append(td)
                    down.append(td.name)
        return found

    def select_domain(self, name: str) -> tuple[frozenset[str], frozenset[str]]:
        """What a SELECT type admits, through nested selects and extensions.

        Args:
            name: The SELECT type's name (case-insensitive).

        Returns:
            `(entities, defined_types)`: entity names an instance may be of,
            and non-SELECT defined type names a typed value may carry. A
            defined type whose underlying type is an entity also adds that
            entity.
        """
        key = name.upper()
        cached = self._domain_cache.get(key)
        if cached is not None:
            return cached
        entities: set[str] = set()
        defined: set[str] = set()
        seen: set[str] = set()
        stack = [key]
        while stack:
            sel = stack.pop()
            if sel in seen:
                continue
            seen.add(sel)
            for td in self.related_types(sel):
                for item in td.members:
                    if item in self.entities:
                        entities.add(item)
                    elif item in self.types:
                        sub = self.types[item]
                        if sub.kind == "select":
                            stack.append(item)
                        else:
                            defined.add(item)
                            target = sub.alias.name if sub.alias else ""
                            if target in self.entities:
                                entities.add(target)
        result = (frozenset(entities), frozenset(defined))
        self._domain_cache[key] = result
        return result

    def enum_items(self, name: str) -> frozenset[str]:
        """The upper-cased items of an enumeration type, extensions included.

        Args:
            name: The enumeration type's name (case-insensitive).

        Returns:
            The items (empty for an unknown or non-enumeration type).
        """
        key = name.upper()
        cached = self._enum_cache.get(key)
        if cached is None:
            cached = frozenset(
                item
                for td in self.related_types(key)
                if td.kind == "enum"
                for item in td.members
            )
            self._enum_cache[key] = cached
        return cached

    def is_open(self, name: str) -> bool:
        """Whether a select/enumeration's domain may be incomplete here.

        A 2004 `EXTENSIBLE` type (or a `BASED_ON` extension of one) is open
        when its domain is empty — an `EXTENSIBLE GENERIC_ENTITY SELECT;` of
        a module whose extensions live in other modules — or when a schema
        of the source file that was not loaded extends it. Values of an open
        type are not judged.

        Args:
            name: The type's name (case-insensitive).

        Returns:
            True if the loaded declarations may not show the whole domain.
        """
        key = name.upper()
        own = self.types.get(key)
        if own is None or not own.extensible:
            # A type that is not EXTENSIBLE has a fixed domain: its items and
            # those its bases list directly - not its bases' other extensions
            # (8.4.1, 8.4.2).
            return False
        related = self.related_types(key)
        bases = set()
        up: TypeDef | None = own
        while up is not None and up.name not in bases:
            bases.add(up.name)
            up = self.types.get(up.based_on) if up.based_on else None
        family = [td for td in related if td.name == key or td.name not in bases]
        if any(td.name in self.unloaded_extensions for td in family):
            return True
        if related[0].kind == "enum":
            return not self.enum_items(name)
        entities, defined = self.select_domain(name)
        return not entities and not defined

    def original_attribute(
        self, entity: str, name: str, _depth: int = 0
    ) -> tuple[str, str] | None:
        r"""Resolve a `RENAMED` attribute to the name it was declared with.

        Args:
            entity: The entity the name is used on (case-insensitive).
            name: The attribute name (case-insensitive).
            _depth: Internal guard against cyclic (malformed) renames.

        Returns:
            `(SUPERTYPE, ORIGINAL)` if `entity` or one of its supertypes
            declares `SELF\supertype.original RENAMED name`, else None.
        """
        key = name.upper()
        for anc in self.supertype_closure(entity):
            ent = self.entities.get(anc)
            if ent is not None and key in ent.renames and _depth < 20:
                sup, original = ent.renames[key]
                deeper = self.original_attribute(sup, original, _depth + 1)
                return deeper or (sup, original)
        return None

    def constraints_for(self, entity: str) -> list[ex.SubtypeConstraintDecl]:
        """The 2004 `SUBTYPE_CONSTRAINT`s declared for a supertype.

        Args:
            entity: The supertype's name (case-insensitive).

        Returns:
            The constraint declarations.
        """
        key = entity.upper()
        return [c for c in self.subtype_constraints.values() if c.entity.upper() == key]

    def category(self, type_ref: TypeRef, _depth: int = 0) -> Category:
        """Return the coarse value category for a type.

        Args:
            type_ref: The type to classify.
            _depth: Internal recursion guard for alias chains.

        Returns:
            One of the `Category` values; `"unknown"` for undeclared types or
            alias chains deeper than 20.
        """
        if _depth > 20:
            return "unknown"
        if type_ref.is_aggregate:
            return "aggregate"
        name = type_ref.name
        if name in _SIMPLE:
            return _SIMPLE[name]
        if name in self.entities:
            return "entity"
        td = self.types.get(name)
        if td is None:
            return "unknown"
        if td.kind == "select":
            return "select"
        if td.kind == "enum":
            return "enum"
        if td.alias is not None:
            return self.category(td.alias, _depth + 1)
        return "unknown"


def load_express(source: StrPath | TextReader, *, encoding: str = "utf-8") -> Schema:
    """Read a `Schema` from an EXPRESS `.exp` path or text file object.

    Args:
        source: A filesystem path, or an object with a `read()` returning text.
        encoding: Text encoding used when `source` is a path; undecodable bytes
            are replaced.

    Returns:
        The parsed schema.
    """
    if isinstance(source, str | os.PathLike):
        with open(os.fspath(source), encoding=encoding, errors="replace") as fh:
            return Schema.from_express(fh.read())
    return Schema.from_express(source.read())
