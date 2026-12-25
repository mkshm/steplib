"""Validation of a parsed STEP model.

Two layers, used together or separately:

- **Integrity** (always available, no schema needed): every `#` and `@`
  reference resolves - to a data section's instance or to a name the
  REFERENCE section defines - and values are well formed; plus what ISO
  10303-21 requires of names and sections: no instance name of only zeros,
  and none used for an entity and a value (6.4.4.3/6.4.4.4,
  `instance-name`), a REFERENCE name defined once and in no data section
  (10.1, `reference`), anchor names unique (9.1, `anchor`), a typed
  parameter wrapping exactly one parameter (Table 3, `typed-parameter`),
  and the DATA sections' parameters (11.1, `data-section`). This catches
  the corruption that actually breaks downstream tools.
- **Schema** (optional, needs an EXPRESS `Schema`):
  - entities are known and each record has the right number of attributes;
  - `$` appears only for `OPTIONAL` attributes, and `*` exactly where an
    inherited attribute is redeclared as `DERIVE` (codes `required`,
    `derived`);
  - values conform to their declared types: entity references point at an
    instance of the right entity (or SELECT member), SELECT values that are not
    references are typed, enumeration items exist (extensions included),
    INTEGER/REAL/STRING/BINARY/BOOLEAN/LOGICAL match, STRING/BINARY widths
    hold, aggregate elements conform (`type`);
  - aggregate bounds and uniqueness hold (`cardinality`, `uniqueness`);
  - `INVERSE` attributes have the declared number of referrers (`inverse`);
  - `UNIQUE` clauses hold across each entity's population (`unique`);
  - each instance's set of entity types is legal (ISO 10303-11 Annex B, via
    `annex_b`): no `ABSTRACT` entity without a subtype, every supertype
    expression satisfied - no two `ONEOF` alternatives, no `AND` operand
    missing - `TOTAL_OVER` satisfied, every supertype present as a partial
    record of a complex instance (`abstract`, `oneof`, `supertype`,
    `total-over`, `complex`), and complex records in alphabetical order
    (`complex-order`, a warning);
  - for a short-form schema set with one governing (root) schema, an instance
    with no entity the root declares or `USE`s is the value of another
    instance's attribute (`reference-only`, `interfaced-only`: Part 11 11.2,
    11.4, Annex C), no instance has an entity outside its entity pool - not
    even implicitly interfaced (`not-interfaced`) - and `TOTAL_OVER` lists are
    pruned to its entity pool.

Only definite violations are reported: an instance (or a referenced one) with
a type the schema does not know is not judged. Expressions are not evaluated
here — `DERIVE` values, domain rules, global rules and most WHERE rules need an
EXPRESS interpreter; WHERE rules are evaluated only for the subset
`step21.where` supports, and only when asked.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

from . import annex_b
from . import express as ex
from .model import (
    AnchorItem,
    Binary,
    ConstantRef,
    Derived,
    EntityInstance,
    EntityRef,
    Enumeration,
    Omitted,
    Parameter,
    StepModel,
    TypedParameter,
    ValueRef,
)
from .schema import AttributeDef, InverseAttribute, Schema, TypeRef
from .where import WhereStats, check_where_rules

__all__ = ["Issue", "Severity", "ValidationResult", "validate"]

#: Severity of a validation issue.
type Severity = Literal["error", "warning"]

ERROR: Final = "error"
WARNING: Final = "warning"


@dataclass(frozen=True, slots=True)
class Issue:
    """One validation finding.

    Attributes:
        severity: `"error"` or `"warning"`.
        code: Short machine-readable tag, e.g. `"dangling-ref"`, `"arity"`.
        message: Human-readable description.
        instance_id: The offending instance's id, if the issue has one.
    """

    severity: Severity
    code: str
    message: str
    instance_id: int | None = None

    def __str__(self) -> str:
        where = f"#{self.instance_id}: " if self.instance_id is not None else ""
        return f"[{self.severity}] {where}{self.message} ({self.code})"


class ValidationResult:
    """The issues found by `validate`; truthy when the model is valid.

    Attributes:
        issues: Every issue, errors first.
        where_stats: WHERE-rule coverage when that check ran, else `None`.
    """

    def __init__(
        self, issues: list[Issue], where_stats: WhereStats | None = None
    ) -> None:
        """Wrap a list of issues.

        Args:
            issues: The issues found.
            where_stats: WHERE-rule statistics, if that check ran.
        """
        self.issues = issues
        self.where_stats = where_stats

    @property
    def errors(self) -> list[Issue]:
        """The error-level issues."""
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        """The warning-level issues."""
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def is_valid(self) -> bool:
        """True when there are no error-level issues (warnings are allowed)."""
        return not self.errors

    def __bool__(self) -> bool:
        return self.is_valid

    def __iter__(self) -> Iterator[Issue]:
        return iter(self.issues)

    def __len__(self) -> int:
        return len(self.issues)

    def __repr__(self) -> str:
        return (
            f"<ValidationResult {len(self.errors)} errors, "
            f"{len(self.warnings)} warnings>"
        )


# --- value traversal ------------------------------------------------------


def _iter_refs(value: object) -> Iterator[EntityRef]:
    """Yield every EntityRef found anywhere inside a value."""
    if isinstance(value, EntityRef):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from _iter_refs(v)
    elif isinstance(value, TypedParameter):
        for v in value.parameters:
            yield from _iter_refs(v)


def _iter_names(values: Iterable[object]) -> Iterator[EntityRef | ValueRef]:
    """Yield every `#n` and `@n` anywhere inside `values` (parameters, items)."""
    for v in values:
        # Recurse only into the containers: no generator per scalar.
        if isinstance(v, EntityRef | ValueRef):
            yield v
        elif isinstance(v, list):
            yield from _iter_names(v)
        elif isinstance(v, TypedParameter):
            yield from _iter_names(v.parameters)


# --- integrity ------------------------------------------------------------


def _reference_id(name: str) -> int:
    """The integer of a REFERENCE section name (`#12`, `@012`)."""
    return int(name[1:])


def _check_integrity(model: StepModel, issues: list[Issue]) -> None:
    exchange = model.exchange
    entities = set(model.instances)
    values: set[int] = set()
    referenced: dict[tuple[bool, int], str] = {}
    for r in exchange.references:
        n = _reference_id(r.name)
        key = (r.is_value, n)
        if key in referenced:
            issues.append(
                Issue(
                    ERROR,
                    "reference",
                    f"{r.name} is associated twice in the REFERENCE section (10.1)",
                )
            )
        referenced[key] = r.name
        if r.is_value:
            values.add(n)
        elif n in model.instances:
            issues.append(
                Issue(
                    ERROR,
                    "reference",
                    f"{r.name} is defined in the REFERENCE section and in a data "
                    "section (10.1)",
                    n,
                )
            )
        else:
            entities.add(n)
    for n in sorted(entities & values):
        issues.append(
            Issue(
                ERROR,
                "instance-name",
                f"#{n} and @{n}: an entity and a value instance name use the "
                "same integer (6.4.4.3)",
            )
        )
    if 0 in entities or 0 in values:
        issues.append(
            Issue(
                ERROR,
                "instance-name",
                "an instance name of only zeros (#0 or @0; 6.4.4.3, 6.4.4.4)",
                0 if 0 in model.instances else None,
            )
        )

    def dangling(ref: EntityRef | ValueRef) -> bool:
        if isinstance(ref, EntityRef):
            return ref.id not in entities
        return ref.id not in values

    for inst in model:
        for rec in inst.records:
            _check_value_wf(rec.parameters, inst.id, issues)
            issues.extend(
                Issue(
                    ERROR,
                    "dangling-ref",
                    f"references {ref!r}, which is not defined",
                    inst.id,
                )
                for ref in _iter_names(rec.parameters)
                if dangling(ref)
            )
    seen: set[str] = set()
    for anchor in exchange.anchors:
        if anchor.name in seen:
            issues.append(
                Issue(
                    ERROR,
                    "anchor",
                    f"anchor <{anchor.name}> is defined twice (9.1)",
                )
            )
        seen.add(anchor.name)
        items: list[AnchorItem] = [anchor.item, *anchor.tags.values()]
        issues.extend(
            Issue(
                ERROR,
                "dangling-ref",
                f"anchor <{anchor.name}> references {ref!r}, which is not defined",
            )
            for ref in _iter_names(items)
            if dangling(ref)
        )
    _check_data_sections(model, issues)


def _check_data_sections(model: StepModel, issues: list[Issue]) -> None:
    """The DATA sections' parameter lists (ISO 10303-21 11.1)."""
    sections = model.exchange.data_sections
    schemas = {s.split("{")[0].strip().upper() for s in model.schemas}

    def bad(message: str) -> None:
        issues.append(Issue(ERROR, "data-section", message))

    names: set[str] = set()
    for k, section in enumerate(sections, 1):
        params = section.parameters
        if not params:
            if len(sections) > 1:
                bad(
                    f"data section {k} has no parameters: with more than one "
                    "data section each names itself and its schema (11.1)"
                )
            elif len(model.schemas) > 1:
                bad(
                    "the only data section names no schema, but FILE_SCHEMA "
                    "lists more than one (11.1)"
                )
            continue
        name, governing = [*params, None, None][:2]
        form = (
            len(params) == 2
            and isinstance(name, str)
            and isinstance(governing, list)
            and len(governing) == 1
            and isinstance(governing[0], str)
        )
        if not form:
            bad(
                f"data section {k}: its parameters shall be a name STRING and "
                "a LIST of one schema name STRING (11.1)"
            )
            continue
        if name in names:
            bad(f"data section name {name!r} is used twice (11.1)")
        names.add(cast(str, name))
        schema = cast(list[str], governing)[0]
        if schemas and schema.split("{")[0].strip().upper() not in schemas:
            bad(
                f"data section {name!r}: schema {schema!r} is not in FILE_SCHEMA (11.1)"
            )


def _check_value_wf(
    params: Iterable[Parameter], inst_id: int, issues: list[Issue]
) -> None:
    for v in params:
        if isinstance(v, Binary):
            if v.nbits < 0 or v.value < 0:
                issues.append(
                    Issue(ERROR, "bad-binary", "malformed binary value", inst_id)
                )
        elif isinstance(v, Enumeration):
            if not v.name:
                issues.append(Issue(ERROR, "bad-enum", "empty enumeration", inst_id))
        elif isinstance(v, float):
            if not math.isfinite(v):
                issues.append(
                    Issue(ERROR, "bad-real", "non-finite real value", inst_id)
                )
        elif isinstance(v, list):
            _check_value_wf(v, inst_id, issues)
        elif isinstance(v, TypedParameter):
            if len(v.parameters) != 1:
                issues.append(
                    Issue(
                        ERROR,
                        "typed-parameter",
                        f"typed parameter {v.keyword} has {len(v.parameters)} "
                        "parameters, not one (Table 3)",
                        inst_id,
                    )
                )
            _check_value_wf(v.parameters, inst_id, issues)


# --- schema ---------------------------------------------------------------


def _first_duplicate(seq: Iterable[object]) -> object | None:
    """Return a duplicated element of `seq` by value, or `None`.

    Hashable elements (references, scalars, enumerations) use a set; the rest
    (nested lists, typed parameters) fall back to equality comparison.
    """
    hseen: set[object] = set()
    lseen: list[object] = []
    for item in seq:
        try:
            if item in hseen:
                return item
            hseen.add(item)
        except TypeError:
            if any(item == s for s in lseen):
                return item
            lseen.append(item)
    return None


def _check_cardinality(
    value: object,
    type_ref: TypeRef,
    attr_name: str,
    inst_id: int,
    issues: list[Issue],
) -> None:
    """Check aggregate bounds and SET/UNIQUE uniqueness, recursing into nesting."""
    agg = type_ref.aggregate
    if agg is None or not isinstance(value, list):
        return  # scalar / $ / ref handled elsewhere
    n = len(value)
    if agg.kind == "ARRAY":
        if agg.lo is not None and agg.hi is not None:
            size = agg.hi - agg.lo + 1
            if n != size:
                issues.append(
                    Issue(
                        ERROR,
                        "cardinality",
                        f"attribute {attr_name!r} is ARRAY [{agg.lo}:{agg.hi}] "
                        f"and must have {size} element(s) but has {n}",
                        inst_id,
                    )
                )
    else:
        hi_text = "?" if agg.hi is None else agg.hi
        if agg.lo is not None and n < agg.lo:
            issues.append(
                Issue(
                    ERROR,
                    "cardinality",
                    f"attribute {attr_name!r} is {agg.kind} [{agg.lo}:{hi_text}] "
                    f"but has only {n} element(s)",
                    inst_id,
                )
            )
        if agg.hi is not None and n > agg.hi:
            issues.append(
                Issue(
                    ERROR,
                    "cardinality",
                    f"attribute {attr_name!r} is {agg.kind} [{agg.lo}:{agg.hi}] "
                    f"but has {n} element(s)",
                    inst_id,
                )
            )
    if agg.kind == "SET" or agg.unique:
        dup = _first_duplicate(value)
        if dup is not None:
            label = "SET" if agg.kind == "SET" else f"{agg.kind} UNIQUE"
            article = "an" if label.startswith("ARRAY") else "a"
            issues.append(
                Issue(
                    ERROR,
                    "uniqueness",
                    f"attribute {attr_name!r} is {article} {label} but has a duplicate "
                    f"element: {dup!r}",
                    inst_id,
                )
            )
    element = type_ref.element
    if element is not None and element.is_aggregate:
        for sub in value:
            _check_cardinality(sub, element, attr_name, inst_id, issues)


def _describe(value: object) -> str:
    """A short phrase naming what kind of value this is, for messages."""
    match value:
        case EntityRef(id=ref_id):
            return f"a reference (#{ref_id})"
        case TypedParameter(keyword=kw):
            return f"a typed value {kw}(...)"
        case Enumeration(name=name):
            return f".{name}."
        case list():
            return "an aggregate"
        case Binary():
            return "a binary"
        case bool():  # pragma: no cover - the parser never produces bool
            return "a boolean"
        case int():
            return "an integer"
        case float():
            return "a real"
        case str():
            return "a string"
    return type(value).__name__


def _freeze(value: object) -> object:
    """A hashable stand-in for a value, for UNIQUE comparisons."""
    match value:
        case list():
            return ("()", tuple(_freeze(v) for v in value))
        case TypedParameter(keyword=kw, parameters=ps):
            return ("T", kw.upper(), tuple(_freeze(v) for v in ps))
        case Enumeration(name=name):
            return (".", name.upper())
        case EntityRef(id=ref_id):
            return ("#", ref_id)
    return value


_LOGICAL = {"BOOLEAN": frozenset({"T", "F"}), "LOGICAL": frozenset({"T", "F", "U"})}


class _SchemaChecker:
    """Structural checks of every instance against a schema.

    Each check reports only definite violations: whenever an instance, a
    referenced instance or a declaration cannot be resolved, the check is
    skipped for it rather than guessed.
    """

    def __init__(self, model: StepModel, schema: Schema, issues: list[Issue]) -> None:
        self.model = model
        self.schema = schema
        self.issues = issues
        self._closures: dict[int, frozenset[str] | None] = {}
        self._derived_cache: dict[frozenset[str], dict[tuple[str, str], str]] = {}
        self._redeclared_cache: dict[
            tuple[str, ...], dict[tuple[str, str], list[AttributeDef]]
        ] = {}
        self._values_cache: dict[int, dict[tuple[str, str], Parameter]] = {}

    def add(self, severity: Severity, code: str, message: str, inst_id: int) -> None:
        self.issues.append(Issue(severity, code, message, inst_id))

    # -- instance helpers --------------------------------------------------
    def closure(self, inst_id: int) -> frozenset[str] | None:
        """Entity types of an instance (None if unknown or not resolvable)."""
        if inst_id not in self._closures:
            inst = self.model.instances.get(inst_id)
            self._closures[inst_id] = (
                None
                if inst is None
                else self.schema.entity_closure(r.keyword for r in inst.records)
            )
        return self._closures[inst_id]

    def record_attrs(
        self, inst: EntityInstance
    ) -> Iterator[tuple[str, Sequence[Parameter], Sequence[AttributeDef] | None]]:
        """`(keyword, parameters, attribute definitions)` per record."""
        for rec in inst.records:
            key = rec.keyword.upper()
            attrs = (
                self.schema.own_attributes(key)
                if inst.is_complex
                else self.schema.flat_attributes(key)
            )
            yield key, rec.parameters, attrs

    def values(self, inst: EntityInstance) -> dict[tuple[str, str], Parameter]:
        """`(DECLARING_ENTITY, ATTR) -> value` for an instance's attributes."""
        cached = self._values_cache.get(inst.id)
        if cached is None:
            cached = {}
            for _, params, attrs in self.record_attrs(inst):
                if attrs is not None and len(attrs) == len(params):
                    for a, v in zip(attrs, params, strict=True):
                        cached[(a.declaring.upper(), a.name.upper())] = v
            self._values_cache[inst.id] = cached
        return cached

    def attribute_key(self, entity: str, name: str) -> tuple[str, str] | None:
        """The `(declaring entity, ATTR)` of an explicit attribute of `entity`."""
        for a in self.schema.flat_attributes(entity) or []:
            if a.name.upper() == name.upper():
                return a.declaring.upper(), a.name.upper()
        renamed = self.schema.original_attribute(entity, name)
        if renamed is not None:  # SELF\super.attr RENAMED name
            for a in self.schema.flat_attributes(renamed[0]) or []:
                if a.name.upper() == renamed[1]:
                    return a.declaring.upper(), a.name.upper()
        return None

    def redeclared(
        self, inst: EntityInstance
    ) -> dict[tuple[str, str], list[AttributeDef]]:
        """Inherited attributes a complex instance's types redeclare (9.2.3.4).

        A simple instance's attributes come from `Schema.flat_attributes`,
        which applies them; a complex one's records list each entity's own
        attributes, so the redeclarations of the other records' entities are
        applied here: `(DECLARING_ENTITY, ATTR)` -> the redeclared attribute,
        most specific last.
        """
        keywords = tuple(sorted(k.upper() for k in inst.keywords))
        cached = self._redeclared_cache.get(keywords)
        if cached is None:
            cached = {}
            for kw in keywords:
                own = {a.name for a in self.schema.own_attributes(kw) or []}
                for a in self.schema.flat_attributes(kw) or []:
                    if a.name in own and a.declaring.upper() == kw:
                        continue
                    original = next(
                        (
                            o
                            for o in self.schema.own_attributes(a.declaring) or []
                            if o.name == a.name
                        ),
                        None,
                    )
                    if original is not None and (
                        original.type.text != a.type.text
                        or original.optional != a.optional
                    ):
                        key = (a.declaring.upper(), a.name.upper())
                        if a not in cached.setdefault(key, []):
                            cached[key].append(a)
            self._redeclared_cache[keywords] = cached
        return cached

    def derived_keys(self, closure: frozenset[str]) -> dict[tuple[str, str], str]:
        """Inherited explicit attributes redeclared as DERIVE -> redeclaring entity."""
        cached = self._derived_cache.get(closure)
        if cached is None:
            cached = {}
            for name in closure:
                for d in self.schema.entities[name].derived:
                    if d.redeclares is not None:
                        key = self.attribute_key(*d.redeclares)
                        if key is not None:
                            cached[key] = name
            self._derived_cache[closure] = cached
        return cached

    # -- per instance ------------------------------------------------------
    def instance(self, inst: EntityInstance) -> None:
        known = True
        for rec in inst.records:
            if not self.schema.has_entity(rec.keyword):
                known = False
                self.add(
                    WARNING, "unknown-entity", f"unknown entity {rec.keyword}", inst.id
                )
        closure = self.closure(inst.id) if known else None
        derived = self.derived_keys(closure) if closure is not None else None
        redeclared = self.redeclared(inst) if inst.is_complex and known else {}
        for key, params, attrs in self.record_attrs(inst):
            if attrs is not None and self.schema.has_entity(key):
                if redeclared:
                    attrs = [
                        redeclared.get((a.declaring.upper(), a.name.upper()), [a])[-1]
                        for a in attrs
                    ]
                self.record(key, params, attrs, inst.id, derived)
        if closure is not None:
            self.structure(inst, closure)

    def record(
        self,
        entity_key: str,
        params: Sequence[Parameter],
        attrs: Sequence[AttributeDef],
        inst_id: int,
        derived: dict[tuple[str, str], str] | None,
    ) -> None:
        if len(params) != len(attrs):
            self.add(
                ERROR,
                "arity",
                f"{entity_key} has {len(params)} attribute(s) but the schema "
                f"defines {len(attrs)}",
                inst_id,
            )
            return  # positions no longer line up; skip per-attribute checks
        for value, attr in zip(params, attrs, strict=True):
            key = (attr.declaring.upper(), attr.name.upper())
            redeclarer = derived.get(key) if derived is not None else None
            if isinstance(value, Derived):
                if derived is not None and redeclarer is None:
                    self.add(
                        ERROR,
                        "derived",
                        f"attribute {attr.name!r} is '*' but is not redeclared "
                        "as DERIVE by any of the instance's types",
                        inst_id,
                    )
                continue
            if redeclarer is not None:
                self.add(
                    ERROR,
                    "derived",
                    f"attribute {attr.name!r} is redeclared as DERIVE in "
                    f"{redeclarer} and must be written as '*'",
                    inst_id,
                )
                continue
            # None can occur in hand-built models; it means "absent" like $.
            if isinstance(value, Omitted) or value is None:
                if not attr.optional:
                    self.add(
                        ERROR,
                        "required",
                        f"attribute {attr.name!r} is not OPTIONAL but is $",
                        inst_id,
                    )
                continue
            _check_cardinality(value, attr.type, attr.name, inst_id, self.issues)
            node = attr.type.node
            if node is not None:
                problem = self.value(value, node, repr(attr.name), 0)
                if problem:
                    self.add(ERROR, "type", f"attribute {problem}", inst_id)

    # -- declared-type checks ---------------------------------------------------
    def value(
        self, value: object, node: ex.TypeNode, where: str, depth: int
    ) -> str | None:
        """Why `value` does not conform to `node` (None if it does or is unknown)."""
        if (
            depth > 32
            or value is None
            or isinstance(value, Omitted | Derived | ConstantRef | ValueRef)
        ):
            return None
        match node:
            case ex.AggregationType(element=element, optional=optional):
                if not isinstance(value, list):
                    return f"{where} expects an aggregate but has {_describe(value)}"
                for i, item in enumerate(value):
                    if isinstance(item, Omitted):
                        if not optional:
                            return (
                                f"{where}[{i + 1}] is $ but elements are not OPTIONAL"
                            )
                        continue
                    problem = self.value(item, element, f"{where}[{i + 1}]", depth + 1)
                    if problem:
                        return problem
                return None
            case ex.SimpleType(name=name, width=width, fixed=fixed):
                return self.simple(value, name, _int_literal(width), fixed, where)
            case ex.NamedType(name=name):
                return self.named(value, name.upper(), where, depth)
        return None

    def simple(
        self, value: object, name: str, width: int | None, fixed: bool, where: str
    ) -> str | None:
        ok: bool
        match name:
            case "INTEGER":
                ok = isinstance(value, int) and not isinstance(value, bool)
            case "REAL" | "NUMBER":
                ok = isinstance(value, int | float) and not isinstance(value, bool)
            case "STRING":
                ok = isinstance(value, str)
                if ok and width is not None and isinstance(value, str):
                    n = len(value)
                    if n > width or (fixed and n != width):
                        size = f"exactly {width}" if fixed else f"at most {width}"
                        return f"{where} is STRING of {size} characters but has {n}"
            case "BINARY":
                ok = isinstance(value, Binary)
                if ok and width is not None and isinstance(value, Binary):
                    n = value.nbits
                    if n > width or (fixed and n != width):
                        size = f"exactly {width}" if fixed else f"at most {width}"
                        return f"{where} is BINARY of {size} bits but has {n}"
            case "BOOLEAN" | "LOGICAL":
                ok = (
                    isinstance(value, Enumeration)
                    and value.name.upper() in _LOGICAL[name]
                )
            case _:  # pragma: no cover - SimpleType names are a closed set
                ok = True
        return None if ok else f"{where} expects {name} but has {_describe(value)}"

    def named(self, value: object, key: str, where: str, depth: int) -> str | None:
        schema = self.schema
        if key in schema.entities:
            if isinstance(value, EntityRef):
                types = self.closure(value.id)
                if types is not None and key not in types:
                    found = "/".join(self.model.instances[value.id].keywords)
                    return (
                        f"{where} must reference a {key} but #{value.id} is a {found}"
                    )
                return None
            return f"{where} expects a reference to {key} but has {_describe(value)}"
        td = schema.types.get(key)
        if td is None:
            return None
        if td.kind == "select":
            return self.select(value, key, where, depth)
        if td.kind == "enum":
            items = schema.enum_items(key)
            if not isinstance(value, Enumeration):
                return f"{where} expects enumeration {key} but has {_describe(value)}"
            if items and not schema.is_open(key) and value.name.upper() not in items:
                return f"{where} has .{value.name}., which is not an item of {key}"
            return None
        alias = td.alias.node if td.alias is not None else None
        return self.value(value, alias, where, depth + 1) if alias is not None else None

    def select(self, value: object, key: str, where: str, depth: int) -> str | None:
        if self.schema.is_open(key):
            return None  # extended in schemas that are not loaded
        entities, defined = self.schema.select_domain(key)
        if isinstance(value, EntityRef):
            types = self.closure(value.id)
            if types is not None and not (types & entities):
                found = "/".join(self.model.instances[value.id].keywords)
                return f"{where} (SELECT {key}) does not admit #{value.id}, a {found}"
            return None
        if isinstance(value, TypedParameter):
            kw = value.keyword.upper()
            if kw not in defined:
                return f"{where} (SELECT {key}) does not admit a typed {kw} value"
            if len(value.parameters) != 1:
                return f"{where} typed value {kw}(...) must wrap exactly one value"
            return self.named(value.parameters[0], kw, f"{where} {kw}(...)", depth + 1)
        return (
            f"{where} (SELECT {key}) has {_describe(value)}; a SELECT value that "
            "is not an entity reference must be written as TYPE_NAME(value)"
        )

    # -- instance structure (Annex B) -------------------------------------
    def structure(self, inst: EntityInstance, closure: frozenset[str]) -> None:
        schema = self.schema
        present = [r.keyword.upper() for r in inst.records]
        if inst.is_complex:
            if present != sorted(present):
                self.add(
                    WARNING,
                    "complex-order",
                    "the partial records of a complex instance should be in "
                    "alphabetical order",
                    inst.id,
                )
            missing = sorted(closure - set(present))
            for sup in missing:
                needed_by = next(
                    k for k in present if sup in schema.supertype_closure(k)
                )
                self.add(
                    ERROR,
                    "complex",
                    f"complex instance lacks the partial record {sup} "
                    f"(a supertype of {needed_by})",
                    inst.id,
                )
        for name in sorted(closure):
            ent = schema.entities[name]
            constraints = schema.constraints_for(name)
            abstract = ent.abstract or any(c.abstract for c in constraints)
            if abstract and not any(
                other != name and name in schema.supertype_closure(other)
                for other in closure
            ):
                self.add(
                    ERROR,
                    "abstract",
                    f"{name} is ABSTRACT and needs one of its subtypes "
                    "to be instantiated",
                    inst.id,
                )
            exprs = [ent.supertype_expr] + [c.expr for c in constraints]
            for expr in exprs:
                if expr is None:
                    continue
                chosen = closure & annex_b.names(expr)
                if not chosen:
                    continue  # none of the constrained subtypes: unconstrained
                found = ", ".join(sorted(chosen))
                clash = annex_b.conflict(expr, chosen)
                if clash is not None:
                    what = f"combines {found}" if len(chosen) > 1 else f"is a {found}"
                    self.add(
                        ERROR,
                        "oneof",
                        f"{name} declares its subtypes {clash}, but this "
                        f"instance {what}",
                        inst.id,
                    )
                elif not annex_b.legal(expr, chosen):
                    self.add(
                        ERROR,
                        "supertype",
                        f"{name} declares SUPERTYPE OF "
                        f"({annex_b.supertype_text(expr)}), which does not allow "
                        f"an instance that is only {found} (an AND operand is "
                        "missing)",
                        inst.id,
                    )
            for c in constraints:
                if not c.total_over or any(t.upper() in closure for t in c.total_over):
                    continue
                # Annex C: subtypes outside the governing schema's entity pool
                # are holes, and TOTAL_OVER of nothing is no constraint.
                listed = [t for t in c.total_over if schema.in_pool(t)]
                if listed:
                    self.add(
                        ERROR,
                        "total-over",
                        f"{name} must be one of {', '.join(listed)} "
                        f"(TOTAL_OVER in {c.name})",
                        inst.id,
                    )

    # -- model-wide: REFERENCE, INVERSE and UNIQUE ------------------------
    def reference_only(self) -> None:
        """Check that dependent instances are used (Part 11 11.2, Annex C).

        An instance with no entity the governing schema declares or `USE`s
        (only `REFERENCE`d or implicitly interfaced ones) cannot be
        instantiated independently: it must be the value of another
        instance's attribute. Instances with an unknown entity are not judged.
        """
        schema = self.schema
        independent = schema.independent
        if independent is None:
            return
        # instances with an entity the schema neither declares nor USEs
        partly: list[tuple[EntityInstance, list[str]]] = []
        for inst in self.model:
            keys = [r.keyword.upper() for r in inst.records]
            if all(k in schema.entities for k in keys) and not independent.issuperset(
                keys
            ):
                partly.append((inst, keys))
        if not partly:
            return
        suspects: list[tuple[EntityInstance, list[str]]] = []
        for inst, keys in partly:
            outside = [k for k in keys if not schema.in_pool(k)]
            if outside:
                # not even implicitly interfaced (11.4; a subtype is not,
                # 11.4.3 NOTE): outside the entity pool, so in no population
                # of the schema (Annex C)
                self.add(
                    ERROR,
                    "not-interfaced",
                    f"{', '.join(outside)} is not interfaced into {schema.name}, "
                    "not even implicitly, so it cannot be instantiated in its data",
                    inst.id,
                )
            elif all(k not in independent for k in keys):
                suspects.append((inst, keys))
        if not suspects:
            return
        used = {
            ref.id
            for inst in self.model
            for rec in inst.records
            for ref in _iter_refs(list(rec.parameters))
            if ref.id != inst.id
        }
        for inst, keys in suspects:
            if inst.id in used:
                continue
            if all(k in schema.reference_only for k in keys):
                code, how = "reference-only", "by REFERENCE only"
            else:
                code, how = "interfaced-only", "only implicitly or by REFERENCE"
            self.add(
                ERROR,
                code,
                f"{', '.join(keys)} is interfaced into {schema.name} {how}, so it "
                "may be instantiated only as the value of another instance's "
                "attribute",
                inst.id,
            )

    # -- model-wide: INVERSE and UNIQUE ------------------------------------
    def inverses(self) -> None:
        schema = self.schema
        sources: dict[int, list[tuple[int, tuple[str, str]]]] = {}
        for inst in self.model:
            for _, params, attrs in self.record_attrs(inst):
                if attrs is None or len(attrs) != len(params):
                    continue
                for a, v in zip(attrs, params, strict=True):
                    role = (a.declaring.upper(), a.name.upper())
                    for ref in _iter_refs(v):
                        sources.setdefault(ref.id, []).append((inst.id, role))
        plan: dict[frozenset[str], list[tuple[str, InverseAttribute]]] = {}
        for inst in self.model:
            closure = self.closure(inst.id)
            if closure is None:
                continue
            if closure not in plan:
                chosen: dict[tuple[str, str], tuple[str, InverseAttribute]] = {}
                redeclared: list[tuple[str, InverseAttribute]] = []
                for name in closure:
                    for inv in schema.entities[name].inverses:
                        if inv.redeclares is None:
                            chosen[(name, inv.name.upper())] = (name, inv)
                        else:
                            redeclared.append((name, inv))
                for name, inv in redeclared:  # subtype redeclarations win
                    target = inv.redeclares
                    if target is not None:
                        chosen[(target[0], target[1].upper())] = (name, inv)
                plan[closure] = list(chosen.values())
            for owner, inv in plan[closure]:
                self.inverse(inst.id, owner, inv, sources.get(inst.id, []))

    def inverse(
        self,
        inst_id: int,
        owner: str,
        inv: InverseAttribute,
        sources: list[tuple[int, tuple[str, str]]],
    ) -> None:
        role = self.attribute_key(inv.entity, inv.attribute)
        if role is None:
            return  # not an explicit attribute we can index
        users: list[int] = []
        for source_id, source_role in sources:
            if source_role != role:
                continue
            types = self.closure(source_id)
            if types is None:
                return  # an unresolvable referrer: cannot count definitely
            if inv.entity in types:
                users.append(source_id)
        distinct = len(set(users))
        low_count = len(users) if inv.aggregate == "BAG" else distinct
        too_few = low_count < inv.lo
        too_many = inv.hi is not None and distinct > inv.hi
        if too_few or too_many:
            if inv.aggregate is None:
                bounds = "exactly 1"
            else:
                hi = "?" if inv.hi is None else inv.hi
                bounds = f"{inv.aggregate} [{inv.lo}:{hi}] of"
            self.add(
                ERROR,
                "inverse",
                f"INVERSE {owner}.{inv.name} requires {bounds} {inv.entity} "
                f"referencing this instance through {inv.attribute}, "
                f"found {distinct}",
                inst_id,
            )

    def uniques(self) -> None:
        schema = self.schema
        constrained = {name for name, e in schema.entities.items() if e.uniques}
        if not constrained:
            return
        population: dict[str, list[EntityInstance]] = {}
        for inst in self.model:
            closure = self.closure(inst.id)
            if closure is not None:
                for name in closure & constrained:
                    population.setdefault(name, []).append(inst)
        for name in sorted(population):
            for rule in schema.entities[name].uniques:
                keys = [
                    self.attribute_key(ent or name, attr)
                    for ent, attr in rule.attributes
                ]
                if any(k is None for k in keys):
                    continue  # names a derived/inverse attribute: not evaluated
                first: dict[tuple[object, ...], int] = {}
                for inst in population[name]:
                    values = self.values(inst)
                    row = [values.get(k) for k in keys if k is not None]
                    if any(v is None or isinstance(v, Omitted | Derived) for v in row):
                        continue  # indeterminate: not compared
                    frozen = tuple(_freeze(v) for v in row)
                    if frozen in first:
                        attrs = ", ".join(a for _, a in rule.attributes)
                        self.add(
                            ERROR,
                            "unique",
                            f"UNIQUE rule {name}.{rule.label} ({attrs}) is violated: "
                            f"same value(s) as #{first[frozen]}",
                            inst.id,
                        )
                    else:
                        first[frozen] = inst.id


def _int_literal(expr: ex.Expr | None) -> int | None:
    if (
        isinstance(expr, ex.Literal_)
        and expr.kind == "int"
        and isinstance(expr.value, int)
    ):
        return expr.value
    return None


def _check_schema(model: StepModel, schema: Schema, issues: list[Issue]) -> None:
    checker = _SchemaChecker(model, schema, issues)
    for inst in model:
        checker.instance(inst)
    checker.reference_only()
    checker.inverses()
    checker.uniques()


def validate(
    model: StepModel,
    schema: Schema | None = None,
    *,
    integrity: bool = True,
    check_where: bool = False,
) -> ValidationResult:
    """Validate `model`.

    Args:
        model: The model to check.
        schema: Enables the structural schema layer; omit it for
            integrity-only checks.
        integrity: Set to False to run schema checks alone.
        check_where: Also evaluate the supported subset of EXPRESS WHERE rules
            (see `step21.where`); requires `schema`. Coverage is reported on
            `ValidationResult.where_stats`.

    Returns:
        The issues found, errors first.
    """
    issues: list[Issue] = []
    if integrity:
        _check_integrity(model, issues)
    if schema is not None:
        _check_schema(model, schema, issues)

    where_stats = None
    if schema is not None and check_where:
        where_issues, where_stats = check_where_rules(model, schema)
        # Entity WHERE and type domain rules belong to an instance; global
        # rules (instance id None) are about the model as a whole.
        issues.extend(
            Issue(ERROR, "where" if inst_id is not None else "rule", message, inst_id)
            for inst_id, _owner, _label, message in where_issues
        )

    # Errors first, then warnings, each in instance order of discovery.
    issues.sort(key=lambda i: i.severity != ERROR)
    return ValidationResult(issues, where_stats=where_stats)
