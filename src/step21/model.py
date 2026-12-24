"""The object model produced by parsing an ISO 10303-21 exchange structure.

The model is deliberately *schema-agnostic*: Part 21 carries no attribute
names, only positional parameters, so an entity instance exposes its keyword
and an ordered list of parameters. References between instances are kept as
light-weight `EntityRef` / `ValueRef` markers until you resolve them against a
`StepModel`, which lets huge files load without building a cyclic Python
object graph up front.

Typing note: parameter values are stored as the precise `Parameter` union, but
the convenience accessors (`EntityInstance.__getitem__`, `EntityInstance.get`,
`EntityInstance.deref`, `StepModel.resolve`) return `Any`. A Part 21 file is
schema-less data, much like JSON: callers know a value's shape from the
application protocol, not from the type checker.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from .exceptions import StepReferenceError

__all__ = [
    "DERIVED",
    "OMITTED",
    "Anchor",
    "AnchorItem",
    "Binary",
    "ConstantRef",
    "DataSection",
    "Derived",
    "EntityInstance",
    "EntityRef",
    "Enumeration",
    "ExchangeStructure",
    "HeaderSection",
    "Omitted",
    "Parameter",
    "Reference",
    "Resource",
    "Signature",
    "SimpleRecord",
    "StepModel",
    "TypedParameter",
    "ValueRef",
]


class _Singleton:
    _name = "?"

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return self._name

    def __reduce__(self) -> str:
        # Pickle by reference to the module-level constant, so unpickling
        # yields the same singleton and `value is OMITTED` keeps working.
        return self._name


class Omitted(_Singleton):
    """The `$` parameter: an optional attribute given no value."""

    _name = "OMITTED"


class Derived(_Singleton):
    """The `*` parameter: a value derived/redeclared by the schema."""

    _name = "DERIVED"


#: Sentinel for the `$` (unset optional) parameter.
OMITTED = Omitted()
#: Sentinel for the `*` (derived) parameter.
DERIVED = Derived()


@dataclass(frozen=True, slots=True)
class EntityRef:
    """A `#nnn` reference to an entity instance.

    Attributes:
        id: The referenced instance id.
    """

    id: int

    def __repr__(self) -> str:
        return f"#{self.id}"


@dataclass(frozen=True, slots=True)
class ValueRef:
    """A `@nnn` reference to a value instance (Edition 3).

    Attributes:
        id: The referenced value-instance id.
    """

    id: int

    def __repr__(self) -> str:
        return f"@{self.id}"


@dataclass(frozen=True, slots=True)
class ConstantRef:
    """A reference to a named constant (`#NAME` / `@NAME`).

    Attributes:
        name: The constant's name, without the `#`/`@` sigil.
        value_instance: True for an `@NAME` (value) constant.
    """

    name: str
    value_instance: bool = False

    def __repr__(self) -> str:
        return f"{'@' if self.value_instance else '#'}{self.name}"


@dataclass(frozen=True, slots=True)
class Enumeration:
    """An enumeration or boolean/logical value such as `.T.` or `.MILLI.`.

    Attributes:
        name: The enumerator, stored without the surrounding dots.
    """

    name: str

    def __repr__(self) -> str:
        return f".{self.name}."

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Resource:
    """A `<uri>` resource reference (anchor items / reference section).

    Attributes:
        uri: The text between the angle brackets.
    """

    uri: str

    def __repr__(self) -> str:
        return f"<{self.uri}>"


@dataclass(frozen=True, slots=True)
class Binary:
    """A binary value, written `"<n><hex…>"` where *n* is 0-3 unused bits.

    Attributes:
        value: The integer value of the bit string.
        nbits: The total number of significant bits.
    """

    value: int
    nbits: int

    def __repr__(self) -> str:
        return f"Binary({self.nbits} bits, 0x{self.value:X})"

    def to_bytes(self) -> bytes:
        """Return the bit string as big-endian bytes.

        Returns:
            `ceil(nbits / 8)` bytes, or `b""` for an empty bit string.
        """
        nbytes = (self.nbits + 7) // 8
        return self.value.to_bytes(nbytes, "big") if nbytes else b""


#: Any value that can appear in a parameter list.
type Parameter = (
    int
    | float
    | str
    | Enumeration
    | Binary
    | EntityRef
    | ValueRef
    | ConstantRef
    | TypedParameter
    | Omitted
    | Derived
    | list[Parameter]
)

#: Any value that can appear as an anchor item or anchor tag value.
type AnchorItem = Parameter | Resource | list[AnchorItem]


@dataclass(slots=True)
class TypedParameter:
    """A typed parameter: `KEYWORD(parameter)` appearing inside a value list.

    Used for SELECT types and defined-type wrappers, e.g.
    `LENGTH_MEASURE(0.005)`.

    Attributes:
        keyword: The type name.
        parameters: The wrapped value(s).
    """

    keyword: str
    parameters: list[Parameter] = field(default_factory=list)

    def __repr__(self) -> str:
        inner = ",".join(_fmt(p) for p in self.parameters)
        return f"{self.keyword}({inner})"


@dataclass(slots=True)
class SimpleRecord:
    """A `KEYWORD(parameters…)` record.

    This is one branch of an entity instance: a plain instance has exactly one
    record, a complex instance has several.

    Attributes:
        keyword: The entity (or header entity) name.
        parameters: The positional parameter values.
    """

    keyword: str
    parameters: list[Parameter] = field(default_factory=list)

    def __repr__(self) -> str:
        inner = ",".join(_fmt(p) for p in self.parameters)
        return f"{self.keyword}({inner})"


@dataclass(slots=True, eq=False)
class EntityInstance:
    """A named entity instance `#id = …`.

    Instances compare and hash by identity (not by value), so they can be put
    in sets and dicts while two distinct `#id` lines never collapse together.

    Attributes:
        id: The instance id (the `nnn` of `#nnn`).
        records: One `SimpleRecord` for a normal instance, several for a
            complex (combined) instance such as
            `#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))`.
    """

    id: int
    records: list[SimpleRecord]
    _model: StepModel | None = field(default=None, repr=False, compare=False)

    # -- shape -----------------------------------------------------------
    @property
    def is_complex(self) -> bool:
        """Whether the instance has more than one record."""
        return len(self.records) != 1

    @property
    def record(self) -> SimpleRecord:
        """The sole record of a simple instance.

        Raises:
            StepReferenceError: The instance is complex.
        """
        if len(self.records) != 1:
            raise StepReferenceError(f"#{self.id} is a complex instance; use .records")
        return self.records[0]

    @property
    def keyword(self) -> str:
        """Keyword of a simple instance (raises on a complex one)."""
        return self.record.keyword

    @property
    def parameters(self) -> list[Parameter]:
        """Parameters of a simple instance (raises on a complex one)."""
        return self.record.parameters

    @property
    def keywords(self) -> list[str]:
        """All keywords, one per record."""
        return [r.keyword for r in self.records]

    def has_type(self, keyword: str) -> bool:
        """Report whether any record has `keyword` (case-insensitive).

        Args:
            keyword: The entity name to look for.

        Returns:
            True if a record matches.
        """
        ku = keyword.upper()
        return any(r.keyword.upper() == ku for r in self.records)

    def record_of(self, keyword: str) -> SimpleRecord | None:
        """Find the record with the given keyword (case-insensitive).

        Args:
            keyword: The entity name to look for.

        Returns:
            The matching record, or `None` if absent.
        """
        ku = keyword.upper()
        for r in self.records:
            if r.keyword.upper() == ku:
                return r
        return None

    # -- navigation ------------------------------------------------------
    def __getitem__(self, index: int) -> Any:
        return self.record.parameters[index]

    def __len__(self) -> int:
        return len(self.record.parameters)

    def deref(self, value: Any) -> Any:
        """Resolve a reference (or references nested in a list) to instances.

        Args:
            value: A parameter value, typically taken from this instance.

        Returns:
            `value` with every `EntityRef` replaced by its `EntityInstance`.

        Raises:
            StepReferenceError: The instance is not attached to a model, or a
                reference is dangling.
        """
        if self._model is None:
            raise StepReferenceError("instance is not attached to a model")
        return self._model.resolve(value)

    def get(self, index: int, default: Any = None) -> Any:
        """Return the parameter at `index`, or `default` if out of range.

        Args:
            index: Non-negative parameter position.
            default: Value returned when `index` is out of range.

        Returns:
            The parameter value or `default`.
        """
        params = self.record.parameters
        return params[index] if 0 <= index < len(params) else default

    def __repr__(self) -> str:
        if self.is_complex:
            body = "".join(repr(r) for r in self.records)
            return f"#{self.id}=({body})"
        return f"#{self.id}={self.record!r}"


# --- Edition-3 sections --------------------------------------------------


@dataclass(slots=True)
class Anchor:
    """An entry of the anchor section mapping an external name to an item.

    Attributes:
        name: The anchor name (text between `<` `>`).
        item: The anchored value.
        tags: The `{name:value}` anchor tags.
    """

    name: str
    item: AnchorItem
    tags: dict[str, AnchorItem] = field(default_factory=dict)


@dataclass(slots=True)
class Reference:
    """An entry of the reference section: a name bound to a resource (URI).

    Attributes:
        name: The occurrence name, e.g. `"#10"` or `"@70"`.
        resource: The URI/text between `<` `>`.
        is_value: True for a value-instance (`@`) reference.
    """

    name: str
    resource: str
    is_value: bool = False


@dataclass(slots=True)
class Signature:
    """A signature section appearing after `END-ISO-10303-21;`.

    Attributes:
        scheme: The signature scheme (currently always empty).
        content: The raw signature body.
    """

    scheme: str
    content: str


@dataclass(slots=True)
class HeaderSection:
    """Parsed HEADER section.

    The three mandatory records are exposed by name; every record (including
    extra, schema-specific header entities) is available in `records`.

    Attributes:
        records: All header records in file order.
    """

    records: list[SimpleRecord] = field(default_factory=list)

    def _find(self, keyword: str) -> SimpleRecord | None:
        for r in self.records:
            if r.keyword.upper() == keyword:
                return r
        return None

    @property
    def file_description(self) -> SimpleRecord | None:
        """The FILE_DESCRIPTION record, if present."""
        return self._find("FILE_DESCRIPTION")

    @property
    def file_name(self) -> SimpleRecord | None:
        """The FILE_NAME record, if present."""
        return self._find("FILE_NAME")

    @property
    def file_schema(self) -> SimpleRecord | None:
        """The FILE_SCHEMA record, if present."""
        return self._find("FILE_SCHEMA")

    @property
    def schemas(self) -> list[str]:
        """The schema identifiers declared by FILE_SCHEMA."""
        rec = self.file_schema
        if rec is None or not rec.parameters:
            return []
        first = rec.parameters[0]
        items = first if isinstance(first, list) else [first]
        return [s for s in items if isinstance(s, str)]


@dataclass(slots=True)
class DataSection:
    """A single DATA section.

    Attributes:
        instances: The section's instances, keyed by id.
        parameters: The optional parenthesised list that may follow the `DATA`
            keyword in Edition 3 (schema population information); empty for
            the classic `DATA;` form.
    """

    instances: dict[int, EntityInstance] = field(default_factory=dict)
    parameters: list[Parameter] = field(default_factory=list)

    def __iter__(self) -> Iterator[EntityInstance]:
        return iter(self.instances.values())

    def __len__(self) -> int:
        return len(self.instances)


@dataclass(slots=True)
class ExchangeStructure:
    """The whole parsed file: header, optional anchor/reference, data, sigs.

    Attributes:
        header: The HEADER section.
        anchors: The ANCHOR section entries (Edition 3).
        references: The REFERENCE section entries (Edition 3).
        data_sections: Every DATA section, in file order.
        signatures: SIGNATURE sections after the end marker (Edition 3).
        duplicates: Ids of identical repeated definitions that were dropped
            (`duplicates="merge"`), once per dropped copy, in file order.
    """

    header: HeaderSection = field(default_factory=HeaderSection)
    anchors: list[Anchor] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    data_sections: list[DataSection] = field(default_factory=list)
    signatures: list[Signature] = field(default_factory=list)
    duplicates: list[int] = field(default_factory=list)


#: What to do with an entity id defined more than once (ISO 10303-21 clause 11
#: forbids it): `"error"` raises; `"merge"` keeps the first definition when
#: every repeat is identical to it (so no reference is ambiguous) and still
#: raises when one differs.
type Duplicates = Literal["error", "merge"]


def _same(a: object, b: object) -> bool:
    """Whether two parameters are the same value, types included.

    Stricter than `==`: the INTEGER `1` and the REAL `1.` differ, as do
    `.T.` and `1`.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, TypedParameter | SimpleRecord) and isinstance(
        b, TypedParameter | SimpleRecord
    ):
        return a.keyword == b.keyword and _same(a.parameters, b.parameters)
    return a == b


def same_instance(a: EntityInstance, b: EntityInstance) -> bool:
    """Whether two instances have the same records (ids aside), exactly.

    Parsed values are compared, so two spellings of one value (`1.0` and
    `1.`, or a string with and without control directives) are the same; an
    INTEGER and a REAL are not.
    """
    return len(a.records) == len(b.records) and all(
        _same(x, y) for x, y in zip(a.records, b.records, strict=True)
    )


def _merge_hint(duplicates: Duplicates) -> str:
    """What a duplicate-id error adds about merging."""
    if duplicates == "merge":
        return ", differently"
    return " (identical copies can be merged: duplicates='merge')"


def _fmt(p: object) -> str:
    """Compact representation of a parameter for `repr`."""
    if isinstance(p, list):
        return "(" + ",".join(_fmt(x) for x in p) + ")"
    return repr(p)


class StepModel:
    """High-level, read-friendly view over an `ExchangeStructure`.

    All data-section instances are merged into one id-indexed table (duplicate
    ids across sections raise, unless `duplicates="merge"` and they are
    identical). This is the object most callers work with:

        model = step21.load("part.stp")
        for inst in model.by_type("CARTESIAN_POINT"):
            x, y, z = inst[1]

    Attributes:
        exchange: The underlying, unmerged exchange structure.
        instances: Every entity instance, keyed by id.
        duplicates: Ids whose identical repeated definitions were dropped,
            once per dropped copy (the parser's and those across sections).
    """

    def __init__(
        self, exchange: ExchangeStructure, *, duplicates: Duplicates = "error"
    ) -> None:
        """Merge the data sections of `exchange` and attach every instance.

        Args:
            exchange: A parsed exchange structure.
            duplicates: See `Duplicates`. With `"merge"`, a repeat in a later
                section that is identical to the first definition is removed
                from that section, so `exchange` stays well formed.

        Raises:
            StepReferenceError: An id is defined in more than one section
                (and, with `"merge"`, differently).
        """
        self.exchange = exchange
        self.instances: dict[int, EntityInstance] = {}
        self.duplicates: list[int] = list(exchange.duplicates)
        for section in exchange.data_sections:
            for id_, inst in list(section.instances.items()):
                first = self.instances.get(id_)
                if first is not None:
                    if duplicates == "merge" and same_instance(first, inst):
                        del section.instances[id_]
                        self.duplicates.append(id_)
                        continue
                    raise StepReferenceError(
                        f"entity id #{id_} is defined more than once"
                        + _merge_hint(duplicates)
                    )
                inst._model = self
                self.instances[id_] = inst

    # -- header shortcuts ------------------------------------------------
    @property
    def header(self) -> HeaderSection:
        """The HEADER section."""
        return self.exchange.header

    @property
    def schemas(self) -> list[str]:
        """The schema identifiers declared by FILE_SCHEMA."""
        return self.header.schemas

    # -- lookup ----------------------------------------------------------
    def get(self, id_: int) -> EntityInstance:
        """Look up an instance by id.

        Args:
            id_: The instance id.

        Returns:
            The instance.

        Raises:
            StepReferenceError: No instance has that id.
        """
        try:
            return self.instances[id_]
        except KeyError:
            raise StepReferenceError(f"no entity instance #{id_}") from None

    def __getitem__(self, id_: int) -> EntityInstance:
        return self.get(id_)

    def __contains__(self, id_: object) -> bool:
        return id_ in self.instances

    def __iter__(self) -> Iterator[EntityInstance]:
        return iter(self.instances.values())

    def __len__(self) -> int:
        return len(self.instances)

    def by_type(self, keyword: str) -> Iterator[EntityInstance]:
        """Iterate over every instance that carries a record with `keyword`.

        Matches complex instances too (any constituent record counts).

        Args:
            keyword: The entity name (case-insensitive).

        Yields:
            Each matching instance, in id-table order.
        """
        ku = keyword.upper()
        for inst in self.instances.values():
            if any(r.keyword.upper() == ku for r in inst.records):
                yield inst

    def one(self, keyword: str) -> EntityInstance:
        """Return the single instance of `keyword`.

        Args:
            keyword: The entity name (case-insensitive).

        Returns:
            The only matching instance.

        Raises:
            StepReferenceError: There are no matches, or more than one.
        """
        it = self.by_type(keyword)
        try:
            first = next(it)
        except StopIteration:
            raise StepReferenceError(f"no instance of type {keyword!r}") from None
        try:
            next(it)
        except StopIteration:
            return first
        raise StepReferenceError(f"more than one instance of type {keyword!r}")

    # -- reference resolution -------------------------------------------
    def resolve(self, value: Any) -> Any:
        """Recursively turn `EntityRef` markers into instances.

        Lists are copied with their references resolved; other values are
        returned unchanged.

        Args:
            value: A parameter value.

        Returns:
            The value with references replaced by `EntityInstance` objects.

        Raises:
            StepReferenceError: A reference names an unknown id.
        """
        if isinstance(value, EntityRef):
            return self.get(value.id)
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if isinstance(value, TypedParameter):
            return TypedParameter(
                value.keyword, [self.resolve(v) for v in value.parameters]
            )
        return value

    def refs_from(self, inst: EntityInstance) -> Iterator[EntityInstance]:
        """Iterate over every instance directly referenced by `inst`.

        Dangling references are skipped; each target is yielded once.

        Args:
            inst: The referring instance.

        Yields:
            Each referenced instance, in first-reference order.
        """
        seen: set[int] = set()

        def walk(value: object) -> Iterator[int]:
            if isinstance(value, EntityRef):
                yield value.id
            elif isinstance(value, list):
                for v in value:
                    yield from walk(v)
            elif isinstance(value, TypedParameter | SimpleRecord):
                for v in value.parameters:
                    yield from walk(v)

        for rec in inst.records:
            for pid in walk(rec):
                if pid not in seen and pid in self.instances:
                    seen.add(pid)
                    yield self.instances[pid]
