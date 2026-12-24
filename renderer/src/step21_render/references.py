"""Resolve a file's REFERENCE section (ISO 10303-21:2016 clauses 9 and 10).

An edition 3 file may name instances and values it does not define:
`#10 = <#part>;` stands for whatever this file's ANCHOR section calls `part`
(10.2.3). A reference that cannot be resolved here (another file, a missing
anchor, a circular definition) is the null value `$` (10.2).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from step21 import (
    OMITTED,
    DataSection,
    EntityInstance,
    EntityRef,
    ExchangeStructure,
    Resource,
    SimpleRecord,
    StepModel,
    TypedParameter,
    ValueRef,
)


class _Resolver:
    def __init__(self, model: StepModel) -> None:
        self.model = model
        self.anchors = {a.name: a.item for a in model.exchange.anchors}
        self.uris: dict[EntityRef | ValueRef, str] = {}
        for r in model.exchange.references:
            if r.name[1:].isdigit():
                n = int(r.name[1:])
                self.uris[ValueRef(n) if r.is_value else EntityRef(n)] = r.resource
        self.values = {name: self.named(name, frozenset()) for name in self.uris}

    def named(self, name: EntityRef | ValueRef, busy: frozenset[Any]) -> Any:
        """What an occurrence name stands for."""
        if name not in self.uris:
            known = isinstance(name, EntityRef) and name.id in self.model
            return name if known else OMITTED
        if name in busy:
            return OMITTED  # circular
        value = self.uri(self.uris[name], busy | {name})
        # An entity instance name stands for an entity, a value name for a value.
        if isinstance(name, EntityRef) != isinstance(value, EntityRef):
            return OMITTED
        return value

    def uri(self, uri: str, busy: frozenset[Any]) -> Any:
        """The item a URI identifies."""
        fragment = uri[1:]
        if not uri.startswith("#") or uri in busy:
            return OMITTED
        if fragment in self.anchors:
            return self.item(self.anchors[fragment], busy | {uri})
        if fragment.isdigit():  # 10.2.7: an instance name
            return self.named(EntityRef(int(fragment)), busy)
        return OMITTED

    def item(self, item: Any, busy: frozenset[Any]) -> Any:
        """The value of an anchor item."""
        if isinstance(item, Resource):
            return self.uri(item.uri, busy)
        if isinstance(item, EntityRef | ValueRef):
            return self.named(item, busy)
        if isinstance(item, list):
            return [self.item(v, busy) for v in item]
        return item

    def substitute(self, value: Any) -> Any:
        """A parameter with the referenced names replaced by their values."""
        if isinstance(value, EntityRef | ValueRef):
            return self.values.get(value, value)
        if isinstance(value, list):
            return [self.substitute(v) for v in value]
        if isinstance(value, TypedParameter):
            return TypedParameter(
                value.keyword, [self.substitute(v) for v in value.parameters]
            )
        return value


def resolve_references(model: StepModel, unsupported: Counter[str]) -> StepModel:
    """Replace the names a REFERENCE section defines by what they stand for.

    Args:
        model: The model (it is not changed).
        unsupported: Counts references that could not be resolved.

    Returns:
        `model` itself if it has no REFERENCE section, else a resolved copy.
    """
    if not model.exchange.references:
        return model
    resolver = _Resolver(model)
    for value in resolver.values.values():
        if value is OMITTED:
            unsupported["unresolved reference"] += 1
    sections = []
    for section in model.exchange.data_sections:
        copies = {
            inst.id: EntityInstance(
                inst.id,
                [
                    SimpleRecord(r.keyword, resolver.substitute(r.parameters))
                    for r in inst.records
                ],
            )
            for inst in section
        }
        sections.append(DataSection(copies, section.parameters))
    # The ANCHOR section stays: it names instances (UUIDs, `uuids`).
    return StepModel(
        ExchangeStructure(
            header=model.exchange.header,
            anchors=model.exchange.anchors,
            data_sections=sections,
        )
    )
