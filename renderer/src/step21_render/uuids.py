"""The UUIDs that identify each annotation.

AP242 gives an item a universally unique identifier with a `UUID_ATTRIBUTE`
(ISO 10303-41's `uuid_attribute_schema`, AP242 edition 3): its subtypes
`V4_UUID_ATTRIBUTE`, `V5_UUID_ATTRIBUTE` and `HASH_BASED_V5_UUID_ATTRIBUTE`
(and `UUID_ATTRIBUTE_WITH_APPROXIMATE_LOCATION`, which may be combined with
them in a complex instance) carry an `identifier` and the `identified_item`s:
a set of items (`UUID_SET_ITEM`) or lists of them (`UUID_LIST_ITEM`, "a
historical record"; every item in them is taken as identified). Part 21
edition 3 can also name an instance in its ANCHOR section, and a name that is
a UUID (optionally `urn:uuid:...`) is taken as one.

An annotation is identified by a UUID on the annotation occurrence itself, on
a draughting callout (or annotation plane) holding it, or on the semantic PMI
it presents (`Annotation.definitions`: a tolerance, a dimension, a datum...).
"""

from __future__ import annotations

import re
from collections import defaultdict

from step21 import EntityInstance, EntityRef, StepModel, TypedParameter

from .errors import BAD_DATA
from .pmi import Annotation, Uuid, _members, is_annotation

#: A UUID's text: 8-4-4-4-12 hexadecimal digits.
UUID_PATTERN = re.compile(
    r"(?:urn:uuid:)?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
    re.IGNORECASE,
)

_SUBTYPES = (
    "UUID_ATTRIBUTE",
    "V4_UUID_ATTRIBUTE",
    "V5_UUID_ATTRIBUTE",
    "HASH_BASED_V5_UUID_ATTRIBUTE",
    "UUID_ATTRIBUTE_WITH_APPROXIMATE_LOCATION",
)

#: A UUID found on an instance: `(value, source, UUID_ATTRIBUTE id or None)`.
type _Found = tuple[str, str, int | None]


def _items(value: object) -> list[int]:
    """Instance ids in an `identified_item`: nested aggregates, typed or not."""
    if isinstance(value, TypedParameter):
        return [i for v in value.parameters for i in _items(v)]
    if isinstance(value, list | tuple):
        return [i for v in value for i in _items(v)]
    return [value.id] if isinstance(value, EntityRef) else []


def _source(inst: EntityInstance) -> str:
    """How a `UUID_ATTRIBUTE` gives its UUID (its version)."""
    if inst.has_type("HASH_BASED_V5_UUID_ATTRIBUTE"):
        rec = inst.record_of("HASH_BASED_V5_UUID_ATTRIBUTE")
        p = rec.parameters if rec is not None else []
        function = p[-1] if p and isinstance(p[-1], str) else ""
        return f"v5, hash {function}" if function else "v5, hash"
    if inst.has_type("V5_UUID_ATTRIBUTE"):
        return "v5"
    if inst.has_type("V4_UUID_ATTRIBUTE"):
        return "v4"
    return "unversioned"


def _attribute(inst: EntityInstance) -> tuple[str, list[int]] | None:
    """`(identifier, identified items)` of a `UUID_ATTRIBUTE`, if well formed."""
    rec = inst.record_of("UUID_ATTRIBUTE") if inst.is_complex else inst.records[0]
    if rec is None or len(rec.parameters) < 2:
        return None
    identifier = rec.parameters[0]
    if not isinstance(identifier, str) or not identifier.strip():
        return None
    return identifier.strip(), _items(rec.parameters[1])


def uuid_targets(model: StepModel) -> dict[int, list[_Found]]:
    """Every UUID in the model, by the instance it identifies."""
    found: dict[int, list[_Found]] = defaultdict(list)
    for inst in model:
        if not any(k in _SUBTYPES for k in inst.keywords):
            continue
        attribute = _attribute(inst)
        if attribute is None:
            continue
        identifier, items = attribute
        for item in items:
            entry: _Found = (identifier, _source(inst), inst.id)
            if entry not in found[item]:
                found[item].append(entry)
    for anchor in model.exchange.anchors:
        match = UUID_PATTERN.fullmatch(anchor.name.strip())
        if match and isinstance(anchor.item, EntityRef):
            anchored: _Found = (match.group(1), "anchor", None)
            if anchored not in found[anchor.item.id]:
                found[anchor.item.id].append(anchored)
    return found


def assign_uuids(model: StepModel, annotations: list[Annotation]) -> int:
    """Fill in each annotation's `uuids`.

    The occurrence's come first, then its callouts', then its semantic PMI's.

    Run after `links.link_annotations` (which finds the `definitions`).

    Returns:
        How many annotations have one.
    """
    by_id = {a.step_id: a for a in annotations}
    if not by_id:
        return 0
    found = uuid_targets(model)
    out: dict[int, list[Uuid]] = defaultdict(list)

    def add(occurrence: int, role: str, item: int) -> None:
        for value, source, attribute in found.get(item, ()):
            uuid = Uuid(value, source, role, item, attribute)
            if uuid not in out[occurrence]:
                out[occurrence].append(uuid)

    for item in found:
        if item not in model:
            continue
        inst = model[item]
        if item in by_id:
            add(item, "occurrence", item)
        elif not is_annotation(inst):
            try:
                members = [m.id for m in _members(inst, set())]
            except BAD_DATA:
                continue
            for occurrence in members:
                if occurrence in by_id:
                    add(occurrence, "callout", item)
    for a in annotations:
        for definition in a.definitions:
            add(a.step_id, "semantics", definition)
    rank = {"occurrence": 0, "callout": 1, "semantics": 2}
    for occurrence, uuids in out.items():  # in file order within each role
        by_id[occurrence].uuids = tuple(sorted(uuids, key=lambda u: rank[u.role]))
    return len(out)
