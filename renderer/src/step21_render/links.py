"""Which geometry each piece of PMI applies to: annotation -> faces and edges.

The chain, as the CAx-IF recommended practices for PMI write it:

* a `DRAUGHTING_MODEL_ITEM_ASSOCIATION` (or its `_WITH_PLACEHOLDER`
  subtype) identifies an annotation occurrence, or a `DRAUGHTING_CALLOUT`
  holding occurrences (AP242), and names its *definition*: a shape aspect
  (AP203 files), or the semantic PMI the annotation presents (AP242);
* the definition leads to shape aspects:

  - a shape aspect (`SHAPE_ASPECT`, `COMPOSITE_SHAPE_ASPECT`,
    `DATUM_FEATURE`, `ALL_AROUND_SHAPE_ASPECT`, ...) is itself one;
  - semantic PMI refers to its aspects by attribute: a size's `applies_to`,
    a location's `relating`/`related`, a tolerance's
    `toleranced_shape_aspect` (every shape-aspect valued attribute is
    followed);
  - a tolerance's datum system (`DATUM_SYSTEM`, `DATUM_REFERENCE*`) leads
    to datums, and a `DATUM` to its datum features (the relating side of the
    `SHAPE_ASPECT_RELATIONSHIP` whose related side is the datum): those are
    the *datum* highlight;
  - a `DATUM` presented by itself (the datum symbol) applies to its features;

* a composite aspect's members are the related sides of the plain
  `SHAPE_ASPECT_RELATIONSHIP`s it relates (a dimensional location is a
  shape-aspect relationship too, and is not followed as membership);
* a `GEOMETRIC_ITEM_SPECIFIC_USAGE` (or a plain
  `ITEM_IDENTIFIED_REPRESENTATION_USAGE`, whose items may come as a typed
  `SET_REPRESENTATION_ITEM`) binds an aspect to representation items:
  faces, edges, solids or shells (expanded to their faces), and other
  geometry (axes, trimmed curves, datum target points) drawn in the
  coordinates of the usage's representation.

Anything that does not resolve (general notes on the whole product, a broken
reference) simply links to nothing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import step21
from step21 import EntityInstance, EntityRef, StepModel, TypedParameter

from .brep import BrepTessellator
from .errors import UnsupportedEntityError
from .geometry import (
    FloatArray,
    Frame,
    Tolerance,
    kind,
    params,
    point,
    ref,
    transform_points,
)
from .pmi import Annotation, Highlight, _Geometry, _members, _segments, is_annotation
from .tessellated import TRIANGULATED, triangulated_items, triangulated_mesh

_FACES = ("ADVANCED_FACE", "FACE_SURFACE", "FACE", *TRIANGULATED)
_CONTAINERS = (
    "ORIENTED_FACE",
    "ORIENTED_CLOSED_SHELL",
    "ORIENTED_OPEN_SHELL",
    "CLOSED_SHELL",
    "OPEN_SHELL",
    "CONNECTED_FACE_SET",
    "MANIFOLD_SOLID_BREP",
    "FACETED_BREP",
    "BREP_WITH_VOIDS",
    "SHELL_BASED_SURFACE_MODEL",
    "FACE_BASED_SURFACE_MODEL",
)
_TESSELLATED = ("TESSELLATED_SOLID", "TESSELLATED_SHELL")
_PLACEMENTS = ("AXIS2_PLACEMENT_3D", "AXIS2_PLACEMENT_2D", "AXIS1_PLACEMENT")


def _usage(inst: EntityInstance) -> list[Any] | None:
    """`(name, description, definition, used_representation, identified_item)`."""
    rec = inst.record_of("ITEM_IDENTIFIED_REPRESENTATION_USAGE")
    p = rec.parameters if rec is not None else inst.records[0].parameters
    return list(p) if len(p) >= 5 else None


def _is_usage(inst: EntityInstance) -> bool:
    """A usage binding an aspect to geometry (not a draughting association)."""
    return any(
        k in ("GEOMETRIC_ITEM_SPECIFIC_USAGE", "ITEM_IDENTIFIED_REPRESENTATION_USAGE")
        for k in inst.keywords
    ) and not any(k.startswith("DRAUGHTING_MODEL_ITEM") for k in inst.keywords)


def _identified(value: Any) -> list[int]:
    """Ids of an `identified_item`: an item, a list, or a typed set.

    AP242 edition 2 writes several items as `SET_REPRESENTATION_ITEM((...))`.
    """
    if isinstance(value, TypedParameter):
        return [i for v in value.parameters for i in _identified(v)]
    if isinstance(value, list):
        return [i for v in value for i in _identified(v)]
    return [value.id] if isinstance(value, EntityRef) else []


def _is_datum(inst: EntityInstance) -> bool:
    return inst.has_type("DATUM")


def _is_datum_reference(inst: EntityInstance) -> bool:
    return any(
        k.startswith(("DATUM_SYSTEM", "DATUM_REFERENCE", "COMMON_DATUM"))
        for k in inst.keywords
    )


@dataclass(slots=True)
class _Found:
    items: set[int] = field(default_factory=set)
    lines: list[FloatArray] = field(default_factory=list)
    points: list[FloatArray] = field(default_factory=list)
    triangles: list[FloatArray] = field(default_factory=list)

    def highlight(self) -> Highlight:
        lines = np.concatenate(self.lines) if self.lines else np.empty((0, 2, 3))
        pts = np.concatenate(self.points) if self.points else np.empty((0, 3))
        tris = np.concatenate(self.triangles) if self.triangles else np.empty((0, 3, 3))
        return Highlight(frozenset(self.items), lines, pts, tris)


class _Linker:
    def __init__(
        self,
        model: StepModel,
        world: Callable[[int], list[FloatArray]],
        angle_unit: Callable[[int], float],
        tol: Tolerance,
        unsupported: Counter[str],
        drawn: set[int] | None,
    ) -> None:
        self.model = model
        self.tol = tol
        self.drawn = drawn
        self._walkers: dict[float, BrepTessellator] = {}
        self.world = world
        self.angle_unit = angle_unit
        self.unsupported = unsupported
        self.geometry = _Geometry(tol, unsupported)
        self.walker = BrepTessellator(tol)
        #: aspect -> [(representation, item)] from GEOMETRIC_ITEM_SPECIFIC_USAGE
        self.uses: dict[int, list[tuple[int, int]]] = defaultdict(list)
        #: composite aspect -> member aspects
        self.members: dict[int, list[int]] = defaultdict(list)
        #: datum -> datum features
        self.features: dict[int, list[int]] = defaultdict(list)
        for inst in model:
            if _is_usage(inst):
                p = _usage(inst)
                if p and isinstance(p[2], EntityRef) and isinstance(p[3], EntityRef):
                    for t in _identified(p[4]):
                        self.uses[p[2].id].append((p[3].id, t))
            elif inst.keywords == ["SHAPE_ASPECT_RELATIONSHIP"]:
                p = inst.parameters
                if (
                    len(p) >= 4
                    and isinstance(p[2], EntityRef)
                    and isinstance(p[3], EntityRef)
                    and p[3].id in model
                ):
                    if _is_datum(model[p[3].id]):
                        self.features[p[3].id].append(p[2].id)
                    else:
                        self.members[p[2].id].append(p[3].id)

    # ------------------------------------------------------------ aspects
    def aspect(self, aspect_id: int, found: _Found, seen: set[int]) -> None:
        """Add the geometry of an aspect and of its members."""
        if aspect_id in seen:
            return
        seen.add(aspect_id)
        for rep_id, item_id in self.uses.get(aspect_id, ()):
            self.item(rep_id, item_id, found)
        for member in self.members.get(aspect_id, ()):
            self.aspect(member, found, seen)
        for feature in self.features.get(aspect_id, ()):  # a datum's features
            self.aspect(feature, found, seen)

    def item(self, rep_id: int, item_id: int, found: _Found) -> None:
        """Add one representation item: a face, edge, body or other geometry."""
        if item_id not in self.model:
            self.unsupported["GEOMETRIC_ITEM_SPECIFIC_USAGE"] += 1
            return
        item = self.model[item_id]
        try:
            if item.has_type("ORIENTED_EDGE"):
                item = ref(item, params(item, "ORIENTED_EDGE")[3])
            if any(item.has_type(k) for k in _FACES) or item.has_type("EDGE_CURVE"):
                self.topology(rep_id, item, found)
            elif any(item.has_type(k) for k in _CONTAINERS):
                for face, _ in self.walker.faces_of(item):
                    self.topology(rep_id, face, found)
            elif any(item.has_type(k) for k in _TESSELLATED):
                for face in triangulated_items(item):
                    self.topology(rep_id, face, found)
            elif item.has_type("CARTESIAN_POINT") or item.has_type("VERTEX_POINT"):
                p = (
                    point(item)
                    if item.has_type("CARTESIAN_POINT")
                    else point(ref(item, params(item, "VERTEX_POINT")[1]))
                )
                found.points += self._placed(rep_id, p[None, :])
            elif any(item.has_type(k) for k in _PLACEMENTS):
                origin = Frame.from_entity(item).origin
                found.points += self._placed(rep_id, origin[None, :])
            else:
                polylines, _ = self.geometry.read(item, self.angle_unit(rep_id))
                segs = _segments(polylines)
                if len(segs):
                    found.lines += [
                        s.reshape(-1, 2, 3)
                        for s in self._placed(rep_id, segs.reshape(-1, 3))
                    ]
        except UnsupportedEntityError as exc:
            self.unsupported[exc.keyword] += 1
        except step21.StepError:  # malformed (a RenderError too): count, skip it
            self.unsupported[kind(item)] += 1

    def topology(self, rep_id: int, item: EntityInstance, found: _Found) -> None:
        """Add a face or edge: by id if the scene draws it, else its shape."""
        if self.drawn is None or item.id in self.drawn:
            found.items.add(item.id)
            return
        unit = self.angle_unit(rep_id)
        walker = self._walkers.setdefault(unit, BrepTessellator(self.tol, unit))
        if item.has_type("EDGE_CURVE"):
            pts = walker.edge_points(item)
            found.lines += [
                np.stack([p[:-1], p[1:]], axis=1) for p in self._placed(rep_id, pts)
            ]
        elif any(item.has_type(k) for k in TRIANGULATED):
            mesh = triangulated_mesh(item)
            found.triangles += self._triangles(rep_id, mesh.positions[mesh.triangles])
        else:
            mesh = walker.face(item, set())
            found.triangles += self._triangles(rep_id, mesh.positions[mesh.triangles])

    def _triangles(self, rep_id: int, tris: FloatArray) -> list[FloatArray]:
        return [t.reshape(-1, 3, 3) for t in self._placed(rep_id, tris.reshape(-1, 3))]

    def _placed(self, rep_id: int, pts: FloatArray) -> list[FloatArray]:
        return [transform_points(m, pts) for m in self.world(rep_id)]

    # -------------------------------------------------------- definitions
    def definition(self, d: EntityInstance) -> tuple[_Found, _Found]:
        """`(applies to, datums)` of what an annotation presents."""
        main, datums = _Found(), _Found()
        seen_main: set[int] = set()
        seen_datum: set[int] = set()
        if _is_datum(d):
            self.aspect(d.id, main, seen_main)  # the datum symbol: its features
            return main, datums
        self.aspect(d.id, main, seen_main)  # an aspect, or usages of the PMI itself
        for target in self._attributes(d):
            if _is_datum_reference(target) or _is_datum(target):
                for datum in self._datums(target, set()):
                    self.aspect(datum, datums, seen_datum)
            elif self._is_aspect(target):
                self.aspect(target.id, main, seen_main)
        return main, datums

    def _attributes(self, d: EntityInstance) -> list[EntityInstance]:
        out = []
        for rec in d.records:
            for value in rec.parameters:
                for v in value if isinstance(value, list) else [value]:
                    if isinstance(v, EntityRef) and v.id in self.model:
                        out.append(self.model[v.id])
        return out

    def _is_aspect(self, inst: EntityInstance) -> bool:
        return (
            inst.id in self.uses
            or inst.id in self.members
            or any("SHAPE_ASPECT" in k or "FEATURE" in k for k in inst.keywords)
        ) and not any(k.endswith("RELATIONSHIP") for k in inst.keywords)

    def _datums(self, inst: EntityInstance, seen: set[int]) -> list[int]:
        """The DATUMs a datum system, compartment or reference leads to."""
        if inst.id in seen or len(seen) > 64:
            return []
        seen.add(inst.id)
        if _is_datum(inst):
            return [inst.id]
        out: list[int] = []
        for target in self._attributes(inst):
            if _is_datum(target) or _is_datum_reference(target):
                out += self._datums(target, seen)
        return out


def link_annotations(
    model: StepModel,
    annotations: list[Annotation],
    world: Callable[[int], list[FloatArray]],
    angle_unit: Callable[[int], float],
    tol: Tolerance,
    unsupported: Counter[str],
    drawn: set[int] | None = None,
) -> None:
    """Fill in each annotation's `applies_to`, `datums`, `semantics` and `definitions`.

    Args:
        model: The STEP model.
        annotations: The annotations to link (changed in place).
        world: The placements of a representation's coordinate space.
        angle_unit: Radians per plane-angle unit of a representation.
        tol: Curve sampling accuracy.
        unsupported: Counts geometry that could not be read.
        drawn: The faces and edges the scene draws (`None`: all of them).
            Other faces and edges are tessellated into the highlight.
    """
    by_id: Mapping[int, Annotation] = {a.step_id: a for a in annotations}
    if not by_id:
        return
    linker = _Linker(model, world, angle_unit, tol, unsupported, drawn)
    main: dict[int, _Found] = defaultdict(_Found)
    datum: dict[int, _Found] = defaultdict(_Found)
    semantics: dict[int, list[str]] = defaultdict(list)
    definitions: dict[int, list[int]] = defaultdict(list)
    for inst in model:
        if not any(
            k.startswith("DRAUGHTING_MODEL_ITEM_ASSOCIATION") for k in inst.keywords
        ):
            continue
        p = _usage(inst)
        if not p or not isinstance(p[2], EntityRef) or p[2].id not in model:
            continue
        occurrences: set[int] = set()
        for v in _identified(p[4]):
            if v in model:
                try:
                    occurrences.update(
                        m.id for m in _members(model[v], set()) if is_annotation(m)
                    )
                except step21.StepError:
                    unsupported[kind(model[v])] += 1
        occurrences &= by_id.keys()
        if not occurrences:
            continue
        d = model[p[2].id]
        found_main, found_datums = linker.definition(d)
        label = "+".join(d.keywords)
        for occ in occurrences:
            _merge(main[occ], found_main)
            _merge(datum[occ], found_datums)
            if label not in semantics[occ]:
                semantics[occ].append(label)
            if d.id not in definitions[occ]:
                definitions[occ].append(d.id)
    for occ, a in by_id.items():
        if occ in main:
            a.applies_to = main[occ].highlight()
            a.datums = datum[occ].highlight()
            a.semantics = tuple(semantics[occ])
            a.definitions = tuple(definitions[occ])


def _merge(into: _Found, other: _Found) -> None:
    into.items |= other.items
    into.lines += other.lines
    into.points += other.points
    into.triangles += other.triangles
