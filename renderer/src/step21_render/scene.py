"""Turn a STEP model into renderable bodies (meshes + edge lines).

Which items are drawn:

* every B-rep solid/shell/surface model, every swept or CSG solid (see
  `solids`) and every tessellated solid/shell/face that is an item of a *shape*
  representation — draughting models (PMI views) and presentation
  representations are skipped;
* items made invisible with INVISIBILITY (directly, through their STYLED_ITEM,
  or through a PRESENTATION_LAYER_ASSIGNMENT) and items of constructive
  (supplemental) geometry representations are hidden unless asked for;
* assemblies are placed through REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION
  (ITEM_DEFINED_TRANSFORMATION) and MAPPED_ITEM; representations related
  without a transformation share one coordinate space.

Colours come from STYLED_ITEM surface styles (COLOUR_RGB or a pre-defined
draughting colour); a face colour wins over its body's colour.

Graphical PMI and saved views come from the draughting models (see `pmi`);
annotations are placed like their draughting model's representation.
"""

from __future__ import annotations

import io
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import step21
from step21 import EntityInstance, EntityRef, Enumeration, StepModel

from .brep import BREP_ROOTS, BrepTessellator, TessellatedFace
from .cache import BuiltItem, BuiltItems, MeshCache
from .errors import BAD_DATA, RenderError, UnsupportedEntityError
from .geometry import (
    FloatArray,
    Frame,
    Tolerance,
    cartesian_operator,
    item_name,
    kind,
    number,
    params,
    point,
    ref,
    refs,
    rigid_inverse,
)
from .links import link_annotations
from .mesh import RGB, TriangleMesh
from .parallel import FacePool
from .pmi import Annotation, SavedView, collect_pmi, invisible_items
from .references import resolve_references
from .settings import Settings
from .short_names import expand_short_names, read_short_names
from .solids import (
    OPERANDS,
    SOLID_ROOTS,
    WELD,
    SolidReader,
    model_size,
    operand_ids,
    shade,
    spread,
)
from .stitch import stitch
from .style import styled_colours
from .summary import GeometrySummary, summarize_geometry
from .tessellated import TESSELLATED_ROOTS, triangulated_items, triangulated_mesh
from .uuids import assign_uuids
from .watertight import MeshCheck, check_mesh

#: Colour for geometry without a style.
DEFAULT_COLOR: RGB = (0.72, 0.75, 0.80)


def _excluded_rep(keyword: str) -> bool:
    """Representation kinds whose items are not part of the shape.

    Draughting models (PMI and saved views), presentation representations
    (note: "REPRESENTATION" itself contains "PRESENTATION") and constructive
    (supplemental) geometry.
    """
    return (
        "DRAUGHTING_MODEL" in keyword
        or "CONSTRUCTIVE_GEOMETRY" in keyword
        or keyword.startswith("PRESENTATION_")
        or keyword.endswith("_PRESENTATION_REPRESENTATION")
    )


_BREPS = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP")
_SOLIDS = (
    "MANIFOLD_SOLID_BREP",
    "BREP_WITH_VOIDS",
    "FACETED_BREP",
    "TESSELLATED_SOLID",
    *SOLID_ROOTS,
)

type BodyKind = Literal["solid", "shell", "tessellated"]
#: `progress(fraction, stage)`: how far `build_scene` is (0..1, or None when
#: it cannot say) and what it is doing. `progress.Task.update` is one.
type ProgressCallback = Callable[[float | None, str], None]
#: The share of `build_scene`'s progress that tessellation takes (PMI the rest).
TESSELLATION_SHARE = 0.9


@dataclass(slots=True)
class Body:
    """One placed, tessellated representation item.

    Attributes:
        name: The item's name attribute.
        step_id: The item's instance id.
        kind: `"solid"`, `"shell"` (B-rep surfaces) or `"tessellated"`.
        closed: True for solids (the mesh should enclose a volume).
        mesh: The triangles, in model coordinates.
        edges: Line segments (k, 2, 3) of the B-rep edges.
        face_ranges: `(first triangle, count)` in `mesh` of each face, by the
            face's instance id.
        edge_ranges: `(first segment, count)` in `edges` of each edge, by the
            EDGE_CURVE's instance id.
        solid_check: For a solid, the check of the closed mesh the watertight
            algorithm builds (`stitch.stitch` for B-reps, joined by identity;
            the drawn mesh keeps each face's own vertices instead); None for
            other items, or if it could not be built.
        item: The representation item read (from the model with short names
            expanded and references resolved), for operations on the exact
            geometry.
        matrix: Its placement (4x4) in model coordinates.
        angle_unit: Radians per plane-angle unit of its context.
    """

    name: str
    step_id: int
    kind: BodyKind
    closed: bool
    mesh: TriangleMesh
    edges: FloatArray
    face_ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    edge_ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    solid_check: MeshCheck | None = None
    item: EntityInstance | None = field(default=None, repr=False, compare=False)
    matrix: FloatArray = field(
        default_factory=lambda: np.eye(4), repr=False, compare=False
    )
    angle_unit: float = 1.0


@dataclass(slots=True)
class SceneStats:
    """What was tessellated and how well.

    Attributes:
        faces: Faces tessellated (B-rep and triangulated).
        fallback_faces: B-rep faces drawn with the planar fallback.
        failed_faces: B-rep faces that produced no triangles.
        max_residual: Largest distance between an edge sample and the
            surface of a face it bounds.
        unprojected: B-rep boundary vertices left off their face's surface.
        hidden_items: Renderable items skipped because they are invisible.
        annotations: Annotation occurrences read (graphical PMI).
        hidden_annotations: How many of them are invisible by default.
        linked_annotations: How many of them link to the geometry they
            apply to.
        uuid_annotations: How many of them have a UUID (see `uuids`).
        unsupported: Entity kinds that were approximated or skipped.
        sewn_solids: Boolean operands that had gaps sewn by position.
        sewn_gap: The widest gap sewn, relative to the operand's size.
        unsewn_solids: Boolean operands not watertight within the
            watertight tolerance (their solid is skipped).
        seconds: Wall time for tessellation.
        cache: What was done with the meshes on disk (see `cache`): `"used"`,
            `"kept"`, `"not kept: ..."`, or `""` when that is off.
    """

    faces: int = 0
    fallback_faces: int = 0
    failed_faces: int = 0
    max_residual: float = 0.0
    unprojected: int = 0
    hidden_items: int = 0
    annotations: int = 0
    hidden_annotations: int = 0
    linked_annotations: int = 0
    uuid_annotations: int = 0
    unsupported: Counter[str] = field(default_factory=Counter)
    sewn_solids: int = 0
    sewn_gap: float = 0.0
    unsewn_solids: int = 0
    seconds: float = 0.0
    cache: str = ""


#: The `SceneStats` fields that tessellation fills (kept with the meshes).
_MESH_COUNTS = (
    "faces",
    "fallback_faces",
    "failed_faces",
    "max_residual",
    "unprojected",
    "sewn_solids",
    "sewn_gap",
    "unsewn_solids",
)


@dataclass(slots=True)
class Scene:
    """Everything needed to draw a model.

    Attributes:
        name: A label (usually the file name).
        bodies: The placed bodies.
        stats: Tessellation statistics.
        length_unit: Millimetres per model length unit (from the first drawn
            representation's context), or None if not stated.
        annotations: The graphical PMI, in model coordinates.
        views: The saved views (cameras with the annotations they show).
        geometry: The drawn items' topology: faces by surface type, edges,
            vertices (see `summary`).
        model: The file as parsed (before short names and references are
            substituted), for the validity checks.
    """

    name: str
    bodies: list[Body]
    stats: SceneStats
    length_unit: float | None = None
    annotations: list[Annotation] = field(default_factory=list)
    views: list[SavedView] = field(default_factory=list)
    geometry: GeometrySummary = field(default_factory=GeometrySummary)
    model: StepModel | None = field(default=None, repr=False, compare=False)

    def mesh(self) -> TriangleMesh:
        """All bodies merged into one mesh."""
        return TriangleMesh.concatenate([b.mesh for b in self.bodies])

    def edges(self) -> FloatArray:
        """All edge segments (k, 2, 3)."""
        parts = [b.edges for b in self.bodies if len(b.edges)]
        return np.concatenate(parts) if parts else np.empty((0, 2, 3))

    def view(self, name: str) -> SavedView:
        """The saved view called `name` (case-insensitive).

        Raises:
            KeyError: If there is no such view.
        """
        for v in self.views:
            if v.name.casefold() == name.casefold():
                return v
        raise KeyError(name)

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Axis-aligned bounds of the geometry and PMI (a unit box if empty)."""
        boxes = [bb for b in self.bodies if (bb := b.mesh.bounds()) is not None]
        for a in self.annotations:
            pts = a.points()
            if len(pts):
                boxes.append((pts.min(axis=0), pts.max(axis=0)))
        if not boxes:
            return np.zeros(3), np.ones(3)
        lows = np.array([lo for lo, _ in boxes], dtype=np.float64)
        highs = np.array([hi for _, hi in boxes], dtype=np.float64)
        return lows.min(axis=0), highs.max(axis=0)


# --------------------------------------------------------------------------
# Model analysis
# --------------------------------------------------------------------------
def _rep_parameters(inst: EntityInstance) -> list[Any] | None:
    """`(name, items, context)` if `inst` is a representation."""
    rec = inst.record_of("REPRESENTATION")
    if rec is not None:
        p = rec.parameters
    elif not inst.is_complex and (
        "REPRESENTATION" in inst.keyword or inst.keyword.endswith("MODEL")
    ):
        p = inst.parameters
    else:
        return None
    if len(p) >= 3 and isinstance(p[1], list) and isinstance(p[2], EntityRef):
        return list(p)
    return None


def _placement_matrix(inst: EntityInstance) -> FloatArray:
    return Frame.from_entity(inst).matrix()


def _relationship(
    inst: EntityInstance,
) -> tuple[int, int, Any] | None:
    """`(rep_1, rep_2, transformation operator or None)` of a relationship."""
    rec = inst.record_of("REPRESENTATION_RELATIONSHIP")
    p = (
        rec.parameters
        if rec is not None
        else (inst.parameters if not inst.is_complex else [])
    )
    if len(p) < 4 or not isinstance(p[2], EntityRef) or not isinstance(p[3], EntityRef):
        return None
    op: Any = None
    if inst.has_type("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
        tp = params(inst, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
        value = tp[0] if rec is not None else tp[4]
        op = value
    return p[2].id, p[3].id, op


def _scaling(factor: float) -> FloatArray:
    return np.diag([factor, factor, factor, 1.0])


def _operator_matrix(op: EntityInstance, scale: float) -> FloatArray:
    """Matrix of a transformation operator.

    An ITEM_DEFINED_TRANSFORMATION maps item_1's frame onto item_2's.

    Args:
        op: The operator.
        scale: The first representation's length unit in the second's.

    Returns:
        The 4x4 matrix.

    Raises:
        UnsupportedEntityError: For other transformation operators.
    """
    if op.has_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D"):
        return cartesian_operator(op) @ _scaling(scale)
    if not op.has_type("ITEM_DEFINED_TRANSFORMATION"):
        raise UnsupportedEntityError(kind(op))
    p = params(op, "ITEM_DEFINED_TRANSFORMATION")
    m1 = _placement_matrix(ref(op, p[2]))
    m2 = _placement_matrix(ref(op, p[3]))
    return m2 @ _scaling(scale) @ rigid_inverse(m1)


_SI_PREFIX = {
    "EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6,
    "KILO": 1e3, "HECTO": 1e2, "DECA": 1e1, "DECI": 1e-1, "CENTI": 1e-2,
    "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12,
}  # fmt: skip


def _unit_size(unit: EntityInstance, base: float, depth: int = 0) -> float | None:
    """Size of a NAMED_UNIT in base units (metre -> `base`, radian -> `base`)."""
    if unit.has_type("SI_UNIT"):
        prefix = params(unit, "SI_UNIT")[0]
        scale = (
            _SI_PREFIX.get(prefix.name, 1.0) if isinstance(prefix, Enumeration) else 1.0
        )
        return base * scale
    if unit.has_type("CONVERSION_BASED_UNIT") and depth < 8:
        measure = ref(unit, params(unit, "CONVERSION_BASED_UNIT")[1])
        rec = next(
            (r for r in measure.records if r.keyword.endswith("MEASURE_WITH_UNIT")),
            None,
        )
        if rec is None or not isinstance(rec.parameters[1], EntityRef):
            return None
        inner = _unit_size(ref(measure, rec.parameters[1]), base, depth + 1)
        return None if inner is None else number(rec.parameters[0]) * inner
    return None


def _context_unit(context: EntityInstance, keyword: str, base: float) -> float | None:
    """Size of the context's `keyword` unit (LENGTH_UNIT, PLANE_ANGLE_UNIT)."""
    rec = context.record_of("GLOBAL_UNIT_ASSIGNED_CONTEXT")
    if rec is None:
        return None
    for unit in refs(context, rec.parameters[0]):
        if unit.has_type(keyword):
            return _unit_size(unit, base)
    return None


def _angle_unit(context: EntityInstance) -> float:
    """Radians per plane-angle unit in a representation context (default 1)."""
    return _context_unit(context, "PLANE_ANGLE_UNIT", 1.0) or 1.0


def _length_unit(context: EntityInstance) -> float | None:
    """Millimetres per length unit in a representation context."""
    return _context_unit(context, "LENGTH_UNIT", 1000.0)


def hidden_items(model: StepModel) -> set[int]:
    """Ids of items and representations made invisible by INVISIBILITY entities.

    A CONTEXT_DEPENDENT_INVISIBILITY applies only in its presentation context
    (see `pmi`), so it hides nothing here.
    """
    hidden: set[int] = set()
    for inv in model.by_type("INVISIBILITY"):
        if not inv.has_type("CONTEXT_DEPENDENT_INVISIBILITY"):
            hidden |= invisible_items(inv)
    return hidden


def _keyword(exc: Exception, inst: EntityInstance) -> str:
    """What to count as unsupported when reading `inst` failed."""
    return exc.keyword if isinstance(exc, UnsupportedEntityError) else kind(inst)


#: The most items (drawable or MAPPED_ITEM) one scene's expansion visits: a
#: hostile file nesting representations that each place the next many times
#: would otherwise ask for billions of placements. What is beyond is left
#: out and counted in `SceneStats.unsupported`.
MAX_PLACEMENTS = 250_000
#: The most triangles the drawn bodies hold together: each distinct
#: placement of an item is its own transformed copy, so a large part placed
#: many ways could exhaust memory. Placements beyond are left out and
#: counted in `SceneStats.unsupported`.
MAX_TRIANGLES = 20_000_000


class _Placement:
    """Representations, their coordinate spaces and world transforms."""

    def __init__(self, model: StepModel, unsupported: Counter[str]) -> None:
        self.model = model
        self._unsupported = unsupported
        self._visits = 0
        self._lists: dict[int, list[EntityInstance]] = {}
        self._operands = operand_ids(model)
        self.reps: dict[int, list[Any]] = {}
        self.excluded: set[int] = set()
        #: Items of constructive (supplemental) geometry representations; they
        #: are hidden even when another representation lists them too.
        self.construction: set[int] = set()
        for inst in model:
            p = _rep_parameters(inst)
            if p is not None:
                self.reps[inst.id] = p
                if any(_excluded_rep(k) for k in inst.keywords):
                    self.excluded.add(inst.id)
                if any("CONSTRUCTIVE_GEOMETRY" in k for k in inst.keywords):
                    self.construction.update(
                        v.id for v in p[1] if isinstance(v, EntityRef)
                    )
        self._parent: dict[int, int] = {}
        self._links: list[tuple[int, int, FloatArray]] = []
        for inst in model:
            if not any("RELATIONSHIP" in k for k in inst.keywords):
                continue
            rel = _relationship(inst)
            if rel is None or rel[0] not in self.reps or rel[1] not in self.reps:
                continue
            child, parent, op = rel
            if op is None:
                self._union(child, parent)
                continue
            try:
                matrix = _operator_matrix(ref(inst, op), self.scale(child, parent))
                self._links.append((child, parent, matrix))
            except BAD_DATA as exc:
                unsupported[_keyword(exc, inst)] += 1
                self._union(child, parent)
        self._up: dict[int, list[tuple[int, FloatArray]]] = {}
        for child, parent, matrix in self._links:
            gc, gp = self._find(child), self._find(parent)
            if gc != gp:
                self._up.setdefault(gc, []).append((gp, matrix))
        self._world: dict[int, list[FloatArray]] = {}
        # Representations instanced by a MAPPED_ITEM of a drawn representation
        # are reached through that item, not drawn on their own.
        self.mapped: set[int] = set()
        #: Invisible representations, and the items skipped because of them.
        self.hidden_reps: set[int] = set()
        self.hidden_found: set[int] = set()
        for rep_id in self.reps:
            if rep_id in self.excluded:
                continue
            for item in self._items(rep_id):
                if item.has_type("MAPPED_ITEM"):
                    try:
                        self.mapped.add(self._mapped(item, rep_id)[0])
                    except BAD_DATA as exc:
                        unsupported[_keyword(exc, item)] += 1

    def _items(self, rep_id: int) -> list[EntityInstance]:
        """A representation's items (dangling references are left out), cached."""
        if rep_id not in self._lists:
            self._lists[rep_id] = self._item_list(rep_id)
        return self._lists[rep_id]

    def _item_list(self, rep_id: int) -> list[EntityInstance]:
        return [
            self.model[v.id]
            for v in self.reps[rep_id][1]
            if isinstance(v, EntityRef) and v.id in self.model
        ]

    def unit(self, rep_id: int) -> float | None:
        """Millimetres per length unit of a representation, if stated."""
        try:
            return _length_unit(self.context(rep_id))
        except BAD_DATA:
            return None

    def scale(self, rep_1: int, rep_2: int) -> float:
        """The length unit of `rep_1` in that of `rep_2` (1 if not stated)."""
        a, b = self.unit(rep_1), self.unit(rep_2)
        return a / b if a and b and not np.isclose(a, b, rtol=1e-9) else 1.0

    def world_unit(self, rep: int) -> float | None:
        """The length unit of the coordinates `world` places `rep` in."""
        parents = {self._find(c): p for c, p, _ in reversed(self._links)}
        seen: set[int] = set()
        while (group := self._find(rep)) in parents and group not in seen:
            seen.add(group)
            rep = parents[group]
        return self.unit(rep)

    def _find(self, rep: int) -> int:
        root = rep
        while self._parent.get(root, root) != root:
            root = self._parent[root]
        self._parent[rep] = root
        return root

    def _union(self, a: int, b: int) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            self._parent[ra] = rb

    def world(self, rep: int, depth: int = 0) -> list[FloatArray]:
        """Every placement of a representation's coordinate space in the world."""
        group = self._find(rep)
        if group in self._world:
            return self._world[group]
        parents = self._up.get(group, [])
        if not parents or depth > 32:
            result = [np.eye(4)]
        else:
            result = [w @ m for gp, m in parents for w in self.world(gp, depth + 1)]
        self._world[group] = result[:4096]
        return self._world[group]

    def _mapped(self, item: EntityInstance, rep_id: int) -> tuple[int, FloatArray]:
        """`(mapped representation, its placement)` of a MAPPED_ITEM of `rep_id`."""
        p = params(item, "MAPPED_ITEM")
        source = ref(item, p[1])
        sp = params(source, "REPRESENTATION_MAP")
        origin = _placement_matrix(ref(source, sp[0]))
        to = ref(item, p[2])
        target = (
            cartesian_operator(to)
            if to.has_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
            else _placement_matrix(to)
        )
        mapped = ref(source, sp[1]).id
        scale = self.scale(mapped, rep_id) if mapped in self.reps else 1.0
        return mapped, target @ _scaling(scale) @ rigid_inverse(origin)

    def items(self) -> Iterator[tuple[EntityInstance, FloatArray, int]]:
        """Yield `(item, world matrix, representation id)` for drawable items.

        At most `MAX_PLACEMENTS` items are visited; if that cuts the
        expansion short, `placements beyond …` is counted as unsupported.
        """
        self._visits = 0
        for rep_id in self.reps:
            if rep_id in self.excluded or rep_id in self.mapped:
                continue
            for matrix in self.world(rep_id):
                if self._visits > MAX_PLACEMENTS:
                    break
                yield from self._expand(rep_id, matrix, 0)
        if self._visits > MAX_PLACEMENTS:
            self._unsupported[f"placements beyond {MAX_PLACEMENTS:,}"] += 1

    def _expand(
        self, rep_id: int, matrix: FloatArray, depth: int
    ) -> Iterator[tuple[EntityInstance, FloatArray, int]]:
        if self._visits > MAX_PLACEMENTS:
            return
        for item in self._items(rep_id):
            self._visits += 1
            if self._visits > MAX_PLACEMENTS:
                return
            if item.id in self._operands and any(item.has_type(k) for k in OPERANDS):
                continue  # drawn as part of the solid it makes up
            if any(
                item.has_type(k) for k in BREP_ROOTS + TESSELLATED_ROOTS + SOLID_ROOTS
            ):
                if rep_id in self.hidden_reps:
                    self.hidden_found.add(item.id)
                else:
                    yield item, matrix, rep_id
            elif item.has_type("MAPPED_ITEM") and depth < 16:
                try:
                    target, local = self._mapped(item, rep_id)
                except BAD_DATA:  # counted on construction
                    continue
                if target in self.reps and target not in self.excluded:
                    # An overflow is left out where it is drawn (not finite).
                    with np.errstate(over="ignore", invalid="ignore"):
                        placed = matrix @ local
                    yield from self._expand(target, placed, depth + 1)

    def context(self, rep_id: int) -> EntityInstance:
        """The representation's context instance."""
        return ref(self.model[rep_id], self.reps[rep_id][2])


# --------------------------------------------------------------------------
# Scene construction
# --------------------------------------------------------------------------
def _model_diagonal(model: StepModel) -> float:
    pts = []
    for v in model.by_type("VERTEX_POINT"):
        try:
            pts.append(point(ref(v, params(v, "VERTEX_POINT")[1])))
        except BAD_DATA:
            continue
    return max(spread(pts), model_size(model)) or 1.0


def _segments(
    polylines: list[tuple[int, FloatArray]],
) -> tuple[FloatArray, dict[int, tuple[int, int]]]:
    """Line segments of the edges, and each edge's `(first, count)` among them."""
    segs, ranges, at = [], {}, 0
    for edge_id, p in polylines:
        if len(p) >= 2:
            segs.append(np.stack([p[:-1], p[1:]], axis=1))
            ranges[edge_id] = (at, len(p) - 1)
            at += len(p) - 1
    return (np.concatenate(segs) if segs else np.empty((0, 2, 3))), ranges


def _face_ranges(faces: list[TessellatedFace]) -> dict[int, tuple[int, int]]:
    """Each face's `(first triangle, count)` in the concatenated mesh."""
    ranges, at = {}, 0
    for f in faces:
        n = len(f.mesh.triangles)
        ranges[f.face_id] = (at, n)
        at += n
    return ranges


def _face_mesh(
    faces: list[TessellatedFace], colours: dict[int, RGB], body_rgb: RGB
) -> TriangleMesh:
    meshes = []
    for f in faces:
        n = len(f.mesh.positions)
        rgb = np.tile(
            np.asarray(colours.get(f.face_id, body_rgb), dtype=np.float64), (n, 1)
        )
        meshes.append(
            TriangleMesh(f.mesh.positions, f.mesh.normals, rgb, f.mesh.triangles)
        )
    return TriangleMesh.concatenate(meshes)


def _stitched_check(
    item: EntityInstance, faces: list[TessellatedFace]
) -> MeshCheck | None:
    """The check of a B-rep solid's faces stitched by identity (None if not a solid)."""
    if not any(item.has_type(k) for k in _BREPS) or not faces:
        return None
    try:
        mesh = stitch([f.mesh for f in faces])
    except (KeyError, IndexError, ValueError):  # pragma: no cover - not in the corpus
        return None  # only the report needs it: never lose the body for it
    return check_mesh(mesh.positions, mesh.triangles, None)


def build_scene(
    model: StepModel,
    *,
    name: str = "",
    quality: str = "normal",
    tolerance: Tolerance | None = None,
    show_hidden: bool = False,
    default_color: RGB = DEFAULT_COLOR,
    pmi: bool = True,
    short_names: Mapping[str, str] | None = None,
    settings: Settings | None = None,
    progress: ProgressCallback | None = None,
    cache: MeshCache | None = None,
) -> Scene:
    """Tessellate the shape geometry of a parsed model.

    Args:
        model: The STEP model.
        name: A label for the scene.
        quality: `"draft"`, `"normal"` or `"fine"` (ignored with `tolerance`).
        tolerance: Explicit tessellation accuracy.
        show_hidden: Also draw items marked invisible.
        default_color: Colour for unstyled geometry.
        pmi: Also collect graphical PMI and saved views.
        short_names: The long name of each short entity name (by default,
            the repository's copy of ISO's table, if there is one).
        settings: Tessellation accuracy relative to the model's size and the
            watertight tolerance (overrides `quality`; `tolerance` overrides
            its accuracy).
        progress: Told how far it is, from the thread it runs on: work units
            (faces of B-rep items, whole other items) up to
            `TESSELLATION_SHARE`, then PMI.
        cache: Where meshes of this very file are kept on disk: used instead
            of tessellating if there are some, else given the new ones.

    Returns:
        The scene.
    """
    start = time.perf_counter()
    report: ProgressCallback = progress or (lambda _fraction, _stage: None)
    report(None, "preparing")
    source = model
    stats = SceneStats()
    if short_names is None:
        short_names = read_short_names()
    model = expand_short_names(model, short_names)
    model = resolve_references(model, stats.unsupported)
    if tolerance is not None:
        tol = tolerance
    elif settings is not None:
        tol = settings.tolerance(_model_diagonal(model))
    else:
        tol = Tolerance.for_size(_model_diagonal(model), quality)
    weld = WELD if settings is None else settings.weld
    colours = styled_colours(model)
    placement = _Placement(model, stats.unsupported)
    hidden = set() if show_hidden else hidden_items(model) | placement.construction
    placement.hidden_reps = hidden & placement.reps.keys()
    tessellators: dict[float, BrepTessellator] = {}
    pool = FacePool(model)  # large items' faces are meshed in worker processes
    readers: dict[float, SolidReader] = {}
    # What the meshes depend on besides the file (see `cache`).
    options = {
        "sag": tol.sag,
        "angle": tol.angle,
        "max_segments": tol.max_segments,
        "weld": weld,
        "hidden": show_hidden,
        "color": list(default_color),
        "short_names": sorted(short_names.items()),
    }
    kept = cache.load(options) if cache is not None else None
    made = kept or BuiltItems()
    built = made.items
    tessellated = SceneStats()  # what making the meshes adds to `stats`
    bodies: list[Body] = []
    seen: set[tuple[int, bytes]] = set()
    hidden_seen: set[int] = set()
    length_unit: float | None = None
    placed = list(placement.items())
    total = _work_units(placed, hidden, tol)
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        report(
            TESSELLATION_SHARE * min(done / total, 1.0), f"tessellating {done}/{total}"
        )

    def stage(what: str) -> Callable[[], None]:
        return lambda: report(TESSELLATION_SHARE * min(done / total, 1.0), what)

    report(0.0, "using the kept meshes" if kept else f"tessellating 0/{total}")
    placed_triangles = 0
    for item, matrix, rep_id in placed:
        key = (item.id, np.round(matrix, 9).tobytes())
        if key in seen:
            continue
        seen.add(key)
        if item.id in hidden:
            hidden_seen.add(item.id)
            continue
        if length_unit is None:
            length_unit = placement.world_unit(rep_id)
        if kept is not None and item.id in kept.failed:
            continue
        if placed_triangles > MAX_TRIANGLES:
            continue  # past the budget: nothing more is built or placed
        if item.id not in built:
            try:
                carriers = BrepTessellator.colour_carriers(item)
                body_rgb = next(
                    (colours[i] for i in carriers if i in colours), default_color
                )
                if any(item.has_type(k) for k in TESSELLATED_ROOTS):
                    faces = [
                        TessellatedFace(f.id, triangulated_mesh(f))
                        for f in triangulated_items(item)
                    ]
                    tessellated.faces += len(faces)
                    built[item.id] = BuiltItem(
                        _face_mesh(faces, colours, body_rgb),
                        np.empty((0, 2, 3)),
                        _face_ranges(faces),
                        {},
                        None,
                    )
                else:
                    unit = _angle_unit(placement.context(rep_id))
                    if unit not in tessellators:
                        tessellators[unit] = BrepTessellator(tol, unit)
                        tessellators[unit].parallel = pool
                    if any(item.has_type(k) for k in SOLID_ROOTS):
                        if unit not in readers:
                            readers[unit] = SolidReader(tessellators[unit], weld)
                        reader = readers[unit]
                        closed = reader.read(item)
                        solid = shade(closed, reader.crease)
                        rgb = np.tile(np.asarray(body_rgb), (len(solid.positions), 1))
                        built[item.id] = BuiltItem(
                            TriangleMesh(
                                solid.positions, solid.normals, rgb, solid.triangles
                            ),
                            solid.edges,
                            {},
                            {},
                            check_mesh(closed.positions, closed.triangles, None),
                        )
                    else:
                        tess = tessellators[unit]
                        tess.on_face, tess.on_join = tick, stage("joining faces")
                        try:
                            faces, polylines = tess.tessellate(item)
                        finally:
                            tess.on_face = tess.on_join = None
                        stage("checking watertightness")()
                        segments, edge_ranges = _segments(polylines)
                        built[item.id] = BuiltItem(
                            _face_mesh(faces, colours, body_rgb),
                            segments,
                            _face_ranges(faces),
                            edge_ranges,
                            _stitched_check(item, faces),
                        )
                if not np.isfinite(built[item.id].mesh.positions).all():
                    del built[item.id]
                    raise RenderError(f"#{item.id}: its mesh is not finite")
            except BAD_DATA as exc:  # a malformed body: skip it, say so
                tessellated.unsupported[_keyword(exc, item)] += 1
                made.failed.add(item.id)
                continue
            if not _counts_faces(item):
                tick()
        mesh, edges, face_ranges, edge_ranges, solid_check = built[item.id]
        body_kind: BodyKind = (
            "tessellated"
            if any(item.has_type(k) for k in TESSELLATED_ROOTS)
            else ("solid" if any(item.has_type(k) for k in _SOLIDS) else "shell")
        )
        placed_triangles += mesh.triangle_count
        if placed_triangles > MAX_TRIANGLES:
            beyond = f"triangles beyond {MAX_TRIANGLES:,}"
            stats.unsupported[beyond] = 1  # once, however many are left out
            continue
        if not np.allclose(matrix, np.eye(4)):
            with np.errstate(over="ignore", invalid="ignore"):
                mesh = mesh.transformed(matrix)
                edges = (
                    edges.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
                ).reshape(-1, 2, 3)
            if not (np.isfinite(mesh.positions).all() and np.isfinite(edges).all()):
                stats.unsupported["placements out of range"] += 1
                continue
        bodies.append(
            Body(
                name=item_name(item),
                step_id=item.id,
                kind=body_kind,
                closed=any(item.has_type(k) for k in _SOLIDS),
                mesh=mesh,
                edges=edges,
                face_ranges=face_ranges,
                edge_ranges=edge_ranges,
                solid_check=solid_check,
                item=item,
                matrix=matrix,
                angle_unit=_angle_unit(placement.context(rep_id)),
            )
        )
    for tess in tessellators.values():
        s = tess.stats
        tessellated.faces += s.faces
        tessellated.fallback_faces += s.fallback_faces
        tessellated.failed_faces += s.failed_faces
        tessellated.max_residual = max(tessellated.max_residual, s.max_residual)
        tessellated.unprojected += s.unprojected
        tessellated.unsupported.update(s.unsupported)
    for reader in readers.values():
        tessellated.sewn_solids += reader.sewn
        tessellated.sewn_gap = max(tessellated.sewn_gap, reader.sewn_gap)
        tessellated.unsewn_solids += reader.unsewn
    if kept is None:
        made.counts = {c: getattr(tessellated, c) for c in _MESH_COUNTS}
        made.unsupported = tessellated.unsupported
        if cache is not None:
            report(TESSELLATION_SHARE, "keeping the meshes")
            try:
                cache.store(options, made)
                stats.cache = "kept"
            except OSError as exc:  # a full disk: only the next load is slower
                stats.cache = f"not kept: {exc}"
    else:
        stats.cache = "used"
    for count in _MESH_COUNTS:
        setattr(stats, count, made.counts[count])
    stats.unsupported.update(made.unsupported)
    stats.hidden_items = len(hidden_seen | placement.hidden_found)
    annotations: list[Annotation] = []
    views: list[SavedView] = []
    if pmi:
        report(TESSELLATION_SHARE, "PMI")
        found = collect_pmi(
            model,
            placement.reps,
            placement.world,
            lambda rep_id: _angle_unit(placement.context(rep_id)),
            tol,
            set() if show_hidden else hidden_items(model),
            stats.unsupported,
        )
        annotations, views = found.annotations, found.views
        report((1.0 + 2 * TESSELLATION_SHARE) / 3, "linking PMI")
        link_annotations(
            model,
            annotations,
            placement.world,
            lambda rep_id: _angle_unit(placement.context(rep_id)),
            tol,
            stats.unsupported,
            drawn={i for b in bodies for i in (*b.face_ranges, *b.edge_ranges)},
        )
        stats.uuid_annotations = assign_uuids(model, annotations)
        stats.linked_annotations = sum(
            1 for a in annotations if a.applies_to or a.datums
        )
        stats.annotations = len(annotations)
        stats.hidden_annotations = found.hidden
    report(1.0, "summary")
    stats.seconds = time.perf_counter() - start
    return Scene(
        name=name,
        bodies=bodies,
        stats=stats,
        length_unit=length_unit,
        annotations=annotations,
        views=views,
        geometry=summarize_geometry(model, bodies),
        model=source,
    )


def _counts_faces(item: EntityInstance) -> bool:
    """Whether `build_scene` reports an item's progress face by face."""
    return not any(item.has_type(k) for k in TESSELLATED_ROOTS + SOLID_ROOTS)


def _work_units(
    placed: list[tuple[EntityInstance, FloatArray, int]],
    hidden: set[int],
    tol: Tolerance,
) -> int:
    """How many progress steps `build_scene` will take for these items.

    A face for each face of a B-rep item, one for any other item; each item
    once, however often it is placed.
    """
    counter = BrepTessellator(tol)
    units = 0
    for item in {item.id: item for item, _, _ in placed}.values():
        if item.id in hidden:
            continue
        if not _counts_faces(item):
            units += 1
            continue
        try:
            units += sum(1 for _ in counter.faces_of(item))
        except BAD_DATA:  # reported when it is tessellated
            continue
    return max(units, 1)


def read_model(source: str | os.PathLike[str]) -> tuple[StepModel, bytes]:
    """Read a STEP file once: the model, and the bytes it was parsed from.

    Identical repeated definitions are read as one (and reported by
    `validity.duplicate_issues`); differing ones still raise.
    """
    with open(source, "rb") as file:
        contents = file.read()
    return step21.load(io.BytesIO(contents), duplicates="merge"), contents


def load_scene(
    source: str | os.PathLike[str] | StepModel,
    *,
    quality: str = "normal",
    tolerance: Tolerance | None = None,
    show_hidden: bool = False,
    default_color: RGB = DEFAULT_COLOR,
    pmi: bool = True,
    short_names: Mapping[str, str] | None = None,
    settings: Settings | None = None,
    progress: ProgressCallback | None = None,
) -> Scene:
    """Read a STEP file (or use a parsed model) and tessellate it.

    Args:
        source: A path or an already parsed `step21.StepModel`.
        quality: `"draft"`, `"normal"` or `"fine"`.
        tolerance: Explicit tessellation accuracy (overrides `quality`).
        show_hidden: Also draw items marked invisible.
        default_color: Colour for unstyled geometry.
        pmi: Also collect graphical PMI and saved views.
        short_names: The long name of each short entity name (see `build_scene`).
        settings: Accuracy and watertight tolerance (see `build_scene`), and
            whether meshes are kept on disk (for a path).
        progress: Told how far it is (`"reading"` the file, without a
            fraction, then as in `build_scene`).

    Returns:
        The scene.
    """
    if isinstance(source, StepModel):
        model, name, cache = source, "", None
    else:
        if progress is not None:
            progress(None, "reading")
        model, contents = read_model(source)
        keep = settings is not None and settings.cache_meshes
        cache = MeshCache(contents) if keep else None
        name = os.path.basename(os.fspath(source))
    return build_scene(
        model,
        name=name,
        quality=quality,
        tolerance=tolerance,
        show_hidden=show_hidden,
        default_color=default_color,
        pmi=pmi,
        short_names=short_names,
        settings=settings,
        progress=progress,
        cache=cache,
    )
