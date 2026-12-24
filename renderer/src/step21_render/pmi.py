"""Graphical PMI (annotations) and saved views from draughting models.

Annotations are the presentation of PMI that the file itself carries
(ISO 10303-46/-47 as profiled by the CAx-IF recommended practices for PMI):

* an annotation occurrence (`ANNOTATION_OCCURRENCE`, `ANNOTATION_CURVE_OCCURRENCE`,
  `TESSELLATED_ANNOTATION_OCCURRENCE`, ...) styles one geometric item: a
  `GEOMETRIC_(CURVE_)SET` of curves (polylines, circles, B-splines, trimmed
  and composite curves) or a `TESSELLATED_GEOMETRIC_SET` of
  `TESSELLATED_CURVE_SET`s (line strips) and triangulated sets (filled text
  and arrowheads), possibly moved by a `REPOSITIONED_TESSELLATED_ITEM`;
* occurrences are items of a draughting model, directly or through
  `DRAUGHTING_CALLOUT` contents and `ANNOTATION_PLANE` elements, and are
  placed like the model's representation (its relationships to the shape and
  the assembly transforms above it);
* placeholder occurrences (`ANNOTATION_PLACEHOLDER_OCCURRENCE*`, the frames
  where a system would typeset semantic PMI) and annotation planes are not
  drawn; text made of fonts (`TEXT_LITERAL`) is counted as unsupported.

A saved view is a draughting model that holds a `CAMERA_MODEL_D3`; it shows
the annotations reachable from that model's items, invisible ones included
(files hide view-specific PMI on a layer), and no others: a view that lists
none (a plain "Top" or "Front") shows none. The camera looks along the z
axis of its view reference system with its y axis up. Two conventions occur
in practice and both are read:

* the projection point at the frame's origin and the view window at
  `view_plane_distance` along +z (AP242 files): the view looks along
  `sign(view_plane_distance) * z` at the window's centre;
* a zero view-plane distance with the eye somewhere on +z (AP203 files,
  ISO 10303-46's "z towards the viewer"): the view looks along -z at the
  frame's origin.

A `CAMERA_MODEL_D3_MULTI_CLIPPING` is a section view: it keeps the shape on
the side its planes' normals point to (`section`). A `VIEW_VOLUME` may also
clip the shape at its front, back and sides. Annotations are never clipped.

Either way the view window's `size_in_y` (or `size_in_x` over the aspect
ratio, whichever is larger) sets the zoom.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import step21
from step21 import (
    EntityInstance,
    EntityRef,
    Enumeration,
    StepModel,
)

from .camera import OrbitCamera
from .curves import IMPLICIT_KNOTS, WRAPPERS, curve_from_entity, trim_range
from .errors import RenderError, UnsupportedEntityError
from .geometry import (
    FloatArray,
    Frame,
    Tolerance,
    is_true,
    item_name,
    kind,
    number,
    params,
    point,
    ref,
    refs,
    transform_points,
)
from .mesh import RGB
from .section import Plane, Region, complement, half_space, intersection, union
from .style import ANNOTATION_STYLES, style_colour
from .tessellated import TRIANGULATED, triangulated_mesh

#: Colour of annotations without a curve or fill style.
ANNOTATION_COLOR: RGB = (0.10, 0.10, 0.12)

#: Items inside annotation geometry that carry nothing to draw.
_NOT_DRAWN = (
    "CARTESIAN_POINT",
    "AXIS2_PLACEMENT_3D",
    "AXIS2_PLACEMENT_2D",
    "AXIS1_PLACEMENT",
    "DIRECTION",
    "PLANAR_BOX",
    "PLANAR_EXTENT",
)

_CURVES = (
    "CIRCLE",
    "ELLIPSE",
    "POLYLINE",
    "B_SPLINE_CURVE_WITH_KNOTS",
    *IMPLICIT_KNOTS,
    *WRAPPERS,
)


def _no_lines() -> FloatArray:
    return np.empty((0, 2, 3))


def _no_points() -> FloatArray:
    return np.empty((0, 3))


def _no_triangles() -> FloatArray:
    return np.empty((0, 3, 3))


@dataclass(slots=True, eq=False)
class Highlight:
    """The geometry a piece of PMI applies to.

    Attributes:
        items: Ids of faces, edges (EDGE_CURVE) and bodies, drawn from the
            scene's bodies wherever they are placed.
        lines: Other referenced curves (axes, trimmed curves, edges the
            scene does not draw), as segments (k, 2, 3) in model coordinates.
        triangles: Referenced faces the scene does not draw (of a shell
            that is not part of a body), (t, 3, 3) in model coordinates.
        points: Referenced points (datum targets, placements' origins) (n, 3)
            in model coordinates.
    """

    items: frozenset[int] = frozenset()
    lines: FloatArray = field(default_factory=_no_lines)
    points: FloatArray = field(default_factory=_no_points)
    triangles: FloatArray = field(default_factory=_no_triangles)

    def __bool__(self) -> bool:
        return bool(self.items) or any(
            len(a) for a in (self.lines, self.points, self.triangles)
        )


@dataclass(frozen=True, slots=True)
class Uuid:
    """A UUID that identifies an annotation (see `uuids`).

    Attributes:
        value: The UUID as written (36 characters for a valid one).
        source: How it is given: `"v4"`, `"v5"`, `"v5, hash <function>"`,
            `"unversioned"` (a `UUID_ATTRIBUTE` of no version subtype) or
            `"anchor"` (an ANCHOR-section name, Part 21 edition 3).
        role: What it is attached to: `"occurrence"` (the annotation
            occurrence itself), `"callout"` (a draughting callout holding it)
            or `"semantics"` (the semantic PMI the annotation presents).
        item: The instance it is attached to.
        step_id: The `UUID_ATTRIBUTE` instance (None for an anchor).
    """

    value: str
    source: str
    role: str
    item: int
    step_id: int | None = None


@dataclass(slots=True, eq=False)
class Annotation:
    """One drawn annotation occurrence, in model coordinates.

    Attributes:
        name: The occurrence's name attribute (e.g. `'Linear Size.1'`).
        step_id: The occurrence's instance id.
        color: Its curve (or fill) style colour.
        lines: Line segments (k, 2, 3).
        triangles: Filled triangles (t, 3, 3).
        hidden: Made invisible (INVISIBILITY, often of a layer): not shown
            by default, but shown by the saved views that list it.
        applies_to: The geometry the PMI applies to (see `links`).
        datums: The datum features a tolerance refers to.
        semantics: The entity types the annotation presents (e.g.
            `FLATNESS_TOLERANCE`, `DIMENSIONAL_SIZE`, `DATUM_FEATURE`).
        definitions: The instances of that semantic PMI (the definitions of
            the draughting associations that present it).
        uuids: The UUIDs that identify it, its callouts or its semantic PMI.
    """

    name: str
    step_id: int
    color: RGB
    lines: FloatArray
    triangles: FloatArray
    hidden: bool = False
    applies_to: Highlight = field(default_factory=Highlight)
    datums: Highlight = field(default_factory=Highlight)
    semantics: tuple[str, ...] = ()
    definitions: tuple[int, ...] = ()
    uuids: tuple[Uuid, ...] = ()

    def points(self) -> FloatArray:
        """Every vertex (n, 3), for bounds."""
        return np.concatenate(
            [self.lines.reshape(-1, 3), self.triangles.reshape(-1, 3)]
        )


@dataclass(slots=True, eq=False)
class SavedView:
    """A saved view: a camera and the annotations it shows.

    Attributes:
        name: The camera's name (e.g. `'MBD_A'`).
        step_id: The `CAMERA_MODEL_D3` instance id.
        target: The point at the centre of the view.
        forward: The viewing direction (unit).
        up: The direction that is up on screen (unit).
        half_width: Half the view window's width.
        half_height: Half the view window's height.
        orthographic: True for a parallel projection.
        annotations: Ids of the annotation occurrences the view shows.
        section: What a section view keeps of the shape (`()`: all of it).
        limits: What the view volume's clipping keeps of the shape.
    """

    name: str
    step_id: int
    target: FloatArray
    forward: FloatArray
    up: FloatArray
    half_width: float
    half_height: float
    orthographic: bool
    annotations: frozenset[int]
    section: Region = ()
    limits: Region = ()

    def region(self, *, flip: bool = False) -> Region:
        """What the view keeps of the shape.

        Args:
            flip: Keep the other side of the section (some files write its
                planes the wrong way round).

        Raises:
            RenderError: If the region has too many planes.
        """
        cut = complement(self.section) if flip and self.section else self.section
        return intersection([cut, self.limits])

    def apply(
        self, camera: OrbitCamera, aspect: float, bounds: tuple[FloatArray, FloatArray]
    ) -> None:
        """Point `camera` the way the view does, fitting its window to `aspect`.

        Args:
            camera: The camera to set.
            aspect: Viewport width over height.
            bounds: The scene's bounds (they set the clipping range).
        """
        half = max(self.half_height, self.half_width / max(aspect, 1e-9))
        camera.set_pose(
            self.forward, self.up, self.target, half, orthographic=self.orthographic
        )
        camera.enclose(*bounds)

    def shows(self, annotation: Annotation) -> bool:
        """Whether the view shows an annotation (it lists it)."""
        return annotation.step_id in self.annotations


def is_annotation(inst: EntityInstance) -> bool:
    """Whether `inst` is an annotation occurrence that carries drawn geometry."""
    if inst.has_type("ANNOTATION_PLANE"):
        return False
    return any(
        "ANNOTATION" in k and k.endswith("OCCURRENCE") and "PLACEHOLDER" not in k
        for k in inst.keywords
    )


def _is_camera(inst: EntityInstance) -> bool:
    # The unions and intersections of a section's planes are not cameras.
    return any(
        k.startswith("CAMERA_MODEL_D3") and not k.endswith(("_UNION", "_INTERSECTION"))
        for k in inst.keywords
    )


def _styled(inst: EntityInstance) -> tuple[Any, Any]:
    """`(styles, item)` of a styled item, simple or complex."""
    rec = inst.record_of("STYLED_ITEM")
    if rec is not None and inst.is_complex:
        return rec.parameters[-2], rec.parameters[-1]
    p = inst.records[0].parameters
    if len(p) < 3:
        raise RenderError(f"#{inst.id}: a styled item needs styles and an item")
    return p[1], p[2]


def _last(inst: EntityInstance, keyword: str) -> Any:
    """The last attribute of `inst`'s `keyword` record (its own last attribute)."""
    p = params(inst, keyword)
    if not p:
        raise RenderError(f"#{inst.id}: {keyword} has no attributes")
    return p[-1]


def _members(inst: EntityInstance, seen: set[int]) -> Iterator[EntityInstance]:
    """Annotation occurrences and cameras under one item of a draughting model."""
    if inst.id in seen:
        return
    seen.add(inst.id)
    if is_annotation(inst) or _is_camera(inst):
        yield inst
        return
    for keyword in ("DRAUGHTING_CALLOUT", "ANNOTATION_PLANE"):
        if inst.has_type(keyword):
            for child in refs(inst, _last(inst, keyword)):
                yield from _members(child, seen)


def invisible_items(inv: EntityInstance) -> set[int]:
    """Ids of what an INVISIBILITY makes invisible.

    Layers stand for the items assigned to them, callouts for their
    annotations, and styled items (annotations aside) for the item they style;
    anything else (a representation, an annotation) for itself.
    """
    out: set[int] = set()
    seen: set[int] = set()
    rec = inv.record_of("INVISIBILITY") or inv.records[0]
    queue = list(rec.parameters[:1])
    while queue:
        value = queue.pop()
        if isinstance(value, list):
            queue += value
        if not isinstance(value, EntityRef) or value.id in seen:
            continue
        seen.add(value.id)
        try:
            target = ref(inv, value)
            if target.has_type("PRESENTATION_LAYER_ASSIGNMENT"):
                queue.append(_last(target, "PRESENTATION_LAYER_ASSIGNMENT"))
            elif target.has_type("DRAUGHTING_CALLOUT"):
                out.update(m.id for m in _members(target, set()))
            elif not is_annotation(target) and any(
                target.has_type(k) for k in ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM")
            ):
                styled = _styled(target)[1]
                if isinstance(styled, EntityRef):
                    out.add(styled.id)
            else:
                out.add(value.id)
        except step21.StepError:  # a broken reference hides nothing
            continue
    return out


class _Geometry:
    """Annotation geometry in the coordinates of its representation."""

    def __init__(self, tol: Tolerance, unsupported: Counter[str]) -> None:
        self.tol = tol
        self.unsupported = unsupported

    def read(
        self, item: EntityInstance, angle_unit: float, depth: int = 0
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        """`(polylines, triangle arrays (t, 3, 3))` of an item."""
        lines: list[FloatArray] = []
        tris: list[FloatArray] = []
        if depth > 32:
            raise RenderError(f"#{item.id}: annotation geometry nests too deeply")
        if item.has_type("TESSELLATED_CURVE_SET"):
            p = params(item, "TESSELLATED_CURVE_SET")
            table = _coordinates(ref(item, p[-2]))
            for strip in p[-1]:
                idx = np.asarray(strip, dtype=np.int64) - 1
                if len(idx) >= 2:
                    lines.append(table[idx])
        elif any(item.has_type(k) for k in TRIANGULATED):
            mesh = triangulated_mesh(item)
            tris.append(mesh.positions[mesh.triangles])
        elif item.has_type("TESSELLATED_GEOMETRIC_SET"):
            self._children(
                item, "TESSELLATED_GEOMETRIC_SET", angle_unit, depth, lines, tris
            )
        elif item.has_type("GEOMETRIC_CURVE_SET") or item.has_type("GEOMETRIC_SET"):
            keyword = (
                "GEOMETRIC_SET"
                if item.has_type("GEOMETRIC_SET")
                else "GEOMETRIC_CURVE_SET"
            )
            self._children(item, keyword, angle_unit, depth, lines, tris)
        elif item.has_type("ANNOTATION_FILL_AREA"):
            # Drawn as its boundary curves.
            self._children(item, "ANNOTATION_FILL_AREA", angle_unit, depth, lines, tris)
        elif item.has_type("COMPOSITE_CURVE"):
            for segment in refs(item, params(item, "COMPOSITE_CURVE")[-2]):
                sub_lines, _ = self.read(
                    ref(segment, _last(segment, "COMPOSITE_CURVE_SEGMENT")),
                    angle_unit,
                    depth + 1,
                )
                lines += sub_lines
        elif item.has_type("TRIMMED_CURVE"):
            lines.append(self._trimmed(item, angle_unit))
        elif any(item.has_type(k) for k in _CURVES):
            curve = curve_from_entity(item)
            lines.append(curve.sample(*curve.domain(), self.tol))
        elif not any(item.has_type(k) for k in _NOT_DRAWN):
            self.unsupported[kind(item)] += 1
        if item.has_type("REPOSITIONED_TESSELLATED_ITEM"):
            frame = Frame.from_entity(
                ref(item, _last(item, "REPOSITIONED_TESSELLATED_ITEM"))
            ).matrix()
            lines = [transform_points(frame, pl) for pl in lines]
            tris = [
                transform_points(frame, t.reshape(-1, 3)).reshape(-1, 3, 3)
                for t in tris
            ]
        return lines, tris

    def _children(
        self,
        item: EntityInstance,
        keyword: str,
        angle_unit: float,
        depth: int,
        lines: list[FloatArray],
        tris: list[FloatArray],
    ) -> None:
        for child in refs(item, _last(item, keyword)):
            sub_lines, sub_tris = self.read(child, angle_unit, depth + 1)
            lines += sub_lines
            tris += sub_tris

    def _trimmed(self, item: EntityInstance, angle_unit: float) -> FloatArray:
        """Sample a TRIMMED_CURVE between its trims, in its sense."""
        curve, t0, t1 = trim_range(item, angle_unit)
        return curve.sample(t0, t1, self.tol)


def _coordinates(inst: EntityInstance) -> FloatArray:
    rows = _last(inst, "COORDINATES_LIST")
    table = np.array([[number(c) for c in xyz] for xyz in rows], dtype=np.float64)
    return table.reshape(-1, 3)


def _segments(polylines: list[FloatArray]) -> FloatArray:
    segs = [np.stack([p[:-1], p[1:]], axis=1) for p in polylines if len(p) >= 2]
    return np.concatenate(segs) if segs else np.empty((0, 2, 3))


def _camera_parameters(cam: EntityInstance) -> tuple[Any, Any]:
    """`(view_reference_system, perspective_of_volume)` of a camera."""
    if cam.is_complex:
        p = params(cam, "CAMERA_MODEL_D3")
        return p[-2], p[-1]
    p = cam.records[0].parameters
    if len(p) < 3:
        raise RenderError(f"#{cam.id}: a camera needs a placement and a view volume")
    return p[1], p[2]


def saved_view(
    cam: EntityInstance, world: FloatArray, annotations: frozenset[int]
) -> SavedView:
    """Read a `CAMERA_MODEL_D3` placed by `world` (see the module notes).

    Raises:
        RenderError: For a malformed camera or view volume.
        UnsupportedEntityError: For a placement or window that cannot be read.
    """
    system, volume_ref = _camera_parameters(cam)
    frame = world @ Frame.from_entity(ref(cam, system)).matrix()
    volume = ref(cam, volume_ref)
    vp = params(volume, "VIEW_VOLUME")
    if len(vp) < 9:
        raise RenderError(f"#{volume.id}: a VIEW_VOLUME has nine attributes")
    projection = vp[0]
    distance = number(vp[2])
    window = ref(volume, vp[8])
    wp = params(window, "PLANAR_BOX")
    sx, sy = abs(number(wp[1])), abs(number(wp[2]))
    origin, y, z = frame[:3, 3], frame[:3, 1], frame[:3, 2]
    if distance != 0.0:
        # Projection runs from the projection point towards the view window.
        eye = float(point(ref(volume, vp[1]))[2])
        forward = math.copysign(1.0, (distance - eye) or distance) * z
        placed = Frame.from_entity(ref(window, wp[3]))
        centre = placed.origin + placed.x * sx / 2 + placed.y * sy / 2
        if not math.isclose(centre[2], distance, rel_tol=1e-6, abs_tol=1e-9):
            centre = np.array([0.0, 0.0, distance])  # window not in view coordinates
        target = transform_points(frame, centre[None, :])[0]
    else:
        forward, target = -z, origin
    return SavedView(
        name=item_name(cam),
        step_id=cam.id,
        target=target,
        forward=forward / np.linalg.norm(forward),
        up=y / np.linalg.norm(y),
        half_width=sx / 2,
        half_height=sy / 2,
        orthographic=not (
            isinstance(projection, Enumeration) and projection.name.upper() == "CENTRAL"
        ),
        annotations=annotations,
    )


def section_region(cam: EntityInstance, world: FloatArray) -> Region:
    """What a camera's section planes keep (`()` if it is not a section view).

    Raises:
        RenderError: For malformed or too many planes.
        UnsupportedEntityError: For clipping by anything but planes.
    """
    keyword = "CAMERA_MODEL_D3_MULTI_CLIPPING"
    if not cam.has_type(keyword):
        return ()

    def read(inst: EntityInstance, depth: int) -> Region:
        if depth > 32:
            raise RenderError(f"#{cam.id}: the section's planes nest too deeply")
        if inst.has_type("PLANE"):
            placement = ref(inst, _last(inst, "PLANE"))
            frame = world @ Frame.from_entity(placement).matrix()
            return ((half_space(frame[:3, 3], frame[:3, 2]),),)
        for name, combine in (
            (keyword, intersection),
            (keyword + "_INTERSECTION", intersection),
            (keyword + "_UNION", union),
        ):
            if inst.has_type(name):
                found = refs(inst, _last(inst, name))
                if not found:
                    raise RenderError(f"#{inst.id}: no clipping planes")
                return combine([read(child, depth + 1) for child in found])
        raise UnsupportedEntityError(kind(inst))

    return read(cam, 0)


def volume_limits(cam: EntityInstance, world: FloatArray, view: SavedView) -> Region:
    """What the clipping of a camera's view volume keeps (`()` if it is off).

    Args:
        cam: The camera.
        world: Its placement.
        view: The saved view read from it.

    Raises:
        RenderError: For a malformed camera or view volume.
    """
    system, volume_ref = _camera_parameters(cam)
    frame = world @ Frame.from_entity(ref(cam, system)).matrix()
    volume = ref(cam, volume_ref)
    vp = params(volume, "VIEW_VOLUME")
    origin, z = frame[:3, 3], frame[:3, 2]
    planes: list[Plane] = []
    # The viewing direction along z says which side of each plane is kept;
    # both planes together keep the space between them.
    clip_front, clip_back = is_true(vp[4]), is_true(vp[6])
    along = float(view.forward @ z) > 0
    if clip_front and clip_back:
        along = number(vp[3]) < number(vp[5])
    if clip_front:
        planes.append(half_space(origin + number(vp[3]) * z, z if along else -z))
    if clip_back:
        planes.append(half_space(origin + number(vp[5]) * z, -z if along else z))
    if is_true(vp[7]):
        eye = transform_points(frame, point(ref(volume, vp[1]))[None, :])[0]
        right = np.cross(view.forward, view.up)
        for axis, other, half in (
            (right, view.up, view.half_width),
            (view.up, right, view.half_height),
        ):
            for side in (axis, -axis):
                rim = view.target + half * side
                inward = -side
                if not view.orthographic:  # the pyramid from the eye
                    inward = np.cross(other, rim - eye)
                    if float(inward @ (view.target - rim)) < 0:
                        inward = -inward
                planes.append(half_space(rim, inward))
    return tuple((plane,) for plane in planes)


def _read_clipping(
    cam: EntityInstance,
    world: FloatArray,
    view: SavedView,
    unsupported: Counter[str],
) -> None:
    """Set what a view keeps; what cannot be read is counted and cuts nothing."""
    try:
        view.limits = volume_limits(cam, world, view)
        view.section = section_region(cam, world)
        view.region(flip=True)  # drawable either way round
    except UnsupportedEntityError as exc:
        unsupported[exc.keyword] += 1
    except step21.StepError:
        view.section = ()
        unsupported[kind(cam)] += 1


@dataclass(slots=True)
class PmiResult:
    """What `collect_pmi` found.

    Attributes:
        annotations: The drawn annotations.
        views: The saved views.
        hidden: How many of the annotations are invisible by default.
    """

    annotations: list[Annotation]
    views: list[SavedView]
    hidden: int


def collect_pmi(
    model: StepModel,
    reps: Mapping[int, list[Any]],
    world: Callable[[int], list[FloatArray]],
    angle_unit: Callable[[int], float],
    tol: Tolerance,
    hidden: set[int],
    unsupported: Counter[str],
) -> PmiResult:
    """Collect the annotations and saved views of a model.

    Args:
        model: The STEP model.
        reps: Every representation, as `(name, items, context)` by id.
        world: The placements of a representation's coordinate space.
        angle_unit: Radians per plane-angle unit of a representation.
        tol: Curve sampling accuracy.
        hidden: Ids of invisible items (annotation occurrences among them
            are marked `hidden`).
        unsupported: Counts entity kinds that could not be drawn.

    Returns:
        The annotations (one per occurrence, every placement included) and
        the saved views.
    """
    homes: dict[int, list[int]] = {}
    hidden_in: dict[int, set[int]] = {}
    for inv in model.by_type("CONTEXT_DEPENDENT_INVISIBILITY"):
        context = _last(inv, "CONTEXT_DEPENDENT_INVISIBILITY")
        if isinstance(context, EntityRef):
            hidden_in.setdefault(context.id, set()).update(invisible_items(inv))
    views: list[SavedView] = []
    seen_cameras: set[int] = set()
    for rep_id, p in reps.items():
        found: list[EntityInstance] = []
        for value in p[1]:
            if not isinstance(value, EntityRef) or value.id not in model:
                continue
            item = model[value.id]
            try:
                found += _members(item, set())
            except step21.StepError:  # a malformed callout or plane: skip it
                unsupported[kind(item)] += 1
        listed = frozenset(x.id for x in found if is_annotation(x))
        shown = listed - hidden_in.get(rep_id, set())
        for occ_id in listed:
            homes.setdefault(occ_id, []).append(rep_id)
        for cam in (x for x in found if _is_camera(x)):
            if cam.id in seen_cameras:
                continue
            seen_cameras.add(cam.id)
            try:
                placed = world(rep_id)[0]
                view = saved_view(cam, placed, shown)
                views.append(view)
                _read_clipping(cam, placed, view, unsupported)
            except UnsupportedEntityError as exc:
                unsupported[exc.keyword] += 1
            except step21.StepError:  # malformed camera: skip it, say so
                unsupported[kind(cam)] += 1
    geometry = _Geometry(tol, unsupported)
    annotations: list[Annotation] = []
    hidden_count = 0
    for occ in model:
        if not is_annotation(occ):
            continue
        home = homes.get(occ.id, [])
        try:
            styles, item = _styled(occ)
            unit = angle_unit(home[0]) if home else 1.0
            polylines, tris = geometry.read(ref(occ, item), unit)
        except UnsupportedEntityError as exc:
            unsupported[exc.keyword] += 1
            continue
        except step21.StepError:  # malformed geometry: skip it, say so
            unsupported[kind(occ)] += 1
            continue
        lines = _segments(polylines)
        triangles = np.concatenate(tris) if tris else np.empty((0, 3, 3))
        # An occurrence in no representation is taken to be in model space.
        matrices = [m for rep_id in home for m in world(rep_id)] or [np.eye(4)]
        placements: dict[bytes, FloatArray] = {}
        for m in matrices:
            placements.setdefault(np.round(m, 9).tobytes(), m)
        placed_lines = [
            transform_points(m, lines.reshape(-1, 3)).reshape(-1, 2, 3)
            for m in placements.values()
        ]
        placed_tris = [
            transform_points(m, triangles.reshape(-1, 3)).reshape(-1, 3, 3)
            for m in placements.values()
        ]
        annotations.append(
            Annotation(
                name=item_name(occ),
                step_id=occ.id,
                color=style_colour(occ, styles, ANNOTATION_STYLES) or ANNOTATION_COLOR,
                lines=np.concatenate(placed_lines),
                triangles=np.concatenate(placed_tris),
                hidden=occ.id in hidden,
            )
        )
        hidden_count += occ.id in hidden
    return PmiResult(annotations, views, hidden_count)
