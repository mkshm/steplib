"""Points on the B-rep surfaces, from the exact geometry (Operation menu).

Every face of every drawn B-rep item gets points evaluated on its surface,
`S(u, v)`, with the face's unit normal (`S_u x S_v`, reversed where the face
or its shell says so; outward on a correctly oriented solid). Positions are
the surface's own closed form or B-spline evaluation, so they lie on the
surface to rounding; the tessellated mesh is not used. Normals come from
the surface's derivatives (central differences, about 1e-10 accurate).

Layout, per face, in the face's parameter space: rows of constant `v` a
`spacing` apart, measured along the surface, and along each row points a
`spacing` apart, measured along the row; so the spacing is even on planes
and cylinders and close to it elsewhere (rows meet at poles: a sphere's
rows get fewer points towards its poles). A point is kept when it is inside
the face's bounds (the same parameter-space rings the tessellator uses;
the bounds are sampled at `edge_sag`) and at least `offset` away, in 3-D,
from every edge bounding its face.

Normals are checked against the material (`material.MaterialClassifier`,
ray parity on the exact geometry): on each face of a B-rep solid, at the
face's point farthest from its edges, a point a short step ahead along the
normal must be outside the solid and one behind it inside. A face found the
other way round, because the file orients it wrongly (its sense or its
shell's), has its normals reversed (`PointCloud.reoriented`); one the check
cannot decide (material thinner than the classifier resolves, a face it
cannot read) keeps the file's orientation and is counted
(`PointCloud.unverified`). Shells and surface models hold no material, so
their normals are the file's.

Placed items get their placement; an item placed twice gets its points twice.
Swept and CSG solids, booleans and triangulated items are not B-reps and
are counted in `PointCloud.skipped`.

The exporter (`sample_groups`, `PointJob`) covers only the faces of point
groups (`point_groups`): group after group, features in the order picked,
each with its group's spacing and offset. A feature on a cylinder or cone
(all of one placed body's faces on that surface) goes through
`sample_rings` instead of the per-face layout: rows a spacing apart along
the first face's axis, each one ring at an even pitch all the way round,
whichever face a point falls on, the offset kept from the feature's outer
edges only (not the seams it contains). `sample_scene` (every face) stays
for the material and mesh-normal checks.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from step21 import EntityInstance, StepError

from .alignment import AlignmentError, Solved
from .brep import BREP_ROOTS, BrepTessellator
from .errors import RenderError
from .geometry import FloatArray, Frame, IntArray, Tolerance, kind
from .progress import Progress as Tasks
from .scene import Scene
from .surfaces import Cone, Cylinder, Plane, Surface
from .tessellate import FaceLoop, face_rings, newell_normal

if TYPE_CHECKING:  # material imports this module
    from .features import FaceGeometry
    from .material import MaterialClassifier
    from .point_groups import PointGroup

#: Samples along a row or column when measuring its length.
_FINE = 257
#: Columns measured to place the rows.
_COLUMNS = 9


@dataclass(slots=True)
class PointCloud:
    """Points with unit normals, in model coordinates.

    Attributes:
        points: Positions (n, 3).
        normals: Unit normals (n, 3).
        faces: Faces sampled.
        empty_faces: Faces that got no point (smaller than the spacing, or
            all within the offset of an edge).
        failed: Faces that could not be sampled, by reason.
        skipped: Items that are not B-reps, by entity type.
        reoriented: Faces of solids whose normals were reversed because they
            pointed into the material (the file orients the face wrongly).
        unverified: Faces of solids whose normals could not be checked
            against the material, so are as the file has them.
    """

    points: FloatArray = field(default_factory=lambda: np.empty((0, 3)))
    normals: FloatArray = field(default_factory=lambda: np.empty((0, 3)))
    faces: int = 0
    empty_faces: int = 0
    failed: Counter[str] = field(default_factory=Counter)
    skipped: Counter[str] = field(default_factory=Counter)
    reoriented: int = 0
    unverified: int = 0

    def __len__(self) -> int:
        return len(self.points)


# --------------------------------------------------------------------------
# One face
# --------------------------------------------------------------------------
def _arc(points: FloatArray) -> FloatArray:
    """Cumulative length along the last-but-one axis of (..., m, 3) points."""
    steps = np.linalg.norm(np.diff(points, axis=-2), axis=-1)
    zero = np.zeros((*steps.shape[:-1], 1))
    return np.concatenate([zero, np.cumsum(steps, axis=-1)], axis=-1)


def _spaced(length: float, spacing: float) -> FloatArray:
    """Positions along `length`, `spacing` apart and centred (at least one)."""
    n = max(1, round(length / spacing))
    spots: FloatArray = (np.arange(n, dtype=np.float64) + 0.5) * (length / n)
    return spots


def _rows(surface: Surface, box: tuple[float, ...], spacing: float) -> FloatArray:
    """`v` of the rows: `spacing` apart along the longest measured column."""
    u0, u1, v0, v1 = box
    us = np.linspace(u0, u1, _COLUMNS)
    vs = np.linspace(v0, v1, _FINE)
    grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
    xyz = surface.evaluate(grid_u.ravel(), grid_v.ravel()).reshape(_COLUMNS, _FINE, 3)
    arcs = _arc(xyz)
    longest = arcs[int(np.argmax(arcs[:, -1]))]
    if longest[-1] <= 0.0:
        return np.array([0.5 * (v0 + v1)])
    return np.interp(_spaced(float(longest[-1]), spacing), longest, vs)


def _row_points(
    surface: Surface, box: tuple[float, ...], rows: FloatArray, spacing: float
) -> FloatArray:
    """`(u, v)` of the points of every row, `spacing` apart along it."""
    u0, u1 = box[0], box[1]
    us = np.linspace(u0, u1, _FINE)
    out = []
    for v in rows:
        xyz = surface.evaluate(us, np.full(_FINE, v))
        arc = _arc(xyz)
        if arc[-1] <= 0.0:
            spots = np.array([0.5 * (u0 + u1)])
        else:
            spots = np.interp(_spaced(float(arc[-1]), spacing), arc, us)
        out.append(np.column_stack([spots, np.full(len(spots), v)]))
    return np.concatenate(out) if out else np.empty((0, 2))


def inside(uv: FloatArray, rings: Iterable[FloatArray]) -> FloatArray:
    """Which `uv` (n, 2) the rings enclose, by the even-odd rule.

    Points on one row (the same `v`) are tested together: the ring sides
    crossing the row are found once and each point counts the crossings to
    its left.
    """
    sides = [(ring, np.roll(ring, -1, axis=0)) for ring in rings if len(ring) >= 3]
    if not sides:
        return np.zeros(len(uv), dtype=bool)
    a = np.concatenate([s[0] for s in sides])
    b = np.concatenate([s[1] for s in sides])
    result = np.zeros(len(uv), dtype=bool)
    for v in np.unique(uv[:, 1]):
        row = np.flatnonzero(uv[:, 1] == v)
        crossing = (a[:, 1] <= v) != (b[:, 1] <= v)
        pa, pb = a[crossing], b[crossing]
        at = pa[:, 0] + (v - pa[:, 1]) * (pb[:, 0] - pa[:, 0]) / (pb[:, 1] - pa[:, 1])
        at.sort()
        result[row] = np.searchsorted(at, uv[row, 0]) % 2 == 1
    return result


def _segments(loops: list[FaceLoop]) -> tuple[FloatArray, FloatArray]:
    """The face's bounds in 3-D as segments `(starts, ends)`."""
    starts, ends = [], []
    for loop in loops:
        pts, _ = loop.points()
        if len(pts) >= 2:
            starts.append(pts)
            ends.append(np.roll(pts, -1, axis=0))
    if not starts:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(starts), np.concatenate(ends)


def far_from(
    points: FloatArray, starts: FloatArray, ends: FloatArray, offset: float
) -> FloatArray:
    """Which points are at least `offset` from every segment.

    Exact, through a grid of cells `1.25 * offset` wide: segments are split
    into pieces at most `offset / 2` long, each filed under the cell of its
    middle, so every piece within `offset` of a point is filed in the
    point's cell or a neighbouring one (3 x 3 x 3).
    """
    keep = np.ones(len(points), dtype=bool)
    if offset <= 0.0 or not len(starts) or not len(points):
        return keep
    # Split the segments so none is longer than offset / 2.
    length = np.linalg.norm(ends - starts, axis=1)
    parts = np.maximum(1, np.ceil(length / (0.5 * offset)).astype(np.int64))
    which = np.repeat(np.arange(len(starts)), parts)
    first = np.repeat(np.cumsum(parts) - parts, parts)
    k = (np.arange(len(which)) - first) / parts[which]
    d = ends[which] - starts[which]
    a = starts[which] + k[:, None] * d
    d = d / parts[which][:, None]
    # File them, and the points, in cells.
    cell = 1.25 * offset
    origin = np.minimum(points.min(axis=0), a.min(axis=0)) - 2 * cell
    span = np.maximum(points.max(axis=0), (a + d).max(axis=0)) - origin
    dims = np.floor(span / cell).astype(np.int64) + 3

    def key(ijk: IntArray) -> IntArray:
        out: IntArray = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        return out

    seg_cells = np.floor((a + 0.5 * d - origin) / cell).astype(np.int64)
    order = np.argsort(key(seg_cells), kind="stable")
    seg_keys = key(seg_cells)[order]
    a, d = a[order], d[order]
    dd = np.maximum((d * d).sum(axis=1), 1e-300)
    point_cells = np.floor((points - origin) / cell).astype(np.int64)
    near = np.zeros(len(points), dtype=bool)
    for shift in np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3):
        keys = key(point_cells + shift)
        lo = np.searchsorted(seg_keys, keys, side="left")
        hi = np.searchsorted(seg_keys, keys, side="right")
        count = hi - lo
        candidates = np.flatnonzero((count > 0) & ~near)
        if not len(candidates):
            continue
        # Every (point, piece) pair of these cells, in bounded batches.
        total = np.cumsum(count[candidates])
        start = 0
        while start < len(candidates):
            done = total[start - 1] if start else 0
            stop = int(np.searchsorted(total, done + 4_000_000, side="right"))
            stop = max(stop, start + 1)
            batch = candidates[start:stop]
            n = count[batch]
            pi = np.repeat(batch, n)
            offsets = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
            si = np.repeat(lo[batch], n) + offsets
            rel = points[pi] - a[si]
            t = np.clip((rel * d[si]).sum(axis=1) / dd[si], 0.0, 1.0)
            gap = rel - t[:, None] * d[si]
            close = (gap * gap).sum(axis=1) < offset * offset
            near[pi[close]] = True
            start = stop
    keep[near] = False
    return keep


def sample_face(
    surface: Surface,
    loops: list[FaceLoop],
    same_sense: bool,
    spacing: float,
    offset: float = 0.0,
) -> tuple[FloatArray, FloatArray]:
    """Points and unit normals on one face (see the module).

    Args:
        surface: The face's surface.
        loops: Its bounds, sampled in 3-D as the face uses them (none: the
            whole, bounded, surface).
        same_sense: The face normal is the surface normal.
        spacing: Distance between neighbouring points.
        offset: Least distance from the face's edges.

    Returns:
        `(points, normals)`, each (n, 3).

    Raises:
        RenderError: If the bounds cannot be arranged in parameter space or
            the surface is unbounded.
    """
    if loops:
        rings = face_rings(surface, loops, same_sense)
        rings = [r for r in rings if np.isfinite(r).all()]
        if not rings:
            raise RenderError("face has no usable bounds")
        box = (
            float(rings[0][:, 0].min()),
            float(rings[0][:, 0].max()),
            float(rings[0][:, 1].min()),
            float(rings[0][:, 1].max()),
        )
    else:
        box = surface.domain()
        if not np.isfinite(box).all():
            raise RenderError("an unbounded surface needs a boundary")
        u0, u1, v0, v1 = box
        rings = [np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])]
    uv = _row_points(surface, box, _rows(surface, box, spacing), spacing)
    uv = uv[inside(uv, rings)]
    points = surface.evaluate(uv[:, 0], uv[:, 1]) if len(uv) else np.empty((0, 3))
    normals = surface.normals(uv[:, 0], uv[:, 1]) if len(uv) else np.empty((0, 3))
    good = np.linalg.norm(normals, axis=1) > 0.5  # not at a pole or apex
    points, normals = points[good], normals[good]
    if not same_sense:
        normals = -normals
    keep = far_from(points, *_segments(loops), offset)
    return points[keep], normals[keep]


# --------------------------------------------------------------------------
# Full rings: the faces of one cylinder or cone, sampled together
# --------------------------------------------------------------------------
#: A ring point that rounding puts on no face (it lies on a seam the faces
#: share) is tried again this many radians either side.
_NUDGE = 1e-9


def _ring_radius(surface: Cylinder | Cone, v: FloatArray) -> FloatArray:
    if isinstance(surface, Cone):
        out: FloatArray = surface.radius + v * surface.tan
        return out
    return np.full(len(v), surface.radius)


def _own_uv(surface: Cylinder | Cone, points: FloatArray) -> FloatArray:
    """`(u, v)` of points on a cylinder or cone in its own frame (closed form)."""
    f = surface.frame
    q = points - f.origin
    return np.column_stack([np.arctan2(q @ f.y, q @ f.x), q @ f.z])


def _inside_periodic(uv: FloatArray, rings: list[FloatArray]) -> FloatArray:
    """`inside`, with `u` tried a period either way (rings may be shifted)."""
    hit = np.zeros(len(uv), dtype=bool)
    for k in (0, 1, -1, 2, -2):
        rest = ~hit
        if not rest.any():
            break
        hit[rest] = inside(uv[rest] + [k * 2 * math.pi, 0.0], rings)
    return hit


def _largest_gap_end(angles: FloatArray) -> tuple[float, float, float]:
    """The largest gap between angles around the circle: `(start, end, size)`."""
    a = np.sort(np.mod(angles, 2 * math.pi))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
    i = int(np.argmax(gaps))
    return float(a[i]), float(a[(i + 1) % len(a)]), float(gaps[i])


def sample_rings(
    faces: Sequence[FaceGeometry], spacing: float, offset: float
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Points on the faces of one cylinder or cone, in full rings.

    The faces lie on one surface (`point_groups.feature_of`). The first
    face's frame is the common frame: rows are heights along its `z`,
    `spacing` apart along the surface (the slant on a cone), in increasing
    height; each row is one ring of `n = round(2π r / spacing)` angles at an
    even pitch all the way round, counter-clockwise about `z`, the same for
    every face, starting half a pitch after the start of the arc the faces
    cover (just after the largest uncovered gap) or, for a closed ring, the
    start of the first face's own arc. A ring point is kept on the face
    whose bounds hold it, at least `offset` from the feature's outer edges:
    edges two of its faces share, or a face's own seam, are inside the
    feature and keep no clearance.

    Args:
        faces: The feature's faces, the first one picked first.
        spacing: Distance between neighbouring points.
        offset: Least distance from the feature's outer edges.

    Returns:
        `(points, normals, owner)` in item coordinates: unit normals out of
        the faces, and the index into `faces` of each point's face.

    Raises:
        RenderError: If a face is not on a cylinder or cone, or none has
            usable bounds.
    """
    surfaces: list[Cylinder | Cone] = []
    for g in faces:
        if not isinstance(g.surface, (Cylinder, Cone)):
            raise RenderError("a ring feature must be on a cylinder or a cone")
        surfaces.append(g.surface)
    common = surfaces[0]
    frame = common.frame
    rings = [face_rings(g.surface, g.loops, g.same_sense) for g in faces]
    rings = [[r for r in rs if np.isfinite(r).all()] for rs in rings]
    if not any(rings):
        raise RenderError("the feature has no usable bounds")
    outline = [np.concatenate([lp.points()[0] for lp in g.loops]) for g in faces]
    heights = np.concatenate([(p - frame.origin) @ frame.z for p in outline])
    h0, h1 = float(heights.min()), float(heights.max())
    slope = math.cos(math.atan(common.tan)) if isinstance(common, Cone) else 1.0

    def angles_of(points: FloatArray) -> FloatArray:
        q = points - frame.origin
        x, y = q @ frame.x, q @ frame.y
        far = np.hypot(x, y) > 1e-9 * (1.0 + float(np.abs(q).max()))
        out: FloatArray = np.arctan2(y[far], x[far])
        return out

    def owners(points: FloatArray) -> IntArray:
        """Index of the face holding each point (-1: none)."""
        owner = np.full(len(points), -1, dtype=np.int64)
        for k, (surface, rs) in enumerate(zip(surfaces, rings, strict=True)):
            rest = owner < 0
            if rs and rest.any():
                hit = _inside_periodic(_own_uv(surface, points[rest]), rs)
                owner[np.flatnonzero(rest)[hit]] = k
        return owner

    def ring(angles: FloatArray, h: float) -> FloatArray:
        out: FloatArray = common.evaluate(angles, np.full(len(angles), h))
        return out

    # Where the rings start.
    middle = 0.5 * (h0 + h1)
    gap_start, gap_end, gap = _largest_gap_end(
        np.concatenate([angles_of(p) for p in outline])
    )
    mid_gap = np.array([gap_start + 0.5 * gap])
    own = Counter(p.edge_id for lp in faces[0].loops for p in lp.pieces)
    seams = [
        p.points
        for lp in faces[0].loops
        for p in lp.pieces
        if own[p.edge_id] > 1 and len(angles_of(p.points))
    ]
    if gap > 0.0 and owners(ring(mid_gap, middle))[0] < 0:
        start = gap_end  # an open arc: from its beginning
    elif seams:
        start = float(angles_of(seams[0])[0])  # a full face: from its seam
    else:
        start = _largest_gap_end(angles_of(outline[0]))[1]
    # The rings.
    rows = (
        h0 + _spaced((h1 - h0) / slope, spacing) * slope if h1 > h0 else np.array([h0])
    )
    radii = _ring_radius(common, rows)
    chunks = []
    for h, r in zip(rows, radii, strict=True):
        if not r > 0.0:
            continue
        count = max(1, round(2 * math.pi * float(r) / spacing))
        steps = np.arange(count, dtype=np.float64) + 0.5
        chunks.append(ring(start + steps * (2 * math.pi / count), float(h)))
    points = np.concatenate(chunks) if chunks else np.empty((0, 3))
    owner = owners(points)
    for nudge in (_NUDGE, -_NUDGE):
        lost = np.flatnonzero(owner < 0)
        if not len(lost):
            break
        q = points[lost] - frame.origin
        turned = np.arctan2(q @ frame.y, q @ frame.x) + nudge
        moved = common.evaluate(turned, q @ frame.z)
        owner[lost] = owners(moved)
    keep = owner >= 0
    points, owner = points[keep], owner[keep]
    normals = np.empty_like(points)
    for k, (g, surface) in enumerate(zip(faces, surfaces, strict=True)):
        mine = owner == k
        if mine.any():
            uv = _own_uv(surface, points[mine])
            sign = (1.0 if g.same_sense else -1.0) * (-1.0 if g.flipped else 1.0)
            normals[mine] = sign * surface.normals(uv[:, 0], uv[:, 1])
    good = np.linalg.norm(normals, axis=1) > 0.5  # not at the apex
    points, normals, owner = points[good], normals[good], owner[good]
    # The feature's outer edges: those not shared inside it.
    uses = Counter(p.edge_id for g in faces for lp in g.loops for p in lp.pieces)
    starts, ends = [], []
    for g in faces:
        for lp in g.loops:
            for piece in lp.pieces:
                if uses[piece.edge_id] == 1 and len(piece.points) >= 2:
                    starts.append(piece.points[:-1])
                    ends.append(piece.points[1:])
    if starts:
        clear = far_from(points, np.concatenate(starts), np.concatenate(ends), offset)
        points, normals, owner = points[clear], normals[clear], owner[clear]
    return points, normals, owner


def plane_of(loops: list[FaceLoop]) -> Plane:
    """The plane of a plain FACE (a faceted B-rep's), facing as the face."""
    pts = np.concatenate([loop.points()[0] for loop in loops])
    outer = next((loop for loop in loops if loop.outer), loops[0])
    normal = newell_normal(outer.points()[0])
    if not np.linalg.norm(normal) > 0:
        raise RenderError("degenerate planar face")
    return Plane(Frame.from_axes(pts.mean(axis=0), normal))


# --------------------------------------------------------------------------
# The scene
# --------------------------------------------------------------------------
type Progress = Callable[[int, int], None]
#: How far `_orient` steps off a face, relative to the model's size (at most).
PROBE_STEP = 1e-4
#: Points of a face `_orient` considers for its probe.
_PROBE_CANDIDATES = 64


@dataclass(slots=True)
class _FacePoints:
    """One face's points in its item's coordinates, and its bounds."""

    points: FloatArray
    normals: FloatArray
    starts: FloatArray
    ends: FloatArray


def _edge_gaps(points: FloatArray, starts: FloatArray, ends: FloatArray) -> FloatArray:
    """Distance from each of `points` to the nearest of the segments."""
    if not len(starts):
        return np.full(len(points), np.inf)
    ab = ends - starts
    length2 = np.where((ab * ab).sum(axis=1) > 0, (ab * ab).sum(axis=1), 1.0)
    rel = points[:, None, :] - starts[None, :, :]
    t = np.clip((rel * ab[None]).sum(axis=2) / length2, 0.0, 1.0)
    nearest = starts[None] + t[..., None] * ab[None]
    gaps: FloatArray = np.linalg.norm(nearest - points[:, None, :], axis=2).min(axis=1)
    return gaps


def _probe(face: _FacePoints) -> tuple[int, float]:
    """The face's point farthest from its edges (of a spread of candidates)."""
    count = len(face.points)
    pick = np.unique(np.linspace(0, count - 1, min(count, _PROBE_CANDIDATES)).round())
    pick = pick.astype(np.int64)
    gaps = _edge_gaps(face.points[pick], face.starts, face.ends)
    best = int(np.argmax(gaps))
    return int(pick[best]), float(gaps[best])


def _orient(
    faces: list[_FacePoints],
    classifier: MaterialClassifier,
    index: int,
    matrix: FloatArray,
    size: float,
    cloud: PointCloud,
    tick: Callable[[], None],
) -> None:
    """Reverse the normals of faces that point into body `index`'s material.

    The faces are the item's, in its own coordinates; `matrix` places them
    as `scene.bodies[index]`, against whose solid they are checked.
    """
    turn = np.linalg.inv(matrix[:3, :3]).T  # normals transform by M^-T
    scale = abs(float(np.linalg.det(matrix[:3, :3]))) ** (1.0 / 3.0)
    for face in faces:
        tick()
        if not len(face.points):
            continue
        i, gap = _probe(face)
        point = matrix[:3, :3] @ face.points[i] + matrix[:3, 3]
        normal = turn @ face.normals[i]
        normal /= np.linalg.norm(normal)
        step = min(PROBE_STEP * size, gap * scale / 4.0)
        found = classifier.facing(index, point, normal, step)
        if found == "in":
            face.normals = -face.normals
            cloud.reoriented += 1
        elif found is None:
            cloud.unverified += 1


def _local(
    item: EntityInstance,
    tess: BrepTessellator,
    spacing: float,
    offset: float,
    cloud: PointCloud,
    tick: Callable[[], None],
) -> list[_FacePoints]:
    """Points and normals of one B-rep item's faces in its own coordinates."""
    faces: list[_FacePoints] = []
    for face, flipped in tess.faces_of(item):
        tick()
        cloud.faces += 1
        try:
            loops = tess.face_loops(face, set())
            surface, same_sense = tess._face_surface(face)
            if surface is None:
                if not loops or face.has_type("ADVANCED_FACE"):
                    raise RenderError("face without a surface")
                surface, same_sense = plane_of(loops), True
            p, n = sample_face(surface, loops, same_sense, spacing, offset)
        except (StepError, RenderError, ValueError, IndexError) as exc:
            reason = exc.keyword if hasattr(exc, "keyword") else type(exc).__name__
            cloud.failed[str(reason)] += 1
            continue
        if not len(p):
            cloud.empty_faces += 1
        faces.append(_FacePoints(p, -n if flipped else n, *_segments(loops)))
    return faces


def brep_bodies(scene: Scene) -> list[int]:
    """Indices of the scene's bodies that are B-rep items."""
    return [
        i
        for i, b in enumerate(scene.bodies)
        if b.item is not None and any(b.item.has_type(k) for k in BREP_ROOTS)
    ]


def sample_scene(
    scene: Scene,
    spacing: float,
    offset: float = 0.0,
    *,
    edge_sag: float | None = None,
    progress: Progress | None = None,
    orient: bool = True,
) -> PointCloud:
    """Points on every face of the scene's B-rep bodies (see the module).

    Args:
        scene: A scene built by `build_scene` (its bodies keep their items).
        spacing: Distance between neighbouring points (model units).
        offset: Least distance from a face's edges (model units).
        edge_sag: Accuracy of the sampled bounds (default: a millionth of
            the model's size, or a hundredth of the spacing if smaller).
        progress: Called with `(steps done, steps)`: a step is a face
            sampled or a face's normals checked (each item once).
        orient: Check the normals of solids' faces against the material and
            reverse those pointing into it (see the module).

    Returns:
        The points, in model coordinates.

    Raises:
        ValueError: If `spacing` is not positive.
    """
    if not spacing > 0.0:
        raise ValueError("the spacing must be positive")
    lo, hi = scene.bounds()
    size = float(np.linalg.norm(hi - lo)) or 1.0
    sag = edge_sag or min(size * 1e-6, spacing * 1e-2)
    cloud = PointCloud()
    tessellators: dict[float, BrepTessellator] = {}
    local: dict[int, tuple[FloatArray, FloatArray]] = {}
    wanted = brep_bodies(scene)
    classifier: MaterialClassifier | None = None
    if orient and wanted:
        from .material import MaterialClassifier  # it uses this module

        classifier = MaterialClassifier(scene)
    # The steps: each item's faces, sampled and (in a solid) checked, once.
    counter = BrepTessellator(Tolerance(sag))
    first: dict[int, int] = {}  # item id -> faces
    total = 0
    for index in wanted:
        item = scene.bodies[index].item
        if item is None or item.id in first:
            continue
        try:
            first[item.id] = sum(1 for _ in counter.faces_of(item))
        except StepError:  # counted as failed when it is sampled
            first[item.id] = 0
        checked = classifier is not None and classifier.holds(index)
        total += first[item.id] * (2 if checked else 1)
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        if progress is not None and done <= total:
            progress(done, total)

    chosen = set(wanted)
    for i, b in enumerate(scene.bodies):
        if i not in chosen:
            cloud.skipped[b.kind if b.item is None else kind(b.item)] += 1
    points, normals = [], []
    for index in wanted:
        body = scene.bodies[index]
        item = body.item
        if item is None:  # pragma: no cover - brep_bodies keeps items only
            continue
        if item.id not in local:
            if body.angle_unit not in tessellators:
                accuracy = Tolerance(sag, math.radians(2.0), 4096)
                tessellators[body.angle_unit] = BrepTessellator(
                    accuracy, body.angle_unit
                )
            tess = tessellators[body.angle_unit]
            faces = _local(item, tess, spacing, offset, cloud, tick)
            if classifier is not None and classifier.holds(index):
                _orient(faces, classifier, index, body.matrix, size, cloud, tick)
            local[item.id] = (
                np.concatenate([f.points for f in faces] or [np.empty((0, 3))]),
                np.concatenate([f.normals for f in faces] or [np.empty((0, 3))]),
            )
        else:
            cloud.faces += sum(1 for _ in tessellators[body.angle_unit].faces_of(item))
        p, n = local[item.id]
        m = body.matrix
        points.append(p @ m[:3, :3].T + m[:3, 3])
        turned = n @ np.linalg.inv(m[:3, :3])  # normals transform by M^-T
        length = np.linalg.norm(turned, axis=1, keepdims=True)
        normals.append(turned / np.where(length > 0, length, 1.0))
    if points:
        cloud.points, cloud.normals = np.concatenate(points), np.concatenate(normals)
    return cloud


def estimate(scene: Scene, spacing: float) -> int:
    """About how many points `spacing` gives (B-rep area over spacing²)."""
    area = sum(scene.bodies[i].mesh.area() for i in brep_bodies(scene))
    return round(area / (spacing * spacing))


@dataclass(slots=True)
class GroupCloud(PointCloud):
    """The points of point groups, group after group (see `sample_groups`).

    Attributes:
        counts: Points per group, in the groups' order.
        missing: Picked faces not in the scene (a body or face gone).
    """

    counts: list[int] = field(default_factory=list)
    missing: int = 0


def _is_ring(geometry: FaceGeometry) -> bool:
    return isinstance(geometry.surface, (Cylinder, Cone))


def sample_groups(
    scene: Scene,
    groups: Sequence[PointGroup],
    *,
    progress: Progress | None = None,
    orient: bool = True,
) -> GroupCloud:
    """Points on the faces of point groups, in the groups' order.

    Group after group; within a group, feature after feature in the order
    picked; a feature on a cylinder or cone is sampled in full rings
    (`sample_rings`), any other face row by row (`sample_face`), each with
    its group's spacing and offset. Faces in no group get no points. Each
    face is placed by its body's matrix, and its normals are checked
    against its body's solid as `sample_scene` does.

    Args:
        scene: A scene built by `build_scene` (its bodies keep their items).
        groups: The groups, in export order.
        progress: Called with `(steps done, steps)`: a step is a face
            sampled or a face's normals checked.
        orient: Check the normals of solids' faces against the material.

    Returns:
        The points in STEP coordinates, with per-group counts.
    """
    from .features import FeatureReader  # features is heavy; only here
    from .material import MaterialClassifier  # it uses this module

    reader = FeatureReader(scene)
    lo, hi = scene.bounds()
    size = float(np.linalg.norm(hi - lo)) or 1.0
    cloud = GroupCloud()
    classifier = MaterialClassifier(scene) if orient and brep_bodies(scene) else None

    def checked(body: int) -> bool:
        return classifier is not None and classifier.holds(body)

    total = sum(
        1 + (1 if checked(body) else 0) for g in groups for body, _ in g.faces()
    )
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        if progress is not None and done <= total:
            progress(done, total)

    points: list[FloatArray] = []
    normals: list[FloatArray] = []
    for group in groups:
        count = 0
        for feature in group.features:
            found: list[tuple[int, FaceGeometry]] = []
            for body, face in feature:
                tick()
                if checked(body):
                    tick()
                try:
                    gone = not 0 <= body < len(scene.bodies)
                    if gone or face not in reader.face_ids(body):
                        cloud.missing += 1
                        continue
                    found.append((body, reader.geometry(body, face)))
                except AlignmentError as exc:
                    cloud.failed[str(exc)] += 1
            for body, faces, owner in _feature_points(found, group, cloud):
                matrix = scene.bodies[body].matrix
                if classifier is not None and classifier.holds(body):
                    _orient(faces, classifier, body, matrix, size, cloud, lambda: None)
                for p, n in _in_order(faces, owner):
                    points.append(p @ matrix[:3, :3].T + matrix[:3, 3])
                    turned = n @ np.linalg.inv(matrix[:3, :3])  # normals by M^-T
                    length = np.linalg.norm(turned, axis=1, keepdims=True)
                    normals.append(turned / np.where(length > 0, length, 1.0))
                    count += len(p)
        cloud.counts.append(count)
    if points:
        cloud.points, cloud.normals = np.concatenate(points), np.concatenate(normals)
    return cloud


type _Run = tuple[int, list[_FacePoints], IntArray | None]


def _in_order(
    faces: list[_FacePoints], owner: IntArray | None
) -> list[tuple[FloatArray, FloatArray]]:
    """A run's points and normals in export order.

    Without `owner`, face after face; with it (a ring feature), every point
    back in its ring position, `owner` naming each point's face.
    """
    if owner is None:
        return [(f.points, f.normals) for f in faces]
    points = np.empty((len(owner), 3))
    normals = np.empty((len(owner), 3))
    for k, f in enumerate(faces):
        mine = owner == k
        points[mine], normals[mine] = f.points, f.normals
    return [(points, normals)]


def _feature_points(
    found: list[tuple[int, FaceGeometry]], group: PointGroup, cloud: PointCloud
) -> list[_Run]:
    """One feature's points per face, in item coordinates, as runs.

    A run is `(body, faces, owner)`: a ring feature is one run (its faces
    share a body) whose `owner` gives each ring point's face, so the faces
    can be oriented one by one and the points put back in ring order; any
    other face is a run of its own, `owner` None.
    """
    if not found:
        return []
    if _is_ring(found[0][1]) and all(_is_ring(g) for _, g in found):
        geometries = [g for _, g in found]
        cloud.faces += len(geometries)
        try:
            p, n, owner = sample_rings(geometries, group.spacing, group.offset)
        except (RenderError, ValueError, IndexError) as exc:
            cloud.failed[type(exc).__name__] += len(geometries)
            return []
        faces = []
        for k, g in enumerate(geometries):
            mine = owner == k
            if not mine.any():
                cloud.empty_faces += 1
            faces.append(_FacePoints(p[mine], n[mine], *_segments(g.loops)))
        return [(found[0][0], faces, owner)]
    out: list[_Run] = []
    for body, g in found:
        cloud.faces += 1
        try:
            p, n = sample_face(
                g.surface, g.loops, g.same_sense, group.spacing, group.offset
            )
        except (RenderError, ValueError, IndexError) as exc:
            cloud.failed[type(exc).__name__] += 1
            continue
        if not len(p):
            cloud.empty_faces += 1
        face = _FacePoints(p, -n if g.flipped else n, *_segments(g.loops))
        out.append((body, [face], None))
    return out


#: `estimate_group`'s ceiling (a spacing too fine to count).
_MOST_POINTS = 10**18


def estimate_group(scene: Scene, group: PointGroup) -> int:
    """About how many points a group gives (its faces' drawn area / spacing²)."""
    area = 0.0
    for body, face in group.faces():
        if not 0 <= body < len(scene.bodies):
            continue
        b = scene.bodies[body]
        span = b.face_ranges.get(face)
        if span is None:
            continue
        first, count = span
        tri = b.mesh.triangles[first : first + count]
        a, c, d = (b.mesh.positions[tri[:, k]] for k in range(3))
        area += 0.5 * float(np.linalg.norm(np.cross(c - a, d - a), axis=1).sum())
    if not group.spacing > 0.0:
        return _MOST_POINTS
    about = area / group.spacing / group.spacing  # inf when it overflows
    return (
        round(about) if math.isfinite(about) and about < _MOST_POINTS else _MOST_POINTS
    )


def write_xyz(path: Path, cloud: PointCloud, alignment: Solved | None = None) -> None:
    """Write `x y z i j k` lines, space separated, in model units.

    With `alignment`, in its coordinates: `R (p - T)` and `R n` (the cloud
    itself, in STEP coordinates, is not changed).
    """
    points, normals = cloud.points, cloud.normals
    if alignment is not None:
        points, normals = alignment.to_alignment(points), alignment.turn(normals)
    data = np.hstack([points, normals])
    with path.open("w", encoding="ascii", newline="\n") as f:
        np.savetxt(f, data, fmt="%.12g", delimiter=" ")


def free_path(folder: Path, stem: str, suffix: str = "") -> Path:
    """`<folder>/<stem>-points[-<suffix>].xyz`, numbered if that file exists."""
    base = f"{stem}-points" + (f"-{suffix}" if suffix else "")
    path = folder / f"{base}.xyz"
    n = 2
    while path.exists():
        path = folder / f"{base}-{n}.xyz"
        n += 1
    return path


def safe_suffix(name: str) -> str:
    """An alignment's name made safe for a file name.

    Letters, digits, `-` and `_` are kept, every run of anything else
    becomes one `_` (trimmed at the ends), at most 40 characters;
    `"alignment"` if nothing is left.
    """
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:40].strip("_")
    return text or "alignment"


# --------------------------------------------------------------------------
# A background job
# --------------------------------------------------------------------------
type JobStatus = Literal["running", "done", "failed"]


@dataclass(slots=True)
class PointJob:
    """Sampling a scene and writing the file, in a background thread.

    Attributes:
        path: The file written.
        groups: The point groups written, in order (`sample_groups`).
        status: `"running"`, `"done"` or `"failed"`.
        done: Steps done so far (faces sampled or checked).
        total: Steps to do (0 until the job knows).
        cloud: The points, when done (in STEP coordinates).
        error: Why it failed.
        seconds: How long it took.
        alignment: The coordinate system written, by name (None: STEP).
    """

    path: Path
    groups: list[PointGroup]
    status: JobStatus = "running"
    done: int = 0
    total: int = 0
    cloud: GroupCloud | None = None
    error: str = ""
    seconds: float = 0.0
    alignment: tuple[str, Solved] | None = None
    _thread: threading.Thread | None = field(default=None, repr=False)

    def start(
        self,
        scene: Scene,
        notify: Callable[[], None] | None = None,
        progress: Tasks | None = None,
    ) -> None:
        """Sample `scene` and write `path` in a daemon thread.

        `notify` is called as bodies are done; a task of `progress` tells how
        many.
        """
        task = None if progress is None else progress.start("Surface points")

        def report(done: int, total: int) -> None:
            self.done, self.total = done, total
            if task is not None:
                task.update(done / total if total else None, f"face {done}/{total}")
            if notify is not None:
                notify()

        def work() -> None:
            start = time.perf_counter()
            try:
                if task is not None:
                    task.update(None, "reading the solids")
                cloud = sample_groups(scene, self.groups, progress=report)
                if task is not None:
                    task.update(None, f"writing {self.path.name}")
                write_xyz(
                    self.path,
                    cloud,
                    None if self.alignment is None else self.alignment[1],
                )
                self.cloud, self.status = cloud, "done"
            except (OSError, ValueError, StepError, MemoryError) as exc:
                self.error, self.status = f"{type(exc).__name__}: {exc}", "failed"
            self.seconds = time.perf_counter() - start
            if task is not None:
                task.finish(self.error)
            if notify is not None:
                notify()

        self._thread = threading.Thread(target=work, name="surface-points", daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the job (for tests and scripts)."""
        if self._thread is not None:
            self._thread.join(timeout)
