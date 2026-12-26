"""Swept solids and constructive solid geometry (ISO 10303-42 clause 6).

Solids that are described by how they are made rather than by their faces:

* extruded and revolved faces or areas, and disks swept along a curve;
* CSG primitives (block, wedge, pyramid, cylinder, cone, eccentric cone,
  sphere, ellipsoid, torus, tetrahedron, convex hexahedron);
* `SOLID_REPLICA`s and `BOOLEAN_RESULT`s of these, of B-rep solids and of
  planar half spaces.

Each is built as one watertight indexed mesh. Booleans are computed by
manifold3d, which needs its operands watertight: the faces of B-rep solids are
stitched together first (see `stitch`).
"""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import manifold3d
import numpy as np
from step21 import OMITTED, EntityInstance, EntityRef, Enumeration, StepModel

from .brep import BrepTessellator
from .curves import WRAPPERS, Conic, Line, curve_from_entity, trim_range
from .errors import BAD_DATA, RenderError, UnsupportedEntityError
from .geometry import (
    FloatArray,
    Frame,
    IntArray,
    cartesian_operator,
    direction,
    is_true,
    kind,
    number,
    params,
    point,
    ref,
    refs,
    transform_points,
)
from .stitch import SolidMesh, stitch

TAU = 2.0 * math.pi

_AREA_SWEEPS = ("EXTRUDED_AREA_SOLID", "REVOLVED_AREA_SOLID")
_FACE_SWEEPS = ("EXTRUDED_FACE_SOLID", "REVOLVED_FACE_SOLID")

#: CSG primitives, with which of their attributes are lengths.
PRIMITIVES: dict[str, tuple[int, int]] = {
    "BLOCK": (2, 5),
    "RIGHT_ANGULAR_WEDGE": (2, 6),
    "RECTANGULAR_PYRAMID": (2, 5),
    "RIGHT_CIRCULAR_CYLINDER": (2, 4),
    "RIGHT_CIRCULAR_CONE": (2, 4),
    "ECCENTRIC_CONE": (2, 7),
    "SPHERE": (1, 2),
    "ELLIPSOID": (2, 5),
    "TORUS": (2, 4),
    "TETRAHEDRON": (0, 0),
    "CONVEX_HEXAHEDRON": (0, 0),
}
#: Solid models, likewise.
_MODELS: dict[str, tuple[int, int]] = {
    "CSG_SOLID": (0, 0),
    "SOLID_REPLICA": (0, 0),
    "EXTRUDED_AREA_SOLID": (3, 4),
    "EXTRUDED_FACE_SOLID": (3, 4),
    "REVOLVED_AREA_SOLID": (0, 0),
    "REVOLVED_FACE_SOLID": (0, 0),
    "SWEPT_DISK_SOLID": (2, 3),
}
#: Solids of these modules that are not drawn (counted as unsupported).
_UNSUPPORTED = (
    "SURFACE_CURVE_SWEPT_AREA_SOLID",
    "SURFACE_CURVE_SWEPT_FACE_SOLID",
    "THICKENED_FACE_SOLID",
    "FACETED_PRIMITIVE",
    "CYCLIDE_SEGMENT_SOLID",
)
#: Items that only count as shape when they are not operands of another item.
OPERANDS = (*PRIMITIVES, "BOOLEAN_RESULT", "FACETED_PRIMITIVE", "CYCLIDE_SEGMENT_SOLID")
#: Representation items that are read here.
SOLID_ROOTS = (*_MODELS, *PRIMITIVES, "BOOLEAN_RESULT", *_UNSUPPORTED)
_BREPS = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP")
_HALF_SPACES = ("HALF_SPACE_SOLID", "BOXED_HALF_SPACE")
_COMPOSITE = (
    "OUTER_BOUNDARY_CURVE",
    "BOUNDARY_CURVE",
    "COMPOSITE_CURVE_ON_SURFACE",
    "COMPOSITE_CURVE",
)


class ShadedMesh(NamedTuple):
    """A mesh ready to draw.

    Attributes:
        positions: Vertices (3t, 3), three per triangle.
        normals: Their unit normals, smooth but across sharp edges.
        triangles: Vertex indices (t, 3).
        edges: The sharp edges, as segments (k, 2, 3).
    """

    positions: FloatArray
    normals: FloatArray
    triangles: IntArray
    edges: FloatArray


def _first(inst: EntityInstance, keywords: Sequence[str]) -> str | None:
    """The first of the keywords that `inst` has."""
    return next((k for k in keywords if inst.has_type(k)), None)


def operand_ids(model: StepModel) -> set[int]:
    """Ids of the primitives and boolean results that make up other items."""
    out: set[int] = set()
    for keyword, first in (("BOOLEAN_RESULT", 2), ("CSG_SOLID", 1)):
        for inst in model.by_type(keyword):
            out.update(
                v.id for v in params(inst, keyword)[first:] if isinstance(v, EntityRef)
            )
    return out


def model_size(model: StepModel) -> float:
    """About how large the solids read here are (0 if there are none)."""
    size = 0.0
    found = False
    for keyword, (first, stop) in (PRIMITIVES | _MODELS).items():
        for inst in model.by_type(keyword):
            found = True
            with contextlib.suppress(*BAD_DATA):  # read when it is drawn
                for value in params(inst, keyword)[first:stop]:
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        size = max(size, 2.0 * abs(number(value)))
    if not found:
        return 0.0
    places = []
    for inst in model.by_type("CARTESIAN_POINT"):
        with contextlib.suppress(*BAD_DATA):  # a bad point is no size
            places.append(point(inst))
    return max(size, spread(places))


def spread(points: Sequence[FloatArray]) -> float:
    """The diagonal of the points' box (0 for none, or if it overflows)."""
    if len(points) < 2:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        diagonal = float(np.linalg.norm(np.ptp(np.asarray(points), axis=0)))
    return diagonal if math.isfinite(diagonal) else 0.0


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------
def _volume(mesh: SolidMesh) -> float:
    p = (mesh.positions - mesh.positions.mean(axis=0))[mesh.triangles]
    return float((p[:, 0] * np.cross(p[:, 1], p[:, 2])).sum()) / 6.0


def _outward(positions: FloatArray, triangles: IntArray) -> SolidMesh:
    """A consistently oriented mesh, turned to face outwards."""
    i, j, k = triangles.T
    mesh = SolidMesh(positions, triangles[(i != j) & (j != k) & (k != i)])
    if len(mesh.triangles) and _volume(mesh) < 0:
        mesh = SolidMesh(positions, mesh.triangles[:, [0, 2, 1]])
    return mesh


def _polyhedron(positions: Any, faces: Sequence[Sequence[int]]) -> SolidMesh:
    """A mesh from the vertex numbers of its (convex) faces."""
    triangles = [(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]
    return _outward(
        np.asarray(positions, dtype=np.float64), np.array(triangles, dtype=np.int64)
    )


def shade(mesh: SolidMesh, crease: float) -> ShadedMesh:
    """Find the normals and the sharp edges of a mesh.

    Args:
        mesh: The mesh.
        crease: Neighbouring faces that turn by more than this (radians) meet
            at a sharp edge.
    """
    triangles = mesh.triangles
    n = len(triangles)
    if not n:
        none = np.empty((0, 3))
        return ShadedMesh(none, none, triangles, np.empty((0, 2, 3)))
    corners = mesh.positions[triangles]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(area, axis=1)
    flat = length <= 1e-14 * max(float(length.max()), 1e-300)
    unit = area / np.where(flat, 1.0, length)[:, None]
    unit[flat] = 0.0
    least = math.cos(crease)
    # Every pair of corners that meet at a vertex.
    vertex = triangles.reshape(-1)
    order = np.argsort(vertex, kind="stable")
    _, start, count = np.unique(vertex[order], return_index=True, return_counts=True)
    each = np.repeat(count, count)  # how many corners meet at each corner
    one = np.repeat(order, each)
    offset = np.arange(len(one)) - np.repeat(np.cumsum(each) - each, each)
    other = order[np.repeat(np.repeat(start, count), each) + offset]
    smooth = (unit[one // 3] * unit[other // 3]).sum(axis=1) >= least
    normals = np.zeros((3 * n, 3))
    np.add.at(normals, one[smooth], area[other[smooth] // 3])
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(size == 0.0, 1.0, size)
    # Edges between (non-degenerate) faces that turn sharply.
    ends = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=-1).reshape(-1, 2)
    owner = np.repeat(np.arange(n), 3)
    ends, owner = np.sort(ends, axis=1)[~flat[owner]], owner[~flat[owner]]
    order = np.lexsort(ends.T)
    ends, owner = ends[order], owner[order]
    same = (ends[1:] == ends[:-1]).all(axis=1)
    turn = (unit[owner[1:]] * unit[owner[:-1]]).sum(axis=1) < least
    sharp = mesh.positions[ends[1:][same & turn]]
    return ShadedMesh(
        corners.reshape(-1, 3), normals, np.arange(3 * n).reshape(n, 3), sharp
    )


def _tidy(points: FloatArray, *, closed: bool) -> FloatArray:
    """A polyline without repeated points (nor the closing one)."""
    if not len(points):
        return points
    eps = float(np.ptp(points, axis=0).max()) * 1e-7
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.concatenate([[True], step > eps])]
    if closed and len(points) > 1 and np.linalg.norm(points[0] - points[-1]) <= eps:
        points = points[:-1]
    return points


def _signed_area(ring: FloatArray) -> float:
    x, y = (ring - ring[0]).T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


class _Profile:
    """A planar area: rings of points in a frame's x-y plane, the largest outside."""

    def __init__(self, frame: Frame, rings: Sequence[FloatArray]) -> None:
        flat = [_tidy(frame.to_local(r)[:, :2], closed=True) for r in rings]
        flat = [r for r in flat if len(r) >= 3 and _signed_area(r) != 0.0]
        if not flat:
            raise RenderError("a swept area has no boundary")
        flat.sort(key=lambda r: -abs(_signed_area(r)))
        for k, ring in enumerate(flat):  # anticlockwise, holes clockwise
            if (_signed_area(ring) > 0) != (k == 0):
                flat[k] = ring[::-1]
        self.points = np.concatenate(
            [frame.origin + r[:, :1] * frame.x + r[:, 1:] * frame.y for r in flat]
        )
        filled = manifold3d.triangulate([np.ascontiguousarray(r) for r in flat])
        self.triangles: IntArray = np.asarray(filled, dtype=np.int64).reshape(-1, 3)
        stops = np.cumsum([len(r) for r in flat])
        #: Which point follows each around its ring.
        self.following: IntArray = np.arange(1, len(self.points) + 1)
        self.following[stops - 1] = np.concatenate([[0], stops[:-1]])

    def swept(self, layers: IntArray, positions: FloatArray) -> SolidMesh:
        """The solid between copies of the area.

        Args:
            layers: The vertex numbers (k, n) of each copy of the points; when
                the last is the first, the solid closes on itself.
            positions: The vertices.
        """
        low, high = layers[:-1], layers[1:]
        a, b = low, low[:, self.following]
        c, d = high[:, self.following], high
        parts = [
            np.stack([a, b, c], axis=-1).reshape(-1, 3),
            np.stack([a, c, d], axis=-1).reshape(-1, 3),
        ]
        if (layers[0] != layers[-1]).any():
            parts += [layers[0][self.triangles[:, ::-1]], layers[-1][self.triangles]]
        return _outward(positions, np.concatenate(parts))

    def extruded(self, move: FloatArray) -> SolidMesh:
        """The area moved along a vector."""
        n = len(self.points)
        return self.swept(
            np.arange(2 * n).reshape(2, n),
            np.concatenate([self.points, self.points + move]),
        )

    def revolved(self, axis: Frame, angle: float, steps: int) -> SolidMesh:
        """The area turned about a frame's z axis (right-handed)."""
        n = len(self.points)
        full = angle >= TAU - 1e-9
        local = axis.to_local(self.points)
        turns = np.linspace(0.0, min(angle, TAU), steps + 1)[:, None]
        x, y, z = local.T
        positions = (
            axis.origin
            + (x * np.cos(turns) - y * np.sin(turns))[..., None] * axis.x
            + (x * np.sin(turns) + y * np.cos(turns))[..., None] * axis.y
            + np.broadcast_to(z, (steps + 1, n))[..., None] * axis.z
        )
        layers = np.arange((steps + 1) * n).reshape(steps + 1, n)
        if full:
            layers[-1] = layers[0]
        # Points on the axis stay where they are.
        radius = np.hypot(x, y)
        on_axis = radius <= 1e-7 * float(radius.max())
        layers[:, on_axis] = layers[0, on_axis]
        return self.swept(layers, positions.reshape(-1, 3))


def swept_disk(path: FloatArray, radius: float, inner: float, steps: int) -> SolidMesh:
    """A disk (with a hole, if `inner` is positive) swept along a polyline.

    Corners are mitred: the outline of each straight piece ends in the plane
    that halves the angle to the next, so every piece keeps the full radius
    and the outline does not twist.

    Raises:
        RenderError: If the path is degenerate or turns back on itself.
    """
    eps = float(np.ptp(path, axis=0).max()) * 1e-6
    closed = len(path) > 3 and float(np.linalg.norm(path[0] - path[-1])) <= eps
    path = _tidy(path, closed=False)
    if closed:
        path[-1] = path[0]
    if len(path) < 2:
        raise RenderError("a swept disk has no path")
    along = np.diff(path, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    # The normals of the planes the pieces end in.
    planes = np.empty_like(path)
    planes[1:-1] = along[:-1] + along[1:]
    if closed:
        planes[0] = planes[-1] = along[-1] + along[0]
    else:
        planes[0], planes[-1] = along[0], along[-1]
        # On a curve the first chord leaves the tangent by half a turn.
        if len(along) > 1 and along[0] @ along[1] > 0.9:
            planes[0] = 1.5 * along[0] - 0.5 * along[1]
        if len(along) > 1 and along[-1] @ along[-2] > 0.9:
            planes[-1] = 1.5 * along[-1] - 0.5 * along[-2]
    planes /= np.maximum(np.linalg.norm(planes, axis=1, keepdims=True), 1e-300)
    if (np.abs((planes[:-1] * along).sum(axis=1)) < 0.1).any():
        raise RenderError("the path of a swept disk turns back on itself")
    frame = Frame.from_axes(path[0], along[0])
    turns = np.linspace(0.0, TAU, steps, endpoint=False)[:, None]
    spokes = np.cos(turns) * frame.x + np.sin(turns) * frame.y
    radii = [radius, inner] if inner > 0.0 else [radius]
    shape = np.concatenate([path[0] + r * spokes for r in radii])
    layers = []
    for k, (p, normal) in enumerate(zip(path, planes, strict=True)):
        d = along[max(k - 1, 0)]
        shape = shape + (((p - shape) @ normal) / (d @ normal))[:, None] * d
        layers.append(shape)
    n, total = len(shape), len(path)
    ids = np.arange(n * total).reshape(total, n)
    if closed:
        # The outline comes back turned about the path: join it to the
        # nearest points of the first one.
        shift = int(np.argmin(np.linalg.norm(layers[0][:steps] - shape[0], axis=1)))
        for k in range(len(radii)):
            ids[-1, k * steps : (k + 1) * steps] = np.roll(
                ids[0, k * steps : (k + 1) * steps], -shift
            )
    ring = np.arange(steps)
    after = np.roll(ring, -1)
    sides = [(ring, after)]
    if inner > 0.0:
        sides.append((after + steps, ring + steps))  # the hole faces inwards
    parts = []
    for i, j in sides:
        a, b, c, d_ = ids[:-1, i], ids[:-1, j], ids[1:, j], ids[1:, i]
        parts += [np.stack([a, b, c], -1), np.stack([a, c, d_], -1)]
    if not closed:
        if inner > 0.0:
            quads = [(ring, after, after + steps), (ring, after + steps, ring + steps)]
            cap = np.concatenate([np.stack(q, axis=-1) for q in quads])
        else:
            cap = np.stack([np.zeros(steps - 2, int), ring[1:-1], ring[2:]], axis=-1)
        parts += [ids[0][cap[:, ::-1]], ids[-1][cap]]
    return _outward(
        np.concatenate(layers), np.concatenate([p.reshape(-1, 3) for p in parts])
    )


# --------------------------------------------------------------------------
# Sewing
# --------------------------------------------------------------------------
def _weld(positions: FloatArray, tol: float) -> IntArray:
    """Number the vertices so that those within about `tol` are the same."""
    numbers = np.arange(len(positions))
    for shift in (0.0, 0.5):  # a pair split by one grid's lines is not by both's
        _, first, cell = np.unique(
            np.floor(positions / tol + shift),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        numbers = first[cell.reshape(-1)][numbers]
        positions = positions[numbers]
    return numbers


def _drop_slivers(positions: FloatArray, triangles: IntArray, tol: float) -> IntArray:
    """Drop triangles whose three points lie on a line.

    `_split_edges` then divides the edge of the neighbour along the longest
    side, which meets those of the other two neighbours.
    """
    corners = positions[triangles]
    sides = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    return triangles[area > tol * sides.max(axis=1)]


def _split_edges(positions: FloatArray, triangles: IntArray, tol: float) -> IntArray:
    """Divide edges at the vertices of neighbours that lie on them."""
    for _ in range(12):
        ends = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=-1)
        keys = ends[..., 0] * len(positions) + ends[..., 1]
        back = ends[..., 1] * len(positions) + ends[..., 0]
        open_ = ~np.isin(keys, back)
        if not open_.any():
            break
        loose = np.unique(ends[open_])
        places = positions[loose]
        out: list[IntArray] = [triangles[~open_.any(axis=1)]]
        changed = False
        for t in np.flatnonzero(open_.any(axis=1)):
            pieces = triangles[t][None]
            for k in np.flatnonzero(open_[t]):
                a, b, c = np.roll(triangles[t], -k)
                d = positions[b] - positions[a]
                length = float(np.linalg.norm(d))
                if length <= 2 * tol:
                    continue
                d = d / length
                at = (places - positions[a]) @ d
                off = np.linalg.norm(places - positions[a] - at[:, None] * d, axis=1)
                on = (off <= tol) & (at > tol) & (at < length - tol)
                on &= ~np.isin(loose, (a, b, c))
                if on.any():
                    stops = [a, *loose[on][np.argsort(at[on])], b]
                    pieces = np.array([(p, q, c) for p, q in itertools.pairwise(stops)])
                    changed = True
                    break  # its other edges have their turn next time round
            out.append(pieces)
        triangles = np.concatenate(out)
        if not changed:
            break
    return triangles


#: The default watertight tolerance (`Settings.weld`).
WELD = 1e-5


def sew(mesh: SolidMesh, weld: float = WELD) -> tuple[manifold3d.Manifold, float]:
    """The mesh as a manifold, and the gap that had to be sewn.

    If it has gaps (the faces of some files do not share their edges), parts
    that nearly meet are sewn together: within 1e-9 of the mesh's size, then
    ten times that, and so on up to `weld`.

    Returns:
        The manifold and the tolerance used (relative to the mesh's size;
        0 when it was watertight as it was).

    Raises:
        RenderError: If the mesh is not watertight within `weld`.
    """
    span = float(np.ptp(mesh.positions, axis=0).max()) if len(mesh.positions) else 0.0
    ladder = [0.0]
    step = 1e-9
    while step <= weld * (1 + 1e-9):
        ladder.append(step)
        step *= 10.0
    if weld > 0.0 and ladder[-1] < weld * (1 - 1e-9):
        ladder.append(weld)
    for tol in ladder:
        triangles = mesh.triangles
        if tol:
            triangles = _weld(mesh.positions, tol * span)[triangles]
            i, j, k = triangles.T
            triangles = triangles[(i != j) & (j != k) & (k != i)]
            triangles = _drop_slivers(mesh.positions, triangles, 1e-12 * span)
            triangles = _split_edges(mesh.positions, triangles, tol * span)
        used, compact = np.unique(triangles, return_inverse=True)
        solid = manifold3d.Manifold(
            manifold3d.Mesh64(
                np.ascontiguousarray(mesh.positions[used]),
                np.ascontiguousarray(compact.reshape(-1, 3).astype(np.uint64)),
            )
        )
        if solid.status() == manifold3d.Error.NoError and solid.volume() > 0.0:
            return solid, tol
    raise RenderError("an operand of a boolean operation is not watertight")


def to_manifold(mesh: SolidMesh, weld: float = WELD) -> manifold3d.Manifold:
    """The mesh as a manifold, sewn within `weld` of its size (see `sew`).

    Raises:
        RenderError: If the mesh is not watertight.
    """
    return sew(mesh, weld)[0]


def from_manifold(solid: manifold3d.Manifold) -> SolidMesh:
    """The mesh of a manifold."""
    mesh = solid.to_mesh64()
    return SolidMesh(
        np.array(mesh.vert_properties, dtype=np.float64)[:, :3],
        np.array(mesh.tri_verts, dtype=np.int64).reshape(-1, 3),
    )


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
class SolidReader:
    """Reads swept and CSG solids.

    Args:
        tessellator: Tessellates B-rep faces; its tolerance and angle unit
            apply here too.
        weld: The watertight tolerance for boolean operands (see `sew`).
    """

    def __init__(self, tessellator: BrepTessellator, weld: float = WELD) -> None:
        self.brep = tessellator
        self.weld = weld
        #: Operands sewn by position, the widest relative gap sewn, and
        #: operands that could not be made watertight.
        self.sewn = 0
        self.sewn_gap = 0.0
        self.unsewn = 0
        self.tol = tessellator.tol
        self.angle_unit = tessellator.angle_unit
        self._meshes: dict[int, SolidMesh] = {}
        self._reading: set[int] = set()  # solids being read (cycle check)
        self._manifolds: dict[int, manifold3d.Manifold] = {}

    def _sew(self, mesh: SolidMesh) -> manifold3d.Manifold:
        """A boolean operand as a manifold, counting what had to be sewn."""
        try:
            solid, gap = sew(mesh, self.weld)
        except RenderError:
            self.unsewn += 1
            raise
        if gap:
            self.sewn += 1
            self.sewn_gap = max(self.sewn_gap, gap)
        return solid

    @property
    def crease(self) -> float:
        """The least angle between faces that is drawn as an edge."""
        return max(1.2 * self.tol.angle, math.radians(20.0))

    def read(self, item: EntityInstance, depth: int = 0) -> SolidMesh:
        """The mesh of a solid.

        Raises:
            UnsupportedEntityError: For solids that are not handled.
            RenderError: For malformed solids.
        """
        if depth > 64 or item.id in self._reading:
            raise RenderError(f"#{item.id}: the solid is defined by itself")
        if len(self._reading) > 64:  # every solid being read is on one path
            raise RenderError(f"#{item.id}: solids nested more than 64 deep")
        if item.id not in self._meshes:
            # A solid being read met again (a boolean through a replica of
            # itself) is a cycle, whatever depth each path restarts at.
            self._reading.add(item.id)
            try:
                self._meshes[item.id] = self._read(item, depth)
            finally:
                self._reading.discard(item.id)
        return self._meshes[item.id]

    def _read(self, item: EntityInstance, depth: int) -> SolidMesh:
        if item.has_type("CSG_SOLID"):
            return self.read(ref(item, params(item, "CSG_SOLID")[1]), depth + 1)
        if item.has_type("BOOLEAN_RESULT"):
            return self._boolean(item, depth)
        if item.has_type("SOLID_REPLICA"):
            p = params(item, "SOLID_REPLICA")
            matrix = cartesian_operator(ref(item, p[2]))
            mesh = self.read(ref(item, p[1]), depth + 1)
            if np.linalg.det(matrix[:3, :3]) < 0:
                mesh = SolidMesh(mesh.positions, mesh.triangles[:, [0, 2, 1]])
            return SolidMesh(transform_points(matrix, mesh.positions), mesh.triangles)
        if item.has_type("SWEPT_DISK_SOLID"):
            return self._swept_disk(item)
        sweep = _first(item, _AREA_SWEEPS + _FACE_SWEEPS)
        if sweep is not None:
            return self._swept(item, sweep)
        primitive = _first(item, tuple(PRIMITIVES))
        if primitive is not None:
            return self._primitive(item, primitive)
        if _first(item, _BREPS) is not None:
            return self._brep(item)
        raise UnsupportedEntityError(kind(item))

    def _brep(self, item: EntityInstance) -> SolidMesh:
        faces, _ = self.brep.tessellate(item)
        mesh = stitch([f.mesh for f in faces])
        if not len(mesh.triangles):
            raise RenderError(f"#{item.id}: a solid has no faces")
        return mesh

    # -------------------------------------------------------------- booleans
    def _boolean(self, item: EntityInstance, depth: int) -> SolidMesh:
        boxes = [np.stack([m.min(axis=0), m.max(axis=0)]) for m in self._leaves(item)]
        half = any(self._half_spaces(item))
        if not boxes:
            raise UnsupportedEntityError("HALF_SPACE_SOLID")
        low = np.min([b[0] for b in boxes], axis=0)
        high = np.max([b[1] for b in boxes], axis=0)
        mesh = from_manifold(self._evaluate(item, low, high, depth, {}))
        margin = 1e-6 * float(np.linalg.norm(high - low))
        if half and (
            (mesh.positions < low - margin).any()
            or (mesh.positions > high + margin).any()
        ):
            # What is left of a half space reaches beyond every bounded solid.
            raise UnsupportedEntityError("HALF_SPACE_SOLID")
        return mesh

    def _operands(
        self, item: EntityInstance, depth: int = 0
    ) -> Iterator[EntityInstance]:
        """The operands of a tree of boolean results, each once.

        A tree may use one operand in several places (both sides of a
        boolean, nested): it is walked as the graph it is, so `n` levels cost
        `n` steps, not `2^n`.
        """
        yield from self._distinct(item, depth, set(), set())

    def _distinct(
        self, item: EntityInstance, depth: int, seen: set[int], path: set[int]
    ) -> Iterator[EntityInstance]:
        if depth > 64 or item.id in path:
            raise RenderError(f"#{item.id}: the solid is defined by itself")
        if item.id in seen:
            return
        seen.add(item.id)
        path.add(item.id)
        if item.has_type("CSG_SOLID"):
            child = ref(item, params(item, "CSG_SOLID")[1])
            yield from self._distinct(child, depth + 1, seen, path)
        elif item.has_type("BOOLEAN_RESULT"):
            for value in params(item, "BOOLEAN_RESULT")[2:4]:
                yield from self._distinct(ref(item, value), depth + 1, seen, path)
        else:
            yield item
        path.discard(item.id)

    def _half_spaces(self, item: EntityInstance) -> Iterator[bool]:
        for operand in self._operands(item):
            yield operand.has_type("HALF_SPACE_SOLID")

    def _leaves(self, item: EntityInstance) -> Iterator[FloatArray]:
        """The points of the bounded operands."""
        for operand in self._operands(item):
            if operand.has_type("BOXED_HALF_SPACE"):
                yield self._enclosure(operand).positions
            elif _first(operand, _HALF_SPACES) is None:
                yield self.read(operand, 1).positions

    def _evaluate(
        self,
        item: EntityInstance,
        low: FloatArray,
        high: FloatArray,
        depth: int,
        done: dict[int, manifold3d.Manifold],
    ) -> manifold3d.Manifold:
        """The manifold of a tree within `low`..`high`; `done` = each node once."""
        if item.id not in done:
            if depth > 64:
                raise RenderError(f"#{item.id}: the solid is defined by itself")
            done[item.id] = self._node(item, low, high, depth, done)
        return done[item.id]

    def _node(
        self,
        item: EntityInstance,
        low: FloatArray,
        high: FloatArray,
        depth: int,
        done: dict[int, manifold3d.Manifold],
    ) -> manifold3d.Manifold:
        if item.has_type("CSG_SOLID"):
            child = ref(item, params(item, "CSG_SOLID")[1])
            return self._evaluate(child, low, high, depth + 1, done)
        if item.has_type("BOOLEAN_RESULT"):
            p = params(item, "BOOLEAN_RESULT")
            a, b = (
                self._evaluate(ref(item, v), low, high, depth + 1, done) for v in p[2:4]
            )
            operator = p[1].name.upper() if isinstance(p[1], Enumeration) else ""
            if operator == "UNION":
                return a + b
            if operator == "INTERSECTION":
                return a ^ b
            if operator == "DIFFERENCE":
                return a - b
            raise RenderError(f"#{item.id}: unknown boolean operator")
        if _first(item, _HALF_SPACES) is not None:
            return self._half_space(item, low, high)
        if item.id not in self._manifolds:
            self._manifolds[item.id] = self._sew(self.read(item, depth + 1))
        return self._manifolds[item.id]

    def _enclosure(self, item: EntityInstance) -> SolidMesh:
        """The box of a BOXED_HALF_SPACE."""
        box = ref(item, params(item, "BOXED_HALF_SPACE")[-1])
        p = params(box, "BOX_DOMAIN")[-4:]
        frame = Frame.from_axes(point(ref(box, p[0])), np.array([0.0, 0.0, 1.0]))
        return _block(frame, *(number(v) for v in p[1:]))

    def _half_space(
        self, item: EntityInstance, low: FloatArray, high: FloatArray
    ) -> manifold3d.Manifold:
        """As much of a half space as can matter near `low`..`high`."""
        boxed = item.has_type("BOXED_HALF_SPACE")
        p = params(item, "BOXED_HALF_SPACE" if boxed else "HALF_SPACE_SOLID")
        if item.is_complex:
            p = ["", *params(item, "HALF_SPACE_SOLID")[-2:]]
        surface = ref(item, p[1])
        if not surface.has_type("PLANE"):
            raise UnsupportedEntityError(f"HALF_SPACE_SOLID({kind(surface)})")
        plane = Frame.from_entity(ref(surface, params(surface, "PLANE")[1]))
        # With an agreement flag of TRUE the normal points out of the material.
        inward = -plane.z if is_true(p[2]) else plane.z
        centre = (low + high) / 2
        distance = float((centre - plane.origin) @ inward)
        reach = 4.0 * float(np.linalg.norm(high - low)) + abs(distance)
        base = Frame.from_axes(centre - distance * inward, inward)
        corner = Frame(base.origin - reach * (base.x + base.y), base.x, base.y, base.z)
        solid = self._sew(_block(corner, 2 * reach, 2 * reach, 2 * reach))
        return solid ^ self._sew(self._enclosure(item)) if boxed else solid

    # ---------------------------------------------------------------- sweeps
    def _swept(self, item: EntityInstance, keyword: str) -> SolidMesh:
        p = params(item, keyword)
        source = ref(item, p[1])
        profile = (
            self._face_profile(source)
            if keyword in _FACE_SWEEPS
            else self._area_profile(source)
        )
        if keyword.startswith("EXTRUDED"):
            return profile.extruded(direction(ref(item, p[2])) * number(p[3]))
        axis = Frame.from_entity(ref(item, p[2]))
        angle = number(p[3]) * self.angle_unit
        if angle <= 0.0:
            raise RenderError(f"#{item.id}: a solid revolved by no angle")
        local = axis.to_local(profile.points)
        radius = float(np.hypot(local[:, 0], local[:, 1]).max())
        steps = max(self.tol.segments(radius, min(angle, TAU)), 3)
        return profile.revolved(axis, angle, steps)

    def _face_profile(self, face: EntityInstance) -> _Profile:
        keyword = _first(face, ("ADVANCED_FACE", "FACE_SURFACE"))
        if keyword is None:
            raise UnsupportedEntityError(kind(face))
        frame = self._plane(ref(face, params(face, keyword)[2]))
        loops = self.brep.face_loops(face, set())
        return _Profile(frame, [loop.points()[0] for loop in loops])

    def _area_profile(self, area: EntityInstance) -> _Profile:
        if not area.has_type("CURVE_BOUNDED_SURFACE"):
            raise UnsupportedEntityError(kind(area))
        p = params(area, "CURVE_BOUNDED_SURFACE")
        if is_true(p[3]):
            raise UnsupportedEntityError("CURVE_BOUNDED_SURFACE.IMPLICIT_OUTER")
        frame = self._plane(ref(area, p[1]))
        return _Profile(frame, [self.polyline(c)[0] for c in refs(area, p[2])])

    def _plane(self, surface: EntityInstance) -> Frame:
        if not surface.has_type("PLANE"):
            raise UnsupportedEntityError(f"swept {kind(surface)}")
        return Frame.from_entity(ref(surface, params(surface, "PLANE")[1]))

    def _swept_disk(self, item: EntityInstance) -> SolidMesh:
        p = params(item, "SWEPT_DISK_SOLID")
        radius = number(p[2])
        inner = 0.0 if p[3] is OMITTED else number(p[3])
        path, _ = self.polyline(ref(item, p[1]), (number(p[4]), number(p[5])))
        return swept_disk(path, radius, inner, max(self.tol.segments(radius, TAU), 8))

    def polyline(
        self,
        inst: EntityInstance,
        span: tuple[float, float] | None = None,
        depth: int = 0,
    ) -> tuple[FloatArray, FloatArray]:
        """Sample a bounded curve.

        Args:
            inst: The curve.
            span: The parameters to start and end at (by default, all of it).
            depth: How deeply the curve is nested in others.

        Returns:
            The points (n, 3) and their parameters, in the file's units.

        Raises:
            UnsupportedEntityError: For unbounded or unknown curves.
        """
        if depth > 32:
            raise RenderError(f"#{inst.id}: the curve is defined by itself")
        wrapper = _first(inst, WRAPPERS)
        if wrapper is not None:
            return self.polyline(ref(inst, params(inst, wrapper)[1]), span, depth + 1)
        composite = _first(inst, _COMPOSITE)
        if composite is not None:
            points, t = self._composite(inst, composite, depth)
        elif inst.has_type("PCURVE"):
            p = params(inst, "PCURVE")
            plane = self._plane(ref(inst, p[1])).matrix()
            items = params(ref(inst, p[2]), "DEFINITIONAL_REPRESENTATION")[1]
            flat, t = self.polyline(ref(inst, items[0]), None, depth + 1)
            points = transform_points(plane, flat)
        elif inst.has_type("TRIMMED_CURVE"):
            curve, start, end = trim_range(inst, self.angle_unit)
            at = curve.sample_parameters(start, end, self.tol)
            points, t = curve.evaluate(at), np.abs(at - start)
            if isinstance(curve, Conic):
                t = t / self.angle_unit
        else:
            curve = curve_from_entity(inst)
            unit = self.angle_unit if isinstance(curve, Conic) else 1.0
            if span is None and isinstance(curve, Line):
                raise UnsupportedEntityError(kind(inst), "an unbounded curve")
            low, high = (
                curve.domain() if span is None else (span[0] * unit, span[1] * unit)
            )
            at = curve.sample_parameters(low, high, self.tol)
            return curve.evaluate(at), at / unit
        if span is not None:
            keep = (t > min(span)) & (t < max(span))
            ends = np.array([min(span), max(span)])
            clipped = np.clip(ends, t[0], t[-1])
            stops = np.stack([np.interp(clipped, t, c) for c in points.T], axis=1)
            points = np.concatenate([stops[:1], points[keep], stops[1:]])
            t = np.concatenate([clipped[:1], t[keep], clipped[1:]])
        return points, t

    def _composite(
        self, inst: EntityInstance, keyword: str, depth: int
    ) -> tuple[FloatArray, FloatArray]:
        p = params(inst, keyword)
        parts: list[FloatArray] = []
        times: list[FloatArray] = []
        done = 0.0
        for segment in refs(inst, p[-2]):
            q = params(segment, "COMPOSITE_CURVE_SEGMENT")
            points, t = self.polyline(ref(segment, q[-1]), None, depth + 1)
            t = t - t[0]
            if not is_true(q[-2]):
                points, t = points[::-1], (t[-1] - t)[::-1]
            parts.append(points)
            times.append(t + done)
            done += float(t[-1])
        if not parts:
            raise RenderError(f"#{inst.id}: a composite curve has no segments")
        return np.concatenate(parts), np.concatenate(times)

    # ------------------------------------------------------------ primitives
    def _turned(self, axis: Frame, outline: Any, radius: float) -> SolidMesh:
        """A closed (distance, height) outline turned about an axis."""
        flat = np.asarray(outline, dtype=np.float64)
        profile = _Profile(
            Frame(axis.origin, axis.x, axis.z, np.cross(axis.x, axis.z)),
            [axis.origin + flat[:, :1] * axis.x + flat[:, 1:] * axis.z],
        )
        return profile.revolved(axis, TAU, max(self.tol.segments(radius, TAU), 8))

    def _arc(self, radius: float, start: float, end: float) -> FloatArray:
        """Points (cos, sin) along an arc."""
        n = max(self.tol.segments(radius, end - start), 8)
        t = np.linspace(start, end, n + 1)
        return radius * np.stack([np.cos(t), np.sin(t)], axis=1)

    def _primitive(self, item: EntityInstance, keyword: str) -> SolidMesh:
        p = params(item, keyword)
        if keyword in ("TETRAHEDRON", "CONVEX_HEXAHEDRON"):
            points = [point(c) for c in refs(item, p[1])]
            if len(points) != (4 if keyword == "TETRAHEDRON" else 8):
                raise RenderError(f"#{item.id}: wrong number of points")
            return _polyhedron(
                points,
                [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
                if keyword == "TETRAHEDRON"
                else _HEXAHEDRON,
            )
        if keyword == "SPHERE":
            frame = Frame.from_axes(point(ref(item, p[2])), np.array([0.0, 0.0, 1.0]))
            radius = number(p[1])
            half = self._arc(radius, -math.pi / 2, math.pi / 2)
            return self._turned(frame, half, radius)
        frame = Frame.from_entity(ref(item, p[1]))
        size = [number(v) for v in p[2:]]
        if keyword == "BLOCK":
            return _block(frame, *size)
        if keyword == "RIGHT_ANGULAR_WEDGE":
            x, y, z, ltx = size
            outline = [(0, 0), (x, 0), (ltx, y), (0, y)]
            ring = [frame.origin + a * frame.x + b * frame.y for a, b in outline]
            return _Profile(frame, [np.array(ring)]).extruded(z * frame.z)
        if keyword == "RECTANGULAR_PYRAMID":
            x, y, h = size
            local = [(0, 0, 0), (x, 0, 0), (x, y, 0), (0, y, 0), (x / 2, y / 2, h)]
            return _polyhedron(
                transform_points(frame.matrix(), np.array(local, float)),
                [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
            )
        if keyword == "RIGHT_CIRCULAR_CYLINDER":
            h, r = size
            return self._turned(frame, [(0, 0), (r, 0), (r, h), (0, h)], r)
        if keyword == "RIGHT_CIRCULAR_CONE":
            # The placement is at the top (or apex); the axis points out of it.
            h, r, angle = size
            base = r + h * math.tan(angle * self.angle_unit)
            return self._turned(frame, [(0, -h), (base, -h), (r, 0), (0, 0)], base)
        if keyword == "TORUS":
            major, minor = size
            tube = self._arc(minor, 0.0, TAU)[:-1] + np.array([major, 0.0])
            return self._turned(frame, tube, major + minor)
        if keyword == "ELLIPSOID":
            unit = max(size)
            half = self._arc(unit, -math.pi / 2, math.pi / 2)
            ball = self._turned(Frame.identity(), half, unit)
            scaled = ball.positions * (np.array(size) / unit)
            return SolidMesh(transform_points(frame.matrix(), scaled), ball.triangles)
        a, b, h, dx, dy, ratio = size  # ECCENTRIC_CONE
        n = max(self.tol.segments(max(a, b) * max(ratio, 1.0), TAU), 8)
        t = np.linspace(0.0, TAU, n, endpoint=False)
        round_ = np.stack([a * np.cos(t), b * np.sin(t), np.zeros(n)], axis=1)
        low, i = np.arange(n), np.roll(np.arange(n), -1)
        faces: list[Sequence[int]] = [low[::-1].tolist()]
        if ratio > 0.0:
            local_ = np.concatenate([round_, round_ * ratio + (dx, dy, h)])
            faces.append((low + n).tolist())
            faces += np.stack([low, i, i + n, low + n], axis=1).tolist()
        else:
            local_ = np.concatenate([round_, [(dx, dy, h)]])
            faces += np.stack([low, i, np.full(n, n)], axis=1).tolist()
        return _polyhedron(transform_points(frame.matrix(), local_), faces)


#: The faces of a CONVEX_HEXAHEDRON, as in its WHERE rules.
_HEXAHEDRON = (
    (0, 1, 2, 3),
    (4, 7, 6, 5),
    (0, 3, 7, 4),
    (3, 2, 6, 7),
    (2, 1, 5, 6),
    (0, 4, 5, 1),
)


def _block(frame: Frame, x: float, y: float, z: float) -> SolidMesh:
    local = np.array(
        [(a, b, c) for c in (0.0, z) for a, b in ((0, 0), (x, 0), (x, y), (0, y))]
    )
    return _polyhedron(transform_points(frame.matrix(), local), _HEXAHEDRON)
