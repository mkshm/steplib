"""Triangulate one trimmed face in its surface's parameter space.

The pipeline for a face is:

1. its bounding loops (already sampled in 3-D, one piece per oriented edge)
   are mapped to `(u, v)` with the surface's inverse;
2. on periodic surfaces the loops are unwrapped, seam edges used twice are
   put a period apart, poles/apexes (where `u` is undefined) become segments,
   and loops that wind once around the surface are joined into a band or
   closed against a pole;
3. the resulting polygon with holes is triangulated, using every vertex (an
   ear clipper that skips collinear ones would cut the corner of an arc that
   is straight in parameter space, as on a cylinder's rim);
4. every triangle is cut along a grid of `u`/`v` lines chosen from the
   surface curvature, so no triangle spans more than one grid cell; triangles
   share the points made on their common sides;
5. interior vertices are mapped back with `S(u, v)`; vertices on the face
   boundary keep the exact edge samples (points created on a boundary chord
   are interpolated along that chord), so neighbouring faces meet without
   cracks. Boundary vertices are identified by the STEP vertex or edge they
   are on (`FaceMesh.nodes` and `border`), so that `stitch` can join faces.

Faces that cannot be handled this way fall back to a triangulation of the 3-D
boundary projected onto its best-fit plane.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

import manifold3d
import numpy as np

from .errors import RenderError
from .geometry import FloatArray, IntArray, Tolerance
from .surfaces import Surface

#: A vertex while cutting: (u, v, x, y, z, exact).
type _Vert = tuple[float, float, float, float, float, bool]
#: What a boundary vertex is: ("v", id of a STEP vertex), or an edge and the
#: position on it (None in the interior of a face).
type Node = Hashable
#: What a side of a triangle runs along: an edge, and the positions on it of
#: the side's start and end (a position is an index into the edge's samples,
#: or between two). None in the interior of a face.
type Side = tuple[Hashable, float, float] | None

#: The "edges" where a face is cut open (these keys are local to the face).
_SEAM_U, _SEAM_V = "seam u", "seam v"
#: A side along a pole or apex, all of it one point.
_POLE: Side = ("pole", 0.0, 0.0)
#: Edges that other faces do not know.
LOCAL = (_SEAM_U, _SEAM_V)


def _flip(side: Side) -> Side:
    return None if side is None else (side[0], side[2], side[1])


@dataclass(slots=True)
class LoopPiece:
    """The samples of one oriented edge, in traversal order.

    Attributes:
        edge_id: STEP id of the underlying edge (seam edges repeat in a loop).
        points: Samples (n >= 2, 3) from the edge's start to its end vertex.
        nodes: What each sample is (n).
        sides: What each segment runs along (n - 1).
    """

    edge_id: int
    points: FloatArray
    nodes: list[Node] = field(default_factory=list)
    sides: list[Side] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Identify the samples by their index, unless told otherwise."""
        n = len(self.points)
        if not self.nodes:
            self.nodes = [(self.edge_id, float(i)) for i in range(n)]
        if not self.sides:
            self.sides = [(self.edge_id, float(i), i + 1.0) for i in range(n - 1)]

    def reversed(self) -> LoopPiece:
        """The same edge, traversed the other way."""
        return LoopPiece(
            self.edge_id,
            self.points[::-1],
            self.nodes[::-1],
            [_flip(side) for side in self.sides[::-1]],
        )


@dataclass(slots=True)
class FaceLoop:
    """One face bound, sampled in 3-D and oriented as the face uses it.

    Attributes:
        pieces: The loop's edges in order (a POLY_LOOP is a single piece).
        outer: True for a FACE_OUTER_BOUND.
    """

    pieces: list[LoopPiece]
    outer: bool = False

    def points(self) -> tuple[FloatArray, IntArray]:
        """Loop vertices (n, 3), without the closing repeat, and piece index."""
        pts = [p.points[:-1] for p in self.pieces]
        idx = [np.full(len(p.points) - 1, k) for k, p in enumerate(self.pieces)]
        if not pts:
            return np.empty((0, 3)), np.empty(0, dtype=np.int64)
        return np.concatenate(pts), np.concatenate(idx).astype(np.int64)

    def nodes(self) -> tuple[list[Node], list[Side]]:
        """What each of `points()` is, and the side from it to the next."""
        return (
            [node for p in self.pieces for node in p.nodes[:-1]],
            [side for p in self.pieces for side in p.sides],
        )


@dataclass(slots=True)
class FaceMesh:
    """Triangles for one face.

    Attributes:
        positions: Vertex positions (n, 3).
        normals: Unit vertex normals (n, 3), pointing out of the face.
        triangles: Vertex indices (k, 3), counter-clockwise seen from outside.
        residual: Largest distance between a boundary sample and the surface
            (a measure of how well edges and surface agree).
        fallback: True if the planar-projection fallback was used.
        nodes: What each vertex is.
        border: `(i, j, side)` for the sides i -> j on the face's boundary.
    """

    positions: FloatArray
    normals: FloatArray
    triangles: IntArray
    residual: float = 0.0
    fallback: bool = False
    nodes: list[Node] = field(default_factory=list)
    border: list[tuple[int, int, Side]] = field(default_factory=list)


class _Ring:
    """A closed polygon in parameter space with per-vertex 3-D data.

    Attributes:
        uv: Parameters (n, 2).
        xyz: Positions (n, 3).
        nodes: What each vertex is.
        sides: What the side from each vertex to the next runs along.
    """

    __slots__ = ("nodes", "sides", "uv", "xyz")

    def __init__(
        self,
        uv: FloatArray,
        xyz: FloatArray,
        nodes: Sequence[Node],
        sides: Sequence[Side],
    ) -> None:
        self.uv, self.xyz = uv, xyz
        self.nodes, self.sides = list(nodes), list(sides)

    def __len__(self) -> int:
        return len(self.uv)

    def shifted(self, axis: int, delta: float) -> _Ring:
        uv = self.uv.copy()
        uv[:, axis] += delta
        return _Ring(uv, self.xyz, self.nodes, self.sides)

    def reversed(self) -> _Ring:
        """The ring the other way round (its last vertex first)."""
        sides = [_flip(side) for side in self.sides[::-1]]
        return _Ring(
            self.uv[::-1], self.xyz[::-1], self.nodes[::-1], sides[1:] + sides[:1]
        )

    def turned(self, anticlockwise: bool) -> _Ring:
        """The ring in the given direction."""
        return self if (self.area() >= 0) == anticlockwise else self.reversed()

    def area(self) -> float:
        x, y = self.uv[:, 0], self.uv[:, 1]
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def cleaned(self, eps: float) -> _Ring:
        """Drop vertices that are (in uv and in 3-D) their predecessor."""
        n = len(self)
        close = np.abs(self.uv - np.roll(self.uv, 1, axis=0)).max(axis=1) <= eps
        keep = [i for i in range(n) if not (close[i] and self._same(i - 1, i))]
        keep = keep or [0]
        # The kept predecessor takes over a dropped vertex's outgoing side.
        stops = [*keep[1:], n + keep[0]]
        return _Ring(
            self.uv[keep],
            self.xyz[keep],
            [self.nodes[i] for i in keep],
            [self.sides[(i - 1) % n] for i in stops],
        )

    def _same(self, i: int, j: int) -> bool:
        return self.nodes[i] is not None and self.nodes[i] == self.nodes[j]


# --------------------------------------------------------------------------
# Parameter-space loops
# --------------------------------------------------------------------------
def _unwrap(
    uv: FloatArray,
    piece: IntArray,
    edge_ids: list[int],
    axis: int,
    period: float,
    same_sense: bool,
) -> None:
    """Make `uv[:, axis]` continuous along the loop, in place.

    Seam edges (the same edge used twice in one loop) end up a period apart.
    NaN entries (singular points: poles, apexes) carry no `u`, so continuity
    is not carried across them: the walk starts just after one and restarts
    after each, and pieces after a gap are only aligned by the seam rule.
    """
    count = int(piece.max(initial=-1)) + 1
    starts_singular = [
        k
        for k in range(count)
        if np.isnan(uv[np.flatnonzero(piece == k)[:1], axis]).any()
    ]
    first = starts_singular[0] if starts_singular else 0
    last: float | None = None
    first_use: dict[int, tuple[float, FloatArray]] = {}
    for k in [(first + j) % count for j in range(count)]:
        sel = np.flatnonzero(piece == k)
        vals = uv[sel, axis]
        for i in range(len(vals)):
            if math.isnan(vals[i]):
                last = None
                continue
            if last is not None:
                vals[i] += period * round((last - vals[i]) / period)
            last = float(vals[i])
        eid = edge_ids[k]
        valid = vals[~np.isnan(vals)]
        if len(valid):
            center = float(valid.mean())
            if eid in first_use:
                first_center, direction = first_use[eid]
                # Only a seam *of this axis* (constant along it) is moved.
                is_seam = float(np.ptp(valid)) < period / 4
                if is_seam and abs(center - first_center) < period / 2:
                    # Both uses collapsed onto one line (the loop crossed a
                    # pole, which carries no u): put this use a period away on
                    # the side where the face lies (left of the first use when
                    # the face normal agrees with the surface normal).
                    left = -direction[1] if axis == 0 else direction[0]
                    sign = 1.0 if (left >= 0) == same_sense else -1.0
                    shift = first_center + sign * period - center
                    vals = vals + shift
                    last = float(vals[~np.isnan(vals)][-1])
            else:
                pts = uv[sel]
                direction = np.nan_to_num(pts[-1] - pts[0])
                first_use[eid] = (center, direction)
        uv[sel, axis] = vals


def _resolve_poles(
    uv: FloatArray, xyz: FloatArray, axis: int, nodes: list[Node], sides: list[Side]
) -> _Ring | None:
    """Replace singular (NaN) points by a segment along the pole.

    Returns:
        The ring, or None if no point is regular.
    """
    bad = np.isnan(uv[:, axis])
    if not bad.any():
        return _Ring(uv, xyz, nodes, sides)
    if bad.all():
        return None
    good = np.flatnonzero(~bad)
    out_uv: list[FloatArray] = []
    source: list[int] = []
    out_sides: list[Side] = []
    for i in range(len(uv)):
        if bad[i]:
            prev = good[good < i][-1] if (good < i).any() else good[-1]
            nxt = good[good > i][0] if (good > i).any() else good[0]
            for src in (prev, nxt):
                p = uv[i].copy()
                p[axis] = uv[src, axis]
                out_uv.append(p)
            source += [i, i]
            out_sides.append(_POLE)
        else:
            out_uv.append(uv[i])
            source.append(i)
        out_sides.append(sides[i])
    return _Ring(np.array(out_uv), xyz[source], [nodes[i] for i in source], out_sides)


def _winding(uv: FloatArray, axis: int, period: float) -> int:
    """How many times a closed, unwrapped loop goes around along `axis`."""
    close = float(uv[0, axis] - uv[-1, axis])
    net = float(uv[-1, axis] - uv[0, axis]) + (close - period * round(close / period))
    return round(net / period)


def _cut_open(ring: _Ring, axis: int, period: float, cut: float, wind: int) -> _Ring:
    """Open a loop that winds once around at the line `axis = cut (mod period)`.

    Returns:
        An open polyline (as a `_Ring` without its closing edge) running in
        increasing `axis` from `cut + k * period` to one period further.
    """
    uv, n = ring.uv, len(ring)
    ext = np.vstack([uv, uv[:1]])
    ext[-1, axis] += wind * period
    lo = float(ext[:, axis].min())
    # The first line `cut + k * period` at or above the loop's minimum; the
    # tolerance + snap keeps round-off (cut = -1e-17, lo = 0) from pushing it
    # a whole period up, past every crossing.
    target = max(cut + period * math.ceil((lo - cut) / period - 1e-9), lo)
    vals = ext[:, axis] - target
    crossing = np.flatnonzero((vals[:-1] <= 0) != (vals[1:] <= 0))
    j = int(crossing[0]) if len(crossing) else 0
    a, b = j, (j + 1) % n
    t = float(vals[j] / (vals[j] - vals[j + 1])) if vals[j] != vals[j + 1] else 0.0
    t = 0.0 if t < 1e-9 else 1.0 if t > 1.0 - 1e-9 else t
    cut_uv = ext[j] + t * (ext[j + 1] - ext[j])
    cut_xyz = ring.xyz[a] + t * (ring.xyz[b] - ring.xyz[a])
    side = ring.sides[j]
    first = last = side
    node = ring.nodes[b if t == 1.0 else a]
    if side is not None and side is not _POLE:
        key, s0, s1 = side
        s = s0 + t * (s1 - s0)
        first, last = (key, s, s1), (key, s0, s)
        if 0.0 < t < 1.0:
            node = (key, s)
    # Walk from the cut point once around the loop back to it.
    order = [(j + 1 + k) % n for k in range(n)]
    body_uv = uv[order].copy()
    body_uv[:, axis] += np.array(
        [wind * period if j + 1 + k >= n else 0.0 for k in range(n)]
    )
    end_uv = cut_uv.copy()
    end_uv[axis] += wind * period
    # sides[i] is i -> i+1; the open end has no closing side.
    out = _Ring(
        np.vstack([cut_uv, body_uv, end_uv]),
        np.vstack([cut_xyz, ring.xyz[order], cut_xyz]),
        [node, *(ring.nodes[i] for i in order), node],
        [first, *(ring.sides[i] for i in order[:-1]), last, None],
    )
    return out.reversed() if wind < 0 else out


def _choose_cut(holes: list[_Ring], axis: int, period: float, default: float) -> float:
    """A seam position (mod period) that avoids the holes' extents."""
    spans = []
    for h in holes:
        lo, hi = float(h.uv[:, axis].min()), float(h.uv[:, axis].max())
        spans.append((lo % period, hi - lo))
    if not spans:
        return default

    def clearance(c: float) -> float:
        best = period
        for start, width in spans:
            rel = (c - start) % period
            if rel <= width:
                return -1.0
            best = min(best, rel - width, period - rel)
        return best

    candidates = [default + period * k / 64 for k in range(64)]
    return max(candidates, key=clearance)


def _parameter_rings(
    surface: Surface, loops: list[FaceLoop], same_sense: bool
) -> tuple[_Ring, list[_Ring], float]:
    """Map face loops to parameter space and build outer ring + holes.

    Returns:
        `(outer, holes, residual)`.

    Raises:
        RenderError: When the loops cannot be arranged into a polygon.
    """
    periods = [surface.period_u, surface.period_v]
    rings: list[_Ring] = []
    outer_flags: list[bool] = []
    residual = 0.0
    for loop in loops:
        pts, piece = loop.points()
        if len(pts) < 2:
            continue
        uv = surface.invert(pts)
        back = surface.evaluate(uv[:, 0], uv[:, 1])
        residual = max(residual, float(np.linalg.norm(back - pts, axis=1).max()))
        sing = surface.singular(uv)
        if sing.any():
            uv[sing, 0] = np.nan
        edge_ids = [p.edge_id for p in loop.pieces]
        for axis, period in enumerate(periods):
            if period is not None:
                _unwrap(uv, piece, edge_ids, axis, period, same_sense)
        resolved = _resolve_poles(uv, pts, 0, *loop.nodes())
        if resolved is None:
            continue
        rings.append(resolved)
        outer_flags.append(loop.outer)
    if not rings:
        raise RenderError("face has no usable loops")

    winding: list[tuple[int, int]] = []  # (axis, turns) per ring
    for ring in rings:
        turns = [
            (axis, _winding(ring.uv, axis, period))
            for axis, period in enumerate(periods)
            if period is not None
        ]
        turns = [t for t in turns if t[1] != 0]
        if len(turns) > 1:
            raise RenderError("loop winds around two directions")
        winding.append(turns[0] if turns else (-1, 0))

    wound = [i for i, (_, w) in enumerate(winding) if w != 0]
    plain = [i for i, (_, w) in enumerate(winding) if w == 0]
    if not wound:
        # The FACE_OUTER_BOUND flag is not trusted (exporters get it wrong,
        # e.g. NIST STC-06): the outer ring is the one enclosing most area.
        main = max(plain, key=lambda i: (abs(rings[i].area()), outer_flags[i]))
        outer = rings[main]
        holes = [rings[i] for i in plain if i != main]
    else:
        axis = winding[wound[0]][0]
        if len(wound) > 2 or any(winding[i][0] != axis for i in wound):
            raise RenderError("unsupported arrangement of wound loops")
        period = periods[axis]
        if period is None:  # pragma: no cover - wound implies periodic
            raise RenderError("winding on a non-periodic axis")
        holes = [rings[i] for i in plain]
        cut = _choose_cut(holes, axis, period, float(rings[wound[0]].uv[0, axis]))
        opened = [_cut_open(rings[i], axis, period, cut, winding[i][1]) for i in wound]
        for k, o in enumerate(opened):  # align both to start at the same line
            opened[k] = o.shifted(axis, opened[0].uv[0, axis] - o.uv[0, axis])
        if len(opened) == 2:
            a, b = opened
            other, other_period = 1 - axis, periods[1 - axis]
            if other_period is not None:
                # Two once-around loops on a doubly periodic surface (torus)
                # bound two bands; the face is the one on its left side.
                side = _interior_side(axis, winding[wound[0]][1], same_sense)
                delta = float(b.uv[:, other].mean() - a.uv[:, other].mean())
                wanted = side * ((side * delta) % other_period)
                b = b.shifted(other, wanted - delta)
            b = b.reversed()  # its closing side (none) stays the last
            low, high = float(a.uv[0, other]), float(b.uv[0, other])
            seam = _SEAM_U if axis == 0 else _SEAM_V
            outer = _Ring(
                np.vstack([a.uv, b.uv]),
                np.vstack([a.xyz, b.xyz]),
                [*a.nodes, *b.nodes],
                [*a.sides[:-1], (seam, low, high), *b.sides[:-1], (seam, high, low)],
            )
        else:
            outer = _close_at_pole(
                surface, opened[0], axis, winding[wound[0]][1], same_sense
            )
        lo = float(outer.uv[:, axis].min())
        holes = [
            h.shifted(axis, _period_shift(h, axis, period, lo, lo + period))
            for h in holes
        ]
        return outer, holes, residual

    for axis, period in enumerate(periods):
        if period is not None:
            lo, hi = float(outer.uv[:, axis].min()), float(outer.uv[:, axis].max())
            holes = [
                h.shifted(axis, _period_shift(h, axis, period, lo, hi)) for h in holes
            ]
    return outer, holes, residual


def face_rings(
    surface: Surface, loops: list[FaceLoop], same_sense: bool
) -> list[FloatArray]:
    """A face's bounds in parameter space: the outer ring, then the holes.

    The same arrangement the triangulation uses (periodic surfaces unwrapped,
    poles and seams closed), so the face is what the rings enclose by the
    even-odd rule.

    Raises:
        RenderError: When the loops cannot be arranged into a polygon.
    """
    outer, holes, _ = _parameter_rings(surface, loops, same_sense)
    return [r.uv for r in (outer, *holes)]


def _period_shift(ring: _Ring, axis: int, period: float, lo: float, hi: float) -> float:
    """Multiple of `period` moving `ring`'s centre into `[lo, hi]`."""
    center = float(ring.uv[:, axis].mean())
    mid = 0.5 * (lo + hi)
    return period * round((mid - center) / period)


def _interior_side(axis: int, wind: int, same_sense: bool) -> int:
    """Which way (+1/-1 along the other axis) the face lies from a wound loop.

    A face lies to the left of its bounds seen from the face normal. Left of
    +u is +v and left of +v is -u in parameter space (seen from `S_u x S_v`);
    a reversed traversal or a face normal opposite to the surface's flips it.
    """
    return (
        (1 if axis == 0 else -1) * (1 if wind > 0 else -1) * (1 if same_sense else -1)
    )


def _close_at_pole(
    surface: Surface, line: _Ring, axis: int, wind: int, same_sense: bool
) -> _Ring:
    """Close an open, once-around polyline against the surface's pole.

    The face lies to the left of its bounds when seen from the face normal,
    which picks the side of the polyline (and so which pole) to close at.

    Raises:
        RenderError: If the surface has no finite bound on that side.
    """
    other = 1 - axis
    box = surface.domain()
    lo, hi = (box[2], box[3]) if other == 1 else (box[0], box[1])
    up = _interior_side(axis, wind, same_sense) > 0
    pole = hi if up else lo
    if not math.isfinite(pole):
        pole = lo if up else hi
    if not math.isfinite(pole):
        raise RenderError("a once-around loop on an unbounded surface")
    ends = np.array([line.uv[-1], line.uv[0]])
    ends[:, other] = pole
    xyz = surface.evaluate(ends[:, 0], ends[:, 1])
    seam = _SEAM_U if axis == 0 else _SEAM_V
    low = float(line.uv[0, other])
    top = _pole_side(surface, ends[0], ends[1])
    if top is _POLE:
        xyz[1] = xyz[0]
    return _Ring(
        np.vstack([line.uv, ends]),
        np.vstack([line.xyz, xyz]),
        [*line.nodes, "pole", "pole"],
        [*line.sides[:-1], (seam, low, pole), top, (seam, pole, low)],
    )


def _pole_side(surface: Surface, a: FloatArray, b: FloatArray) -> Side:
    """`_POLE` if the line a-b in parameter space is one point in 3-D."""
    line = a + np.linspace(0.0, 1.0, 5)[:, None] * (b - a)
    xyz = surface.evaluate(line[:, 0], line[:, 1])
    size = max(1e-6, float(np.abs(xyz).max()))
    return _POLE if float(np.ptp(xyz, axis=0).max()) <= 1e-9 * size else None


# --------------------------------------------------------------------------
# Triangulation and refinement
# --------------------------------------------------------------------------
def fill(rings: Sequence[FloatArray]) -> IntArray:
    """Triangulate an anticlockwise polygon with clockwise holes.

    Every side of every ring is a side of exactly one triangle.
    """
    tri = manifold3d.triangulate([np.ascontiguousarray(r) for r in rings])
    return np.asarray(tri, dtype=np.int64).reshape(-1, 3)


#: A boundary vertex this close to a grid line (of the face's extent) is on it.
_ON_LINE = 1e-9


def _snap(values: FloatArray, lines: FloatArray) -> FloatArray:
    """One coordinate of the boundary, on a (sorted) grid line where it nearly is.

    A line that misses an edge's sample by rounding alone would cut the edge
    right beside it: two vertices of the solid on one point, which the faces
    at the edge may join differently.
    """
    if not len(lines) or not len(values):
        return values
    after = np.clip(np.searchsorted(lines, values), 1, max(len(lines) - 1, 1))
    left, right = lines[after - 1], lines[np.minimum(after, len(lines) - 1)]
    nearest = np.where(values - left <= right - values, left, right)
    near = np.abs(nearest - values) <= _ON_LINE * float(np.ptp(values))
    return np.where(near, nearest, values)


class _Cutter:
    """Cuts an indexed triangulation along lines of the parameter space.

    A side that two polygons share is cut once, so they stay joined.
    """

    def __init__(self, verts: list[_Vert], nodes: list[Node]) -> None:
        self.verts, self.nodes = verts, nodes
        self.sides: dict[tuple[int, int], Side] = {}
        self._cuts: dict[tuple[int, int, int, float], int] = {}

    def _cut(self, i: int, j: int, axis: int, c: float) -> int:
        """The vertex where the side i-j crosses the line `axis = c`."""
        if i > j:
            i, j = j, i
        key = (i, j, axis, c)
        found = self._cuts.get(key)
        if found is not None:
            return found
        p, q = self.verts[i], self.verts[j]
        t = (c - p[axis]) / (q[axis] - p[axis])
        u, v, x, y, z = (a + t * (b - a) for a, b in zip(p[:5], q[:5], strict=True))
        if axis == 0:
            u = c
        else:
            v = c
        n = len(self.verts)
        node: Node = None
        exact = False
        side = self.sides.get((i, j))
        if side is _POLE:
            node, exact = self.nodes[i], True
            self.sides[i, n] = self.sides[j, n] = _POLE
        elif side is not None:
            edge, s0, s1 = side
            s = s0 + t * (s1 - s0)
            # Rounding may put it at an end of the side, which has a name already.
            node = self.nodes[i] if s == s0 else self.nodes[j] if s == s1 else (edge, s)
            exact = edge not in LOCAL
            self.sides[i, n] = (edge, s0, s)
            self.sides[j, n] = (edge, s1, s)
        self.verts.append((u, v, x, y, z, exact))
        self.nodes.append(node)
        self._cuts[key] = n
        return n

    def _clip(self, poly: list[int], axis: int, c: float, sign: float) -> list[int]:
        """The part of a convex polygon where `sign * (coord - c) <= 0`."""
        out: list[int] = []
        n = len(poly)
        dist = [sign * (self.verts[i][axis] - c) for i in poly]
        for k in range(n):
            dp, dq = dist[k], dist[(k + 1) % n]
            if dp <= 0:
                out.append(poly[k])
            if dp < 0 < dq or dq < 0 < dp:
                out.append(self._cut(poly[k], poly[(k + 1) % n], axis, c))
        return out

    def slice(self, poly: list[int], axis: int, lines: FloatArray) -> list[list[int]]:
        """Cut a convex polygon by the lines `axis = c` (sorted)."""
        values = [self.verts[i][axis] for i in poly]
        i0 = int(np.searchsorted(lines, min(values), side="right"))
        i1 = int(np.searchsorted(lines, max(values), side="left"))
        pieces = []
        for c in lines[i0:i1].tolist():
            pieces.append(self._clip(poly, axis, c, 1.0))
            poly = self._clip(poly, axis, c, -1.0)
        return [*pieces, poly]


def tessellate_face(
    surface: Surface, loops: list[FaceLoop], same_sense: bool, tol: Tolerance
) -> FaceMesh:
    """Triangulate a face of `surface` bounded by `loops`.

    Args:
        surface: The face geometry.
        loops: The bounds, sampled in 3-D in the orientation the face uses.
        same_sense: The face's `same_sense` flag (face normal = surface normal).
        tol: Accuracy for the interior refinement grid.

    Returns:
        The face triangles (falling back to a planar projection of the
        boundary when the loops cannot be arranged in parameter space).
    """
    try:
        outer, holes, residual = _parameter_rings(surface, loops, same_sense)
        return _triangulate(surface, outer, holes, same_sense, tol, residual)
    except (RenderError, ValueError, IndexError, FloatingPointError):
        return planar_fallback(loops)


def whole_surface(surface: Surface, same_sense: bool, tol: Tolerance) -> FaceMesh:
    """Triangulate a whole closed surface (a face bounded by a VERTEX_LOOP).

    Raises:
        RenderError: If the surface is unbounded.
    """
    u0, u1, v0, v1 = surface.domain()
    if not np.isfinite([u0, u1, v0, v1]).all():
        raise RenderError("an unbounded surface needs a boundary")
    uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    xyz = surface.evaluate(uv[:, 0], uv[:, 1])
    right: Side = None
    low, high = _pole_side(surface, uv[0], uv[1]), _pole_side(surface, uv[2], uv[3])
    nodes: list[Node] = ["south", "south", "north", "north"]
    if surface.period_u is not None:
        right = (_SEAM_U, v0, v1)
    if surface.period_v is not None:
        low, high = (_SEAM_V, u0, u1), (_SEAM_V, u1, u0)
        nodes = ["corner"] * 4
    ring = _Ring(uv, xyz, nodes, [low, right, high, _flip(right)])
    return _triangulate(surface, ring, [], same_sense, tol, 0.0)


def _triangulate(
    surface: Surface,
    outer: _Ring,
    holes: list[_Ring],
    same_sense: bool,
    tol: Tolerance,
    residual: float,
) -> FaceMesh:
    span = float(np.ptp(outer.uv, axis=0).max()) or 1.0
    outer = outer.cleaned(span * 1e-12)
    holes = [h.cleaned(span * 1e-12) for h in holes]
    if len(outer) < 3:
        raise RenderError("degenerate outer loop")
    holes = [h for h in holes if len(h) >= 3]
    rings = [outer.turned(True), *(h.turned(False) for h in holes)]
    uv = np.vstack([r.uv for r in rings])
    box = (
        float(uv[:, 0].min()),
        float(uv[:, 0].max()),
        float(uv[:, 1].min()),
        float(uv[:, 1].max()),
    )
    us, vs = (np.sort(lines) for lines in surface.grid_lines(box, tol))
    uv = np.stack([_snap(uv[:, 0], us), _snap(uv[:, 1], vs)], axis=1)
    tris = fill(np.split(uv, np.cumsum([len(r) for r in rings])[:-1]))
    if len(tris) == 0:
        raise RenderError("the boundary encloses no area")
    xyz = np.vstack([r.xyz for r in rings])
    cutter = _Cutter(
        [
            (float(a), float(b), float(x), float(y), float(z), True)
            for (a, b), (x, y, z) in zip(uv, xyz, strict=True)
        ],
        [node for r in rings for node in r.nodes],
    )
    start = 0
    for r in rings:
        n = len(r)
        for i, side in enumerate(r.sides):
            a, b = start + i, start + (i + 1) % n
            cutter.sides[min(a, b), max(a, b)] = side if a < b else _flip(side)
        start += n

    out_tris: list[tuple[int, int, int]] = []
    for t in tris.tolist():
        for strip in cutter.slice(t, 0, us):
            for piece in cutter.slice(strip, 1, vs):
                out_tris.extend(
                    (piece[0], piece[m], piece[m + 1]) for m in range(1, len(piece) - 1)
                )

    data = np.array([v[:5] for v in cutter.verts], dtype=np.float64).reshape(-1, 5)
    exact = np.array([v[5] for v in cutter.verts], dtype=bool)
    positions = data[:, 2:5].copy()
    if (~exact).any():
        positions[~exact] = surface.evaluate(data[~exact, 0], data[~exact, 1])
    normals = surface.normals(data[:, 0], data[:, 1])
    # A pole or apex has no normal of its own (`_patch_normals` gives one).
    normals[np.asarray(surface.singular(data[:, :2]), dtype=bool)] = 0.0
    triangles = np.array(out_tris, dtype=np.int64).reshape(-1, 3)
    if not surface.planar:
        untangled = _Untangler(
            surface, data[:, :2], positions, normals, triangles, cutter.nodes
        )
        untangled.run(cutter.sides)
        positions, normals, triangles = untangled.arrays()
        cutter.nodes.extend([None] * untangled.added)
    border = _border(triangles, cutter.sides)
    if not same_sense:
        normals = -normals
        triangles = triangles[:, [0, 2, 1]]
    _patch_normals(positions, normals, triangles)
    return FaceMesh(
        positions,
        normals,
        triangles,
        residual=residual,
        nodes=cutter.nodes,
        border=border,
    )


#: A triangle whose normal is further than this (cosine) from the surface's
#: normals at its corners is repaired; rounds of repair at most.
_AGREEMENT, _ROUNDS = 0.5, 8


def agreement(
    positions: FloatArray, normals: FloatArray, triangles: IntArray
) -> FloatArray:
    """Cosine between each triangle's normal and the mean of its vertex normals.

    1.0 for a triangle without a direction (no area, or no vertex normal),
    which is never judged.
    """
    p = positions[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(n, axis=1)
    mean = normals[triangles].sum(axis=1)
    length = np.linalg.norm(mean, axis=1)
    longest = np.max(np.linalg.norm(p - np.roll(p, -1, axis=1), axis=2), axis=1)
    directed = (twice_area > 1e-6 * longest * longest) & (length > 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = (n * mean).sum(axis=1) / (twice_area * length)
    return np.where(directed, cos, 1.0)


def _key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


class _Untangler:
    """Repairs triangles that turn away from the surface, inside one face.

    A sliver on a curved surface (three nearly collinear points in parameter
    space) can face any way in 3-D, even into the solid. Such a triangle (see
    `_AGREEMENT`) gets the flip of one of its interior sides that most
    improves the worse of the two triangles involved; failing that, its
    longest interior side is split at its parameter-space midpoint, a new
    vertex on the surface, and the next round flips again. A round that does
    not leave fewer such triangles is undone and ends the repair, so a face
    never gets worse. Boundary sides are never flipped or split, so the face
    meets its neighbours exactly as before, and no repair makes a side that
    the solid has already; triangles without area are kept
    as they are (conforming edges need them). A side ending at a pole or an
    apex (no normal there) is flipped but never split: splitting towards a
    pole only makes more slivers (a fan from a pole to a meridian through it
    stands edge-on, whatever is done).
    """

    def __init__(
        self,
        surface: Surface | None,
        uv: FloatArray,
        positions: FloatArray,
        normals: FloatArray,
        triangles: IntArray,
        nodes: Sequence[Node],
    ) -> None:
        self.surface = surface  # None: flips only
        # Each vertex's number, the same for those that are one point of the
        # solid (both sides of a seam, the copies of a pole).
        first: dict[Node, int] = {}
        self.same = np.arange(len(positions), dtype=np.int64)
        for i, node in enumerate(nodes):
            if node is not None:
                self.same[i] = first.setdefault(node, i)
        self.uv = [uv]
        self.pos = [positions]
        self.nrm = [normals]
        self.tris = triangles.tolist()
        self.count = len(positions)
        self.added = 0
        self._points: tuple[FloatArray, FloatArray] | None = None
        self._lists: tuple[list[list[float]], list[list[float]]] | None = None

    def _vertices(self) -> tuple[FloatArray, FloatArray]:
        """Positions and normals (cached until a split adds a vertex)."""
        if self._points is None:
            self._points = (np.concatenate(self.pos), np.concatenate(self.nrm))
            self._lists = None
        return self._points

    def _judge(self, tri: list[int]) -> float | None:
        """`agreement` of one triangle, or None if it has no area.

        Plain floats: numpy costs more than the arithmetic on three points.
        """
        if self._lists is None:
            pos, nrm = self._vertices()
            self._lists = (pos.tolist(), nrm.tolist())
        points, normals = self._lists
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (points[i] for i in tri)
        ux, uy, uz, vx, vy, vz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        twice_area = math.sqrt(nx * nx + ny * ny + nz * nz)
        longest = max(
            ux * ux + uy * uy + uz * uz,
            vx * vx + vy * vy + vz * vz,
            (cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2,
        )
        if not twice_area > 1e-6 * longest:
            return None
        mx, my, mz = (math.fsum(normals[i][axis] for i in tri) for axis in range(3))
        length = math.sqrt(mx * mx + my * my + mz * mz)
        if not length > 1e-9:
            return 1.0
        cos: float = (nx * mx + ny * my + nz * mz) / (twice_area * length)
        return cos

    def arrays(self) -> tuple[FloatArray, FloatArray, IntArray]:
        """`(positions, normals, triangles)` as repaired."""
        pos, nrm = self._vertices()
        return pos, nrm, np.array(self.tris, dtype=np.int64).reshape(-1, 3)

    def _bad(self) -> tuple[FloatArray, IntArray]:
        """Agreement of every triangle, and the repairable ones that are bad."""
        pos, nrm, tris = self.arrays()
        q = agreement(pos, nrm, tris)
        return q, np.flatnonzero(q < _AGREEMENT)

    def run(self, sides: dict[tuple[int, int], Side]) -> None:
        """Flip while that helps; then split in rounds while they help."""
        self._pass(sides, split=False)
        if self.surface is None:
            return
        _, bad = self._bad()
        for _ in range(_ROUNDS):
            if not len(bad):
                return
            saved = (
                list(self.uv),
                list(self.pos),
                list(self.nrm),
                [list(t) for t in self.tris],
                self.count,
                self.added,
            )
            self._pass(sides, split=True)
            self._pass(sides, split=False)
            _, now = self._bad()
            if len(now) >= len(bad):
                self.uv, self.pos, self.nrm, self.tris = saved[:4]
                self.count, self.added = saved[4], saved[5]
                self._points = None
                return
            bad = now

    def _identity(self) -> IntArray:
        """`same`, with the vertices splits added."""
        added = np.arange(len(self.same), self.count, dtype=np.int64)
        return np.concatenate([self.same, added])

    def _pass(self, sides: dict[tuple[int, int], Side], *, split: bool) -> None:
        """Split once around each bad triangle, or flip until no flip helps.

        Each flip raises the worse agreement of the two triangles it changes,
        so flipping ends.
        """
        same = self._identity()
        edges: dict[int, set[Hashable]] = {}  # those each boundary vertex is on
        if not split:
            for (i, j), side in sides.items():
                if side is not None and side is not _POLE:
                    edges.setdefault(int(same[i]), set()).add(side[0])
                    edges.setdefault(int(same[j]), set()).add(side[0])
        for _ in range(1 if split else 4 * _ROUNDS):
            q, bad = self._bad()
            if not len(bad):
                return
            # Only the triangles with two corners on bad ones can share a side.
            tris = np.array(self.tris, dtype=np.int64)
            corner = np.zeros(self.count, dtype=bool)
            corner[tris[bad]] = True
            owners: dict[tuple[int, int], list[int]] = {}
            for k in np.flatnonzero(corner[tris].sum(axis=1) >= 2).tolist():
                a, b, c = self.tris[k]
                for i, j in ((a, b), (b, c), (c, a)):
                    owners.setdefault((min(i, j), max(i, j)), []).append(k)
            # Every side that ends at a corner of a bad triangle.
            taken: set[tuple[int, int]] = set()
            if not split:
                named = same[tris]
                corner[:] = False
                corner[named[bad]] = True
                for a, b, c in named[corner[named].any(axis=1)].tolist():
                    taken.update(_key(i, j) for i, j in ((a, b), (b, c), (c, a)))

            def free(x: int, y: int, taken: set[tuple[int, int]] = taken) -> bool:
                """Whether a new side x - y is the only one there."""
                i, j = int(same[x]), int(same[y])
                return (
                    i != j
                    and _key(i, j) not in taken
                    and edges.get(i, set()).isdisjoint(edges.get(j, ()))
                )

            touched: set[int] = set()
            changed = False
            for k in bad[np.argsort(q[bad])].tolist():
                if k in touched:
                    continue
                pairs = self._interior(k, owners, sides, q, touched)
                if split:
                    done = self._split(k, pairs, same)
                else:
                    made = self._flip(k, pairs, q, free)
                    done = made is not None
                    if made is not None:
                        taken.add(_key(int(same[made[0]]), int(same[made[1]])))
                if done:
                    touched.update((k, *(k2 for _, _, k2 in pairs)))
                    changed = True
            if not changed:
                return

    def _interior(
        self,
        k: int,
        owners: dict[tuple[int, int], list[int]],
        sides: dict[tuple[int, int], Side],
        q: FloatArray,
        touched: set[int],
    ) -> list[tuple[int, int, int]]:
        """`(a, b, other triangle)` for each side a -> b of k that may change."""
        a, b, c = self.tris[k]
        out = []
        for i, j in ((a, b), (b, c), (c, a)):
            key = (min(i, j), max(i, j))
            near = owners.get(key, [])
            if sides.get(key) is not None or len(near) != 2:
                continue  # on the boundary, or not shared by two triangles
            other = near[0] if near[1] == k else near[1]
            if other in touched or (q[other] == 1.0 and self._flat(other)):
                continue
            out.append((i, j, other))
        return out

    def _flat(self, k: int) -> bool:
        """Whether triangle k has no area (kept as it is)."""
        return self._judge(self.tris[k]) is None

    @staticmethod
    def _third(tri: list[int], a: int, b: int) -> int:
        return next(v for v in tri if v not in (a, b))

    def _flip(
        self,
        k: int,
        pairs: list[tuple[int, int, int]],
        q: FloatArray,
        free: Callable[[int, int], bool],
    ) -> tuple[int, int] | None:
        """Flip the side of k that helps most; the new side, if any.

        Never to a side the solid has already (`free`): four triangles would
        meet there, and the mesh would no longer be a surface.
        """
        best: tuple[float, list[int], list[int], int] | None = None
        for a, b, other in pairs:
            x, y = self._third(self.tris[k], a, b), self._third(self.tris[other], a, b)
            if not free(x, y):
                continue
            first, second = [a, y, x], [y, b, x]
            q1, q2 = self._judge(first), self._judge(second)
            if q1 is None or q2 is None:
                continue
            worst = min(q1, q2)
            if worst > min(q[k], q[other]) + 1e-12 and (
                best is None or worst > best[0]
            ):
                best = (worst, first, second, other)
        if best is None:
            return None
        _, first, second, other = best
        self.tris[k], self.tris[other] = first, second
        return first[1], first[2]

    def _apart(self, k: int, a: int, b: int, other: int, same: IntArray) -> bool:
        """Whether a split of a - b joins its middle to four different points.

        Not where two of them are one point on both sides of a seam: both
        sides from the middle would be the same one of the solid. Vertices
        that splits of this round added are points of their own.
        """
        x, y = self._third(self.tris[k], a, b), self._third(self.tris[other], a, b)
        ids = [int(same[v]) if v < len(same) else v for v in (a, b, x, y)]
        return len(set(ids)) == 4

    def _split(self, k: int, pairs: list[tuple[int, int, int]], same: IntArray) -> bool:
        if self.surface is None:
            return False
        pos, nrm = self._vertices()
        regular = np.linalg.norm(nrm, axis=1) > 0.5
        pairs = [
            (a, b, other)
            for a, b, other in pairs
            if regular[a] and regular[b] and self._apart(k, a, b, other, same)
        ]
        if not pairs:
            return False
        a, b, other = max(
            pairs, key=lambda s: float(np.linalg.norm(pos[s[0]] - pos[s[1]]))
        )
        uv = np.concatenate(self.uv)
        mid = (uv[a] + uv[b]) / 2.0
        m = self.count
        self.uv.append(mid[None])
        self.pos.append(self.surface.evaluate(mid[:1], mid[1:]))
        self.nrm.append(self.surface.normals(mid[:1], mid[1:]))
        self.count += 1
        self.added += 1
        self._points = None
        x, y = self._third(self.tris[k], a, b), self._third(self.tris[other], a, b)
        self.tris[k] = [a, m, x]
        self.tris[other] = [b, m, y]
        self.tris.extend([[m, b, x], [m, a, y]])
        return True


def refill(mesh: FaceMesh) -> None:
    """Triangulate a planar face again from its boundary, in place.

    For a face with no interior vertices whose boundary vertices have moved
    (onto curved edges, which may bulge into the face past a vertex near
    them): the old triangles could turn over, these cannot. The rings are
    followed along the border sides as the triangles wind them (the face on
    their left, seen from its normal) and filled in the plane. Left alone
    when the rings are not simple chains of every vertex, or the fill does
    not take every side.
    """
    wound = {
        (int(a), int(b))
        for t in mesh.triangles
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    }
    following: dict[int, int] = {}
    for i, j, _ in mesh.border:
        # `border` keeps the winding the face had before it was reversed.
        if (i, j) not in wound:
            i, j = j, i
        if i in following:
            return  # two rings touch at a vertex
        following[i] = j
    if len(following) != len(mesh.positions) or not following:
        return  # interior vertices, or none at all
    rings: list[list[int]] = []
    left = set(following)
    while left:
        start = min(left)
        ring = [start]
        nxt = following[start]
        while nxt != start:
            if nxt not in left or nxt in ring:
                return
            ring.append(nxt)
            nxt = following[nxt]
        left.difference_update(ring)
        rings.append(ring)
    normal = mesh.normals[0]
    e1 = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.5:
        e1 = np.cross(normal, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    order = np.array([v for ring in rings for v in ring], dtype=np.int64)
    flat = mesh.positions @ np.stack([e1, e2], axis=1)
    try:
        triangles = order[fill([flat[ring] for ring in rings])]
    except (ValueError, RuntimeError):  # pragma: no cover - manifold3d refused
        return
    sides = {
        (int(a), int(b))
        for t in triangles
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    }
    # n vertices in r rings (r - 1 holes) make n + 2r - 4 triangles.
    expected = len(order) + 2 * len(rings) - 4
    if len(triangles) == expected and all(
        (i, j) in sides for i, j in following.items()
    ):
        mesh.triangles = triangles


def untangle(mesh: FaceMesh) -> None:
    """Flip interior sides of a face's folded triangles, in place.

    For a face whose vertices have moved since it was triangulated (see
    `brep.BrepTessellator.tessellate`): `_Untangler`'s flips, never its
    splits (they need the parameters, unwrapped as triangulation had them).
    """
    if not (agreement(mesh.positions, mesh.normals, mesh.triangles) < _AGREEMENT).any():
        return
    sides: dict[tuple[int, int], Side] = {
        (min(i, j), max(i, j)): side for i, j, side in mesh.border
    }
    flips = _Untangler(
        None,
        np.zeros((len(mesh.positions), 2)),
        mesh.positions,
        mesh.normals,
        mesh.triangles,
        mesh.nodes,
    )
    flips.run(sides)
    mesh.triangles = flips.arrays()[2]


def _border(
    triangles: IntArray, sides: dict[tuple[int, int], Side]
) -> list[tuple[int, int, Side]]:
    """The triangles' sides that are on the boundary."""
    out: list[tuple[int, int, Side]] = []
    for i, j in (
        np.stack([triangles, np.roll(triangles, -1, axis=1)], -1)
        .reshape(-1, 2)
        .tolist()
    ):
        side = sides.get((i, j) if i < j else (j, i))
        if side is not None and side is not _POLE:
            out.append((i, j, side if i < j else _flip(side)))
    return out


def _patch_normals(
    positions: FloatArray, normals: FloatArray, triangles: IntArray
) -> None:
    """Fill zero normals (poles, apexes) in place.

    From the normals of the other corners of their triangles, which are the
    surface's, rather than from the triangles themselves: a sliver at a pole
    may be wound either way. Failing that (every corner a pole), from the
    triangles' normals, then from the face's mean.
    """
    missing = np.linalg.norm(normals, axis=1) < 0.5
    if not missing.any():
        return
    acc = np.zeros_like(normals)
    known = np.where(missing[:, None], 0.0, normals)
    for corner in range(3):
        others = (
            known[triangles[:, (corner + 1) % 3]]
            + known[triangles[:, (corner + 2) % 3]]
        )
        np.add.at(acc, triangles[:, corner], others)
    p = positions[triangles]
    face_n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(acc, axis=1)
    fix = missing & (length > 1e-9)
    normals[fix] = acc[fix] / length[fix, None]
    missing &= ~fix
    if not missing.any():
        return
    acc = np.zeros_like(normals)
    for corner in range(3):
        np.add.at(acc, triangles[:, corner], face_n)
    length = np.linalg.norm(acc, axis=1)
    fix = missing & (length > 0)
    normals[fix] = acc[fix] / length[fix, None]
    # Vertices touching no triangle with area: use the face's mean normal.
    rest = missing & ~fix
    if rest.any():
        total = face_n.sum(axis=0)
        norm = float(np.linalg.norm(total))
        normals[rest] = total / norm if norm > 0 else np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
# Fallback and planar polygons
# --------------------------------------------------------------------------
def newell_normal(pts: FloatArray) -> FloatArray:
    """Area-weighted normal of a closed 3-D polygon (zero if degenerate)."""
    nxt = np.roll(pts, -1, axis=0)
    n = np.array(
        [
            np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])),
            np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])),
            np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])),
        ]
    )
    length = float(np.linalg.norm(n))
    return n / length if length > 0 else n


def planar_fallback(loops: list[FaceLoop]) -> FaceMesh:
    """Triangulate the loops projected onto the outer loop's best-fit plane.

    Exact for planar (faceted) faces; an approximation otherwise.
    """
    usable = [(lp.points()[0], lp) for lp in loops]
    usable = [(p, lp) for p, lp in usable if len(p) >= 3]
    empty = FaceMesh(
        np.empty((0, 3)),
        np.empty((0, 3)),
        np.empty((0, 3), dtype=np.int64),
        fallback=True,
    )
    if not usable:
        return empty
    polys = [p for p, _ in usable]
    # As in parameter space, the largest loop is taken as the outer one.
    outer_i = max(
        range(len(polys)),
        key=lambda i: (
            float(np.linalg.norm(np.ptp(polys[i], axis=0))),
            usable[i][1].outer,
        ),
    )
    usable.insert(0, usable.pop(outer_i))
    polys.insert(0, polys.pop(outer_i))
    normal = newell_normal(polys[0])
    if not normal.any():
        return empty
    helper = (
        np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    ax = np.cross(normal, helper)
    ax /= np.linalg.norm(ax)
    ay = np.cross(normal, ax)
    axes = np.stack([ax, ay], axis=1)
    rings = []
    for k, (p, lp) in enumerate(usable):
        nodes, sides = lp.nodes()
        rings.append(_Ring(p @ axes, p, nodes, sides).turned(k == 0))
    pts = np.vstack([r.xyz for r in rings])
    tri = fill([r.uv for r in rings])
    stops = np.cumsum([0] + [len(r) for r in rings])
    table: dict[tuple[int, int], Side] = {}
    for start, r in zip(stops.tolist(), rings, strict=False):
        for i, side in enumerate(r.sides):
            a, b = start + i, start + (i + 1) % len(r)
            table[min(a, b), max(a, b)] = side if a < b else _flip(side)
    border = _border(tri, table)
    # The triangles run anticlockwise as `ax` turns to `ay`: about the normal,
    # since the frame is right-handed.
    normals = np.tile(normal, (len(pts), 1))
    return FaceMesh(
        pts,
        normals,
        tri,
        fallback=True,
        nodes=[node for r in rings for node in r.nodes],
        border=border,
    )
