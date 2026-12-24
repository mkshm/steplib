"""Section (clipping) regions of saved views and the faces they cut open.

A `Region` is the part of space a view keeps, in conjunctive form: a point is
kept when, for *every* clause, it is in the positive half space of *some*
plane of the clause. This covers ISO 10303-46's clipping entities, which nest
intersections and unions of half spaces ("the infinite halfspace defined by
the plane and its positive normal").

The renderer discards fragments outside the region; `cross_section` computes
what closes the hole in a solid: the solid's cross-section with each plane, to
be drawn only where that plane bounds the region.
"""

from __future__ import annotations

import itertools
from collections import Counter

import mapbox_earcut as earcut
import numpy as np
from numpy.typing import NDArray

from .errors import RenderError
from .geometry import FloatArray, IntArray

#: A half space `a*x + b*y + c*z + d >= 0` (unit normal).
type Plane = tuple[float, float, float, float]
#: Clauses of planes: all clauses, any plane of each. `()` keeps everything.
type Region = tuple[tuple[Plane, ...], ...]

#: The most planes a region may list (the size of the shader's arrays).
MAX_PLANES = 32


def half_space(origin: FloatArray, normal: FloatArray) -> Plane:
    """The half space `normal` points into, bounded by the plane at `origin`.

    Raises:
        RenderError: If `normal` is zero.
    """
    length = float(np.linalg.norm(normal))
    if length == 0.0:
        raise RenderError("a clipping plane has no normal")
    n = normal / length
    return float(n[0]), float(n[1]), float(n[2]), -float(n @ origin)


def _checked(region: Region) -> Region:
    if sum(len(clause) for clause in region) > MAX_PLANES:
        raise RenderError(f"a section needs more than {MAX_PLANES} planes")
    return region


def intersection(regions: list[Region]) -> Region:
    """What every region keeps.

    Raises:
        RenderError: If the result needs more than `MAX_PLANES` planes.
    """
    merged = dict.fromkeys(clause for region in regions for clause in region)
    return _checked(tuple(merged))


def union(regions: list[Region]) -> Region:
    """What any of the regions keeps.

    Raises:
        RenderError: If the result needs more than `MAX_PLANES` planes.
    """
    out: Region = ((),)  # nothing
    for region in regions:
        # (a and b) or (c and d) = (a or c) and (a or d) and (b or c) and ...
        pairs = itertools.product(out, region)
        clauses = dict.fromkeys(tuple(dict.fromkeys(a + b)) for a, b in pairs)
        out = _checked(tuple(clauses))
    return out


def keeps(region: Region, points: FloatArray) -> NDArray[np.bool_]:
    """Which points (n, 3) a region keeps (the shaders' test, in numpy)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    kept = np.ones(len(pts), dtype=bool)
    for clause in region:
        planes = np.asarray(clause, dtype=np.float64).reshape(-1, 4)
        kept &= (pts @ planes[:, :3].T + planes[:, 3] >= 0.0).any(axis=1)
    return kept


def complement(region: Region) -> Region:
    """The other side of a region.

    Raises:
        RenderError: If the result needs more than `MAX_PLANES` planes.
    """
    return union(
        [tuple(((-a, -b, -c, -d),) for a, b, c, d in clause) for clause in region]
    )


def _loops(start: list[int], end: list[int]) -> list[list[int]]:
    """Chain directed segments `start[i] -> end[i]` into simple closed loops.

    Each entry lists the points of one loop. Chains that do not close (a
    leaking mesh) are dropped.
    """
    following: dict[int, list[int]] = {}
    for a, b in zip(start, end, strict=True):
        if a != b:
            following.setdefault(a, []).append(b)
    loops = []
    for first in list(following):
        path, position = [first], {first: 0}
        while following.get(path[-1]):
            at = following[path[-1]].pop()
            if at in position:  # back on the path: that part of it is a loop
                loop = path[position[at] :]
                if len(loop) >= 3:
                    loops.append(loop)
                for p in loop[1:]:
                    del position[p]
                del path[position[at] + 1 :]
            else:
                position[at] = len(path)
                path.append(at)
    return loops


def _bridges(
    start: list[int], end: list[int], points: FloatArray, gap: float
) -> list[tuple[int, int]]:
    """Segments that join loose ends to the loose starts nearest to them.

    Faces meet within the file's tolerance, not exactly, so a chain may stop
    a little before the next one starts; gaps up to `gap` are bridged.
    """
    surplus = Counter(end)
    surplus.subtract(start)
    loose = [p for p, n in surplus.items() for _ in range(n)]
    wanting = [p for p, n in surplus.items() for _ in range(-n)]
    pairs = sorted(
        (float(np.linalg.norm(points[a] - points[b])), i, j)
        for i, a in enumerate(loose)
        for j, b in enumerate(wanting)
    )
    out: dict[int, int] = {}
    taken: set[int] = set()
    for distance, i, j in pairs:
        if distance <= gap and i not in out and j not in taken:
            out[i] = j
            taken.add(j)
    return [(loose[i], wanting[j]) for i, j in out.items()]


def _snap(points: FloatArray, tol: float) -> tuple[list[int], list[int]]:
    """Number the different 2-D points: `(number of each, first of each number)`."""
    cells: dict[tuple[int, int], list[int]] = {}
    numbers: list[int] = []
    firsts: list[int] = []
    for k, (x, y) in enumerate(points.tolist()):
        i, j = int(x // tol), int(y // tol)
        for near in itertools.product((i, i - 1, i + 1), (j, j - 1, j + 1)):
            for number in cells.get(near, ()):
                p = points[firsts[number]]
                if abs(p[0] - x) <= tol and abs(p[1] - y) <= tol:
                    numbers.append(number)
                    break
            else:
                continue
            break
        else:
            cells.setdefault((i, j), []).append(len(firsts))
            numbers.append(len(firsts))
            firsts.append(k)
    return numbers, firsts


def _area(polygon: FloatArray) -> float:
    """Signed area of a closed 2-D polygon (n, 2)."""
    x, y = (polygon - polygon[0]).T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def _contains(polygon: FloatArray, inner: FloatArray) -> bool:
    """Whether a closed 2-D polygon contains (most of) another's vertices."""
    a, b = polygon[:, None], np.roll(polygon, -1, axis=0)[:, None]
    p = inner[:: max(1, len(inner) // 9)][None]
    crossing = (a[..., 1] > p[..., 1]) != (b[..., 1] > p[..., 1])
    rise = np.where(crossing, b[..., 1] - a[..., 1], 1.0)
    x = a[..., 0] + (p[..., 1] - a[..., 1]) / rise * (b[..., 0] - a[..., 0])
    inside = (crossing & (x > p[..., 0])).sum(axis=0) % 2
    return float(inside.mean()) > 0.5


def cross_section(
    positions: FloatArray, triangles: IntArray, plane: Plane
) -> tuple[FloatArray, FloatArray]:
    """Cut a closed mesh with a plane.

    Args:
        positions: Vertices (n, 3).
        triangles: Vertex indices (t, 3) of a watertight mesh.
        plane: The cutting plane.

    Returns:
        The cross-section's area as triangles (k, 3, 3) and its outline as
        segments (s, 2, 3).
    """
    none = np.empty((0, 3, 3)), np.empty((0, 2, 3))
    normal = np.array(plane[:3])
    height = positions @ normal + plane[3]
    above = height >= 0.0
    if above.all() or not above.any():
        return none
    # Each cut triangle goes up through the plane along one edge and down
    # along another; its neighbours go through those edges the other way, so
    # the segments from up to down chain around the section.
    count = above[triangles].sum(axis=1)
    cut = triangles[(count == 1) | (count == 2)]
    tail, head = cut, np.roll(cut, -1, axis=1)
    ends = []
    for through in (~above[tail] & above[head], above[tail] & ~above[head]):
        a, b = tail[through], head[through]
        t = (height[a] / (height[a] - height[b]))[:, None]
        ends.append(positions[a] * (1.0 - t) + positions[b] * t)
    places = np.concatenate(ends)
    x = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
    x /= np.linalg.norm(x)
    flat = np.stack([places @ x, places @ np.cross(normal, x)], axis=1)
    # Drawn faces do not share vertices (they are not stitched, see `stitch`),
    # and one may divide a common edge where the other does not: the ends meet
    # by position.
    span = float(np.ptp(positions, axis=0).max())
    numbers, firsts = _snap(flat, span * 1e-6)
    places, flat = places[firsts], flat[firsts]
    start, end = numbers[: len(cut)], numbers[len(cut) :]
    for a, b in _bridges(start, end, flat, span * 1e-2):
        start.append(a)
        end.append(b)
    loops = _loops(start, end)
    areas, outlines = [none[0]], [none[1]]
    for loop in loops:
        outline = places[loop]
        outlines.append(np.stack([outline, np.roll(outline, -1, axis=0)], axis=1))
    # Holes run the other way round; each is in the smallest loop around it.
    sizes = [_area(flat[loop]) for loop in loops]
    sign = 1.0 if sum(sizes) >= 0 else -1.0
    order = sorted(range(len(loops)), key=lambda k: abs(sizes[k]))
    outer = {k: [loops[k]] for k in order if sign * sizes[k] > 0}
    for k in order:
        if k not in outer:
            for o, rings in outer.items():
                if abs(sizes[o]) > abs(sizes[k]) and _contains(
                    flat[loops[o]], flat[loops[k]]
                ):
                    rings.append(loops[k])
                    break
    for rings in outer.values():
        ids = np.concatenate([np.array(ring) for ring in rings])
        stops = np.cumsum([len(ring) for ring in rings]).astype(np.uint32)
        filled = earcut.triangulate_float64(np.ascontiguousarray(flat[ids]), stops)
        areas.append(places[ids[np.asarray(filled, dtype=np.int64)]].reshape(-1, 3, 3))
    return np.concatenate(areas), np.concatenate(outlines)
