"""What is under the cursor: screen-space picking in numpy.

Every annotation's line segments and triangles are projected with the
camera; the annotation picked is the one whose nearest segment (or a
triangle containing the cursor) is closest to the cursor, within a radius
in pixels. `SurfacePicker` finds the point of the drawn mesh under the
cursor (the pivot the viewer orbits about). No GPU read-back, so it works
the same offscreen and in tests.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from .camera import OrbitCamera
from .geometry import FloatArray
from .mesh import TriangleMesh
from .pmi import Annotation
from .section import Region, keeps

type BoolArray = NDArray[np.bool_]


class AnnotationPicker:
    """Picks annotations on screen.

    Args:
        annotations: The annotations that may be picked (in the order a
            caller's indices refer to).
    """

    def __init__(self, annotations: list[Annotation]) -> None:
        self.annotations = annotations
        lines = [a.lines.reshape(-1, 2, 3) for a in annotations]
        tris = [a.triangles.reshape(-1, 3, 3) for a in annotations]
        self._segments = np.concatenate(lines) if lines else np.empty((0, 2, 3))
        self._triangles = np.concatenate(tris) if tris else np.empty((0, 3, 3))
        self._segment_owner = np.repeat(
            np.arange(len(annotations)), [len(x) for x in lines]
        ).astype(np.int64)
        self._triangle_owner = np.repeat(
            np.arange(len(annotations)), [len(x) for x in tris]
        ).astype(np.int64)

    def pick(
        self,
        camera: OrbitCamera,
        width: float,
        height: float,
        x: float,
        y: float,
        candidates: Iterable[int] | None = None,
        radius: float = 6.0,
    ) -> int | None:
        """The index of the annotation under `(x, y)`, or None.

        Args:
            camera: The camera the scene is drawn with.
            width: Viewport width in pixels.
            height: Viewport height in pixels.
            x: Cursor x in pixels from the left.
            y: Cursor y in pixels from the top.
            candidates: Indices that may be picked (default: all), e.g. the
                annotations a saved view shows.
            radius: How far from a line, in pixels, still picks it.
        """
        if width <= 0 or height <= 0:
            return None
        allowed = np.zeros(len(self.annotations), dtype=bool)
        allowed[
            list(
                range(len(self.annotations)) if candidates is None else list(candidates)
            )
        ] = True
        matrix = camera.projection(width / height) @ camera.view()
        cursor = np.array([x, y])
        best: tuple[float, int] | None = None

        seg_mask = allowed[self._segment_owner]
        if seg_mask.any():
            a, a_ok = _screen(matrix, self._segments[seg_mask, 0], width, height)
            b, b_ok = _screen(matrix, self._segments[seg_mask, 1], width, height)
            d = _segment_distance(cursor, a, b)
            d[~(a_ok & b_ok)] = np.inf
            k = int(np.argmin(d))
            if d[k] <= radius:
                best = (float(d[k]), int(self._segment_owner[seg_mask][k]))

        tri_mask = allowed[self._triangle_owner]
        if tri_mask.any():
            corners = [
                _screen(matrix, self._triangles[tri_mask, i], width, height)
                for i in range(3)
            ]
            ok = corners[0][1] & corners[1][1] & corners[2][1]
            inside = _inside(cursor, corners[0][0], corners[1][0], corners[2][0]) & ok
            if inside.any() and (best is None or best[0] > 0.0):
                best = (0.0, int(self._triangle_owner[tri_mask][np.argmax(inside)]))
        return None if best is None else best[1]


def _screen(
    matrix: FloatArray, pts: FloatArray, width: float, height: float
) -> tuple[FloatArray, BoolArray]:
    """Pixel coordinates (y down) of points, and which are in front of the eye."""
    clip = np.hstack([pts, np.ones((len(pts), 1))]) @ matrix.T
    w = clip[:, 3]
    ok = w > 1e-9
    ndc = clip[:, :2] / np.where(ok, w, 1.0)[:, None]
    px = np.empty_like(ndc)
    px[:, 0] = (ndc[:, 0] + 1.0) * 0.5 * width
    px[:, 1] = (1.0 - ndc[:, 1]) * 0.5 * height
    return px, ok


def _segment_distance(p: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    ab = b - a
    length2 = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(
        np.einsum("ij,ij->i", p - a, ab) / np.where(length2 > 0, length2, 1.0), 0, 1
    )
    nearest = a + t[:, None] * ab
    distance: FloatArray = np.linalg.norm(nearest - p, axis=1)
    return distance


def _inside(p: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray) -> BoolArray:
    def side(u: FloatArray, v: FloatArray) -> FloatArray:
        cross: FloatArray = (v[:, 0] - u[:, 0]) * (p[1] - u[:, 1]) - (
            v[:, 1] - u[:, 1]
        ) * (p[0] - u[:, 0])
        return cross

    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    return ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))


class SurfacePicker:
    """Finds the nearest point of a mesh under the cursor.

    Args:
        mesh: The triangles drawn (model coordinates).
    """

    def __init__(self, mesh: TriangleMesh) -> None:
        self._positions = np.asarray(mesh.positions, dtype=np.float64)
        self._triangles = np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)

    def pick(
        self,
        camera: OrbitCamera,
        width: float,
        height: float,
        x: float,
        y: float,
        region: Region = (),
    ) -> FloatArray | None:
        """The visible point of the mesh under `(x, y)`, or None.

        See `pick_triangle` for the arguments.
        """
        hit = self.pick_triangle(camera, width, height, x, y, region)
        return None if hit is None else hit[1]

    def pick_triangle(
        self,
        camera: OrbitCamera,
        width: float,
        height: float,
        x: float,
        y: float,
        region: Region = (),
    ) -> tuple[int, FloatArray] | None:
        """The visible triangle under `(x, y)` and the point hit, or None.

        Args:
            camera: The camera the scene is drawn with.
            width: Viewport width in pixels.
            height: Viewport height in pixels.
            x: Cursor x in pixels from the left.
            y: Cursor y in pixels from the top.
            region: The section drawn: points it cuts away are not seen.
        """
        if width <= 0 or height <= 0 or not len(self._triangles):
            return None
        matrix = camera.projection(width / height) @ camera.view()
        screen, ok = _screen(matrix, self._positions, width, height)
        corners = screen[self._triangles]  # (n, 3, 2)
        near = (
            ok[self._triangles].all(axis=1)
            & (corners[:, :, 0].min(axis=1) <= x)
            & (corners[:, :, 0].max(axis=1) >= x)
            & (corners[:, :, 1].min(axis=1) <= y)
            & (corners[:, :, 1].max(axis=1) >= y)
        )
        indices = np.flatnonzero(near)
        candidates = self._triangles[indices]
        if not len(candidates):
            return None
        # The cursor's ray: unproject it onto the near and far clip planes.
        inverse = np.linalg.inv(matrix)
        ndc = (2.0 * x / width - 1.0, 1.0 - 2.0 * y / height)
        ends = np.array([[ndc[0], ndc[1], -1.0, 1.0], [ndc[0], ndc[1], 1.0, 1.0]])
        ends = ends @ inverse.T
        origin, far = ends[0, :3] / ends[0, 3], ends[1, :3] / ends[1, 3]
        t, hit = _ray_hits(origin, far - origin, self._positions[candidates])
        if region:
            points = origin + t[:, None] * (far - origin)
            hit &= keeps(region, points)
        if not hit.any():
            return None
        choice = int(np.argmin(np.where(hit, t, np.inf)))
        point: FloatArray = origin + float(t[choice]) * (far - origin)
        return int(indices[choice]), point


def _ray_hits(
    origin: FloatArray, direction: FloatArray, triangles: FloatArray
) -> tuple[FloatArray, BoolArray]:
    """Where a ray meets triangles (n, 3, 3), by Moller-Trumbore.

    Returns:
        The distances along the ray in multiples of `direction`, and which
        triangles it meets between `origin` and `origin + direction`.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    usable = np.abs(det) > 1e-12 * np.maximum(scale, 1e-300) * np.linalg.norm(direction)
    inv = 1.0 / np.where(usable, det, 1.0)
    s = origin - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t: FloatArray = np.einsum("ij,ij->i", e2, q) * inv
    tol = 1e-9
    inside = (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)
    hit = usable & inside & (t >= 0.0) & (t <= 1.0)
    return t, hit
