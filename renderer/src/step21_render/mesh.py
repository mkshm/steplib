"""Indexed triangle meshes with per-vertex normals and colours."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import FloatArray, IntArray, transform_points, transform_vectors

type RGB = tuple[float, float, float]


@dataclass(slots=True)
class TriangleMesh:
    """An indexed triangle mesh.

    Attributes:
        positions: Vertex positions (n, 3), float64.
        normals: Unit vertex normals (n, 3).
        colors: Linear RGB vertex colours in [0, 1] (n, 3).
        triangles: Vertex indices (k, 3), counter-clockwise seen from outside.
    """

    positions: FloatArray
    normals: FloatArray
    colors: FloatArray
    triangles: IntArray

    @classmethod
    def empty(cls) -> TriangleMesh:
        """A mesh with no vertices."""
        z = np.empty((0, 3))
        return cls(z, z.copy(), z.copy(), np.empty((0, 3), dtype=np.int64))

    @classmethod
    def concatenate(cls, meshes: Sequence[TriangleMesh]) -> TriangleMesh:
        """Merge meshes into one (indices are rebased)."""
        meshes = [m for m in meshes if len(m.positions)]
        if not meshes:
            return cls.empty()
        offsets = np.cumsum([0] + [len(m.positions) for m in meshes[:-1]])
        return cls(
            np.concatenate([m.positions for m in meshes]),
            np.concatenate([m.normals for m in meshes]),
            np.concatenate([m.colors for m in meshes]),
            np.concatenate(
                [m.triangles + o for m, o in zip(meshes, offsets, strict=True)]
            ),
        )

    @property
    def vertex_count(self) -> int:
        """Number of vertices."""
        return len(self.positions)

    @property
    def triangle_count(self) -> int:
        """Number of triangles."""
        return len(self.triangles)

    def transformed(self, matrix: FloatArray) -> TriangleMesh:
        """Return a copy placed by a 4x4 `matrix`.

        The matrix is rigid but for a uniform scale or a reflection
        (CARTESIAN_TRANSFORMATION_OPERATOR_3D).
        """
        if np.allclose(matrix, np.eye(4)):
            return self
        det = float(np.linalg.det(matrix[:3, :3]))
        return TriangleMesh(
            transform_points(matrix, self.positions),
            transform_vectors(matrix, self.normals) / abs(det) ** (1 / 3),
            self.colors,
            self.triangles[:, [0, 2, 1]] if det < 0 else self.triangles,
        )

    def bounds(self) -> tuple[FloatArray, FloatArray] | None:
        """Axis-aligned bounds `(min, max)` of the referenced vertices."""
        if not len(self.triangles):
            return None
        used = self.positions[np.unique(self.triangles)]
        return used.min(axis=0), used.max(axis=0)

    def _corners(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        p = self.positions[self.triangles]
        return p[:, 0], p[:, 1], p[:, 2]

    def area(self) -> float:
        """Total surface area."""
        a, b, c = self._corners()
        return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())

    def volume(self, origin: FloatArray | None = None) -> float:
        """Signed enclosed volume (divergence theorem).

        For a closed, consistently outward-oriented mesh this is the solid's
        volume and does not depend on `origin`; comparing two origins is a
        cheap watertightness check.
        """
        o = np.zeros(3) if origin is None else origin
        a, b, c = self._corners()
        return float(np.einsum("ij,ij->i", a - o, np.cross(b - o, c - o)).sum()) / 6.0

    def flat_shaded(self) -> TriangleMesh:
        """Unshared vertices with face normals (for meshes lacking normals)."""
        a, b, c = self._corners()
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.where(length == 0.0, 1.0, length)
        k = len(self.triangles)
        return TriangleMesh(
            self.positions[self.triangles].reshape(-1, 3),
            np.repeat(n, 3, axis=0),
            self.colors[self.triangles].reshape(-1, 3),
            np.arange(3 * k, dtype=np.int64).reshape(k, 3),
        )
