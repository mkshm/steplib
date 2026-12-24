"""Join the faces of a B-rep solid into one watertight mesh.

Faces are tessellated on their own, but know which STEP vertex, or which edge
and where on it, each vertex of their boundary is (`FaceMesh.nodes`). Both
faces along an edge start from the same samples of it; each may divide the
straight pieces between them further. Dividing each face where any other does
makes their boundaries the same, without comparing coordinates.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import NamedTuple

import numpy as np

from .geometry import FloatArray, IntArray
from .tessellate import LOCAL, FaceMesh, Node, Side


class SolidMesh(NamedTuple):
    """A closed triangle mesh whose neighbouring triangles share vertices.

    Attributes:
        positions: Vertices (n, 3).
        triangles: Vertex indices (t, 3), counter-clockwise seen from outside.
    """

    positions: FloatArray
    triangles: IntArray


def _own(face: int, key: Hashable) -> Hashable:
    """An edge's name among all faces (seams are a face's own)."""
    return (face, key) if key in LOCAL else key


def _name(face: int, node: Node) -> Hashable:
    """A vertex's name among all faces."""
    if isinstance(node, str):  # a pole
        return (face, node)
    if isinstance(node, tuple) and node[0] in LOCAL:
        return (_own(face, node[0]), node[1])
    return node


def edge_stops(faces: Sequence[FaceMesh]) -> dict[Hashable, list[float]]:
    """Where the faces divide each edge (positions on it, sorted).

    By edge id; a seam, which is one face's own, by `(face index, seam)`.
    """
    found: dict[Hashable, set[float]] = defaultdict(set)
    for k, face in enumerate(faces):
        for _, _, side in face.border:
            if side is not None:
                found[_own(k, side[0])].update(side[1:])
    return {edge: sorted(at) for edge, at in found.items()}


def _between(at: list[float], s0: float, s1: float) -> list[float]:
    """The stops strictly between s0 and s1, in the order from s0 to s1."""
    inner = at[bisect_right(at, min(s0, s1)) : bisect_left(at, max(s0, s1))]
    return inner if s0 < s1 else inner[::-1]


def conform(faces: Sequence[FaceMesh]) -> list[FaceMesh]:
    """Divide each face's boundary wherever another face divides the edge.

    Each face keeps vertices of its own (they are not shared, as `stitch`'s
    are), but afterwards neighbouring faces have the same vertices along
    their common edges: no T-junctions, so a boundary vertex may then leave
    the straight side it was on (onto its own surface) without opening a
    crack. A new vertex starts on the side, its normal interpolated.
    """
    stops = edge_stops(faces)
    out: list[FaceMesh] = []
    for k, face in enumerate(faces):
        positions = list(face.positions)
        normals = list(face.normals)
        nodes = [*face.nodes, *[None] * (len(positions) - len(face.nodes))]
        added: dict[tuple[int, int], list[int]] = {}
        border: list[tuple[int, int, Side]] = []
        for i, j, side in face.border:
            if side is None:  # pragma: no cover - a border side has an edge
                continue
            key, s0, s1 = side
            chain, at = [i], [s0]
            for s in _between(stops[_own(k, key)], s0, s1):
                t = (s - s0) / (s1 - s0)
                normal = normals[i] + t * (normals[j] - normals[i])
                length = float(np.linalg.norm(normal))
                chain.append(len(positions))
                at.append(s)
                positions.append(positions[i] + t * (positions[j] - positions[i]))
                normals.append(normal / length if length > 0 else normal)
                nodes.append((key, s))
            chain.append(j)
            at.append(s1)
            border += [
                (a, b, (key, sa, sb))
                for (a, b), (sa, sb) in zip(
                    itertools.pairwise(chain), itertools.pairwise(at), strict=True
                )
            ]
            if len(chain) > 2:
                added[i, j] = chain[1:-1]
                added[j, i] = chain[-2:0:-1]
        if not added:
            out.append(face)
            continue
        triangles: list[list[int]] = []
        for a, b, c in face.triangles.tolist():
            sides = [added.get(side, []) for side in ((a, b), (b, c), (c, a))]
            triangles.extend(_divided(a, b, c, *sides))
        out.append(
            FaceMesh(
                np.array(positions).reshape(-1, 3),
                np.array(normals).reshape(-1, 3),
                np.array(triangles, dtype=np.int64).reshape(-1, 3),
                face.residual,
                face.fallback,
                nodes,
                border,
            )
        )
    return out


def stitch(faces: Sequence[FaceMesh]) -> SolidMesh:
    """Join faces at the edges they share."""
    stops = edge_stops(faces)

    numbers: dict[Hashable, int] = {}
    positions: list[FloatArray] = []
    out: list[list[int]] = []
    for k, face in enumerate(faces):
        index: list[int] = []
        for i, position in enumerate(face.positions):
            node = face.nodes[i] if i < len(face.nodes) else None
            name = _name(k, node) if node is not None else (k, i, "inside")
            if name not in numbers:
                numbers[name] = len(positions)
                positions.append(position)
            index.append(numbers[name])
        # What to add between two vertices; a flipped face has the sides reversed.
        added: dict[tuple[int, int], list[int]] = {}
        for i, j, side in face.border:
            if side is None:  # pragma: no cover - a border side has an edge
                continue
            edge, s0, s1 = _own(k, side[0]), side[1], side[2]
            new = []
            for s in _between(stops[edge], s0, s1):
                name = (edge, s)
                if name not in numbers:
                    numbers[name] = len(positions)
                    t = (s - s0) / (s1 - s0)
                    p, q = face.positions[i], face.positions[j]
                    positions.append(p + t * (q - p))
                new.append(numbers[name])
            if new:
                added[i, j] = new
                added[j, i] = new[::-1]
        for a, b, c in face.triangles.tolist():
            sides = [added.get(side, []) for side in ((a, b), (b, c), (c, a))]
            p, q, r = index[a], index[b], index[c]
            out.extend(_divided(p, q, r, *sides))
    triangles = np.array(out, dtype=np.int64).reshape(-1, 3)
    # Triangles that use a vertex twice have collapsed at a pole.
    keep = (triangles != np.roll(triangles, 1, axis=1)).all(axis=1)
    return SolidMesh(np.array(positions).reshape(-1, 3), triangles[keep])


def _divided(
    p: int, q: int, r: int, pq: list[int], qr: list[int], rp: list[int]
) -> list[list[int]]:
    """A triangle whose sides have more vertices on them, as triangles."""
    if not (pq or qr or rp):
        return [[p, q, r]]
    # Take off a fan at each corner's opposite side in turn.
    out: list[list[int]] = []
    line = [p, *pq, q]
    if pq:
        # Every piece of p-q, with r; the pieces next to r-p and q-r keep those.
        for k, (a, b) in enumerate(itertools.pairwise(line)):
            out += _divided(
                b,
                r,
                a,
                qr if k == len(line) - 2 else [],
                rp if k == 0 else [],
                [],
            )
        return out
    return _divided(q, r, p, qr, rp, pq)
