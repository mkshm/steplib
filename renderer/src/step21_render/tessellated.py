"""Read AP242 tessellated geometry (triangulated faces and surface sets)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from step21 import EntityInstance

from .errors import RenderError
from .geometry import FloatArray, IntArray, number, params, ref, refs
from .tessellate import FaceMesh

#: Leaf items that carry triangles.
TRIANGULATED = (
    "TRIANGULATED_FACE",
    "COMPLEX_TRIANGULATED_FACE",
    "TRIANGULATED_SURFACE_SET",
    "COMPLEX_TRIANGULATED_SURFACE_SET",
)

#: Representation items handled by this module.
TESSELLATED_ROOTS = ("TESSELLATED_SOLID", "TESSELLATED_SHELL", *TRIANGULATED)


def triangulated_items(item: EntityInstance) -> Iterator[EntityInstance]:
    """Yield the triangulated faces/sets of a tessellated solid, shell or face."""
    for keyword in ("TESSELLATED_SOLID", "TESSELLATED_SHELL"):
        if item.has_type(keyword):
            for child in refs(item, params(item, keyword)[1]):
                yield from triangulated_items(child)
            return
    if any(item.has_type(k) for k in TRIANGULATED):
        yield item


def _strip_triangles(strips: list[list[int]]) -> list[tuple[int, int, int]]:
    out = []
    for strip in strips:
        for k in range(len(strip) - 2):
            a, b, c = strip[k], strip[k + 1], strip[k + 2]
            if k % 2:
                a, b = b, a
            out.append((a, b, c))
    return out


def _fan_triangles(fans: list[list[int]]) -> list[tuple[int, int, int]]:
    return [
        (fan[0], fan[k], fan[k + 1]) for fan in fans for k in range(1, len(fan) - 1)
    ]


def _smooth_normals(positions: FloatArray, triangles: IntArray) -> FloatArray:
    p = positions[triangles]
    face_n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    acc = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(acc, triangles[:, corner], face_n)
    length = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.where(length == 0.0, 1.0, length)


def file_indices(values: object, count: int, what: str) -> IntArray:
    """1-based indices from the file, checked to name one of `count` points.

    Unchecked, 0 would become -1, which numpy reads as the last point and the
    GPU as index 4294967295: a read outside the vertex buffer.

    Raises:
        RenderError: If one is out of range (or not an integer).
    """
    try:
        array = np.asarray(values, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RenderError(f"{what} index is not an integer") from exc
    if array.size and (array.min() < 1 or array.max() > count):
        raise RenderError(f"{what} index is outside 1..{count}")
    return array


def triangulated_mesh(item: EntityInstance) -> FaceMesh:
    """Build the triangles of one TRIANGULATED_* / COMPLEX_TRIANGULATED_* item.

    Raises:
        RenderError: If the item is not a triangulated face or surface set.
    """
    keyword = next((k for k in TRIANGULATED if item.has_type(k)), None)
    if keyword is None:
        raise RenderError(f"#{item.id} is not a triangulated item")
    p = params(item, keyword)
    coords = ref(item, p[1])
    table = np.array(
        [[number(c) for c in xyz] for xyz in params(coords, "COORDINATES_LIST")[2]],
        dtype=np.float64,
    ).reshape(-1, 3)
    is_face = keyword.endswith("_FACE")
    pnindex = p[5] if is_face else p[4]
    rest = p[6:] if is_face else p[5:]
    if pnindex:
        chosen = file_indices(pnindex, len(table), "pnindex")
        positions = table[chosen - 1]
    else:
        positions = table
    if keyword.startswith("COMPLEX_"):
        tris = _strip_triangles(rest[0]) + _fan_triangles(rest[1])
    else:
        tris = [(t[0], t[1], t[2]) for t in rest[0]]
    triangles = file_indices(tris, len(positions), "a triangle").reshape(-1, 3) - 1
    keep = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 0] != triangles[:, 2])
    )
    triangles = triangles[keep]
    given = np.array([[number(c) for c in n] for n in p[3]], dtype=np.float64).reshape(
        -1, 3
    )
    if len(given) == len(positions):
        normals = given
    elif len(given) == 1:
        normals = np.tile(given[0], (len(positions), 1))
    else:
        normals = _smooth_normals(positions, triangles)
    return FaceMesh(positions, normals, triangles)
