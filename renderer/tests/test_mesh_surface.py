"""Every drawn vertex of a B-rep face is on the face's exact surface.

The surface is read again from the STEP file (`BrepTessellator._face_surface`,
the same reading `material.MaterialClassifier` uses), never from the mesh.
Four claims, for every B-rep body of every corpus file and the small solids:

1. Position: each interior vertex of a face lies on that face's surface, to
   rounding (`ON`, relative to the body's size: what `Surface.invert`
   resolves on a B-spline). A boundary vertex lies on the edge curve itself
   (`brep.BrepTessellator.edge_point`, never on a chord), so it is as far
   from the surface as the file's own edge is: exactly on it where the file
   is exact, else within `RESIDUAL` times the largest distance from an edge
   sample to a face's surface (`SceneStats.max_residual`; FTC-11 AP242 has
   B-spline edges 0.014 mm off their cylinders). Both faces at an edge hold
   the same point there, so the mesh stays closed.
2. Normal: each vertex normal is the surface's unit normal there, times one
   sign per face (`SENSE`: the face's `same_sense`, reversed for a face used
   reversed in its shell). A pole or apex has no normal; there the vertex
   normal must lean the way of its triangles' other vertices.
3. Side: that signed normal points out of the material, as the classifier
   decides from the exact B-rep: one probe per face, at the surface point
   under the triangle centre farthest from the edges, steps along it into
   `outside` and against it into `inside` (`test_mesh_normals.wrong_vectors`).
   With 2, every vertex normal of the face points out of the material.
4. Wireframe: each line drawn along an edge is a side of a face's boundary
   in the mesh, with the same two ends, so the edges never leave the faces.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from step21_render.brep import BrepTessellator
from step21_render.geometry import Tolerance
from step21_render.material import MaterialClassifier
from step21_render.scene import Body, Scene
from step21_render.surfaces import Surface
from test_corpus import CORPUS, scene_of
from test_material import build
from test_mesh_normals import SOLIDS, boundary_vertices, edge_distance, wrong_vectors

type Floats = NDArray[np.float64]

#: Largest distance from a vertex to its surface, relative to the body's size.
ON = 1e-8
#: Boundary vertices: how much further than an edge sample from the surface
#: (a point between samples) the file's mismatch may put them.
RESIDUAL = 1.1
#: Largest angle (degrees) between a vertex normal and the surface's normal.
ANGLE = 0.01


class ExactFace(NamedTuple):
    """A drawn face and its surface, read from the file.

    Attributes:
        face_id: The face's instance id (`Body.face_ranges`' key).
        surface: The face's surface, in the item's own coordinates.
        sense: +1 if the face's normals are the surface's, -1 if reversed.
    """

    face_id: int
    surface: Surface
    sense: float


def brep_bodies(scene: Scene) -> list[Body]:
    """The bodies drawn from B-rep items (solids and shells)."""
    return [
        b
        for b in scene.bodies
        if b.item is not None and b.face_ranges and b.kind != "tessellated"
    ]


def exact_faces(body: Body) -> list[ExactFace]:
    """Every face of a body's item with its surface and sense."""
    assert body.item is not None
    tess = BrepTessellator(Tolerance(1.0), body.angle_unit)
    faces = []
    for face, flipped in tess.faces_of(body.item):
        surface, same_sense = tess._face_surface(face)
        assert surface is not None, face.id
        sense = (1.0 if same_sense else -1.0) * (-1.0 if flipped else 1.0)
        faces.append(ExactFace(face.id, surface, sense))
    return faces


class Placed(NamedTuple):
    """A face's vertices in the item's coordinates, and the surface there."""

    vertices: NDArray[np.int64]
    local: Floats
    uv: Floats
    on: Floats
    normals: Floats  # in model coordinates, signed by the face's sense


def in_domain(surface: Surface, uv: Floats) -> Floats:
    """Parameters clamped into the surface's domain where it is not periodic.

    Rounding may put a point at a cone's apex just past it, onto the other
    nappe, whose normal is reversed.
    """
    u0, u1, v0, v1 = surface.domain()
    if surface.period_u is None:
        uv[:, 0] = np.clip(uv[:, 0], u0, u1)
    if surface.period_v is None:
        uv[:, 1] = np.clip(uv[:, 1], v0, v1)
    return uv


def place(body: Body, face: ExactFace) -> Placed:
    """Map a face's drawn vertices to the item's space and onto its surface."""
    first, count = body.face_ranges[face.face_id]
    vertices = np.unique(body.mesh.triangles[first : first + count])
    inverse = np.linalg.inv(body.matrix)
    local = body.mesh.positions[vertices] @ inverse[:3, :3].T + inverse[:3, 3]
    uv = in_domain(face.surface, face.surface.invert(local))
    on = face.surface.evaluate(uv[:, 0], uv[:, 1])
    # Normals map by the inverse transpose (a mirror keeps them outward).
    normals = face.sense * face.surface.normals(uv[:, 0], uv[:, 1]) @ inverse[:3, :3]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(length > 0, length, 1.0)
    return Placed(vertices, local, uv, on, normals)


def size_of(body: Body) -> float:
    return float(np.linalg.norm(np.ptp(body.mesh.positions, axis=0)))


def check_positions(body: Body, residual: float) -> tuple[int, int]:
    """Assert claim 1 for a body; return (interior, boundary) vertices checked.

    `residual` is the file's largest edge-to-surface distance.
    """
    size, interior, boundary = size_of(body), 0, 0
    drawn = sum(count for _, count in body.face_ranges.values())
    assert drawn == body.mesh.triangle_count  # every triangle is a face's
    for face in exact_faces(body):
        placed = place(body, face)
        first, count = body.face_ranges[face.face_id]
        rim = np.isin(
            placed.vertices,
            boundary_vertices(body.mesh.triangles[first : first + count]),
        )
        off = np.linalg.norm(placed.on - placed.local, axis=1)
        if (~rim).any():
            worst = float(off[~rim].max())
            assert worst <= ON * size, (face.face_id, worst / size)
        if rim.any():
            worst = float(off[rim].max())
            assert worst <= ON * size + RESIDUAL * residual, (face.face_id, worst)
        interior += int((~rim).sum())
        boundary += int(rim.sum())
    return interior, boundary


def check_normals(body: Body) -> tuple[int, int]:
    """Assert claim 2 for a body; return (regular, singular) vertices checked."""
    mesh = body.mesh
    regular = singular = 0
    for face in exact_faces(body):
        placed = place(body, face)
        drawn = mesh.normals[placed.vertices]
        assert np.allclose(np.linalg.norm(drawn, axis=1), 1.0)
        # A pole or apex, or a degenerate side of a B-spline: no normal there.
        pole = face.surface.singular(placed.uv).astype(bool) | (
            np.linalg.norm(placed.normals, axis=1) < 0.5
        )
        cos = (drawn[~pole] * placed.normals[~pole]).sum(axis=1)
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        if len(angle):
            worst = int(np.argmax(angle))
            assert angle[worst] <= ANGLE, (face.face_id, angle[worst])
        regular += int((~pole).sum())
        if pole.any():
            # A pole's normal leans the way of its triangles' other vertices.
            first, count = body.face_ranges[face.face_id]
            tris = mesh.triangles[first : first + count]
            exact = dict(zip(placed.vertices.tolist(), placed.normals, strict=True))
            for v in placed.vertices[pole].tolist():
                around = np.unique(tris[(tris == v).any(axis=1)])
                lean = sum((exact[w] for w in around.tolist() if w != v), np.zeros(3))
                assert float(mesh.normals[v] @ lean) > 0, (face.face_id, v)
                singular += 1
    return regular, singular


def face_probe(
    body: Body, face: ExactFace, classifier: MaterialClassifier
) -> tuple[Floats, Floats, float] | None:
    """The point, signed normal and step of claim 3's probe (None: too narrow)."""
    mesh, size = body.mesh, size_of(body)
    first, count = body.face_ranges[face.face_id]
    tris = mesh.triangles[first : first + count]
    centres = mesh.positions[tris].mean(axis=1)
    lo, hi = mesh.positions[tris].reshape(-1, 3).min(axis=0), centres.max(axis=0)
    hi = np.maximum(hi, mesh.positions[tris].reshape(-1, 3).max(axis=0))
    reach = float(np.linalg.norm(hi - lo))
    edges = body.edges
    near = edges[
        (edges.max(axis=1) >= lo - reach).all(axis=1)
        & (edges.min(axis=1) <= hi + reach).all(axis=1)
    ]
    gap = edge_distance(centres, near)
    inverse = np.linalg.inv(body.matrix)
    floor = 40 * classifier.tolerance  # wrong_vectors halves down to 20x
    for k in np.argsort(gap)[::-1][:8].tolist():
        step = min(1e-4 * size, gap[k] / 4)
        if step <= floor:
            return None
        local = inverse[:3, :3] @ centres[k] + inverse[:3, 3]
        uv = in_domain(face.surface, face.surface.invert(local[None]))
        normal = face.sense * face.surface.normals(uv[:, 0], uv[:, 1])[0]
        if face.surface.singular(uv).any() or np.linalg.norm(normal) < 0.5:
            continue
        on = face.surface.evaluate(uv[:, 0], uv[:, 1])[0]
        normal = normal @ inverse[:3, :3]
        point = body.matrix[:3, :3] @ on + body.matrix[:3, 3]
        return point, normal / np.linalg.norm(normal), step
    return None


def check_sides(scene: Scene, bodies: list[Body]) -> tuple[int, int]:
    """Assert claim 3 for solid bodies; return (faces probed, too narrow)."""
    classifier = MaterialClassifier(scene)
    points, vectors, steps = [], [], []
    narrow = 0
    for body in bodies:
        for face in exact_faces(body):
            probe = face_probe(body, face, classifier)
            if probe is None:
                narrow += 1
                continue
            points.append(probe[0])
            vectors.append(probe[1])
            steps.append(probe[2])
    wrong = wrong_vectors(
        classifier, np.array(points), np.array(vectors), np.array(steps)
    )
    assert wrong == []
    return len(points), narrow


def stray_lines(body: Body) -> int:
    """How many of a body's edge lines are not sides of its faces' boundaries."""
    tris = body.mesh.triangles
    sides = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    # Faces share no vertices: a side on a face's boundary has one triangle.
    sides, uses = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    sides = sides[uses == 1]
    ends = body.mesh.positions[sides]
    tolerance = 1e-12 * max(size_of(body), float(np.abs(ends).max()))
    # Compare only the sides whose middles are as far along a skew direction.
    skew = np.array([0.5377, 0.6183, 0.5732])
    along = ends.mean(axis=1) @ skew
    order = np.argsort(along)
    ends, along = ends[order], along[order]
    at = body.edges.mean(axis=1) @ skew
    first = np.searchsorted(along, at - 2 * tolerance)
    last = np.searchsorted(along, at + 2 * tolerance, side="right")
    stray = 0
    for line, i, j in zip(body.edges, first.tolist(), last.tolist(), strict=True):
        near = ends[i:j]
        same = np.abs(near - line).max(axis=(1, 2), initial=0.0) <= tolerance
        turned = np.abs(near - line[::-1]).max(axis=(1, 2), initial=0.0) <= tolerance
        stray += not (same | turned).any()
    return stray


def solid_bodies(scene: Scene) -> list[Body]:
    return [b for b in brep_bodies(scene) if b.closed]


# --------------------------------------------------------------------------
# Small solids
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", SOLIDS)
def test_primitive_vertices_are_on_their_surfaces(name: str) -> None:
    scene = build(SOLIDS[name])
    (body,) = brep_bodies(scene)
    interior, boundary = check_positions(body, scene.stats.max_residual)
    assert boundary > 0 and (interior > 0) == (name not in ("box", "hollow", "bspline"))
    # These solids' edges are exactly on their surfaces.
    assert scene.stats.max_residual <= ON * size_of(body)
    assert len(body.edges) and stray_lines(body) == 0
    regular, singular = check_normals(body)
    assert regular > 0
    assert (singular > 0) == (name in ("sphere", "hemisphere", "cone"))  # poles, apex
    probed, narrow = check_sides(scene, [body])
    assert (probed, narrow) == (len(body.face_ranges), 0)


def test_a_wrong_vertex_is_caught() -> None:
    """Moving a vertex off its surface, or turning its normal, fails."""
    scene = build(SOLIDS["torus"])
    (body,) = brep_bodies(scene)
    first, count = next(iter(body.face_ranges.values()))
    v = int(body.mesh.triangles[first + count // 2, 0])
    saved = body.mesh.positions[v].copy(), body.mesh.normals[v].copy()
    body.mesh.positions[v] += 1e-6 * size_of(body) * body.mesh.normals[v]
    with pytest.raises(AssertionError):
        check_positions(body, scene.stats.max_residual)
    body.mesh.positions[v] = saved[0]
    tilt = np.cross(saved[1], [0.0, 0.0, 1.0]) + np.cross(saved[1], [1.0, 0.0, 0.0])
    body.mesh.normals[v] = (saved[1] + 0.01 * tilt) / np.linalg.norm(
        saved[1] + 0.01 * tilt
    )
    with pytest.raises(AssertionError):
        check_normals(body)
    body.mesh.normals[v] = saved[1]
    check_positions(body, scene.stats.max_residual)
    check_normals(body)


def test_a_line_off_the_mesh_is_caught() -> None:
    """A chord over two of the mesh's sides is not one of them."""
    (body,) = brep_bodies(build(SOLIDS["cylinder"]))
    a, b = next(
        (a, b)
        for a, b in itertools.pairwise(body.edges)
        if np.array_equal(a[1], b[0]) and np.linalg.norm(np.cross(*np.ptp([a, b], 1)))
    )
    body.edges = np.array([[a[0], b[1]]])
    assert stray_lines(body) == 1


# --------------------------------------------------------------------------
# The corpus
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", CORPUS)
def test_corpus_vertices_are_on_their_surfaces(name: str) -> None:
    scene = scene_of(name)
    bodies = brep_bodies(scene)
    if not bodies:
        assert name.endswith("-tg.stp")
        return
    assert scene.stats.unprojected == 0
    interior = 0
    for body in bodies:
        # A body of planar faces only has no interior vertices (`refill`).
        inside, boundary = check_positions(body, scene.stats.max_residual)
        interior += inside
        assert boundary > 0
        assert stray_lines(body) == 0
        regular, _ = check_normals(body)
        assert regular > 0
    assert interior > 0


@pytest.mark.parametrize("name", CORPUS)
def test_corpus_vertex_normals_point_out_of_the_material(name: str) -> None:
    scene = scene_of(name)
    bodies = solid_bodies(scene)
    if not bodies:
        assert name.endswith("-tg.stp")
        return
    probed, narrow = check_sides(scene, bodies)
    # Only faces narrower than the classifier can resolve go unprobed.
    assert narrow <= 0.02 * (probed + narrow), (probed, narrow)
