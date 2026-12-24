"""The drawn mesh's surface vectors agree with the material the B-rep bounds.

The judge is `material.MaterialClassifier`, which works on the exact B-rep and
never on the mesh. A surface vector is right when a short step along it
leaves the material and a step against it enters it:

- vertex normals (`TriangleMesh.normals`, used for shading), probed at
  vertices: those are on the exact surface;
- triangle winding (`TriangleMesh.triangles`, counter-clockwise seen from
  outside), probed at triangle centres on planar faces, where a centre is on
  the exact surface too; on curved faces the winding is checked against the
  vertex normals of the same triangle instead.

Probes keep clear of the B-rep edges: next to a concave edge, a step along
one face's normal can land on the neighbouring face. Where the material is
thinner than the step (near an apex), both steps leave it, so the step is
halved until the answer is definite; a wrong vector gives inside/outside at
every step. Points the tessellator duplicates within a face (poles, apexes)
have no normal and are not probed. Triangles without a
direction (zero area: the tessellator keeps the collinear vertices that
conforming edges need) are not judged.
"""

from __future__ import annotations

import dataclasses
from collections import Counter

import numpy as np
import pytest
from numpy.typing import NDArray

from step21_render import brep, tessellate
from step21_render.brep import BrepTessellator
from step21_render.material import SOLID_ROOTS, MaterialClassifier
from step21_render.scene import Body, Scene, load_scene
from step21_render.surfaces import surface_from_entity
from test_corpus import CORPUS, scene_of
from test_material import PRIMITIVES, _hollow_box, build

from support import DATA_DIR

type Floats = NDArray[np.float64]

#: Steps along a vector: at most this fraction of the solid's size.
STEP = 1e-4


def solids(scene: Scene) -> list[Body]:
    return [
        b
        for b in scene.bodies
        if b.item is not None and any(b.item.has_type(k) for k in SOLID_ROOTS)
    ]


def edge_distance(points: Floats, edges: Floats) -> Floats:
    """Distance from each point to the nearest B-rep edge segment (k, 2, 3)."""
    a, b = edges[:, 0], edges[:, 1]
    ab = b - a
    length2 = (ab * ab).sum(axis=1)
    best = np.full(len(points), np.inf)
    for k in range(0, len(points), 256):
        p = points[k : k + 256, None]
        t = ((p - a) * ab).sum(axis=2) / np.where(length2 > 0, length2, 1.0)
        nearest = a + np.clip(t, 0.0, 1.0)[..., None] * ab
        best[k : k + 256] = np.linalg.norm(nearest - p, axis=2).min(axis=1)
    return best


def triangle_normals(body: Body) -> tuple[Floats, NDArray[np.bool_]]:
    """Unit winding normals of the triangles, and which have a direction."""
    m = body.mesh
    tri = m.positions[m.triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    longest = np.max(
        [np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)],
        axis=0,
    )
    size = float(np.linalg.norm(np.ptp(m.positions, axis=0)))
    # A needle narrower than the classifier's tolerance (1e-7 of the size)
    # has no side it could tell apart: its winding is rounding.
    height = twice_area / np.where(longest > 0, longest, 1.0)
    directed = (
        (longest > 1e-9 * size)
        & (twice_area > 1e-6 * longest * longest)
        & (height > 1e-7 * size)
    )
    unit = cross / np.where(twice_area > 0, twice_area, 1.0)[:, None]
    return unit, directed


def folded(body: Body) -> NDArray[np.bool_]:
    """Directed triangles wound against their own vertex normals."""
    unit, directed = triangle_normals(body)
    shading = body.mesh.normals[body.mesh.triangles].sum(axis=1)
    length = np.linalg.norm(shading, axis=1)
    cos = (unit * shading).sum(axis=1) / np.where(length > 0, length, 1.0)
    return directed & (cos < -1e-6)  # edge-on (cos 0) is not into the solid


def boundary_vertices(triangles: NDArray[np.int64]) -> NDArray[np.int64]:
    """Vertices on a side that only one of `triangles` has (a face's bounds).

    By topology, not distance: a boundary vertex is on its face's surface,
    off the edges' drawn chords, so it can look far from every edge.
    """
    sides = np.sort(
        np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=-1), axis=-1
    ).reshape(-1, 2)
    unique, counts = np.unique(sides, axis=0, return_counts=True)
    return np.unique(unique[counts == 1])


def probes(
    body: Body, faces: list[int] | None = None, sample: int | None = None
) -> tuple[Floats, Floats, Floats, Counter[str]]:
    """Points on the exact surface, their mesh vectors and safe steps.

    Per face: its interior vertex farthest from the edges with its vertex
    normal, and on planar faces also its triangle centre farthest from the
    edges with the triangle's winding normal. With `sample`, up to that many
    of every such point of the body instead (chosen at random, reproducibly).

    Returns:
        `(points, vectors, steps, counts)`; counts has `vertex`, `winding`
        and `skipped` (faces with no point far enough from the edges).
    """
    m = body.mesh
    size = float(np.linalg.norm(np.ptp(m.positions, axis=0)))
    unit, directed = triangle_normals(body)
    points, vectors, steps = [], [], []
    counts: Counter[str] = Counter()
    chosen = sorted(body.face_ranges) if faces is None else faces
    for face in chosen:
        first, count = body.face_ranges[face]
        tris = np.arange(first, first + count)
        verts = np.unique(m.triangles[tris])
        flat = np.ptp(m.normals[verts], axis=0).max() < 1e-9
        lo, hi = m.positions[verts].min(axis=0), m.positions[verts].max(axis=0)
        _, where, repeats = np.unique(
            m.positions[verts], axis=0, return_inverse=True, return_counts=True
        )
        verts = verts[repeats[where.ravel()] == 1]  # not a pole or an apex
        verts = np.setdiff1d(verts, boundary_vertices(m.triangles[tris]))
        candidates = [("vertex", m.positions[verts], m.normals[verts])]
        tris = tris[directed[tris]]
        if flat and len(tris):
            centres = m.positions[m.triangles[tris]].mean(axis=1)
            candidates.append(("winding", centres, unit[tris]))
        # A vertex is no further from an edge than from its face's boundary,
        # so edges further than the face's diagonal from its box cannot count.
        reach = float(np.linalg.norm(hi - lo))
        near = body.edges[
            (body.edges.max(axis=1) >= lo - reach).all(axis=1)
            & (body.edges.min(axis=1) <= hi + reach).all(axis=1)
        ]
        found = False
        for kind, pts, vecs in candidates:
            gap = edge_distance(pts, near)
            step = np.minimum(STEP * size, gap / 4)
            usable = np.flatnonzero(step > 1e-5 * size)
            if sample is None:
                usable = usable[np.argsort(gap[usable])[-1:]]
            if len(usable):
                found = True
                counts[kind] += len(usable)
                points.append(pts[usable])
                vectors.append(vecs[usable])
                steps.append(step[usable])
        counts["skipped"] += not found
    if not points:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0), counts
    pts, vecs, sizes = (np.concatenate(x) for x in (points, vectors, steps))
    if sample is not None and len(pts) > sample:
        keep = np.random.default_rng(5).choice(len(pts), sample, replace=False)
        pts, vecs, sizes = pts[keep], vecs[keep], sizes[keep]
    return pts, vecs, sizes, counts


def wrong_vectors(
    classifier: MaterialClassifier, points: Floats, vectors: Floats, steps: Floats
) -> list[tuple[str, str]]:
    """`(ahead, behind)` states of the probes that are not outside/inside.

    A probe whose steps land on the same side (thin material) is tried again
    with half the step, down to 20 times the classifier's tolerance.
    """
    wrong: list[tuple[str, str]] = []
    floor = 20 * classifier.tolerance
    for p, v, step in zip(points, vectors, steps, strict=True):
        while True:
            ahead, behind = classifier.states(np.array([p + step * v, p - step * v]))
            if ahead == behind and step / 2 >= floor:
                step /= 2
                continue
            if (ahead, behind) != ("outside", "inside"):
                wrong.append((ahead, behind))
            break
    return wrong


# --------------------------------------------------------------------------
# Small solids
# --------------------------------------------------------------------------
SOLIDS = {
    **{name: make for name, (make, _) in PRIMITIVES.items()},
    "hollow": _hollow_box,
}


@pytest.mark.parametrize("name", SOLIDS)
def test_primitive_vectors_point_out_of_the_material(name: str) -> None:
    scene = build(SOLIDS[name])
    classifier = MaterialClassifier(scene)
    (body,) = solids(scene)
    points, vectors, steps, counts = probes(body, sample=150)
    assert not counts["skipped"]
    # Planar faces have no vertex off their edges: only their winding is probed.
    assert counts["winding" if name in ("box", "hollow", "bspline") else "vertex"] > 0
    assert wrong_vectors(classifier, points, vectors, steps) == []
    assert not folded(body).any()


def test_turned_vectors_follow_their_placement() -> None:
    """A placed copy's normals turn with it (a void's face inwards too)."""
    scene = build(_hollow_box)
    (body,) = solids(scene)
    turned = np.eye(4)
    turned[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    turned[:3, 3] = (30, 0, 0)
    mesh = body.mesh
    moved = dataclasses.replace(
        mesh,
        positions=mesh.positions @ turned[:3, :3].T + turned[:3, 3],
        normals=mesh.normals @ turned[:3, :3].T,
    )
    edges = body.edges @ turned[:3, :3].T + turned[:3, 3]
    scene.bodies.append(
        dataclasses.replace(body, mesh=moved, edges=edges, matrix=turned)
    )
    classifier = MaterialClassifier(scene)
    points, vectors, steps, _ = probes(scene.bodies[1], sample=60)
    assert len(points) and wrong_vectors(classifier, points, vectors, steps) == []
    # A mesh whose normals were not turned would be caught.
    assert wrong_vectors(classifier, points, vectors @ turned[:3, :3], steps)


# --------------------------------------------------------------------------
# The corpus
# --------------------------------------------------------------------------
#: Directed triangles wound against their vertex normals (and so, by the test
#: below, into the material), per corpus file: what is left of a tessellation
#: defect (1,935 of 932,078 triangles before `brep.BrepTessellator` refined
#: edges by the curvature of their surfaces and `tessellate._Untangler`
#: repaired folds inside faces; boundary vertices then moved onto the edge
#: curves, planar faces being filled again and curved ones flipped where that
#: folded them). Long, thin triangles on curved surfaces whose chords sag
#: about as much as they are wide fold over; the mesh stays consistently
#: oriented, so the watertight checks pass. Those left are where no flip or
#: split of an interior side leaves the face with fewer (boundary sides never
#: move, so that faces still meet exactly). Needles narrower than the
#: classifier's tolerance are not judged (`triangle_normals`). A change may
#: bring these down, never up; anything not listed has none.
FOLDED = {
    "nist_ctc_02_asme1_ap242-e2.stp": 28,
    "nist_ctc_02_asme1_rc.stp": 1,
    "nist_ctc_05_asme1_ap242-e1.stp": 2,
    "nist_ctc_05_asme1_rd.stp": 2,
    "nist_ftc_07_asme1_ap242-e2.stp": 1,
    "nist_stc_10_asme1_ap242-e2.stp": 6,
}


@pytest.mark.parametrize("name", CORPUS)
def test_corpus_triangles_face_their_vertex_normals(name: str) -> None:
    """Only the pinned triangles fold (vertex normals: `test_mesh_surface`)."""
    bodies = solids(scene_of(name))
    if not bodies:
        assert name.endswith("-tg.stp")
        return
    assert sum(int(folded(b).sum()) for b in bodies) == FOLDED.get(name, 0)


def test_the_folded_triangles_face_into_the_material(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FTC-11's two fillets (tori of tube radius 0.1 mm), judged at the surface.

    Without the fix (edges sampled by their curve alone, boundary vertices
    on their chords, no repair) their
    triangles fold into the material while their vertex normals are right;
    with it, none do.
    """
    name = "nist_ftc_11_asme1_ap242-e2.stp"
    monkeypatch.setattr(tessellate, "_AGREEMENT", -2.0)
    monkeypatch.setattr(BrepTessellator, "note_edges", lambda self, faces: None)
    # Boundary vertices left on the edges' chords, as they were.
    monkeypatch.setattr(brep, "conform", list)
    monkeypatch.setattr(BrepTessellator, "_onto_surface", lambda *_: None)
    scene = load_scene(DATA_DIR / name)
    monkeypatch.undo()
    (body,) = solids(scene)
    classifier = MaterialClassifier(scene)
    unit, _ = triangle_normals(body)
    bad = folded(body)
    model = scene.model
    assert model is not None
    for face in FILLETS:
        first, count = body.face_ranges[face]
        tris = np.arange(first, first + count)
        tris = tris[bad[tris]][::10]
        assert len(tris)
        instance = model[face]
        surface = surface_from_entity(instance.deref(instance.parameters[2]))
        centres = body.mesh.positions[body.mesh.triangles[tris]].mean(axis=1)
        uv = surface.invert(centres)
        on = surface.evaluate(uv[:, 0], uv[:, 1])  # the exact surface
        steps = np.full(len(tris), 1e-3)  # a hundredth of the tube's radius
        shading = body.mesh.normals[body.mesh.triangles[tris]].sum(axis=1)
        shading /= np.linalg.norm(shading, axis=1, keepdims=True)
        # The vertex normals point out; the triangles' winding points in.
        assert wrong_vectors(classifier, on, shading, steps) == []
        wrong = wrong_vectors(classifier, on, unit[tris], steps)
        assert wrong == [("inside", "outside")] * len(tris)
    (fixed,) = solids(scene_of(name))
    assert not folded(fixed).any()
    for face in FILLETS:
        assert fixed.face_ranges[face][1] > 0


#: FTC-11's fillet faces.
FILLETS = (1198, 1199)
