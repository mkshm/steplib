"""Stitching tessellated faces into watertight meshes, by identity alone."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

import manifold3d
import numpy as np
import pytest
import step21
from hypothesis import given
from hypothesis import strategies as st

from step21_render import Tolerance
from step21_render.brep import BrepTessellator
from step21_render.errors import RenderError
from step21_render.scene import _model_diagonal
from step21_render.solids import sew, to_manifold
from step21_render.stitch import SolidMesh, _divided, stitch
from step21_render.tessellate import fill

from render_support import (
    Brep,
    add_box,
    add_bspline_box,
    add_cone,
    add_cylinder,
    add_hemisphere,
    add_sphere,
    add_torus,
)
from support import DATA_DIR

CORPUS = sorted(p.name for p in DATA_DIR.glob("*.stp"))


def solids(model: step21.StepModel, tol: Tolerance) -> list[SolidMesh]:
    degrees = any(
        {"CONVERSION_BASED_UNIT", "PLANE_ANGLE_UNIT"} <= set(i.keywords) for i in model
    )
    out = []
    for keyword in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP"):
        for item in model.by_type(keyword):
            brep = BrepTessellator(tol, math.radians(1.0) if degrees else 1.0)
            out.append(stitch([f.mesh for f in brep.tessellate(item)[0]]))
    return out


def open_sides(mesh: SolidMesh) -> int:
    """How many sides are not used equally often in both directions."""
    ends = np.stack([mesh.triangles, np.roll(mesh.triangles, -1, axis=1)], axis=-1)
    there = Counter(map(tuple, ends.reshape(-1, 2).tolist()))
    return sum(n != there[j, i] for (i, j), n in there.items())


def assert_watertight(mesh: SolidMesh) -> float:
    """Check the mesh as it is, with nothing welded; return its volume."""
    assert open_sides(mesh) == 0
    triangles = np.ascontiguousarray(mesh.triangles.astype(np.uint64))
    solid = manifold3d.Manifold(manifold3d.Mesh64(mesh.positions, triangles))
    assert solid.status() == manifold3d.Error.NoError
    return float(solid.volume())


@pytest.mark.parametrize("name", CORPUS)
def test_every_corpus_solid_is_watertight(name: str) -> None:
    model = step21.load(DATA_DIR / name)
    meshes = solids(model, Tolerance.for_size(_model_diagonal(model)))
    assert meshes or "-tg" in name
    for mesh in meshes:
        assert assert_watertight(mesh) > 0


@pytest.mark.parametrize("angle", [4.0, 15.0, 40.0])
@pytest.mark.parametrize(
    ("add", "volume"),
    [
        (lambda b: add_box(b), 1.0),
        (lambda b: add_cylinder(b, 1.0, 3.0), 3 * math.pi),
        (lambda b: add_sphere(b, 2.0), 32 * math.pi / 3),
        (lambda b: add_hemisphere(b, 1.0), 2 * math.pi / 3),
        (lambda b: add_cone(b, 1.0, 3.0), math.pi),
        (lambda b: add_torus(b, 3.0, 1.0), 6 * math.pi**2),
        (lambda b: add_bspline_box(b), None),
        (lambda b: whole(b, "SPHERICAL_SURFACE('',#{},1.)"), 4 * math.pi / 3),
        (lambda b: whole(b, "TOROIDAL_SURFACE('',#{},3.,1.)"), 6 * math.pi**2),
    ],
)
def test_synthetic_solids_are_watertight(
    add: Callable[[Brep], int], volume: float | None, angle: float
) -> None:
    b = Brep()
    b.rep([add(b)])
    (mesh,) = solids(step21.loads(b.text()), Tolerance(0.2, math.radians(angle)))
    found = assert_watertight(mesh)
    assert found > 0
    if volume is not None and angle < 5:
        assert found == pytest.approx(volume, rel=1e-2)


def whole(b: Brep, surface: str) -> int:
    """A solid bounded by one closed surface."""
    s = b.add(surface.format(b.axis((0, 0, 0))))
    return b.solid([b.face(s, [b.vertex_loop(b.vertex((1, 0, 0)))])])


def test_a_faceted_solid_is_watertight() -> None:
    b = Brep()
    points = [b.point(p) for p in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))]
    faces = []
    for corners in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)):
        ids = ",".join(f"#{points[k]}" for k in corners)
        loop = b.add(f"POLY_LOOP('',({ids}))")
        faces.append(f"#{b.add(f"FACE('',(#{b.add(f"FACE_BOUND('',#{loop},.T.)")}))")}")
    shell = b.add(f"CLOSED_SHELL('',({','.join(faces)}))")
    b.rep([b.add(f"FACETED_BREP('',#{shell})")])
    (mesh,) = solids(step21.loads(b.text()), Tolerance(0.1, 0.1))
    assert len(mesh.positions) == 4
    assert assert_watertight(mesh) == pytest.approx(1 / 6)


def test_a_missing_face_leaves_the_mesh_open() -> None:
    b = Brep()
    item = add_box(b)
    b.rep([item])
    model = step21.loads(b.text())
    faces, _ = BrepTessellator(Tolerance(0.1, 0.1)).tessellate(model[item])
    assert open_sides(stitch([f.mesh for f in faces[1:]])) == 4 * 2 - 4
    assert len(stitch([]).triangles) == 0


def test_unrelated_faces_are_sewn_by_position() -> None:
    """Faces that do not share their edges in the file can still be operands."""
    b = Brep()
    item = add_cylinder(b, 1.0, 3.0)
    b.rep([item])
    model = step21.loads(b.text())
    faces, _ = BrepTessellator(Tolerance(0.2, 0.1)).tessellate(model[item])
    meshes = [f.mesh for f in faces]
    starts = np.cumsum([0] + [len(m.positions) for m in meshes])
    soup = SolidMesh(
        np.concatenate([m.positions for m in meshes]),
        np.concatenate([m.triangles + n for m, n in zip(meshes, starts, strict=False)]),
    )
    assert open_sides(soup)
    assert to_manifold(soup).volume() == pytest.approx(3 * math.pi, rel=1e-2)
    _, gap = sew(soup)
    assert 0 < gap <= 1e-5
    assert sew(soup, 3e-5)[1] == gap  # the ladder stops where it is sewn
    with pytest.raises(RenderError, match="not watertight"):
        to_manifold(soup, 0.0)  # the watertight tolerance is off


@given(st.integers(0, 4), st.integers(0, 4), st.integers(0, 4))
def test_a_divided_triangle_keeps_its_outline(k: int, m: int, n: int) -> None:
    ids = iter(range(3, 99))
    pq, qr, rp = ([next(ids) for _ in range(c)] for c in (k, m, n))
    out = _divided(0, 1, 2, pq, qr, rp)
    assert len(out) == 1 + k + m + n
    sides = Counter((t[i], t[(i + 1) % 3]) for t in out for i in range(3))
    outline = {(i, j) for i, j in sides if (j, i) not in sides}
    ring = [0, *pq, 1, *qr, 2, *rp]
    assert outline == set(zip(ring, ring[1:] + ring[:1], strict=True))


@given(st.integers(0, 6), st.integers(0, 6))
def test_filling_uses_collinear_vertices(k: int, m: int) -> None:
    """Every side of the outline is a triangle's side, straight runs included."""
    bottom = [(x, 0.0) for x in np.linspace(0, 1, k + 2)]
    top = [(x, 1.0) for x in np.linspace(1, 0, m + 2)]
    ring = np.array(bottom + top)
    tri = fill([ring]).tolist()
    sides = {(t[i], t[(i + 1) % 3]) for t in tri for i in range(3)}
    assert all((i, (i + 1) % len(ring)) in sides for i in range(len(ring)))
