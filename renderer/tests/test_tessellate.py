"""Tessellate synthetic B-rep solids and compare with closed-form geometry."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable

import numpy as np
import pytest
import step21

from step21_render import Scene, Tolerance, build_scene
from step21_render.scene import load_scene
from step21_render.tessellate import (
    FaceLoop,
    FaceMesh,
    LoopPiece,
    _snap,
    agreement,
    newell_normal,
    planar_fallback,
    untangle,
)

from render_support import (
    Brep,
    add_box,
    add_bspline_box,
    add_cone,
    add_cylinder,
    add_hemisphere,
    add_sphere,
    add_torus,
    real,
)
from support import DATA_DIR

TOL = Tolerance(sag=1e-4, angle=math.radians(4))


def scene_of(b: Brep, items: list[int], **kwargs: object) -> Scene:
    b.rep(items)
    return build_scene(step21.loads(b.text()), tolerance=TOL, **kwargs)  # type: ignore[arg-type]


def solid_volume(scene: Scene) -> float:
    (body,) = scene.bodies
    return body.mesh.volume()


def assert_closed(scene: Scene) -> None:
    """Volume must not depend on the origin (watertight + consistently oriented)."""
    for body in scene.bodies:
        v0 = body.mesh.volume()
        v1 = body.mesh.volume(origin=np.array([123.0, -45.0, 67.0]))
        assert v0 > 0
        assert abs(v0 - v1) <= 1e-9 * max(abs(v0), 1.0)


def test_box_exact() -> None:
    b = Brep()
    scene = scene_of(b, [add_box(b, (0, 0, 0), (2, 3, 4))])
    (body,) = scene.bodies
    assert body.kind == "solid" and body.closed and body.name == "box"
    assert body.mesh.volume() == pytest.approx(24.0)
    assert body.mesh.area() == pytest.approx(2 * (6 + 8 + 12))
    assert_closed(scene)
    lo, hi = scene.bounds()
    assert np.allclose(lo, 0) and np.allclose(hi, [2, 3, 4])
    assert scene.stats.faces == 6 and scene.stats.fallback_faces == 0
    assert len(body.edges) == 12  # line edges are one segment each
    # Normals point outwards: compare with the direction from the centre.
    centre = np.array([1.0, 1.5, 2.0])
    out = body.mesh.positions[body.mesh.triangles].mean(axis=1) - centre
    tri_n = body.mesh.normals[body.mesh.triangles[:, 0]]
    assert (np.einsum("ij,ij->i", out, tri_n) > 0).all()


@pytest.mark.parametrize(
    ("build", "volume", "area"),
    [
        (
            lambda b: add_cylinder(b, 2.0, 5.0),
            math.pi * 4 * 5,
            2 * math.pi * 2 * 5 + 2 * math.pi * 4,
        ),
        (lambda b: add_sphere(b, 3.0), 4 / 3 * math.pi * 27, 4 * math.pi * 9),
        (
            lambda b: add_hemisphere(b, 3.0),
            2 / 3 * math.pi * 27,
            2 * math.pi * 9 + math.pi * 9,
        ),
        (
            lambda b: add_cone(b, 2.0, 3.0),
            math.pi * 4 * 3 / 3,
            math.pi * 2 * math.hypot(2, 3) + math.pi * 4,
        ),
        (
            lambda b: add_torus(b, 5.0, 1.5),
            2 * math.pi**2 * 5 * 1.5**2,
            4 * math.pi**2 * 5 * 1.5,
        ),
        (add_bspline_box, 1.0, 6.0),
    ],
    ids=["cylinder", "sphere", "hemisphere", "cone", "torus", "bspline-box"],
)
def test_primitive_volume_and_area(
    build: Callable[[Brep], int], volume: float, area: float
) -> None:
    b = Brep()
    scene = scene_of(b, [build(b)])
    assert scene.stats.fallback_faces == 0 and scene.stats.failed_faces == 0
    assert_closed(scene)
    (body,) = scene.bodies
    assert body.mesh.volume() == pytest.approx(volume, rel=2e-3)
    assert body.mesh.area() == pytest.approx(area, rel=2e-3)
    assert scene.stats.max_residual < 1e-9


def test_cone_semi_angle_in_degrees() -> None:
    """CONICAL_SURFACE's semi-angle is in the context's plane-angle unit."""
    b = Brep(degrees=True)
    scene = scene_of(b, [add_cone(b, 2.0, 3.0)])
    assert solid_volume(scene) == pytest.approx(4 * math.pi, rel=2e-3)
    assert scene.stats.max_residual < 1e-9


def test_quality_presets_order_triangle_counts() -> None:
    counts = []
    for quality in ("draft", "normal", "fine"):
        b = Brep()
        b.rep([add_cylinder(b, 2.0, 5.0)])
        scene = build_scene(step21.loads(b.text()), quality=quality)
        counts.append(scene.mesh().triangle_count)
    assert counts[0] < counts[1] < counts[2]
    with pytest.raises(ValueError, match="unknown quality"):
        Tolerance.for_size(1.0, "ultra")


def test_reversed_bound_selects_the_same_hemisphere() -> None:
    """A loop used backwards under a FACE_BOUND .F. is the same bound.

    On a sphere bounded by one circle the loop direction decides which half
    is the face, so a mishandled flag would produce the lower half.
    """
    b = Brep()
    v = b.vertex((3, 0, 0))
    equator = b.edge(v, v, b.circle((0, 0, 0), 3.0))
    surface = b.add(f"SPHERICAL_SURFACE('',#{b.axis((0, 0, 0))},3.)")
    cap_loop = b.loop([(equator, False)])
    cap_bound = b.add(f"FACE_BOUND('',#{cap_loop},.F.)")
    cap = b.add(f"ADVANCED_FACE('',(#{cap_bound}),#{surface},.T.)")
    disc = b.face(b.plane((0, 0, 0), (0, 0, 1)), [b.loop([(equator, False)])], False)
    scene = scene_of(b, [b.solid([cap, disc])])
    assert solid_volume(scene) == pytest.approx(18 * math.pi, rel=2e-3)


def test_missing_outer_bound_flag_and_oriented_face() -> None:
    """Faces with only FACE_BOUNDs, and ORIENTED_FACE .F. over a flipped face."""
    b = Brep()
    solid = add_box(b)
    for i, rec in enumerate(b.records):
        if "FACE_OUTER_BOUND" in rec:
            n, _, rest = rec.partition("=")
            b.records[i] = n + "=FACE_BOUND" + rest.removeprefix("FACE_OUTER_BOUND")
    # Flip the first face's same_sense and wrap it in an ORIENTED_FACE .F.
    shell_i = next(i for i, r in enumerate(b.records) if "CLOSED_SHELL" in r)
    first_face = b.records[shell_i].split("',(#")[1].split(",")[0]
    face_i = next(i for i, r in enumerate(b.records) if r.startswith(f"#{first_face}="))
    b.records[face_i] = b.records[face_i].replace(",.T.);", ",.F.);")
    oriented = b.add(f"ORIENTED_FACE('',*,#{first_face},.F.)")
    b.records[shell_i] = b.records[shell_i].replace(
        f"(#{first_face},", f"(#{oriented},"
    )
    scene = scene_of(b, [solid])
    assert solid_volume(scene) == pytest.approx(1.0)
    assert_closed(scene)


def test_brep_with_voids_and_oriented_shell() -> None:
    b = Brep()
    outer = add_box(b, (0, 0, 0), (4, 4, 4))
    inner = add_box(b, (1, 1, 1), (2, 2, 2))
    # solid() adds the CLOSED_SHELL immediately before the solid.
    void = b.add(f"ORIENTED_CLOSED_SHELL('',*,#{inner - 1},.F.)")
    solid = b.add(f"BREP_WITH_VOIDS('',#{outer - 1},(#{void}))")
    scene = scene_of(b, [solid])
    assert solid_volume(scene) == pytest.approx(64.0 - 1.0)
    assert_closed(scene)


def test_faceted_brep_poly_loops() -> None:
    """FACETED_BREP with plain FACEs bounded by POLY_LOOPs (a tetrahedron)."""
    b = Brep()
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    pts = [b.point(c) for c in corners]
    faces = []
    for tri in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
        loop = b.add("POLY_LOOP('',(" + ",".join(f"#{pts[i]}" for i in tri) + "))")
        bound = b.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        faces.append(b.add(f"FACE('',(#{bound}))"))
    shell = b.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
    solid = b.add(f"FACETED_BREP('tet',#{shell})")
    scene = scene_of(b, [solid])
    assert solid_volume(scene) == pytest.approx(1 / 6)
    assert scene.stats.fallback_faces == 0
    assert_closed(scene)


def test_unsupported_surface_and_curve_fall_back() -> None:
    """Unknown geometry degrades to planar faces / straight edges, and is counted."""
    b = Brep()
    solid = add_box(b)
    for i, rec in enumerate(b.records):
        if "PLANE(" in rec:  # first plane -> an unsupported surface type
            n = rec.split("=")[0]
            b.records[i] = (
                f"{n}=OFFSET_SURFACE('',#{b.plane((0, 0, 0), (0, 0, 1))},0.,.F.);"
            )
            break
    for i, rec in enumerate(b.records):
        if "=LINE(" in rec:  # first line -> an unsupported curve type
            n, _, rest = rec.partition("=")
            b.records[i] = n + "=OFFSET_CURVE_3D" + rest.removeprefix("LINE")
            break
    scene = scene_of(b, [solid])
    assert solid_volume(scene) == pytest.approx(1.0)
    assert scene.stats.fallback_faces == 1
    assert scene.stats.unsupported["OFFSET_SURFACE"] == 1
    assert scene.stats.unsupported["OFFSET_CURVE_3D"] >= 1


def test_open_shell_and_surface_models() -> None:
    b = Brep()
    add_box(b)
    faces = [r.split("=")[0] for r in b.records if "ADVANCED_FACE" in r][:2]
    shell = b.add("OPEN_SHELL('',(" + ",".join(faces) + "))")
    sbsm = b.add(f"SHELL_BASED_SURFACE_MODEL('s',(#{shell}))")
    cfs = b.add("CONNECTED_FACE_SET('',(" + faces[0] + "))")
    fbsm = b.add(f"FACE_BASED_SURFACE_MODEL('f',(#{cfs}))")
    scene = scene_of(b, [sbsm, fbsm])
    kinds = sorted(body.kind for body in scene.bodies)
    assert kinds == ["shell", "shell"]
    assert sorted(body.mesh.area() for body in scene.bodies) == pytest.approx(
        [1.0, 2.0]
    )


def test_tessellated_solid_strips_fans_and_triangles() -> None:
    """A unit cube as AP242 tessellated geometry (pnindex, strips, fans, triangles)."""
    b = Brep()
    corners = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    coords = b.add(
        "COORDINATES_LIST('',8,("
        + ",".join(f"({','.join(real(c) for c in p)})" for p in corners)
        + "))"
    )
    faces = [
        # bottom (z=0) via a strip over pnindex (1-based into coords)
        b.add(
            f"COMPLEX_TRIANGULATED_FACE('',#{coords},4,(),$,(1,3,2,4),((1,2,3,4)),())"
        ),
        # top via a fan, no pnindex
        b.add(
            f"COMPLEX_TRIANGULATED_FACE('',#{coords},8,((0.,0.,1.)),$,(),(),((5,6,8,7)))"
        ),
        # four sides as plain triangles
        b.add(
            f"TRIANGULATED_FACE('',#{coords},8,(),$,(),"
            "((1,2,6),(1,6,5),(2,4,8),(2,8,6),(4,3,7),(4,7,8),(3,1,5),(3,5,7)))"
        ),
    ]
    solid = b.add(
        "TESSELLATED_SOLID('cube',(" + ",".join(f"#{f}" for f in faces) + "),$)"
    )
    surface_set = b.add(f"TRIANGULATED_SURFACE_SET('',#{coords},8,(),(),((1,2,6)))")
    scene = scene_of(b, [solid, surface_set])
    cube = next(body for body in scene.bodies if body.name == "cube")
    assert cube.kind == "tessellated" and cube.closed
    assert cube.mesh.volume() == pytest.approx(1.0)
    assert cube.mesh.area() == pytest.approx(6.0)
    assert len(cube.edges) == 0
    assert len(scene.bodies) == 2


def test_planar_fallback_degenerate_inputs() -> None:
    assert planar_fallback([]).fallback
    line = FaceLoop(
        [LoopPiece(1, np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0.0]]))]
    )
    mesh = planar_fallback([line])
    assert mesh.fallback and len(mesh.triangles) == 0
    assert not newell_normal(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])).any()


# --------------------------------------------------------------------------
# Repairing folded triangles
# --------------------------------------------------------------------------
def folded_pair(extra: list[list[int]], nodes: list[Hashable]) -> FaceMesh:
    """Two triangles on side 0-1, the first folded over the second, and others.

    Flipping 0-1 to 2-3 would unfold them.
    """
    positions = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, -0.3, 0], [0.5, -1, 0], [9, 0, 0], [0.5, -0.3, 0]]
    )
    normals = np.tile([0.0, 0.0, 1.0], (6, 1))
    triangles = np.array([[0, 1, 2], [1, 0, 3], *extra])
    return FaceMesh(positions, normals, triangles, nodes=nodes)


def sides_used(mesh: FaceMesh, same: dict[int, int]) -> Counter[frozenset[int]]:
    return Counter(
        frozenset(same.get(v, v) for v in (t[i], t[i - 1]))
        for t in mesh.triangles.tolist()
        for i in range(3)
    )


def test_a_flip_unfolds_a_triangle() -> None:
    mesh = folded_pair([], [None] * 6)
    assert agreement(mesh.positions, mesh.normals, mesh.triangles).min() < 0
    untangle(mesh)
    assert agreement(mesh.positions, mesh.normals, mesh.triangles).min() > 0.9
    assert frozenset((2, 3)) in sides_used(mesh, {})


@pytest.mark.parametrize(
    ("extra", "nodes"),
    [
        # Side 2-3 has its two triangles already...
        ([[2, 3, 4], [3, 2, 4]], [None] * 6),
        # ...or 5-3 has, 5 being the same point of the solid (across a seam).
        (
            [[5, 3, 4], [3, 5, 4]],
            [None, None, ("seam u", 1.0), None, None, ("seam u", 1.0)],
        ),
    ],
)
def test_a_flip_never_makes_a_side_twice(
    extra: list[list[int]], nodes: list[Hashable]
) -> None:
    mesh = folded_pair(extra, nodes)
    untangle(mesh)
    assert max(sides_used(mesh, {5: 2}).values()) == 2


def test_a_flip_never_joins_two_points_of_one_edge() -> None:
    """The face across the edge may have that side too."""
    mesh = folded_pair([], [None, None, (7, 1.0), (7, 3.0), None, None])
    mesh.border = [(2, 4, (7, 1.0, 2.0)), (4, 3, (7, 2.0, 3.0))]
    before = mesh.triangles.copy()
    untangle(mesh)
    assert np.array_equal(mesh.triangles, before)


def test_boundary_vertices_beside_a_grid_line_are_put_on_it() -> None:
    lines = np.array([1.0, 2.0, 3.0])
    values = np.array([0.0, 1.0 + 1e-13, 2.0 - 1e-13, 2.5, 3.0, 4.0])
    snapped = _snap(values, lines)
    assert snapped.tolist() == [0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
    assert _snap(values, np.empty(0)) is values
    assert _snap(values, np.array([2.5 + 1e-12])).tolist()[3] == 2.5 + 1e-12


def test_a_large_file_is_watertight() -> None:
    """3,601 faces: the repair once made 71 sides of four triangles."""
    path = DATA_DIR.parent / "realworld" / "DWG0302716_Rev0.STEP"
    if not path.exists():
        pytest.skip("not in this checkout")
    (body,) = load_scene(path).bodies
    check = body.solid_check
    assert check is not None and check.watertight
    assert check.volume == pytest.approx(3.38147, rel=1e-4)
