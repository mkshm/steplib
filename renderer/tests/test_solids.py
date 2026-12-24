"""Swept solids, CSG primitives and booleans, against closed-form volumes."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import step21
from hypothesis import given, settings
from hypothesis import strategies as st

from step21_render import Body, RenderError, Scene, Tolerance, build_scene, load_scene
from step21_render.__main__ import main
from step21_render.brep import BrepTessellator
from step21_render.short_names import (
    DEFAULT_FILE,
    expand_short_names,
    read_short_names,
)
from step21_render.solids import (
    PRIMITIVES,
    SolidReader,
    shade,
    swept_disk,
    to_manifold,
)
from step21_render.stitch import SolidMesh

from render_support import Brep, Vec, add_box, add_cylinder, real
from support import DATA_DIR

TOL = Tolerance(sag=1e-5, angle=math.radians(2))
PI = math.pi


def scene_of(b: Brep, *items: int, tol: Tolerance | None = TOL) -> Scene:
    b.rep(items, "CSG_SHAPE_REPRESENTATION")
    return build_scene(step21.loads(b.text()), tolerance=tol)


def body_of(b: Brep, item: int) -> Body:
    """The one body of a document, checked to be closed and outside out."""
    scene = scene_of(b, item)
    assert not scene.stats.unsupported
    (body,) = scene.bodies
    assert body.kind == "solid" and body.closed
    v = body.mesh.volume()
    assert v > 0
    assert body.mesh.volume(np.array([50.0, -30, 20])) == pytest.approx(v, rel=1e-6)
    lengths = np.linalg.norm(body.mesh.normals, axis=1)
    assert np.allclose(lengths[lengths > 0.5], 1.0)
    return body


def box_of(body: Body) -> tuple[list[float], list[float]]:
    bounds = body.mesh.bounds()
    assert bounds is not None
    return np.round(bounds[0], 3).tolist(), np.round(bounds[1], 3).tolist()


def axis1(b: Brep, p: Vec = (0, 0, 0), z: Vec = (0, 0, 1)) -> int:
    return b.add(f"AXIS1_PLACEMENT('',#{b.point(p)},#{b.direction(z)})")


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def _points(b: Brep, *pts: Vec) -> str:
    return ",".join(f"#{b.point(p)}" for p in pts)


type Build = Callable[[Brep], str]
_CASES: dict[str, tuple[Build, float, tuple[list[float], list[float]]]] = {
    "block": (
        lambda b: f"BLOCK('',#{b.axis((1, 1, 1))},2.,3.,4.)",
        24,
        ([1, 1, 1], [3, 4, 5]),
    ),
    "wedge": (
        lambda b: f"RIGHT_ANGULAR_WEDGE('',#{b.axis((0, 0, 0))},4.,2.,5.,1.)",
        25,
        ([0, 0, 0], [4, 2, 5]),
    ),
    "wedge to an edge": (
        lambda b: f"RIGHT_ANGULAR_WEDGE('',#{b.axis((0, 0, 0))},4.,2.,5.,0.)",
        20,
        ([0, 0, 0], [4, 2, 5]),
    ),
    "pyramid": (
        lambda b: f"RECTANGULAR_PYRAMID('',#{b.axis((0, 0, 0))},2.,3.,4.)",
        8,
        ([0, 0, 0], [2, 3, 4]),
    ),
    "cylinder": (
        lambda b: f"RIGHT_CIRCULAR_CYLINDER('',#{axis1(b, (0, 0, 1))},4.,2.)",
        16 * PI,
        ([-2, -2, 1], [2, 2, 5]),
    ),
    # The placement is at the apex; the axis points out of the cone.
    "cone": (
        lambda b: f"RIGHT_CIRCULAR_CONE('',#{axis1(b)},3.,0.,{real(math.atan(2 / 3))})",
        4 * PI,
        ([-2, -2, -3], [2, 2, 0]),
    ),
    "frustum": (
        lambda b: f"RIGHT_CIRCULAR_CONE('',#{axis1(b)},3.,1.,{real(math.atan(1 / 3))})",
        PI * 3 * (1 + 2 + 4) / 3,
        ([-2, -2, -3], [2, 2, 0]),
    ),
    "eccentric cone": (
        lambda b: f"ECCENTRIC_CONE('',#{b.axis((0, 0, 0))},2.,1.,3.,1.,0.5,0.5)",
        PI * 2 * 3 * (1 + 0.5 + 0.25) / 3,
        ([-2, -1, 0], [2, 1, 3]),
    ),
    "oblique cone": (
        lambda b: f"ECCENTRIC_CONE('',#{b.axis((0, 0, 0))},2.,1.,3.,5.,0.,0.)",
        2 * PI,
        ([-2, -1, 0], [5, 1, 3]),
    ),
    "sphere": (
        lambda b: f"SPHERE('',2.,#{b.point((1, 0, 0))})",
        32 * PI / 3,
        ([-1, -2, -2], [3, 2, 2]),
    ),
    "ellipsoid": (
        lambda b: f"ELLIPSOID('',#{b.axis((0, 0, 0))},1.,2.,3.)",
        8 * PI,
        ([-1, -2, -3], [1, 2, 3]),
    ),
    "torus": (
        lambda b: f"TORUS('',#{axis1(b)},3.,1.)",
        6 * PI**2,
        ([-4, -4, -1], [4, 4, 1]),
    ),
    "tetrahedron": (
        lambda b: (
            "TETRAHEDRON('',("
            + _points(b, (0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3))
            + "))"
        ),
        1,
        ([0, 0, 0], [1, 2, 3]),
    ),
    "hexahedron": (
        lambda b: (
            "CONVEX_HEXAHEDRON('',("
            + _points(
                b,
                *((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)),
                *((0, 0, 3), (2, 0, 3), (2, 2, 3), (0, 2, 3)),
            )
            + "))"
        ),
        12,
        ([0, 0, 0], [2, 2, 3]),
    ),
}


@pytest.mark.parametrize("name", _CASES)
def test_primitives(name: str) -> None:
    build, volume, bounds = _CASES[name]
    b = Brep()
    root = b.add(f"CSG_SOLID('',#{b.add(build(b))})")
    body = body_of(b, root)
    assert body.mesh.volume() == pytest.approx(volume, rel=2e-3)
    low, high = box_of(body)
    assert low == pytest.approx(bounds[0], abs=0.01)
    assert high == pytest.approx(bounds[1], abs=0.01)


def test_every_primitive_is_tested() -> None:
    b = Brep()
    used = {build(b).split("(")[0] for build, _, _ in _CASES.values()}
    assert used == set(PRIMITIVES)


def test_a_placed_primitive_turns_with_its_axes() -> None:
    b = Brep()
    body = body_of(
        b, b.add(f"BLOCK('',#{b.axis((0, 0, 0), (1, 0, 0), (0, 1, 0))},2.,3.,4.)")
    )
    assert box_of(body) == ([0, 0, 0], [4, 2, 3])


def test_cone_angles_are_in_the_files_unit() -> None:
    b = Brep(degrees=True)
    body = body_of(b, b.add(f"RIGHT_CIRCULAR_CONE('',#{axis1(b)},3.,0.,45.)"))
    assert body.mesh.volume() == pytest.approx(9 * PI, rel=2e-3)


def test_the_tolerance_follows_the_size() -> None:
    def triangles(radius: float) -> int:
        b = Brep()
        item = b.add(f"SPHERE('',{real(radius)},#{b.point((0, 0, 0))})")
        return scene_of(b, item, tol=None).mesh().triangle_count

    assert triangles(1.0) == triangles(1000.0) == triangles(0.001)


# --------------------------------------------------------------------------
# Shading
# --------------------------------------------------------------------------
def test_sharp_edges_and_smooth_normals() -> None:
    b = Brep()
    box = body_of(b, b.add(f"BLOCK('',#{b.axis((0, 0, 0))},1.,1.,1.)"))
    ends = np.sort(np.linalg.norm(box.edges[:, 0] - box.edges[:, 1], axis=1))
    assert len(ends) == 12 and np.allclose(ends, 1.0)  # no face diagonals
    b = Brep()
    can = body_of(b, b.add(f"RIGHT_CIRCULAR_CYLINDER('',#{axis1(b)},2.,1.)"))
    assert np.allclose(np.hypot(*can.edges.reshape(-1, 3)[:, :2].T), 1.0)
    assert set(np.round(can.edges[..., 2].ravel(), 6)) == {0.0, 2.0}
    side = np.abs(can.mesh.normals[:, 2]) < 0.5
    p, n = can.mesh.positions[side], can.mesh.normals[side]
    assert np.allclose(n[:, :2], p[:, :2], atol=2e-2)  # radial
    b = Brep()
    ball = body_of(b, b.add(f"SPHERE('',1.,#{b.point((0, 0, 0))})"))
    assert len(ball.edges) == 0
    assert np.allclose(ball.mesh.normals, ball.mesh.positions, atol=3e-2)
    assert (
        len(shade(SolidMesh(np.empty((0, 3)), np.empty((0, 3), int)), 0.5).edges) == 0
    )


# --------------------------------------------------------------------------
# Extrusion and revolution
# --------------------------------------------------------------------------
def polygon_face(
    b: Brep,
    *loops: list[Vec],
    origin: Vec = (0, 0, 0),
    z: Vec = (0, 0, 1),
    x: Vec = (1, 0, 0),
) -> int:
    """A FACE_SURFACE in a plane, bounded by polygons."""
    bounds = []
    for k, pts in enumerate(loops):
        loop = b.add(f"POLY_LOOP('',({_points(b, *pts)}))")
        kind = "FACE_BOUND" if k else "FACE_OUTER_BOUND"
        bounds.append(f"#{b.add(f"{kind}('',#{loop},.T.)")}")
    plane = b.plane(origin, z, x)
    return b.add(f"FACE_SURFACE('',({','.join(bounds)}),#{plane},.T.)")


SQUARE: list[Vec] = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
HOLE: list[Vec] = [(1, 1, 0), (1, 2, 0), (2, 2, 0), (2, 1, 0)]


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_extruded_faces_keep_their_holes(down: bool, reverse: bool) -> None:
    b = Brep()
    loops = [SQUARE, HOLE]
    face = polygon_face(b, *([lp[::-1] for lp in loops] if reverse else loops))
    way = b.direction((0, 0, -1 if down else 1))
    body = body_of(b, b.add(f"EXTRUDED_FACE_SOLID('',#{face},#{way},2.)"))
    assert body.mesh.volume() == pytest.approx(30)
    assert box_of(body) == ([0, 0, -2 if down else 0], [4, 4, 0 if down else 2])
    assert len(body.edges) == 24


def test_an_oblique_extrusion_goes_its_depth_along_the_direction() -> None:
    b = Brep()
    way = b.direction((3, 0, 4))
    item = b.add(f"EXTRUDED_FACE_SOLID('',#{polygon_face(b, SQUARE)},#{way},5.)")
    body = body_of(b, item)
    assert box_of(body) == ([0, 0, 0], [7, 4, 4])
    assert body.mesh.volume() == pytest.approx(64)


def test_an_extruded_face_bounded_by_an_edge() -> None:
    b = Brep()
    v = b.vertex((2, 0, 0))
    edge = b.edge(v, v, b.circle((0, 0, 0), 2.0))
    face = b.face(b.plane((0, 0, 0), (0, 0, 1)), [b.loop([(edge, True)])])
    item = b.add(f"EXTRUDED_FACE_SOLID('',#{face},#{b.direction((0, 0, 1))},3.)")
    assert body_of(b, item).mesh.volume() == pytest.approx(12 * PI, rel=2e-3)


def strip(b: Brep, r0: float, r1: float, h: float = 2.0) -> int:
    """A rectangle x in r0..r1, z in 0..h in the x-z plane."""
    pts: list[Vec] = [(r0, 0, 0), (r1, 0, 0), (r1, 0, h), (r0, 0, h)]
    return polygon_face(b, pts, z=(0, -1, 0))


@pytest.mark.parametrize("r0", [0.0, 1.0])
@pytest.mark.parametrize("angle", [PI / 3, PI / 2, 1.5 * PI, 2 * PI])
def test_revolved_faces(r0: float, angle: float) -> None:
    b = Brep()
    face = strip(b, r0, 3.0)
    item = b.add(f"REVOLVED_FACE_SOLID('',#{face},#{axis1(b)},{real(angle)})")
    body = body_of(b, item)
    assert body.mesh.volume() == pytest.approx(angle * (9 - r0**2), rel=2e-3)
    # It leaves the face towards axis x p = +y.
    middle = body.mesh.positions[:, 1]
    assert middle.max() > 2.5 and (angle > PI or middle.min() > -1e-9)


def test_revolved_faces_at_full_turn_have_no_seam() -> None:
    b = Brep(degrees=True)
    item = b.add(f"REVOLVED_FACE_SOLID('',#{strip(b, 1, 3)},#{axis1(b)},360.)")
    edges = body_of(b, item).edges
    assert np.allclose(edges[:, 0, 2], edges[:, 1, 2])  # only circles


def test_a_face_revolved_the_other_way() -> None:
    b = Brep()
    down = axis1(b, (0, 0, 0), (0, 0, -1))
    item = b.add(f"REVOLVED_FACE_SOLID('',#{strip(b, 1, 3)},#{down},1.5)")
    assert body_of(b, item).mesh.positions[:, 1].max() < 1e-9


# --------------------------------------------------------------------------
# Swept areas: curve-bounded surfaces
# --------------------------------------------------------------------------
def line_segment(b: Brep, p: Vec, q: Vec) -> int:
    """A TRIMMED_CURVE from p to q."""
    d = np.subtract(q, p)
    line = b.line(p, d / np.linalg.norm(d))
    return b.add(
        f"TRIMMED_CURVE('',#{line},(#{b.point(p)}),(#{b.point(q)}),.T.,.CARTESIAN.)"
    )


def composite(
    b: Brep,
    parts: list[tuple[int, bool]],
    keyword: str = "COMPOSITE_CURVE",
    end: str = "CONTINUOUS",
) -> int:
    segments = []
    for k, (curve, same) in enumerate(parts):
        code = end if k == len(parts) - 1 else "CONTINUOUS"
        sense = ".T." if same else ".F."
        segments.append(
            f"#{b.add(f'COMPOSITE_CURVE_SEGMENT(.{code}.,{sense},#{curve})')}"
        )
    return b.add(f"{keyword}('',({','.join(segments)}),.F.)")


def half_disc(b: Brep, plane: int) -> int:
    """A half disc of radius 2 (y >= 0) with a hole of radius 0.5, as an area."""
    arc = b.add(
        f"TRIMMED_CURVE('',#{b.circle((0, 0, 0), 2.0)},(PARAMETER_VALUE(0.)),"
        f"(PARAMETER_VALUE({real(PI)})),.T.,.PARAMETER.)"
    )
    flat = line_segment(b, (2, 0, 0), (-2, 0, 0))
    wrapped = b.add(f"BOUNDED_SURFACE_CURVE('',#{arc},(#{plane}),.CURVE_3D.)")
    outer = composite(b, [(wrapped, True), (flat, False)], "OUTER_BOUNDARY_CURVE")
    hole = composite(b, [(b.circle((0, 1, 0), 0.5), False)], "BOUNDARY_CURVE")
    return b.add(f"CURVE_BOUNDED_SURFACE('',#{plane},(#{hole},#{outer}),.F.)")


def test_extruded_areas() -> None:
    b = Brep()
    area = half_disc(b, b.plane((0, 0, 0), (0, 0, 1)))
    way = b.direction((0, 0, 1))
    body = body_of(b, b.add(f"EXTRUDED_AREA_SOLID('',#{area},#{way},3.)"))
    assert body.mesh.volume() == pytest.approx(3 * (2 * PI - PI / 4), rel=2e-3)


def test_revolved_areas() -> None:
    b = Brep()
    area = half_disc(b, b.plane((0, 0, 0), (0, 0, 1)))
    axis = axis1(b, (0, 0, 0), (1, 0, 0))
    body = body_of(b, b.add(f"REVOLVED_AREA_SOLID('',#{area},#{axis},{real(2 * PI)})"))
    # A ball with a ring-shaped hole.
    expected = 32 * PI / 3 - 2 * PI**2 * 0.25
    assert body.mesh.volume() == pytest.approx(expected, rel=2e-3)


def test_areas_bounded_in_the_planes_parameters() -> None:
    b = Brep()
    plane = b.plane((0, 0, 7), (1, 0, 0), (0, 1, 0))  # u = y, v = z
    flat = b.add(
        "CIRCLE('',#"
        + str(
            b.add(f"AXIS2_PLACEMENT_2D('',#{b.add("CARTESIAN_POINT('',(1.,2.))")},$)")
        )
        + ",1.)"
    )
    definition = b.add(f"DEFINITIONAL_REPRESENTATION('',(#{flat}),#{b.context()})")
    curve = b.add(f"PCURVE('',#{plane},#{definition})")
    outer = composite(b, [(curve, True)], "BOUNDARY_CURVE")
    area = b.add(f"CURVE_BOUNDED_SURFACE('',#{plane},(#{outer}),.F.)")
    way = b.direction((1, 0, 0))
    body = body_of(b, b.add(f"EXTRUDED_AREA_SOLID('',#{area},#{way},2.)"))
    assert box_of(body) == ([0, 0, 8], [2, 2, 10])


# --------------------------------------------------------------------------
# Swept disks
# --------------------------------------------------------------------------
def pipe(
    b: Brep, path: int, r: float, inner: float | None, t0: float, t1: float
) -> Body:
    hole = "$" if inner is None else real(inner)
    return body_of(
        b,
        b.add(f"SWEPT_DISK_SOLID('',#{path},{real(r)},{hole},{real(t0)},{real(t1)})"),
    )


def test_straight_pipes() -> None:
    b = Brep()
    body = pipe(b, b.line((0, 0, 0), (0, 0, 1)), 2.0, None, 1.0, 5.0)
    assert body.mesh.volume() == pytest.approx(16 * PI, rel=2e-3)
    assert box_of(body)[0][2] == 1 and box_of(body)[1][2] == 5
    b = Brep()
    body = pipe(b, b.line((0, 0, 0), (0, 0, 1)), 2.0, 1.0, 0.0, 4.0)
    assert body.mesh.volume() == pytest.approx(12 * PI, rel=2e-3)


def test_bent_pipes_keep_their_radius() -> None:
    # Around a right angle: mitred, the pieces' volumes cancel at the corner.
    b = Brep()
    path = b.add(f"POLYLINE('',({_points(b, (0, 0, 0), (10, 0, 0), (10, 10, 0))}))")
    body = pipe(b, path, 1.0, None, 0.0, 2.0)
    assert body.mesh.volume() == pytest.approx(20 * PI, rel=2e-3)
    assert box_of(body) == ([0, -1, -1], [pytest.approx(11, abs=0.01), 10, 1])


@pytest.mark.parametrize("inner", [None, 0.5])
def test_a_ring_is_a_torus(inner: float | None) -> None:
    """Part 42's example: a circle from 0 to 360 degrees."""
    b = Brep(degrees=True)
    body = pipe(b, b.circle((0, 0, 0), 5.0), 1.0, inner, 0.0, 360.0)
    area = PI * (1 - (inner or 0.0) ** 2)
    assert body.mesh.volume() == pytest.approx(10 * PI * area, rel=3e-3)
    assert len(body.edges) == 0  # no seam


def test_an_arc_ends_square_to_the_path() -> None:
    b = Brep(degrees=True)
    body = pipe(b, b.circle((0, 0, 0), 5.0), 1.0, None, 0.0, 90.0)
    assert body.mesh.volume() == pytest.approx(5 * PI / 2 * PI, rel=3e-3)
    assert box_of(body)[0][:2] == pytest.approx([0, 0], abs=2e-3)


def test_composite_paths_are_parametrised_by_their_segments() -> None:
    def path(b: Brep) -> int:
        arc = b.add(
            f"TRIMMED_CURVE('',#{b.circle((10, 5, 0), 5.0)},(PARAMETER_VALUE(-90.)),"
            "(PARAMETER_VALUE(0.)),.T.,.PARAMETER.)"
        )
        parts = [(line_segment(b, (0, 0, 0), (10, 0, 0)), True), (arc, True)]
        return composite(b, parts, end="DISCONTINUOUS")

    b = Brep(degrees=True)  # 10 along the line, then 90 degrees
    body = pipe(b, path(b), 1.0, None, 0.0, 100.0)
    assert body.mesh.volume() == pytest.approx(PI * (10 + 2.5 * PI), rel=3e-3)
    b = Brep(degrees=True)
    body = pipe(b, path(b), 1.0, None, 4.0, 10.0)
    assert box_of(body) == ([4, -1, -1], [10, 1, 1])
    b = Brep(degrees=True)
    body = pipe(b, path(b), 1.0, None, 10.0, 55.0)
    assert body.mesh.volume() == pytest.approx(PI * 1.25 * PI, rel=3e-3)


@settings(max_examples=30, deadline=None)
@given(st.floats(0.5, 3.0), st.integers(1, 4), st.floats(0.05, 0.4), st.booleans())
def test_helical_pipes(pitch: float, turns: int, radius: float, hollow: bool) -> None:
    t = np.linspace(0, 2 * PI * turns, 60 * turns + 1)
    path = np.stack([3 * np.cos(t), 3 * np.sin(t), pitch * t], axis=1)
    inner = radius / 2 if hollow else 0.0
    mesh = swept_disk(path, radius, inner, 24)
    solid = to_manifold(mesh)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    area = 12 * math.sin(2 * PI / 24) * (radius**2 - inner**2)
    assert solid.volume() == pytest.approx(length * area, rel=5e-3)


def test_a_closed_path_out_of_the_plane() -> None:
    t = np.linspace(0, 2 * PI, 200)
    path = np.stack(
        [4 * np.cos(t), 4 * np.sin(t), np.sin(2 * t) + np.cos(3 * t)], axis=1
    )
    solid = to_manifold(swept_disk(path, 0.3, 0.1, 16))
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    area = 8 * math.sin(2 * PI / 16) * (0.09 - 0.01)
    assert solid.volume() == pytest.approx(length * area, rel=1e-2)


def test_degenerate_paths() -> None:
    with pytest.raises(RenderError, match="no path"):
        swept_disk(np.zeros((2, 3)), 1.0, 0.0, 8)
    back = np.array([[0.0, 0, 0], [5, 0, 0], [0, 0.01, 0]])
    with pytest.raises(RenderError, match="turns back"):
        swept_disk(back, 1.0, 0.0, 8)


# --------------------------------------------------------------------------
# Booleans
# --------------------------------------------------------------------------
def block(b: Brep, lo: Vec, hi: Vec) -> int:
    x, y, z = np.subtract(hi, lo)
    return b.add(f"BLOCK('',#{b.axis(lo)},{real(x)},{real(y)},{real(z)})")


def boolean(b: Brep, op: str, first: int, second: int) -> int:
    return b.add(f"BOOLEAN_RESULT('',.{op}.,#{first},#{second})")


def solid_of(b: Brep, tree: int) -> int:
    return b.add(f"CSG_SOLID('',#{tree})")


@pytest.mark.parametrize(
    ("op", "volume"), [("UNION", 12), ("INTERSECTION", 4), ("DIFFERENCE", 4)]
)
def test_the_three_operators(op: str, volume: float) -> None:
    b = Brep()
    one = block(b, (0, 0, 0), (2, 2, 2))
    two = block(b, (1, 0, 0), (3, 2, 2))  # some of its faces coincide with one's
    body = body_of(b, solid_of(b, boolean(b, op, one, two)))
    assert body.mesh.volume() == pytest.approx(volume)
    assert len(body.edges) > 0


def test_a_block_with_a_hole() -> None:
    """The example of boolean_result."""
    b = Brep()
    drill = b.add(f"RIGHT_CIRCULAR_CYLINDER('',#{axis1(b, (2, 2, -1))},4.,1.)")
    tree = boolean(b, "DIFFERENCE", block(b, (0, 0, 0), (4, 4, 2)), drill)
    body = body_of(b, solid_of(b, tree))
    assert body.mesh.volume() == pytest.approx(32 - 2 * PI, rel=2e-3)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_boolean_trees_against_voxels(data: st.DataObject) -> None:
    """Trees of blocks with integer corners: count unit cells."""
    cells = np.stack(np.meshgrid(*[np.arange(5) + 0.5] * 3, indexing="ij"), -1)
    b = Brep()

    def tree(depth: int) -> tuple[int, np.ndarray]:
        if depth == 0 or not data.draw(st.booleans()):
            lo = [data.draw(st.integers(0, 3)) for _ in range(3)]
            hi = [data.draw(st.integers(c + 1, 5)) for c in lo]
            inside = ((cells > lo) & (cells < hi)).all(axis=-1)
            return block(b, lo, hi), inside
        (i, p), (j, q) = tree(depth - 1), tree(depth - 1)
        op = data.draw(st.sampled_from(["UNION", "INTERSECTION", "DIFFERENCE"]))
        result = {"UNION": p | q, "INTERSECTION": p & q, "DIFFERENCE": p & ~q}[op]
        return boolean(b, op, i, j), result

    root, expected = tree(3)
    scene = scene_of(b, solid_of(b, root))
    assert not scene.stats.unsupported
    assert scene.mesh().volume() == pytest.approx(float(expected.sum()), abs=1e-6)


def test_booleans_of_b_rep_and_swept_solids() -> None:
    b = Brep()
    box = add_box(b, (0, 0, 0), (4, 4, 2))
    drill = add_cylinder(b, 1.0, 3.0)  # at the origin: a quarter cuts the box
    tree = boolean(b, "DIFFERENCE", box, drill)
    way = b.direction((0, 0, 1))
    slab = b.add(f"EXTRUDED_FACE_SOLID('',#{polygon_face(b, SQUARE)},#{way},1.)")
    tree = boolean(b, "INTERSECTION", tree, slab)
    body = body_of(b, solid_of(b, tree))
    assert body.mesh.volume() == pytest.approx(16 - PI / 4, rel=3e-3)


@pytest.mark.parametrize("flag", [".T.", ".F."])
def test_half_spaces(flag: str) -> None:
    """With an agreement flag of TRUE the normal points out of the material."""
    b = Brep()
    half = b.add(f"HALF_SPACE_SOLID('',#{b.plane((0, 0, 0.5), (0, 0, 1))},{flag})")
    tree = boolean(b, "INTERSECTION", half, block(b, (0, 0, 0), (2, 2, 2)))
    body = body_of(b, solid_of(b, tree))
    assert body.mesh.volume() == pytest.approx(2 if flag == ".T." else 6)
    b = Brep()
    half = b.add(f"HALF_SPACE_SOLID('',#{b.plane((0, 0, 0.5), (0, 0, 1))},{flag})")
    tree = boolean(b, "DIFFERENCE", block(b, (0, 0, 0), (2, 2, 2)), half)
    body = body_of(b, solid_of(b, tree))
    assert body.mesh.volume() == pytest.approx(6 if flag == ".T." else 2)


def test_a_far_half_space_still_covers_everything() -> None:
    b = Brep()
    half = b.add(f"HALF_SPACE_SOLID('',#{b.plane((0, 0, 900), (0, 0, 1))},.T.)")
    tree = boolean(b, "INTERSECTION", block(b, (0, 0, 0), (2, 2, 2)), half)
    assert body_of(b, solid_of(b, tree)).mesh.volume() == pytest.approx(8)


def test_a_boxed_half_space_is_bounded() -> None:
    b = Brep()
    box = b.add(f"BOX_DOMAIN(#{b.point((0, 0, 0))},2.,2.,2.)")
    half = b.add(f"BOXED_HALF_SPACE('',#{b.plane((0, 0, 1), (0, 0, 1))},.T.,#{box})")
    tree = boolean(b, "UNION", block(b, (5, 0, 0), (6, 1, 1)), half)
    assert body_of(b, solid_of(b, tree)).mesh.volume() == pytest.approx(5)


def test_replicas_are_moved_scaled_and_mirrored() -> None:
    b = Brep()
    wedge = b.add(f"RIGHT_ANGULAR_WEDGE('',#{b.axis((0, 0, 0))},4.,2.,1.,1.)")
    parent = solid_of(b, wedge)
    x, y, z = (b.direction(d) for d in ((-1, 0, 0), (0, 1, 0), (0, 0, 1)))
    op = b.add(
        "CARTESIAN_TRANSFORMATION_OPERATOR_3D"
        f"('','','',#{x},#{y},#{b.point((10, 0, 0))},2.,#{z})"
    )
    body = body_of(b, b.add(f"SOLID_REPLICA('',#{parent},#{op})"))
    assert body.mesh.volume() == pytest.approx(40)
    assert box_of(body) == ([2, 0, 0], [10, 4, 2])


def test_a_replica_of_a_b_rep() -> None:
    b = Brep()
    op = b.add(
        f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('','','',$,$,#{b.point((3, 0, 0))},$,$)"
    )
    body = body_of(b, b.add(f"SOLID_REPLICA('',#{add_box(b)},#{op})"))
    assert box_of(body) == ([3, 0, 0], [4, 1, 1])


def test_operands_listed_as_items_are_not_drawn_again() -> None:
    b = Brep()
    one, two = block(b, (0, 0, 0), (2, 2, 2)), block(b, (1, 1, 1), (3, 3, 3))
    tree = boolean(b, "DIFFERENCE", one, two)
    root = solid_of(b, tree)
    loose = block(b, (9, 9, 9), (10, 10, 10))
    scene = scene_of(b, one, two, tree, root, loose)
    assert [x.step_id for x in scene.bodies] == [root, loose]


def test_a_solids_colour_and_visibility() -> None:
    b = Brep()
    root = solid_of(b, block(b, (0, 0, 0), (1, 1, 1)))
    styled = b.paint(root, (1.0, 0.0, 0.0))
    (body,) = scene_of(b, root).bodies
    assert np.allclose(body.mesh.colors, [1, 0, 0])
    b.add(f"INVISIBILITY((#{styled}))")
    scene = build_scene(step21.loads(b.text()))
    assert scene.bodies == [] and scene.stats.hidden_items == 1


# --------------------------------------------------------------------------
# What cannot be drawn is counted
# --------------------------------------------------------------------------
def _cycle(b: Brep) -> int:
    n = b._next
    return solid_of(b, b.add(f"BOOLEAN_RESULT('',.UNION.,#{n},#{n})"))


def _curved_half_space(b: Brep) -> int:
    surface = b.add(f"CYLINDRICAL_SURFACE('',#{b.axis((0, 0, 0))},1.)")
    half = b.add(f"HALF_SPACE_SOLID('',#{surface},.T.)")
    return boolean(b, "INTERSECTION", block(b, (0, 0, 0), (1, 1, 1)), half)


def _unbounded(b: Brep) -> int:
    half = b.add(f"HALF_SPACE_SOLID('',#{b.plane((0, 0, 0), (0, 0, 1))},.T.)")
    return boolean(b, "UNION", block(b, (0, 0, 0), (1, 1, 1)), half)


def _only_half_spaces(b: Brep) -> int:
    half = b.add(f"HALF_SPACE_SOLID('',#{b.plane((0, 0, 0), (0, 0, 1))},.T.)")
    return boolean(b, "UNION", half, half)


def _leaking(b: Brep) -> int:
    box = add_box(b)
    record = next(r for r in b.records if "CLOSED_SHELL" in r)
    b.records[b.records.index(record)] = record.replace("(#", "(", 1).replace(
        record.split("(#")[1].split(",")[0] + ",", "", 1
    )
    return boolean(b, "UNION", box, block(b, (5, 5, 5), (6, 6, 6)))


def _curved_profile(b: Brep) -> int:
    surface = b.add(f"CYLINDRICAL_SURFACE('',#{b.axis((0, 0, 0))},1.)")
    face = b.add(f"FACE_SURFACE('',(),#{surface},.T.)")
    return b.add(f"EXTRUDED_FACE_SOLID('',#{face},#{b.direction((0, 0, 1))},1.)")


def _implicit_area(b: Brep) -> int:
    area = b.add(f"CURVE_BOUNDED_SURFACE('',#{b.plane((0, 0, 0), (0, 0, 1))},(),.T.)")
    return b.add(f"EXTRUDED_AREA_SOLID('',#{area},#{b.direction((0, 0, 1))},1.)")


def _unbounded_profile(b: Brep) -> int:
    plane = b.plane((0, 0, 0), (0, 0, 1))
    outer = composite(b, [(b.line((0, 0, 0), (1, 0, 0)), True)], "BOUNDARY_CURVE")
    area = b.add(f"CURVE_BOUNDED_SURFACE('',#{plane},(#{outer}),.F.)")
    return b.add(f"EXTRUDED_AREA_SOLID('',#{area},#{b.direction((0, 0, 1))},1.)")


_BROKEN: dict[str, Callable[[Brep], int]] = {
    "cycle": _cycle,
    "curved half space": _curved_half_space,
    "unbounded": _unbounded,
    "only half spaces": _only_half_spaces,
    "leaking operand": _leaking,
    "curved profile": _curved_profile,
    "implicit area": _implicit_area,
    "unbounded profile": _unbounded_profile,
    "operator": lambda b: boolean(b, "XOR", block(b, (0, 0, 0), (1, 1, 1)), add_box(b)),
    "dangling": lambda b: solid_of(b, 9999),
    "points": lambda b: b.add(f"TETRAHEDRON('',({_points(b, (0, 0, 0), (1, 0, 0))}))"),
    "no angle": lambda b: b.add(
        f"REVOLVED_FACE_SOLID('',#{strip(b, 1, 3)},#{axis1(b)},0.)"
    ),
    "no boundary": lambda b: b.add(
        f"EXTRUDED_FACE_SOLID('',#{polygon_face(b)},#{b.direction((0, 0, 1))},1.)"
    ),
    "plain face": lambda b: b.add(
        f"EXTRUDED_FACE_SOLID('',#{b.add("FACE('',())")},#{b.direction((0, 0, 1))},1.)"
    ),
    "other area": lambda b: b.add(
        f"EXTRUDED_AREA_SOLID('',#{add_box(b)},#{b.direction((0, 0, 1))},1.)"
    ),
    "cyclide": lambda b: b.add(
        f"CYCLIDE_SEGMENT_SOLID('',#{b.axis((0, 0, 0))},1.,2.,0.1,0.1,1.)"
    ),
    "swept along a surface": lambda b: b.add(
        "SURFACE_CURVE_SWEPT_AREA_SOLID('',$,$,0.,1.,$)"
    ),
    "empty path": lambda b: b.add(
        f"SWEPT_DISK_SOLID('',#{b.add("COMPOSITE_CURVE('',(),.F.)")},1.,$,0.,1.)"
    ),
}


@pytest.mark.parametrize("name", _BROKEN)
def test_what_cannot_be_drawn_is_counted_and_the_rest_drawn(name: str) -> None:
    b = Brep()
    bad = _BROKEN[name](b)
    good = add_box(b, (20, 0, 0), (21, 1, 1), name="good")
    scene = scene_of(b, bad, good)
    assert [x.name for x in scene.bodies] == ["good"]
    assert sum(scene.stats.unsupported.values()) >= 1


# --------------------------------------------------------------------------
# B-rep operands from the corpus
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "nist_ctc_01_asme1_ap242-e1.stp",
        "nist_ctc_03_asme1_ap242-e2.stp",
        "nist_ftc_09_asme1_rd.stp",
        "nist_ftc_11_asme1_ap242-e2.stp",
    ],
)
def test_corpus_solids_can_be_operands(name: str) -> None:
    scene = load_scene(DATA_DIR / name, pmi=False)
    body = scene.bodies[0]
    model = step21.load(DATA_DIR / name)
    degrees = any(
        {"CONVERSION_BASED_UNIT", "PLANE_ANGLE_UNIT"} <= set(i.keywords) for i in model
    )
    unit = math.radians(1.0) if degrees else 1.0
    reader = SolidReader(BrepTessellator(Tolerance.for_size(500.0), unit))
    mesh = reader.read(model[body.step_id])
    assert to_manifold(mesh).volume() == pytest.approx(body.mesh.volume(), rel=1e-2)


# --------------------------------------------------------------------------
# Short names
# --------------------------------------------------------------------------
def test_short_names_read_like_long_ones(tmp_path: Path) -> None:
    b = Brep()
    b.rep([add_box(b)])
    text = b.text()
    names = read_short_names()
    if not names:
        pytest.skip("no docs/short-names.txt")
    for short, long in names.items():
        text = text.replace(f"={long}(", f"={short}(")
        text = text.replace(f"({long}(", f"({short}(").replace(
            f"){long}(", f"){short}("
        )
    model = step21.loads(text)
    assert not any(k in names.values() for inst in model for k in inst.keywords)
    assert build_scene(model).mesh().volume() == pytest.approx(1.0)
    assert build_scene(model, short_names={}).bodies == []
    path = tmp_path / "short.stp"
    path.write_text(text)
    assert main([str(path), "--stats"]) == 0
    assert main([str(path), "--stats", "--short-names", str(DEFAULT_FILE)]) == 0
    assert main([str(path), "--stats", "--short-names", "missing.txt"]) == 2


def test_the_short_name_table(tmp_path: Path) -> None:
    table = tmp_path / "names.txt"
    table.write_text("ALPHA AA\r\nBETA BB\r\nGAMMA BB\r\nDELTA ALPHA\r\n\r\nodd\r\n")
    # BB is ambiguous, and ALPHA is an entity of its own.
    assert read_short_names(table) == {"AA": "ALPHA"}
    model = step21.loads(Brep().text())
    assert expand_short_names(model, {"AA": "ALPHA"}) is model
    if DEFAULT_FILE.is_file():
        assert read_short_names()["MNSLBR"] == "MANIFOLD_SOLID_BREP"


def test_shared_boolean_operands_are_evaluated_once() -> None:
    """A boolean using one operand on both sides, nested: linear, not 2^n."""
    import time

    b = Brep()
    tree = block(b, (0, 0, 0), (1, 1, 1))
    for _ in range(20):  # 2^20 paths through the tree, 21 distinct items
        tree = boolean(b, "UNION", tree, tree)
    start = time.perf_counter()
    body = body_of(b, solid_of(b, tree))
    assert time.perf_counter() - start < 5.0
    assert body.mesh.volume() == pytest.approx(1.0)


def test_a_boolean_through_a_replica_of_itself_is_refused() -> None:
    """#bool = UNION(block, replica of #bool): a cycle, reported, not recursed."""
    b = Brep()
    one = block(b, (0, 0, 0), (1, 1, 1))
    x, y, z = (b.direction(d) for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    op = b.add(
        "CARTESIAN_TRANSFORMATION_OPERATOR_3D"
        f"('','','',#{x},#{y},#{b.point((5, 0, 0))},1.,#{z})"
    )
    tree = b._next
    replica = tree + 1
    assert boolean(b, "UNION", one, replica) == tree
    assert b.add(f"SOLID_REPLICA('',#{tree},#{op})") == replica
    scene = scene_of(b, solid_of(b, tree))
    assert scene.bodies == []
    assert sum(scene.stats.unsupported.values()) == 1


def test_deep_chains_through_replicas_are_refused() -> None:
    """Distinct booleans nested through replicas: bounded, not Python's limit."""
    b = Brep()
    x, y, z = (b.direction(d) for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    op = b.add(
        "CARTESIAN_TRANSFORMATION_OPERATOR_3D"
        f"('','','',#{x},#{y},#{b.point((0, 0, 0))},1.,#{z})"
    )
    tree = block(b, (0, 0, 0), (1, 1, 1))
    for _ in range(300):
        replica = b.add(f"SOLID_REPLICA('',#{tree},#{op})")
        tree = boolean(b, "UNION", block(b, (0, 0, 0), (1, 1, 1)), replica)
    scene = scene_of(b, solid_of(b, tree))
    assert scene.bodies == []
    assert sum(scene.stats.unsupported.values()) == 1
