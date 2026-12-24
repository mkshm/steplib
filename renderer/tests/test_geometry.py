"""Unit tests: B-splines, curves, surfaces, frames, camera, PNG and meshes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import step21

from step21_render import OrbitCamera, RenderError, Tolerance, TriangleMesh
from step21_render.bspline import Basis, curve_points, expand_knots, homogeneous
from step21_render.camera import look_at, orthographic, perspective
from step21_render.curves import Conic, Line, Polyline, curve_from_entity
from step21_render.errors import UnsupportedEntityError
from step21_render.geometry import (
    Frame,
    direction,
    is_true,
    number,
    params,
    point,
    ref,
    rigid_inverse,
)
from step21_render.png import decode_png, encode_png
from step21_render.surfaces import (
    BSplineSurface,
    Cone,
    Cylinder,
    Extrusion,
    Plane,
    Revolution,
    Sphere,
    Surface,
    Torus,
    grid_values,
    surface_from_entity,
)

from render_support import Brep, real

TOL = Tolerance(sag=1e-3)


def model(records: str) -> step21.StepModel:
    from support import step_text

    return step21.loads(step_text(records))


# --------------------------------------------------------------------------
# Entity access and frames
# --------------------------------------------------------------------------
def test_accessors() -> None:
    m = model(
        "#1=CARTESIAN_POINT('',(1.,2.));#2=DIRECTION('',(0.,0.,2.));"
        "#3=DIRECTION('',(0.,0.,0.));#4=T(LENGTH_MEASURE(2.5),.T.,'x',#1);"
    )
    assert point(m[1]).tolist() == [1.0, 2.0, 0.0]
    assert direction(m[2]).tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(RenderError, match="zero-length"):
        direction(m[3])
    assert number(m[4][0]) == 2.5 and is_true(m[4][1]) and not is_true(m[4][2])
    with pytest.raises(RenderError, match="expected a number"):
        number(m[4][2])
    with pytest.raises(RenderError, match="expected an entity reference"):
        ref(m[4], m[4][2])
    assert ref(m[4], m[4][3]).id == 1
    with pytest.raises(UnsupportedEntityError, match="has no LINE record"):
        params(m[1], "LINE")


def test_frames() -> None:
    m = model(
        "#1=CARTESIAN_POINT('',(1.,2.,3.));#2=DIRECTION('',(0.,0.,1.));"
        "#3=DIRECTION('',(1.,1.,0.));#4=AXIS2_PLACEMENT_3D('',#1,#2,#3);"
        "#5=AXIS2_PLACEMENT_3D('',#1,$,$);#6=AXIS2_PLACEMENT_2D('',#1,#3);"
        "#7=AXIS1_PLACEMENT('',#1,#3);#8=AXIS1_PLACEMENT('',#1,$);#9=T('');"
    )
    f = Frame.from_entity(m[4])
    assert np.allclose(f.x, np.array([1, 1, 0]) / math.sqrt(2))
    assert np.allclose(np.cross(f.x, f.y), f.z)
    assert np.allclose(
        Frame.from_entity(m[5]).matrix(),
        np.eye(4) + np.pad([[1], [2], [3]], ((0, 1), (3, 0))),
    )
    assert np.allclose(Frame.from_entity(m[6]).z, [0, 0, 1])
    assert np.allclose(Frame.from_entity(m[7]).z, np.array([1, 1, 0]) / math.sqrt(2))
    assert np.allclose(Frame.from_entity(m[8]).z, [0, 0, 1])
    with pytest.raises(UnsupportedEntityError):
        Frame.from_entity(m[9])
    # A z axis along +X picks another default x.
    g = Frame.from_axes(np.zeros(3), np.array([1.0, 0, 0]))
    assert abs(float(g.x @ g.z)) < 1e-12
    mat = f.matrix()
    assert np.allclose(rigid_inverse(mat) @ mat, np.eye(4))
    assert np.allclose(f.to_local(np.array([[1.0, 2.0, 3.0]])), 0)


def test_tolerance() -> None:
    tol = Tolerance(sag=0.01, angle=math.radians(10))
    assert tol.segments(1.0, math.pi) == math.ceil(math.pi / tol.angle_step(1.0))
    assert tol.angle_step(0.001) == pytest.approx(math.radians(10))  # tiny radius
    assert tol.segments(1.0, 0.0) == 1
    assert Tolerance(sag=1e-9, max_segments=50).segments(1e6, 2 * math.pi) == 50


# --------------------------------------------------------------------------
# B-splines
# --------------------------------------------------------------------------
def quarter_circle_basis() -> tuple[Basis, np.ndarray]:
    basis = Basis(2, expand_knots([3, 3], [0.0, 1.0]))
    w = math.sqrt(0.5)
    ctrl = homogeneous(
        np.array([[1.0, 0, 0], [1, 1, 0], [0, 1, 0]]), np.array([1, w, 1])
    )
    return basis, ctrl


def test_rational_bspline_quarter_circle() -> None:
    basis, ctrl = quarter_circle_basis()
    t = np.linspace(0, 1, 50)
    pts = curve_points(basis, ctrl, t)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0)
    _, n = basis.evaluate(t)
    assert np.allclose(n.sum(axis=1), 1.0)  # partition of unity
    assert basis.domain == (0.0, 1.0) and basis.n_ctrl == 3
    with pytest.raises(RenderError):
        expand_knots([1, 2], [0.0])


def test_bspline_curve_entity_sampling_and_inversion() -> None:
    m = model(
        "#1=CARTESIAN_POINT('',(1.,0.,0.));#2=CARTESIAN_POINT('',(1.,1.,0.));"
        "#3=CARTESIAN_POINT('',(0.,1.,0.));"
        "#4=(BOUNDED_CURVE()B_SPLINE_CURVE(2,(#1,#2,#3),.CIRCULAR_ARC.,.F.,.F.)"
        "B_SPLINE_CURVE_WITH_KNOTS((3,3),(0.,1.),.PIECEWISE_BEZIER_KNOTS.)CURVE()"
        "GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE((1.,0.707106781186548,1.))"
        "REPRESENTATION_ITEM(''));"
        "#5=B_SPLINE_CURVE_WITH_KNOTS('',1,(#1,#2,#3),.POLYLINE_FORM.,.F.,.F.,(2,1,2),(0.,0.5,1.),.UNSPECIFIED.);"
    )
    arc = curve_from_entity(m[4])
    pts = arc.sample(0.0, 1.0, Tolerance(sag=1e-4, angle=math.radians(5)))
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0)
    assert len(pts) > 10
    t = arc.parameter(np.array([[math.sqrt(0.5), math.sqrt(0.5), 0.0]]))
    assert np.allclose(
        arc.evaluate(t), [[math.sqrt(0.5), math.sqrt(0.5), 0]], atol=1e-9
    )
    poly = curve_from_entity(m[5])
    assert len(poly.sample(0.0, 1.0, TOL)) == 3  # degree 1: knots only
    assert len(poly.sample(1.0, 0.25, TOL)) == 3  # reversed range


def test_conics_lines_polylines() -> None:
    circle = Conic(Frame.identity(), 2.0, 2.0)
    assert circle.parameter(np.array([[0.0, -2.0, 0.0]]))[0] == pytest.approx(
        1.5 * math.pi
    )
    # A loose sag leaves the 10 degree angle limit in charge: 18 segments.
    assert (
        len(circle.sample(0, math.pi, Tolerance(sag=1.0, angle=math.radians(10)))) == 19
    )
    ellipse = Conic(Frame.identity(), 3.0, 1.0)
    p = ellipse.evaluate(np.array([0.7]))
    assert ellipse.parameter(p)[0] == pytest.approx(0.7)
    line = Line(np.zeros(3), np.array([2.0, 0, 0]))
    assert line.parameter(np.array([[4.0, 1.0, 0.0]]))[0] == pytest.approx(2.0)
    assert len(line.sample(0, 5, TOL)) == 2 and line.domain()[0] < 0
    poly = Polyline(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]))
    assert poly.parameter(np.array([[1.0, 0.5, 0.2]]))[0] == pytest.approx(1.5)
    assert len(poly.sample(0.5, 2.5, TOL)) == 4
    assert len(poly.sample(2.5, 0.5, TOL)) == 4
    assert np.allclose(poly.evaluate(np.array([3.0])), [[1, 1, 1]])


def test_curve_wrappers_and_unsupported() -> None:
    m = model(
        "#1=CARTESIAN_POINT('',(0.,0.,0.));#2=DIRECTION('',(1.,0.,0.));"
        "#3=VECTOR('',#2,2.);#4=LINE('',#1,#3);"
        "#5=SURFACE_CURVE('',#4,(),.CURVE_3D.);#6=SEAM_CURVE('',#5,(),.CURVE_3D.);"
        "#7=TRIMMED_CURVE('',#6,(),(),.T.,.PARAMETER.);"
        "#8=POLYLINE('',(#1,#1));#9=CLOTHOID('');"
        "#10=AXIS2_PLACEMENT_3D('',#1,$,$);#11=ELLIPSE('',#10,3.,1.);"
    )
    assert isinstance(curve_from_entity(m[7]), Line)
    assert isinstance(curve_from_entity(m[8]), Polyline)
    assert isinstance(curve_from_entity(m[11]), Conic)
    with pytest.raises(UnsupportedEntityError) as exc:
        curve_from_entity(m[9])
    assert exc.value.keyword == "CLOTHOID"


# --------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------
def roundtrip(surface: Surface, uv: np.ndarray) -> None:
    pts = surface.evaluate(uv[:, 0], uv[:, 1])
    back = surface.invert(pts)
    assert np.allclose(surface.evaluate(back[:, 0], back[:, 1]), pts, atol=1e-7)


def bspline_patch() -> BSplineSurface:
    """A bicubic bump over [0,3]^2."""
    xs = np.linspace(0, 3, 4)
    pts = np.array([[[x, y, math.sin(x) * math.cos(y)] for y in xs] for x in xs])
    basis = Basis(3, expand_knots([4, 4], [0.0, 1.0]))
    return BSplineSurface(basis, basis, homogeneous(pts, None))


@pytest.mark.parametrize(
    "surface",
    [
        Plane(Frame.identity()),
        Cylinder(Frame.identity(), 2.0),
        Cone(Frame.identity(), 2.0, 0.4),
        Sphere(Frame.identity(), 3.0),
        Torus(Frame.identity(), 5.0, 1.0),
        bspline_patch(),
        Extrusion(Conic(Frame.identity(), 2.0, 1.0), np.array([0.0, 0.0, 3.0])),
        Revolution(
            Line(np.array([2.0, 0, 0]), np.array([1.0, 0, 1.0])), Frame.identity()
        ),
    ],
    ids=lambda s: type(s).__name__,
)
def test_surface_inversion_roundtrip(surface: Surface) -> None:
    rng = np.random.default_rng(1)
    u0, u1, v0, v1 = surface.domain()
    u0, u1 = max(u0, -2.0), min(u1, 2.0) if math.isfinite(u1) else 2.0
    v0, v1 = max(v0, -1.0), min(v1, 1.0)
    uv = np.column_stack(
        [rng.uniform(u0 + 0.1, u1 - 0.1, 25), rng.uniform(v0 + 0.05, v1 - 0.05, 25)]
    )
    roundtrip(surface, uv)
    n = surface.normals(uv[:, 0], uv[:, 1])
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    us, vs = surface.grid_lines((u0, u1, v0, v1), TOL)
    assert ((us > u0) & (us < u1)).all() and ((vs > v0) & (vs < v1)).all()


def test_singularities_and_domains() -> None:
    sphere = Sphere(Frame.identity(), 1.0)
    assert sphere.singular(np.array([[0.3, math.pi / 2], [0.3, 0.0]])).tolist() == [
        True,
        False,
    ]
    cone = Cone(Frame.identity(), 1.0, math.pi / 4)
    assert cone.domain()[2] == pytest.approx(-1.0)
    assert cone.singular(np.array([[0.0, -1.0]])).tolist() == [True]
    flipped = Cone(Frame.identity(), 1.0, -math.pi / 4)
    assert flipped.domain()[3] == pytest.approx(1.0)
    assert math.isinf(Cone(Frame.identity(), 1.0, 0.0).domain()[3])
    lemon = Torus(Frame.identity(), 1.0, 2.0)
    assert lemon.singular(np.array([[0.0, 2 * math.pi / 3]])).tolist() == [True]
    assert not Torus(Frame.identity(), 3.0, 1.0).singular(np.zeros((1, 2))).any()
    rev = Revolution(Line(np.zeros(3), np.array([0.0, 0, 1])), Frame.identity())
    assert rev.singular(np.array([[0.0, 0.5]])).tolist() == [True]
    assert grid_values(0.0, 1.0, 0.25).tolist() == [0.25, 0.5, 0.75]
    assert grid_values(0.0, math.inf, 0.25).size == 0
    assert grid_values(0.0, 1.0, 1e-9, limit=10).size == 9


def test_curvature_is_the_largest_principal_curvature() -> None:
    u = np.array([0.3, 2.0])
    v = np.array([0.2, 0.5])
    flat = Plane(Frame.identity()).curvature(u, v)
    assert flat == pytest.approx([0.0, 0.0], abs=1e-6)
    assert Cylinder(Frame.identity(), 0.1).curvature(u, v) == pytest.approx(10.0)
    assert Sphere(Frame.identity(), 1.5).curvature(u, v) == pytest.approx(1 / 1.5)
    tube = Torus(Frame.identity(), 28.5, 0.1).curvature(u, v)
    assert tube == pytest.approx(10.0, rel=1e-4)
    # A cone's only curvature is round its axis: cos(angle) / radius there.
    cone = Cone(Frame.identity(), 1.0, math.atan(0.5))
    radius = 1.0 + 0.5 * v
    expected = math.cos(math.atan(0.5)) / radius
    assert cone.curvature(u, v) == pytest.approx(expected, rel=1e-4)
    # At a pole the differences are taken beside it, inside the domain.
    pole = Sphere(Frame.identity(), 1.0).curvature(u[:1], np.array([math.pi / 2]))
    assert pole == pytest.approx([1.0], rel=1e-4)


def test_closed_bspline_is_periodic() -> None:
    """A full circle swept along z as a rational B-spline is closed in u."""
    w = math.sqrt(0.5)
    ring = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
    ]
    weights = [1, w, 1, w, 1, w, 1, w, 1]
    pts = np.array([[[x, y, z] for z in (0.0, 1.0)] for x, y in ring], dtype=float)
    wts = np.array([[wt, wt] for wt in weights], dtype=float)
    bu = Basis(2, expand_knots([3, 2, 2, 2, 3], [0, 0.25, 0.5, 0.75, 1]))
    bv = Basis(1, expand_knots([2, 2], [0.0, 1.0]))
    s = BSplineSurface(bu, bv, homogeneous(pts, wts))
    assert s.period_u == pytest.approx(1.0) and s.period_v is None
    a = s.evaluate(np.array([0.1]), np.array([0.5]))
    assert np.allclose(s.evaluate(np.array([1.1]), np.array([0.5])), a)  # wraps


def test_surface_entities() -> None:
    m = model(
        "#1=CARTESIAN_POINT('',(0.,0.,0.));#2=AXIS2_PLACEMENT_3D('',#1,$,$);"
        "#3=CONICAL_SURFACE('',#2,1.,45.);#4=DIRECTION('',(0.,0.,1.));"
        "#5=VECTOR('',#4,2.);#6=LINE('',#1,#5);"
        "#7=SURFACE_OF_LINEAR_EXTRUSION('',#6,#5);"
        "#8=AXIS1_PLACEMENT('',#1,#4);#9=SURFACE_OF_REVOLUTION('',#6,#8);"
        "#10=SPHERICAL_SURFACE('',#2,1.);#11=TOROIDAL_SURFACE('',#2,3.,1.);"
        "#12=CYLINDRICAL_SURFACE('',#2,1.);#13=PLANE('',#2);#14=OFFSET_SURFACE('',#13,1.,.F.);"
        "#15=DEGENERATE_TOROIDAL_SURFACE('',#2,1.,2.,.T.);"
    )
    cone = surface_from_entity(m[3], angle_unit=math.pi / 180)
    assert isinstance(cone, Cone) and cone.tan == pytest.approx(1.0)
    assert isinstance(surface_from_entity(m[7]), Extrusion)
    assert isinstance(surface_from_entity(m[9]), Revolution)
    for i, cls in ((10, Sphere), (11, Torus), (12, Cylinder), (13, Plane), (15, Torus)):
        assert isinstance(surface_from_entity(m[i]), cls)
    with pytest.raises(UnsupportedEntityError):
        surface_from_entity(m[14])


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
def test_projections() -> None:
    p = perspective(60.0, 2.0, 1.0, 10.0)
    near = p @ np.array([0, 0, -1.0, 1])
    far = p @ np.array([0, 0, -10.0, 1])
    assert near[2] / near[3] == pytest.approx(-1) and far[2] / far[3] == pytest.approx(
        1
    )
    o = orthographic(2.0, 1.5, 1.0, 5.0)
    assert (o @ np.array([3.0, 2.0, -1.0, 1]))[:2] == pytest.approx([1.0, 1.0])
    v = look_at(np.array([0, 0, 5.0]), np.zeros(3), np.array([0, 0, 1.0]))  # along up
    assert np.allclose(v[:3, :3] @ v[:3, :3].T, np.eye(3))


@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("view", ["iso", "front", "top", "bottom", "left"])
def test_fit_keeps_box_in_view(view: str, ortho: bool) -> None:
    lo, hi = np.array([-1.0, 0, 2]), np.array([3.0, 1, 2.5])
    cam = OrbitCamera(orthographic=ortho)
    cam.set_view(view)
    cam.fit(lo, hi, aspect=1.5)
    mvp = cam.projection(1.5) @ cam.view()
    corners = np.array(
        [
            [x, y, z, 1]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    clip = corners @ mvp.T
    ndc = clip[:, :3] / clip[:, 3:]
    assert (np.abs(ndc) <= 1.0 + 1e-9).all()
    assert np.abs(ndc[:, :2]).max() > 0.6  # and fills a good part of it


def test_camera_controls() -> None:
    cam = OrbitCamera()
    cam.fit(np.zeros(3), np.ones(3))
    eye = cam.eye()
    cam.orbit(90.0, 100.0)  # over the top: no limit
    assert cam.elevation == pytest.approx(135.264)
    assert np.isfinite(cam.view()).all() and cam.upside_down()
    cam.orbit(0.0, -500.0)
    assert -180.0 <= cam.elevation < 180.0 and np.isfinite(cam.view()).all()
    target = cam.target.copy()
    cam.set_view("front")
    cam.pan(0.5, 0.0)
    assert cam.target[1] == pytest.approx(target[1])  # moved sideways only
    assert cam.target[0] != pytest.approx(target[0])
    d = cam.distance
    cam.zoom(0.5)
    assert cam.distance == pytest.approx(d / 2)
    cam.zoom(1e-9)
    assert cam.distance == pytest.approx(cam.radius * 1e-3)
    with pytest.raises(ValueError, match="unknown view"):
        cam.set_view("diagonal")
    assert not np.allclose(eye, cam.eye())


# --------------------------------------------------------------------------
# PNG and meshes
# --------------------------------------------------------------------------
def test_png_roundtrip_and_errors() -> None:
    img = np.random.default_rng(0).integers(0, 255, (7, 5, 3), dtype=np.uint8)
    data = encode_png(img)
    assert data.startswith(b"\x89PNG") and np.array_equal(decode_png(data), img)
    with pytest.raises(RenderError):
        encode_png(img[:, :, :2])
    with pytest.raises(RenderError, match="not a PNG"):
        decode_png(b"GIF89a")
    grey = data.replace(
        b"IHDR" + data[16:29], b"IHDR" + data[16:24] + b"\x08\x00" + data[26:29]
    )
    with pytest.raises(RenderError):
        decode_png(grey)


def test_mesh_helpers() -> None:
    empty = TriangleMesh.empty()
    assert empty.bounds() is None and empty.vertex_count == 0
    assert TriangleMesh.concatenate([empty]).triangle_count == 0
    tri = TriangleMesh(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        np.zeros((3, 3)),
        np.ones((3, 3)),
        np.array([[0, 1, 2]]),
    )
    both = TriangleMesh.concatenate([tri, tri])
    assert both.triangles.tolist() == [[0, 1, 2], [3, 4, 5]]
    flat = both.flat_shaded()
    assert np.allclose(flat.normals, [0, 0, 1]) and flat.vertex_count == 6
    assert tri.transformed(np.eye(4)) is tri
    moved = tri.transformed(
        Frame.from_axes(np.array([0, 0, 5.0]), np.array([0, 0, 1.0])).matrix()
    )
    bb = moved.bounds()
    assert bb is not None and bb[0][2] == pytest.approx(5.0)
    assert tri.area() == pytest.approx(0.5)


def test_real_formatting_helper() -> None:
    assert real(1) == "1." and real(1e-20) == "1.E-20" and real(0.5) == "0.5"
    assert Brep().text().startswith("ISO-10303-21;")


def test_bspline_tangents_are_exact() -> None:
    """Against differences, on a rational surface with an inner knot."""
    rng = np.random.default_rng(4)
    bu = Basis(3, expand_knots([4, 1, 4], [0.0, 0.4, 1.0]))
    bv = Basis(2, expand_knots([3, 3], [0.0, 2.0]))
    net = homogeneous(rng.random((5, 3, 3)), 0.5 + rng.random((5, 3)))
    surface = BSplineSurface(bu, bv, net)
    u, v = rng.uniform(0.01, 0.99, 50), rng.uniform(0.01, 1.99, 50)
    s, su, sv = surface.tangents(u, v)
    du, dv = surface.derivatives(u, v)
    assert np.allclose(s, surface.evaluate(u, v), atol=1e-14)
    assert np.allclose(su, du, atol=1e-7) and np.allclose(sv, dv, atol=1e-7)


def test_points_are_found_from_a_pole() -> None:
    """Points nearest to a collapsed side, whose parameter there says nothing.

    (Not those square to the side the search starts on, `v = 1` here: no step
    along it comes closer to them.)
    """
    basis = Basis(1, expand_knots([2, 2], [0.0, 1.0]))
    bow = Basis(2, expand_knots([3, 3], [0.0, 1.0]))
    tip = [[0.0, 0.0, 0.0]] * 3
    rim = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.2], [0.0, 1.0, 0.0]]
    fan = BSplineSurface(basis, bow, homogeneous(np.array([tip, rim]), None))
    assert not fan.tangents(np.zeros(1), np.full(1, 0.5))[2].any()
    v = np.linspace(0.0, 0.95, 20)
    for u in (1e-3, 0.01, 0.05, 0.5):
        roundtrip(fan, np.stack([np.full(20, u), v], axis=1))
