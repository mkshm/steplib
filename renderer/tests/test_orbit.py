"""Orbiting about a point of the model, without limits, and the origin's arrows."""

from __future__ import annotations

import math

import numpy as np
import pytest
import step21

from step21_render import OrbitCamera, TriangleMesh, build_scene
from step21_render.camera import look_at
from step21_render.geometry import FloatArray
from step21_render.picking import SurfacePicker, _screen
from step21_render.render import AXIS_COLORS, origin_arrows, origin_labels
from step21_render.section import half_space, keeps

from render_support import Brep, add_box

W, H = 400.0, 300.0


def box_mesh() -> TriangleMesh:
    b = Brep()
    b.rep([add_box(b, (0, 0, 0), (2, 1, 1))])
    return build_scene(step21.loads(b.text())).mesh()


def pixel(camera: OrbitCamera, point: FloatArray) -> FloatArray:
    matrix = camera.projection(W / H) @ camera.view()
    px, ok = _screen(matrix, np.asarray(point, float).reshape(1, 3), W, H)
    assert ok.all()
    at: FloatArray = px[0]
    return at


def test_up_is_z_below_the_poles() -> None:
    # The same view as looking at the target with Z up, as before.
    cam = OrbitCamera(target=np.array([1.0, 2.0, 3.0]), distance=7.0)
    for az, el in ((-45.0, 35.264), (10.0, -80.0), (200.0, 89.0), (0.0, 0.0)):
        cam.azimuth, cam.elevation = az, el
        expected = look_at(cam.eye(), cam.target, np.array([0.0, 0.0, 1.0]))
        assert np.allclose(cam.view(), expected)
        assert not cam.upside_down()


def test_orbit_has_no_limit_and_no_jump() -> None:
    cam = OrbitCamera()
    start = cam.view()
    previous = start
    for _ in range(360):  # once round over both poles, a degree at a time
        cam.orbit(0.0, 1.0)
        view = cam.view()
        assert np.isfinite(view).all()
        # Rotation by one degree: the axes move by about 0.017 at most.
        assert np.abs(view[:3, :3] - previous[:3, :3]).max() < 0.02
        previous = view
    assert np.allclose(cam.view(), start, atol=1e-9)
    cam.orbit(0.0, 120.0)  # 35.264 + 120: past the north pole
    assert cam.upside_down() and cam.up()[2] < 0
    assert -180.0 <= cam.elevation < 180.0
    cam.orbit(0.0, 500.0)
    assert -180.0 <= cam.elevation < 180.0


def test_orbit_about_a_pivot_keeps_it_in_place() -> None:
    cam = OrbitCamera()
    cam.fit(np.zeros(3), np.array([2.0, 1.0, 1.0]), W / H)
    pivot = np.array([2.0, 0.2, 0.9])  # a corner region, not the target
    at = pixel(cam, pivot)
    distance = cam.distance
    for d_az, d_el in ((30.0, 0.0), (0.0, 70.0), (-50.0, 90.0), (10.0, -200.0)):
        cam.orbit(d_az, d_el, pivot)
        assert pixel(cam, pivot) == pytest.approx(at, abs=1e-6)
        assert cam.distance == distance
    assert not np.allclose(cam.target, [1.0, 0.5, 0.5])  # the target moved
    # About the target (no pivot), the target stays.
    target = cam.target.copy()
    cam.orbit(25.0, 40.0)
    assert np.allclose(cam.target, target)


def test_enclose_keeps_the_box_between_the_clip_planes() -> None:
    cam = OrbitCamera(target=np.array([5.0, 0.0, 0.0]))
    cam.enclose(np.zeros(3), np.array([2.0, 2.0, 2.0]))
    assert cam.radius == pytest.approx(math.sqrt(3) + math.sqrt(16 + 1 + 1))


def test_surface_picker_finds_the_visible_face() -> None:
    picker = SurfacePicker(box_mesh())
    cam = OrbitCamera(orthographic=False)
    cam.set_view("front")  # looking along +Y at the y = 0 face
    cam.fit(np.zeros(3), np.array([2.0, 1.0, 1.0]), W / H)
    point = picker.pick(cam, W, H, W / 2, H / 2)
    assert point is not None
    assert point == pytest.approx([1.0, 0.0, 0.5], abs=1e-9)
    # Off the model, or an empty viewport: nothing.
    assert picker.pick(cam, W, H, 2.0, 2.0) is None
    assert picker.pick(cam, 0.0, H, W / 2, H / 2) is None
    # A section that cuts the front away shows the inside of the back face.
    region = ((half_space(np.array([0.0, 0.5, 0.0]), np.array([0.0, 1.0, 0.0])),),)
    behind = picker.pick(cam, W, H, W / 2, H / 2, region)
    assert behind == pytest.approx([1.0, 1.0, 0.5], abs=1e-9)
    # Orthographic views cast parallel rays.
    cam.orthographic = True
    hit = picker.pick(cam, W, H, W / 2 + 40, H / 2)
    assert hit is not None and hit[1] == pytest.approx(0.0, abs=1e-9)
    assert hit[0] > 1.0


def test_surface_picker_on_an_empty_mesh() -> None:
    b = Brep()
    empty = build_scene(step21.loads(b.text())).mesh()
    assert SurfacePicker(empty).pick(OrbitCamera(), W, H, 1.0, 1.0) is None


def test_keeps_follows_the_region() -> None:
    a = half_space(np.zeros(3), np.array([1.0, 0.0, 0.0]))  # x >= 0
    b = half_space(np.zeros(3), np.array([0.0, 1.0, 0.0]))  # y >= 0
    points = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])
    assert keeps((), points).tolist() == [True, True, True]
    assert keeps(((a,), (b,)), points).tolist() == [True, False, False]
    assert keeps(((a, b),), points).tolist() == [True, True, False]


def test_origin_arrows_point_along_the_axes() -> None:
    rows = origin_arrows(10.0)
    assert rows.shape[1] == 6 and len(rows) % 9 == 0
    each = len(rows) // 3
    for k in range(3):
        part = rows[k * each : (k + 1) * each]
        assert np.allclose(part[:, 3:], AXIS_COLORS[k])
        assert part[:, k].max() == pytest.approx(10.0)  # the tip
        assert part[:, k].min() == pytest.approx(0.0)  # from the origin
        others = np.delete(part[:, :3], k, axis=1)
        assert np.abs(others).max() <= 0.7 + 1e-9  # thin: the cone's radius
    right, up = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    labels = origin_labels(10.0, right, up)
    assert labels.shape == (2 * (2 + 3 + 3), 6)
    # Each letter faces the eye: it lies in the plane of `right` and `up`.
    x_letter = labels[:4, :3]
    assert np.allclose(x_letter[:, 1], 0.0) and x_letter[:, 0].min() > 10.0
