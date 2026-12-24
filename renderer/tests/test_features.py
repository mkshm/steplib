"""Directions and centres read from a picked face's exact surface."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest
import step21

from step21_render.alignment import AlignmentError
from step21_render.camera import OrbitCamera
from step21_render.features import (
    FacePick,
    Feature,
    FeatureReader,
    centre,
    direction,
    face_at,
)
from step21_render.picking import SurfacePicker
from step21_render.scene import Scene, build_scene

from render_support import (
    Brep,
    add_box,
    add_bspline_box,
    add_cone,
    add_cylinder,
    add_sphere,
    add_torus,
)


def scene_of(build: Callable[[Brep], int | list[int]]) -> Scene:
    b = Brep()
    items = build(b)
    b.rep(items if isinstance(items, list) else [items])
    return build_scene(step21.loads(b.text()))


def features(scene: Scene, body: int = 0) -> list[tuple[int, Feature]]:
    """Every face of a body with its feature, read at the face's first vertex."""
    reader = FeatureReader(scene)
    b = scene.bodies[body]
    found = []
    for face, (first, _) in b.face_ranges.items():
        corner = b.mesh.positions[b.mesh.triangles[first][0]]
        point = (float(corner[0]), float(corner[1]), float(corner[2]))
        found.append((face, reader.read(FacePick(body, face, point))))
    return found


def by_kind(scene: Scene, kind: str, body: int = 0) -> list[Feature]:
    return [f for _, f in features(scene, body) if f.kind == kind]


def test_plane_feature() -> None:
    scene = scene_of(lambda b: add_box(b, (0, 0, 0), (2, 4, 6)))
    planes = by_kind(scene, "plane")
    assert len(planes) == 6
    top = next(f for f in planes if f.vector[2] > 0.5)
    assert np.allclose(top.vector, [0, 0, 1])
    assert top.axis is None
    assert top.centre is not None and np.allclose(top.centre, [1, 2, 6])
    bottom = next(f for f in planes if f.vector[2] < -0.5)
    assert np.allclose(bottom.vector, [0, 0, -1])
    assert bottom.centre is not None and np.allclose(bottom.centre, [1, 2, 0])


def test_cylinder_feature() -> None:
    scene = scene_of(lambda b: add_cylinder(b, 1.0, 4.0, at=(3, 1, 0)))
    reader = FeatureReader(scene)
    body = scene.bodies[0]
    side = next(face for face, f in features(scene) if f.kind == "cylinder")
    f = reader.read(FacePick(0, side, (4.0, 1.0, 2.0)))
    assert f.axis is not None and abs(float(f.axis @ [0, 0, 1])) == pytest.approx(1.0)
    assert f.centre is not None and np.allclose(f.centre, [3, 1, 2])
    assert np.allclose(f.vector, [1, 0, 0])
    # The cap planes' centres are the circles' centres.
    caps = sorted(
        (f.centre for f in by_kind(scene, "plane") if f.centre is not None),
        key=lambda c: float(c[2]),
    )
    assert np.allclose(caps[0], [3, 1, 0]) and np.allclose(caps[1], [3, 1, 4])
    assert body.item is not None


def test_tilted_cylinder() -> None:
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    scene = scene_of(lambda b: add_cylinder(b, 0.5, 2.0, at=(1, 2, 3), axis=axis))
    (f,) = by_kind(scene, "cylinder")
    assert f.axis is not None and abs(float(f.axis @ axis)) == pytest.approx(1.0)
    assert f.centre is not None and np.allclose(f.centre, np.array([1, 2, 3]) + axis)


def test_cone_sphere_torus_features() -> None:
    (cone,) = by_kind(scene_of(lambda b: add_cone(b, 2.0, 3.0)), "cone")
    assert cone.axis is not None and abs(float(cone.axis[2])) == pytest.approx(1.0)
    assert cone.centre is not None and np.allclose(cone.centre, [0, 0, 1.5], atol=1e-6)
    (sphere,) = by_kind(scene_of(lambda b: add_sphere(b, 2.0)), "sphere")
    assert sphere.axis is None
    assert sphere.centre is not None and np.allclose(sphere.centre, 0.0)
    assert np.linalg.norm(sphere.vector) == pytest.approx(1.0)
    (torus,) = by_kind(scene_of(lambda b: add_torus(b, 3.0, 1.0)), "torus")
    assert torus.axis is not None and np.allclose(np.abs(torus.axis), [0, 0, 1])
    assert torus.centre is not None and np.allclose(torus.centre, 0.0)


def test_normals_point_out_of_the_material() -> None:
    scene = scene_of(lambda b: add_sphere(b, 2.0))
    reader = FeatureReader(scene)
    face = next(iter(scene.bodies[0].face_ranges))
    f = reader.read(FacePick(0, face, (0.0, 2.0, 0.0)))
    assert np.allclose(f.vector, [0, 1, 0], atol=1e-9)


def test_bspline_has_vector_only() -> None:
    scene = scene_of(add_bspline_box)
    found = by_kind(scene, "surface")
    assert found
    for f in found:
        assert f.axis is None and f.centre is None
        assert np.linalg.norm(f.vector) == pytest.approx(1.0)


def test_missing_axis_and_centre_are_refused() -> None:
    box = scene_of(lambda b: add_box(b))
    plane = by_kind(box, "plane")[0]
    with pytest.raises(AlignmentError, match="plane has no axis"):
        direction(plane, "axis", False)
    assert np.allclose(direction(plane, "vector", True), -plane.vector)
    surface = by_kind(scene_of(add_bspline_box), "surface")[0]
    with pytest.raises(AlignmentError, match="has no centre"):
        centre(surface)
    cylinder = by_kind(scene_of(lambda b: add_cylinder(b, 1.0, 2.0)), "cylinder")[0]
    assert cylinder.axis is not None
    assert np.allclose(direction(cylinder, "axis", True), -cylinder.axis)
    assert np.allclose(centre(cylinder), [0, 0, 1])


def test_placed_body() -> None:
    scene = scene_of(lambda b: add_box(b, hi=(1, 1, 1)))
    moved = np.eye(4)
    moved[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # a quarter turn about z
    moved[:3, 3] = (10, 0, 0)
    scene.bodies.append(dataclasses.replace(scene.bodies[0], matrix=moved))
    plus_x = next(f for f in by_kind(scene, "plane", 0) if f.vector[0] > 0.5)
    turned = by_kind(scene, "plane", 1)
    assert any(np.allclose(f.vector, [0, 1, 0]) for f in turned)
    assert plus_x.centre is not None
    centres = [f.centre for f in turned if f.centre is not None]
    expected = moved[:3, :3] @ plus_x.centre + moved[:3, 3]
    assert any(np.allclose(c, expected) for c in centres)


def test_face_at_and_pick_triangle() -> None:
    scene = scene_of(
        lambda b: [add_box(b, hi=(1, 1, 1)), add_cylinder(b, 0.2, 1.0, at=(5, 0, 0))]
    )
    camera = OrbitCamera()
    camera.fit(*scene.bounds(), 1.0)
    camera.elevation = 90.0
    camera.azimuth = -90.0
    camera.target = np.array([0.5, 0.5, 0.0])
    picker = SurfacePicker(scene.mesh())
    hit = picker.pick_triangle(camera, 400, 400, 200, 200)
    assert hit is not None
    triangle, point = hit
    assert np.allclose(point, [0.5, 0.5, 1.0], atol=1e-9)
    found = face_at(scene, triangle)
    assert found is not None
    body, face = found
    f = FeatureReader(scene).read(FacePick(body, face, (0.5, 0.5, 1.0)))
    assert f.kind == "plane" and np.allclose(f.vector, [0, 0, 1])
    assert face_at(scene, len(scene.mesh().triangles)) is None
    assert face_at(scene, -1) is None
    # The cylinder's faces come after the box's triangles.
    last = len(scene.mesh().triangles) - 1
    tail = face_at(scene, last)
    assert tail is not None and tail[0] == 1
    assert picker.pick(camera, 400, 400, 200, 200) is not None


def test_tessellated_bodies_are_refused() -> None:
    scene = scene_of(lambda b: add_box(b))
    scene.bodies.append(
        dataclasses.replace(scene.bodies[0], item=None, kind="tessellated")
    )
    face = next(iter(scene.bodies[1].face_ranges))
    reader = FeatureReader(scene)
    with pytest.raises(AlignmentError, match="no exact surface"):
        reader.read(FacePick(1, face, (0.0, 0.0, 0.0)))
    with pytest.raises(AlignmentError, match="no exact surface"):
        reader.read(FacePick(0, 999999, (0.0, 0.0, 0.0)))
    with pytest.raises(AlignmentError, match="no exact surface"):
        reader.read(FacePick(7, face, (0.0, 0.0, 0.0)))


def test_a_singular_placement_is_refused() -> None:
    scene = scene_of(lambda b: add_box(b))
    scene.bodies[0] = dataclasses.replace(scene.bodies[0], matrix=np.zeros((4, 4)))
    face = next(iter(scene.bodies[0].face_ranges))
    with pytest.raises(AlignmentError):
        FeatureReader(scene).read(FacePick(0, face, (0.0, 0.0, 0.0)))
