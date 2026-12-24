"""Full-ring sampling of cylinder and cone features (`points.sample_rings`)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import step21

from step21_render.errors import RenderError
from step21_render.features import FaceGeometry, FeatureReader
from step21_render.geometry import FloatArray
from step21_render.point_groups import feature_of
from step21_render.points import sample_rings
from step21_render.scene import Scene, build_scene
from step21_render.surfaces import Cone, Cylinder

from render_support import (
    Brep,
    add_box,
    add_cylinder,
    add_split_cone,
    add_split_cylinder,
)

TAU = 2 * math.pi


def scene_of(build: Callable[[Brep], int]) -> Scene:
    b = Brep()
    b.rep([build(b)])
    return build_scene(step21.loads(b.text()))


def feature(scene: Scene, nth: int = 0) -> list[FaceGeometry]:
    """The nth curved face's feature (that face first), as geometries."""
    reader = FeatureReader(scene)
    curved = [
        f
        for f in reader.face_ids(0)
        if isinstance(reader.geometry(0, f).surface, (Cylinder, Cone))
    ]
    refs = feature_of(reader, (0, curved[nth]))
    return [reader.geometry(b, f) for b, f in refs]


def rows(points: FloatArray) -> list[FloatArray]:
    """The points split into rows (runs of equal height), in order."""
    z = np.round(points[:, 2], 6)
    cuts = np.flatnonzero(np.diff(z)) + 1
    return np.split(points, cuts)


def steps(row: FloatArray) -> FloatArray:
    """Counter-clockwise angle steps between consecutive points of a row."""
    a = np.arctan2(row[:, 1], row[:, 0])
    out: FloatArray = np.mod(np.diff(a), TAU)
    return out


def test_rings_go_all_the_way_round() -> None:
    scene = scene_of(lambda b: add_split_cylinder(b, 10, 20))
    points, normals, owner = sample_rings(feature(scene), 1.0, 0.0)
    split = rows(points)
    assert len(split) == 20
    heights = [float(r[0, 2]) for r in split]
    assert heights == sorted(heights)
    n = round(TAU * 10)
    for row in split:
        assert len(row) == n
        assert np.allclose(steps(row), TAU / n, atol=1e-9)
    assert np.allclose(np.hypot(points[:, 0], points[:, 1]), 10.0, atol=1e-9)
    radial = points.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.allclose(np.sum(normals * radial, axis=1), 1.0, atol=1e-9)
    assert set(owner.tolist()) == {0, 1}


def test_rings_ignore_the_frames() -> None:
    plain = scene_of(lambda b: add_split_cylinder(b, 10, 20))
    framed = scene_of(
        lambda b: add_split_cylinder(
            b,
            10,
            20,
            frames=(
                ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
                ((0, 0, 7), (0, 0, -1), (0, 1, 0)),
            ),
        )
    )
    a, na, _ = sample_rings(feature(plain), 1.0, 0.5)
    b, nb, _ = sample_rings(feature(framed), 1.0, 0.5)
    assert np.allclose(a, b, atol=1e-9)
    assert np.allclose(na, nb, atol=1e-9)


def test_the_first_face_sets_the_direction() -> None:
    framed = scene_of(
        lambda b: add_split_cylinder(
            b,
            10,
            20,
            frames=(
                ((0, 0, 20), (0, 0, -1), (1, 0, 0)),
                ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
            ),
        )
    )
    points, _, _ = sample_rings(feature(framed), 1.0, 0.0)
    split = rows(points)
    # The first face's z points down: rows go down, rings turn the other way.
    assert float(split[0][0, 2]) > float(split[-1][0, 2])
    assert np.allclose(steps(split[0][::-1]), TAU / len(split[0]), atol=1e-9)


def test_single_full_face_has_no_seam_gap() -> None:
    scene = scene_of(lambda b: add_cylinder(b, 10, 20))
    points, _, _ = sample_rings(feature(scene), 1.0, 2.0)
    split = rows(points)
    for row in split:
        assert np.allclose(steps(row), TAU / len(row), atol=1e-9)
    assert float(points[:, 2].min()) >= 2.0 - 1e-9
    assert float(points[:, 2].max()) <= 18.0 + 1e-9


def test_open_arc_starts_at_its_beginning() -> None:
    scene = scene_of(lambda b: add_split_cylinder(b, 10, 20, arc=math.pi))
    for nth in (0, 1):  # whichever half is picked first
        points, _, _ = sample_rings(feature(scene, nth), 1.0, 1.5)
        for row in rows(points):
            angles = np.arctan2(row[:, 1], row[:, 0])
            assert np.all(np.diff(angles) > 0)  # from the arc's start, no jump
            # Clear of the two straight edges bounding the missing section...
            assert math.hypot(row[0, 0] - 10, row[0, 1]) >= 1.5 - 1e-9
            assert math.hypot(row[-1, 0] + 10, row[-1, 1]) >= 1.5 - 1e-9
            # ...and no gap at the seam between the halves.
            assert np.allclose(np.diff(angles), TAU / round(TAU * 10), atol=1e-9)


def test_cone_rings() -> None:
    scene = scene_of(lambda b: add_split_cone(b, 10, 10))
    points, normals, _ = sample_rings(feature(scene), 1.0, 0.0)
    split = rows(points)
    counts = [len(r) for r in split]
    heights = [float(r[0, 2]) for r in split]
    # The cone's z points down, from the apex: rows go down, counts grow.
    assert heights == sorted(heights, reverse=True)
    assert counts == sorted(counts)
    assert counts[0] >= 1
    assert float(points[:, 2].max()) < 10.0
    for row in split:
        if len(row) > 1:
            assert np.allclose(steps(row[::-1]), TAU / len(row), atol=1e-9)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.all(normals[:, 2] > 0)  # out of the material, upwards


def test_ring_rejects_planes() -> None:
    scene = scene_of(lambda b: add_box(b))
    reader = FeatureReader(scene)
    face = reader.face_ids(0)[0]
    with pytest.raises(RenderError):
        sample_rings([reader.geometry(0, face)], 1.0, 0.0)


def test_cone_rings_ignore_the_frames() -> None:
    plain = scene_of(lambda b: add_split_cone(b, 10, 10))
    framed = scene_of(
        lambda b: add_split_cone(
            b,
            10,
            10,
            frames=(
                ((0, 0, 0), (0, 0, -1), (1, 0, 0)),
                ((0, 0, 4), (0, 0, -1), (0, 1, 0)),
            ),
        )
    )
    a, _, _ = sample_rings(feature(plain), 0.7, 0.3)
    b, _, _ = sample_rings(feature(framed), 0.7, 0.3)
    assert len(a) > 100
    assert np.allclose(a, b, atol=1e-9)


def test_a_single_full_face_starts_at_its_seam() -> None:
    scene = scene_of(lambda b: add_cylinder(b, 10, 20))  # seam along +X
    points, _, _ = sample_rings(feature(scene), 1.0, 0.0)
    for row in rows(points):
        first = math.atan2(row[0, 1], row[0, 0])
        assert first == pytest.approx(math.pi / len(row), abs=1e-9)
