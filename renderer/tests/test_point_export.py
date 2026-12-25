"""Exporting point groups: order, per-group settings, missing faces."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import step21

from step21_render.features import FeatureReader
from step21_render.point_groups import PointGroup, feature_of
from step21_render.points import (
    PointJob,
    estimate_group,
    sample_groups,
    write_xyz,
)
from step21_render.scene import Scene, build_scene
from step21_render.surfaces import Cylinder, Plane

from render_support import Brep, add_box, add_split_cylinder

BOX = 0  # body index of the box (lo (20, 0, 0), hi (30, 10, 10))
CYL = 1  # of the split cylinder (r 10, h 20, about Z)


def model() -> Scene:
    b = Brep()
    b.rep([add_box(b, (20, 0, 0), (30, 10, 10)), add_split_cylinder(b, 10, 20)])
    return build_scene(step21.loads(b.text()))


def plane_face(scene: Scene, normal: tuple[float, float, float]) -> int:
    """The box face whose plane normal (out of the box) is `normal`."""
    reader = FeatureReader(scene)
    for f in reader.face_ids(BOX):
        g = reader.geometry(BOX, f)
        if isinstance(g.surface, Plane):
            n = g.surface.frame.z * (1 if g.same_sense else -1)
            if np.allclose(n, normal):
                return f
    raise AssertionError(normal)


def cylinder(scene: Scene) -> list[tuple[int, int]]:
    reader = FeatureReader(scene)
    side = next(
        f
        for f in reader.face_ids(CYL)
        if isinstance(reader.geometry(CYL, f).surface, Cylinder)
    )
    return feature_of(reader, (CYL, side))


def on_box_top(p: np.ndarray) -> np.ndarray:
    return (
        (np.abs(p[:, 2] - 10) < 1e-9) & (p[:, 0] >= 20 - 1e-9) & (p[:, 0] <= 30 + 1e-9)
    )


def on_cylinder(p: np.ndarray) -> np.ndarray:
    near: np.ndarray = np.abs(np.hypot(p[:, 0], p[:, 1]) - 10) < 1e-9
    return near


def test_groups_are_written_in_order(tmp_path: Path) -> None:
    scene = model()
    top = PointGroup("Top", 1.0, 0.0, [[(BOX, plane_face(scene, (0, 0, 1)))]])
    bore = PointGroup("Bore", 1.0, 0.0, [cylinder(scene)])
    for groups in ([top, bore], [bore, top]):
        cloud = sample_groups(scene, groups)
        assert len(cloud.counts) == 2 and sum(cloud.counts) == len(cloud.points)
        path = tmp_path / "out.xyz"
        write_xyz(path, cloud)
        data = np.loadtxt(path)
        first, rest = data[: cloud.counts[0], :3], data[cloud.counts[0] :, :3]
        if groups[0] is top:
            assert on_box_top(first).all() and on_cylinder(rest).all()
        else:
            assert on_cylinder(first).all() and on_box_top(rest).all()


def test_features_in_pick_order() -> None:
    scene = model()
    picks = [(0, 0, 1), (1, 0, 0), (0, 0, -1)]
    group = PointGroup("Box", 1.0, 0.0, [[(BOX, plane_face(scene, n))] for n in picks])
    cloud = sample_groups(scene, [group])
    p = cloud.points
    blocks = [p[:, 2] > 10 - 1e-9, p[:, 0] > 30 - 1e-9, p[:, 2] < 1e-9]
    labels = np.select(blocks, [0, 1, 2], -1)
    assert (labels >= 0).all()
    assert (np.diff(labels) >= 0).all()  # all of the first, then the second...
    assert set(labels.tolist()) == {0, 1, 2}


def test_ungrouped_faces_are_left_out() -> None:
    scene = model()
    group = PointGroup("Bore", 1.0, 0.0, [cylinder(scene)])
    cloud = sample_groups(scene, [group])
    assert len(cloud.points) > 0 and on_cylinder(cloud.points).all()


def test_rings_in_the_export() -> None:
    scene = model()
    cloud = sample_groups(scene, [PointGroup("Bore", 1.0, 0.0, [cylinder(scene)])])
    p = cloud.points
    n = round(2 * math.pi * 10)
    assert len(p) == 20 * n
    first_ring = p[:n]
    assert np.allclose(first_ring[:, 2], first_ring[0, 2])
    angles = np.mod(
        np.diff(np.arctan2(first_ring[:, 1], first_ring[:, 0])), 2 * math.pi
    )
    assert np.allclose(angles, 2 * math.pi / n, atol=1e-9)


def test_per_group_settings() -> None:
    scene = model()
    fine = PointGroup("Fine", 0.5, 0.0, [[(BOX, plane_face(scene, (0, 0, 1)))]])
    coarse = PointGroup("Coarse", 1.0, 2.0, [[(BOX, plane_face(scene, (0, 0, -1)))]])
    cloud = sample_groups(scene, [fine, coarse])
    assert cloud.counts[0] == 400  # 10 x 10 at 0.5
    bottom = cloud.points[cloud.counts[0] :]
    assert len(bottom) > 0
    x, y = bottom[:, 0], bottom[:, 1]
    clearance = np.minimum.reduce([x - 20, 30 - x, y, 10 - y])
    assert float(clearance.min()) >= 2.0 - 1e-9


def test_missing_faces_are_counted() -> None:
    scene = model()
    group = PointGroup("Gone", 1.0, 0.0, [[(9, 1)], [(BOX, 99999)]])
    cloud = sample_groups(scene, [group])
    assert cloud.missing == 2 and cloud.counts == [0] and len(cloud.points) == 0


def test_normals_point_out_of_the_material() -> None:
    scene = model()
    cloud = sample_groups(scene, [PointGroup("Bore", 1.0, 0.0, [cylinder(scene)])])
    radial = cloud.points * [1, 1, 0]
    assert (np.sum(cloud.normals * radial, axis=1) > 0).all()
    assert cloud.unverified == 0


def test_estimate_group() -> None:
    scene = model()
    group = PointGroup("Top", 0.5, 0.0, [[(BOX, plane_face(scene, (0, 0, 1)))]])
    assert estimate_group(scene, group) == 400


def test_point_job_writes_the_groups(tmp_path: Path) -> None:
    scene = model()
    groups = [PointGroup("Bore", 1.0, 0.0, [cylinder(scene)])]
    job = PointJob(tmp_path / "out.xyz", groups)
    job.start(scene)
    job.wait(60)
    assert job.status == "done" and job.cloud is not None
    assert len(np.loadtxt(job.path)) == len(job.cloud.points) > 0


def test_estimate_saturates() -> None:
    scene = model()
    group = PointGroup("Top", 1e-200, 0.0, [[(BOX, plane_face(scene, (0, 0, 1)))]])
    assert estimate_group(scene, group) >= 10**18


def test_minimum_points_on_a_face_smaller_than_the_spacing() -> None:
    scene = model()
    top = [(BOX, plane_face(scene, (0, 0, 1)))]  # 10 x 10
    alone = sample_groups(scene, [PointGroup("T", 20.0, 0.0, [top])])
    assert len(alone.points) == 1  # centred, one spacing being wider than the face
    cloud = sample_groups(scene, [PointGroup("T", 20.0, 0.0, [top], min_points=9)])
    assert len(cloud.points) >= 9 and on_box_top(cloud.points).all()
    assert cloud.denser == 1 and cloud.short == 0 and cloud.empty_faces == 0
    # The points stay a regular grid, a spacing apart.
    p = cloud.points[:, :2]
    gaps = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(gaps, np.inf)
    assert np.allclose(gaps.min(axis=1), gaps.min())


def test_minimum_points_inside_the_offset() -> None:
    scene = model()
    top = [(BOX, plane_face(scene, (0, 0, 1)))]
    # An offset of 6 leaves no room on a 10 x 10 face: it is halved for 4.
    plain = sample_groups(scene, [PointGroup("T", 1.0, 6.0, [top])])
    assert len(plain.points) == 0
    cloud = sample_groups(scene, [PointGroup("T", 1.0, 6.0, [top], min_points=4)])
    p = cloud.points
    assert len(p) >= 4 and cloud.denser == 1 and cloud.short == 0
    clearance = np.minimum.reduce([p[:, 0] - 20, 30 - p[:, 0], p[:, 1], 10 - p[:, 1]])
    assert float(clearance.min()) >= 3.0 - 1e-9  # the offset halved once


def test_minimum_points_met_already_changes_nothing() -> None:
    scene = model()
    top = [(BOX, plane_face(scene, (0, 0, 1)))]
    a = sample_groups(scene, [PointGroup("T", 1.0, 0.0, [top])])
    b = sample_groups(scene, [PointGroup("T", 1.0, 0.0, [top], min_points=100)])
    assert np.array_equal(a.points, b.points) and b.denser == 0


def test_minimum_points_on_a_ring_feature() -> None:
    scene = model()
    feature = cylinder(scene)
    coarse = sample_groups(scene, [PointGroup("B", 40.0, 0.0, [feature])])
    cloud = sample_groups(scene, [PointGroup("B", 40.0, 0.0, [feature], min_points=30)])
    assert len(cloud.points) > len(coarse.points) and on_cylinder(cloud.points).all()
    assert cloud.short == 0
    # Each half got its 30, and the rings are still even all the way round.
    for half in (cloud.points[:, 1] >= 0, cloud.points[:, 1] < 0):
        assert half.sum() >= 30
    ring = cloud.points[np.isclose(cloud.points[:, 2], cloud.points[0, 2])]
    steps = np.mod(np.diff(np.arctan2(ring[:, 1], ring[:, 0])), 2 * math.pi)
    assert np.allclose(steps, steps[0])


def test_minimum_points_gives_up_past_the_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import step21_render.points as points

    monkeypatch.setattr(points, "MAX_CANDIDATES", 10)
    scene = model()
    top = [(BOX, plane_face(scene, (0, 0, 1)))]
    cloud = sample_groups(scene, [PointGroup("T", 20.0, 0.0, [top], min_points=50)])
    assert cloud.denser == 1 and cloud.short == 1 and len(cloud.points) < 50


def test_estimate_counts_the_minimum() -> None:
    scene = model()
    top = [(BOX, plane_face(scene, (0, 0, 1)))]
    assert estimate_group(scene, PointGroup("T", 20.0, 0.0, [top])) == 0
    assert estimate_group(scene, PointGroup("T", 20.0, 0.0, [top], min_points=9)) == 9


def test_grids_are_refused_before_they_are_built() -> None:
    from step21_render.points import TooManyPoints, sample_face, sample_rings

    scene = model()
    reader = FeatureReader(scene)
    g = reader.geometry(BOX, plane_face(scene, (0, 0, 1)))  # 10 x 10
    assert len(sample_face(g.surface, g.loops, g.same_sense, 1.0, most=100)[0]) == 100
    with pytest.raises(TooManyPoints):
        sample_face(g.surface, g.loops, g.same_sense, 1.0, most=99)
    with pytest.raises(TooManyPoints):  # refused on the rows' estimate alone
        sample_face(g.surface, g.loops, g.same_sense, 1e-6, most=1000)
    rings = [reader.geometry(b, f) for b, f in cylinder(scene)]
    with pytest.raises(TooManyPoints):
        sample_rings(rings, 1.0, 0.0, most=10)
    with pytest.raises(TooManyPoints):  # too many rows
        sample_rings(rings, 1e-3, 0.0, most=1000)


def test_the_ring_cap_counts_the_whole_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    import step21_render.points as points

    built: list[int] = []
    real = points.sample_rings

    def counting(*args: object, **kwargs: object) -> object:
        out = real(*args, **kwargs)  # type: ignore[arg-type]
        built.append(len(out[0]))
        return out

    monkeypatch.setattr(points, "MAX_CANDIDATES", 200)
    monkeypatch.setattr(points, "sample_rings", counting)
    scene = model()
    cloud = sample_groups(
        scene, [PointGroup("B", 40.0, 0.0, [cylinder(scene)], min_points=500)]
    )
    assert cloud.short == 2 and built and max(built[1:], default=0) <= 200
