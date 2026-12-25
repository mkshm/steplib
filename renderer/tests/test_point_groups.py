"""Point groups: the model, its store and the faces of one feature."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import step21

from step21_render.features import FeatureReader
from step21_render.geometry import Frame
from step21_render.point_groups import (
    MAX_GROUPS,
    PointGroup,
    check_group,
    feature_of,
    load_groups,
    owner,
    same_surface,
    save_groups,
    store_path,
)
from step21_render.scene import Scene, build_scene
from step21_render.surfaces import Cone, Cylinder, Plane

from render_support import (
    Brep,
    add_box,
    add_cylinder,
    add_split_cone,
    add_split_cylinder,
)


def _step(tmp_path: Path) -> Path:
    path = tmp_path / "part.stp"
    path.write_text("ISO-10303-21; not really; END-ISO-10303-21;\n")
    return path


def _groups() -> list[PointGroup]:
    return [
        PointGroup("Bore A", 0.5, 0.25, [[(0, 12), (0, 14)], [(1, 7)]]),
        PointGroup("Top", 2.0, 0.0, [[(0, 3)]], min_points=12),
    ]


def test_round_trip(tmp_path: Path) -> None:
    step = _step(tmp_path)
    before = step.read_bytes()
    save_groups(step, _groups())
    loaded, messages = load_groups(step)
    assert loaded == _groups() and messages == []
    assert loaded[0].faces() == [(0, 12), (0, 14), (1, 7)]
    assert step.read_bytes() == before
    assert store_path(step).parent.name == "point-groups"


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_groups(_step(tmp_path)) == ([], [])


def _good() -> dict[str, Any]:
    return {
        "format": 1,
        "file": "part.stp",
        "groups": [
            {"name": "A", "spacing": 1.0, "offset": 0.0, "features": [[[0, 1]]]},
            {"name": "B", "spacing": 1.0, "offset": 0.0, "features": [[[0, 2]]]},
        ],
    }


def _bad(change: str) -> str:
    data = _good()
    g = data["groups"][0]
    match change:
        case "not json":
            return "{not json"
        case "format":
            data["format"] = 2
        case "groups":
            data["groups"] = {"a": 1}
        case "name":
            g["name"] = 5
        case "nan":
            return json.dumps(data).replace('"spacing": 1.0', '"spacing": NaN', 1)
        case "zero":
            g["spacing"] = 0
        case "negative":
            g["spacing"] = -1
        case "bool":
            g["spacing"] = True
        case "offset":
            g["offset"] = -1
        case "min text":
            g["min_points"] = "5"
        case "min fraction":
            g["min_points"] = 2.5
        case "min bool":
            g["min_points"] = True
        case "min negative":
            g["min_points"] = -1
        case "min huge":
            g["min_points"] = 10**6
        case "short ref":
            g["features"] = [[[1]]]
        case "text ref":
            g["features"] = [[["a", 2]]]
        case "bool ref":
            g["features"] = [[[True, 2]]]
        case "empty feature":
            g["features"] = [[]]
        case "many":
            data["groups"] = [
                {"name": f"G{i}", "spacing": 1.0, "offset": 0.0, "features": []}
                for i in range(MAX_GROUPS + 1)
            ]
        case "duplicate name":
            data["groups"][1]["name"] = "a"
        case "shared face":
            data["groups"][1]["features"] = [[[0, 1]]]
    return json.dumps(data)


@pytest.mark.parametrize(
    "change",
    [
        "not json",
        "format",
        "groups",
        "name",
        "nan",
        "zero",
        "negative",
        "bool",
        "offset",
        "min text",
        "min fraction",
        "min bool",
        "min negative",
        "min huge",
        "short ref",
        "text ref",
        "bool ref",
        "empty feature",
        "many",
        "duplicate name",
        "shared face",
    ],
)
def test_hostile_files_are_ignored(tmp_path: Path, change: str) -> None:
    step = _step(tmp_path)
    path = store_path(step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_bad(change))
    before = path.read_bytes()
    groups, messages = load_groups(step)
    assert groups == []
    assert len(messages) == 1
    assert messages[0].startswith("Point groups file ignored: ")
    assert path.read_bytes() == before


def test_the_good_file_loads(tmp_path: Path) -> None:
    step = _step(tmp_path)
    path = store_path(step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_good()))
    groups, messages = load_groups(step)
    assert [g.name for g in groups] == ["A", "B"] and messages == []


def test_check_group() -> None:
    good = PointGroup("Bore", 1.0, 0.5)
    assert check_group(good, ["Other"]) == {}
    assert set(check_group(PointGroup("  ", 1.0), [])) == {"Name"}
    assert set(check_group(PointGroup("bore", 1.0), ["Bore"])) == {"Name"}
    assert set(check_group(PointGroup("x" * 65, 1.0), [])) == {"Name"}
    assert set(check_group(PointGroup("A", 0.0), [])) == {"Spacing"}
    assert set(check_group(PointGroup("A", float("inf")), [])) == {"Spacing"}
    assert set(check_group(PointGroup("A", 1.0, -1.0), [])) == {"Offset"}
    assert set(check_group(PointGroup("A", 1.0, float("nan")), [])) == {"Offset"}
    assert "group" in check_group(PointGroup("bore", 1.0), ["Bore"])["Name"]


def test_owner() -> None:
    groups = _groups()
    assert owner(groups, (0, 14)) == 0
    assert owner(groups, (0, 3)) == 1
    assert owner(groups, (5, 5)) is None


# --------------------------------------------------------------------------
# Faces of one cylinder or cone
# --------------------------------------------------------------------------
def scene_of(build: Callable[[Brep], int | list[int]]) -> Scene:
    b = Brep()
    items = build(b)
    b.rep(items if isinstance(items, list) else [items])
    return build_scene(step21.loads(b.text()))


def _frame(o: tuple[float, ...], z: tuple[float, ...], x: tuple[float, ...]) -> Frame:
    zz = np.asarray(z, float) / np.linalg.norm(z)
    xx = np.asarray(x, float) - (np.asarray(x, float) @ zz) * zz
    xx /= np.linalg.norm(xx)
    return Frame(np.asarray(o, float), xx, np.cross(zz, xx), zz)


def test_same_surface() -> None:
    base = Cylinder(_frame((0, 0, 0), (0, 0, 1), (1, 0, 0)), 5.0)
    same = [
        Cylinder(_frame((0, 0, 7), (0, 0, -1), (0, 1, 0)), 5.0),
        Cylinder(_frame((0, 0, -3), (0, 0, 1), (1, 1, 0)), 5.0),
    ]
    other = [
        Cylinder(_frame((0, 0, 0), (0, 0, 1), (1, 0, 0)), 5.1),
        Cylinder(_frame((0.1, 0, 0), (0, 0, 1), (1, 0, 0)), 5.0),
        Cylinder(_frame((0, 0, 0), (0, 0.01, 1), (1, 0, 0)), 5.0),
        Cone(_frame((0, 0, 0), (0, 0, 1), (1, 0, 0)), 5.0, 0.3),
        Plane(_frame((0, 0, 0), (0, 0, 1), (1, 0, 0))),
    ]
    assert all(same_surface(base, s, 1e-9) for s in same)
    assert not any(same_surface(base, s, 1e-9) for s in other)
    cone = Cone(_frame((0, 0, 0), (0, 0, -1), (1, 0, 0)), 10.0, math.atan(1.0))
    # The same cone placed 4 lower (z points down): radius 14 there.
    shifted = Cone(_frame((0, 0, -4), (0, 0, -1), (0, 1, 0)), 14.0, math.atan(1.0))
    opened = Cone(_frame((0, 0, 20), (0, 0, 1), (1, 0, 0)), 10.0, math.atan(1.0))
    assert same_surface(cone, shifted, 1e-9)
    assert not same_surface(cone, opened, 1e-9)
    assert not same_surface(cone, Cone(cone.frame, 10.0, 0.7), 1e-9)


def _side_faces(scene: Scene, body: int = 0) -> list[int]:
    reader = FeatureReader(scene)
    return [
        f
        for f in scene.bodies[body].face_ranges
        if isinstance(reader.geometry(body, f).surface, (Cylinder, Cone))
    ]


@pytest.mark.parametrize(
    "frames",
    [
        None,
        (((0, 0, 0), (0, 0, 1), (1, 0, 0)), ((0, 0, 9), (0, 0, -1), (0, 1, 0))),
    ],
)
def test_feature_of_split_cylinder(frames: object) -> None:
    scene = scene_of(lambda b: add_split_cylinder(b, 10, 20, frames=frames))  # type: ignore[arg-type]
    first, second = _side_faces(scene)
    reader = FeatureReader(scene)
    assert feature_of(reader, (0, first)) == [(0, first), (0, second)]
    assert feature_of(reader, (0, second)) == [(0, second), (0, first)]
    plane = next(f for f in scene.bodies[0].face_ranges if f not in (first, second))
    assert feature_of(reader, (0, plane)) == [(0, plane)]


def test_feature_of_split_cone() -> None:
    frames = (((0, 0, 0), (0, 0, -1), (1, 0, 0)), ((0, 0, 4), (0, 0, -1), (0, 1, 0)))
    scene = scene_of(lambda b: add_split_cone(b, 10, 10, frames=frames))
    first, second = _side_faces(scene)
    assert feature_of(FeatureReader(scene), (0, first)) == [(0, first), (0, second)]


def test_feature_of_stays_in_its_body() -> None:
    scene = scene_of(
        lambda b: [add_split_cylinder(b, 10, 20), add_split_cylinder(b, 10, 20)]
    )
    first, second = _side_faces(scene, 0)
    found = feature_of(FeatureReader(scene), (0, first))
    assert found == [(0, first), (0, second)]
    assert all(body == 0 for body, _ in found)


def test_feature_of_unreadable_face_is_itself() -> None:
    scene = scene_of(lambda b: add_box(b))
    assert feature_of(FeatureReader(scene), (0, 999999)) == [(0, 999999)]


@pytest.mark.parametrize(
    "build",
    [
        lambda b: add_split_cylinder(b, 10, 20),
        lambda b: add_split_cylinder(b, 10, 20, arc=math.pi),
        lambda b: add_split_cylinder(
            b,
            10,
            20,
            frames=(
                ((0, 0, 5), (0, 0, -1), (0, 1, 0)),
                ((0, 0, -2), (0, 0, 1), (1, 1, 0)),
            ),
        ),
        lambda b: add_split_cone(b, 10, 10),
        lambda b: add_cylinder(b, 10, 20),
    ],
    ids=["split", "sector", "frames", "cone", "one-face"],
)
def test_split_builders_are_watertight(build: Callable[[Brep], int]) -> None:
    scene = scene_of(build)
    assert scene.stats.fallback_faces == 0
    check = scene.bodies[0].solid_check
    assert check is not None and check.watertight
    assert check.volume is not None and check.volume > 0


def _band(b: Brep, r: float, z0: float, z1: float) -> int:
    from render_support import real

    v0, v1 = b.vertex((r, 0, z0)), b.vertex((r, 0, z1))
    bottom = b.edge(v0, v0, b.circle((0, 0, z0), r))
    top = b.edge(v1, v1, b.circle((0, 0, z1), r))
    seam = b.line_edge(v0, v1, (r, 0, z0), (r, 0, z1))
    side = b.add(f"CYLINDRICAL_SURFACE('',#{b.axis((0, 0, 0))},{real(r)})")
    loop = b.loop([(bottom, True), (seam, True), (top, False), (seam, False)])
    return b.face(side, [loop])


def test_faces_apart_on_one_surface_are_separate_features() -> None:
    b = Brep()
    faces = [_band(b, 10, 0, 4), _band(b, 10, 6, 10)]
    b.rep([b.solid(faces)])
    scene = build_scene(step21.loads(b.text()))
    reader = FeatureReader(scene)
    first, second = reader.face_ids(0)
    assert feature_of(reader, (0, first)) == [(0, first)]
    assert feature_of(reader, (0, second)) == [(0, second)]


def test_check_group_bounds_by_model_size() -> None:
    assert set(check_group(PointGroup("A", 1e-200), [])) == {"Spacing"}
    assert set(check_group(PointGroup("A", 1e-4), [], diagonal=1000.0)) == {"Spacing"}
    assert check_group(PointGroup("A", 1e-2), [], diagonal=1000.0) == {}
    assert set(check_group(PointGroup("A", 1.0, 1e-5), [], diagonal=1000.0)) == {
        "Offset"
    }
    assert check_group(PointGroup("A", 1.0, 0.0), [], diagonal=1000.0) == {}


def test_older_files_have_no_minimum(tmp_path: Path) -> None:
    step = _step(tmp_path)
    path = store_path(step)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_good()))  # no "min_points"
    loaded, messages = load_groups(step)
    assert messages == [] and [g.min_points for g in loaded] == [0, 0]


@pytest.mark.parametrize(
    ("value", "ok"), [(0, True), (10_000, True), (10_001, False), (-1, False)]
)
def test_check_minimum_points(value: int, ok: bool) -> None:
    group = PointGroup("A", 1.0, 0.0, min_points=value)
    assert ("Minimum" not in check_group(group, [], 10.0)) == ok
