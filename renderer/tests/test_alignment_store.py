"""Alignment inputs, resolving them against a scene, and their JSON file."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import step21

from step21_render.alignment import AlignmentError, Solved
from step21_render.alignment_store import (
    Alignment,
    DirectionInput,
    OriginInput,
    check_name,
    load_alignments,
    resolve,
    save_alignments,
    store_path,
)
from step21_render.features import FacePick, FeatureReader
from step21_render.scene import Scene, build_scene
from step21_render.settings import config_path

from render_support import Brep, add_box, add_cylinder


def write_model(tmp_path: Path) -> tuple[Path, Scene]:
    b = Brep()
    items = [
        add_box(b, (0, 0, 0), (10, 4, 6)),
        add_cylinder(b, 0.5, 2.0, at=(3, 1, 6)),
        add_cylinder(b, 0.5, 2.0, at=(7, 1, 6)),
    ]
    b.rep(items)
    text = b.text()
    path = tmp_path / "part.stp"
    path.write_text(text, encoding="ascii")
    return path, build_scene(step21.loads(text))


def face_of(
    scene: Scene, body: int, kind: str, normal: tuple[float, ...] | None = None
) -> FacePick:
    reader = FeatureReader(scene)
    b = scene.bodies[body]
    for face, (first, _) in b.face_ranges.items():
        c = b.mesh.positions[b.mesh.triangles[first][0]]
        pick = FacePick(body, face, (float(c[0]), float(c[1]), float(c[2])))
        f = reader.read(pick)
        if f.kind == kind and (normal is None or np.allclose(f.vector, normal)):
            return pick
    raise LookupError(kind)


def picked(scene: Scene) -> Alignment:
    top = face_of(scene, 0, "plane", (0, 0, 1))
    left, right = face_of(scene, 1, "cylinder"), face_of(scene, 2, "cylinder")
    return Alignment(
        "Picked",
        level=DirectionInput(source="pick", pick=top),
        rotate_axis="+X",
        rotate=DirectionInput(source="type", typed=(1.0, 0.0, 0.0)),
        origin=[
            OriginInput(source="pick", picks=[left, right]),
            OriginInput(source="pick", picks=[left, right]),
            OriginInput(source="pick", picks=[top]),
        ],
    )


def test_defaults() -> None:
    a = Alignment("A")
    assert a.level_axis == "+Z" and a.rotate_axis == "+X"
    assert a.level.typed == (0.0, 0.0, 1.0) and a.rotate.typed == (1.0, 0.0, 0.0)
    assert [o.source for o in a.origin] == ["step", "step", "step"]
    s = resolve(a, None)
    assert np.allclose(s.rotation, np.eye(3)) and np.allclose(s.origin, 0.0)


def test_resolve_picks(tmp_path: Path) -> None:
    _, scene = write_model(tmp_path)
    s = resolve(picked(scene), FeatureReader(scene))
    assert np.allclose(s.rotation, np.eye(3))
    # X', Y' at the midpoint of the cylinders' centres, Z' on the top face.
    assert np.allclose(s.origin, [5, 1, 6])


def test_resolve_rotate_by_angle_and_reverse() -> None:
    a = Alignment(
        "A",
        level=DirectionInput(typed=(0.0, 0.0, 1.0), reverse=True),
        rotate=DirectionInput(source="angle", angle=90.0),
        origin=[
            OriginInput(source="type", typed=1.0),
            OriginInput(),
            OriginInput(),
        ],
    )
    s = resolve(a, None)
    assert np.allclose(s.rotation[2], [0, 0, -1])
    assert np.linalg.det(s.rotation) == pytest.approx(1.0)
    assert np.allclose(s.rotation @ s.origin, [1, 0, 0])


def test_resolve_names_the_step(tmp_path: Path) -> None:
    _, scene = write_model(tmp_path)
    reader = FeatureReader(scene)
    top = face_of(scene, 0, "plane", (0, 0, 1))
    a = Alignment("A", level=DirectionInput(source="pick", pick=top, mode="axis"))
    with pytest.raises(AlignmentError, match=r"^Level: plane has no axis"):
        resolve(a, reader)
    a = Alignment("A", rotate=DirectionInput(typed=(0.0, 0.0, 2.0)))
    with pytest.raises(AlignmentError, match=r"^Rotate: .*parallel"):
        resolve(a, reader)
    a = Alignment("A", rotate_axis="-Z")
    with pytest.raises(AlignmentError, match=r"^Rotate: .*perpendicular"):
        resolve(a, reader)
    a = Alignment(
        "A", origin=[OriginInput(), OriginInput(source="pick"), OriginInput()]
    )
    with pytest.raises(AlignmentError, match=r"^Translate Y': no centre"):
        resolve(a, reader)
    surface = Alignment("A", level=DirectionInput(source="pick", pick=top))
    with pytest.raises(AlignmentError, match=r"^Level: no model"):
        resolve(surface, None)
    a = Alignment("A", level=DirectionInput(source="angle"))
    with pytest.raises(AlignmentError, match=r"^Level: "):
        resolve(a, reader)


def test_round_trip(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    reader = FeatureReader(scene)
    typed = Alignment(
        "Typed",
        level_axis="-Y",
        level=DirectionInput(typed=(0.0, 0.0, 1.0)),
        rotate=DirectionInput(source="angle", angle=30.0),
        origin=[OriginInput(source="type", typed=2.5), OriginInput(), OriginInput()],
    )
    alignments = [typed, picked(scene)]
    for a in alignments:
        a.solved = resolve(a, reader)
    written = save_alignments(path, alignments)
    assert written == store_path(path)
    assert written.parent == config_path().parent / "alignments"
    loaded, messages = load_alignments(path, reader)
    assert messages == []
    assert [a.name for a in loaded] == ["Typed", "Picked"]
    for before, after in zip(alignments, loaded, strict=True):
        assert after.review is False
        assert after.level == before.level and after.rotate == before.rotate
        assert after.origin == before.origin
        assert after.level_axis == before.level_axis
        assert before.solved is not None and after.solved is not None
        assert np.allclose(after.solved.rotation, before.solved.rotation)
        assert np.allclose(after.solved.origin, before.solved.origin)
    # Without a reader the stored numbers are taken as they are.
    plain, _ = load_alignments(path, None)
    assert plain[1].solved is not None and not plain[1].review


def test_missing_store_is_empty(tmp_path: Path) -> None:
    path, _ = write_model(tmp_path)
    assert load_alignments(path, None) == ([], [])


def test_changed_file_is_not_reused(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    a = Alignment("A")
    a.solved = resolve(a, None)
    save_alignments(path, [a])
    data = bytearray(path.read_bytes())
    data[-3] ^= 0x01
    path.write_bytes(bytes(data))
    assert load_alignments(path, FeatureReader(scene)) == ([], [])


def test_review_when_faces_moved(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    a = Alignment(
        "A", level=DirectionInput(source="pick", pick=FacePick(0, 999999, (0, 0, 0)))
    )
    a.solved = Solved(np.eye(3), np.zeros(3))
    save_alignments(path, [a])
    (loaded,), messages = load_alignments(path, FeatureReader(scene))
    assert loaded.review is True
    assert loaded.solved is not None and np.allclose(loaded.solved.rotation, np.eye(3))
    assert any("A" in m for m in messages)


def test_review_when_the_result_differs(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    a = Alignment("A")
    a.solved = Solved(np.eye(3), np.array([0.0, 0.0, 1.0]))  # not what resolves
    save_alignments(path, [a])
    (loaded,), _ = load_alignments(path, FeatureReader(scene))
    assert loaded.review is True


def _hostile(name: str) -> object:
    good: dict[str, Any] = {
        "name": "A",
        "level_axis": "+Z",
        "level": {
            "source": "type",
            "pick": None,
            "mode": "vector",
            "reverse": False,
            "typed": [0, 0, 1],
            "angle": 0,
        },
        "rotate_axis": "+X",
        "rotate": {
            "source": "type",
            "pick": None,
            "mode": "vector",
            "reverse": False,
            "typed": [1, 0, 0],
            "angle": 0,
        },
        "origin": [{"source": "step", "picks": [], "typed": 0}] * 3,
        "solved": {"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "origin": [0, 0, 0]},
    }
    match name:
        case "list":
            return [good]
        case "format":
            return {"format": 2, "alignments": [good]}
        case "nan":
            return {
                "format": 1,
                "alignments": [
                    {**good, "level": {**good["level"], "typed": [math.nan, 0, 1]}}
                ],
            }
        case "axis":
            return {"format": 1, "alignments": [{**good, "level_axis": "+W"}]}
        case "rotation":
            return {
                "format": 1,
                "alignments": [
                    {
                        **good,
                        "solved": {
                            "rotation": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                            "origin": [0, 0, 0],
                        },
                    }
                ],
            }
        case "many":
            return {"format": 1, "alignments": [good] * 10001}
        case "long-name":
            return {"format": 1, "alignments": [{**good, "name": "x" * 1_000_000}]}
        case "bool-as-number":
            return {
                "format": 1,
                "alignments": [
                    {**good, "level": {**good["level"], "typed": [True, 0, 1]}}
                ],
            }
        case "pick":
            return {
                "format": 1,
                "alignments": [
                    {
                        **good,
                        "level": {
                            **good["level"],
                            "pick": {"body": "0", "face": 1, "point": [0, 0, 0]},
                        },
                    }
                ],
            }
    raise ValueError(name)


@pytest.mark.parametrize(
    "case",
    [
        "text",
        "list",
        "format",
        "nan",
        "axis",
        "rotation",
        "many",
        "long-name",
        "bool-as-number",
        "pick",
    ],
)
def test_hostile_files_are_ignored(tmp_path: Path, case: str) -> None:
    path, _ = write_model(tmp_path)
    store = store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    content = "{not json" if case == "text" else json.dumps(_hostile(case))
    store.write_text(content, encoding="utf-8")
    before = store.read_bytes()
    alignments, messages = load_alignments(path, None)
    assert alignments == [] and len(messages) == 1
    assert store.read_bytes() == before


def test_names() -> None:
    for bad, taken in (("", []), ("   ", []), ("A", ["a"]), ("x" * 65, [])):
        with pytest.raises(AlignmentError):
            check_name(bad, taken)
    assert check_name("  B ", ["A"]) == "B"
    assert check_name("A", []) == "A"


def test_step_file_is_never_written(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    before, stamp = path.read_bytes(), os.stat(path).st_mtime_ns
    a = picked(scene)
    a.solved = resolve(a, FeatureReader(scene))
    save_alignments(path, [a])
    load_alignments(path, FeatureReader(scene))
    assert path.read_bytes() == before and os.stat(path).st_mtime_ns == stamp
