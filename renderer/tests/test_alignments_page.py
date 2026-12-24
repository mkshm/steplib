"""Coordinate Systems > Alignments: building alignments in the panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import step21

from step21_render.alignment_store import Alignment, OriginInput, store_path
from step21_render.features import FacePick, FeatureReader
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.menu import Menu
from step21_render.gui.panel import InfoPanel, ViewState, default_pages
from step21_render.gui.panel.alignments_page import AlignmentsPage
from step21_render.scene import Scene, build_scene

from render_support import Brep, add_box, add_cylinder

TALL = Rect(0, 0, InfoPanel.width(2), 4000)


def write_model(tmp_path: Path) -> tuple[Path, Scene]:
    b = Brep()
    b.rep(
        [
            add_box(b, (0, 0, 0), (10, 4, 6)),
            add_cylinder(b, 0.5, 2.0, at=(3, 1, 6)),
            add_cylinder(b, 0.5, 2.0, at=(7, 1, 6)),
        ]
    )
    text = b.text()
    path = tmp_path / "part.stp"
    path.write_text(text, encoding="ascii")
    return path, build_scene(step21.loads(text))


def pick_of(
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


class Driver:
    """Builds a panel showing the page, frame by frame."""

    def __init__(self, page: AlignmentsPage, scene: Scene) -> None:
        self.page = page
        self.panel = InfoPanel(scene, [page])
        self.ui = self.frame()[0]

    def frame(
        self,
        mouse: tuple[float, float] | None = None,
        *,
        chars: str = "",
        keys: tuple[str, ...] = (),
    ) -> tuple[Ui, list[tuple[str, object]]]:
        ui = Ui(
            UiInput(mouse=mouse, clicked=mouse is not None, chars=chars, keys=keys), 2
        )
        actions = self.panel.build(ui, TALL, ViewState())
        self.ui = ui
        return ui, actions

    def click(self, key: str) -> list[tuple[str, object]]:
        self.frame()  # the layout as it is now
        r = self.ui.widgets[key]
        _, actions = self.frame((r.x + r.w / 2, r.y + r.h / 2))
        after = self.frame()[1]  # the page shows what the click changed
        return actions + after

    def type(self, key: str, text: str) -> list[tuple[str, object]]:
        self.click(key)
        self.frame(keys=("end",) + ("backspace",) * 40, chars=text)
        _, actions = self.frame(keys=("enter",))
        return actions + self.frame()[1]

    def texts(self) -> str:
        return "\n".join(self.page.lines)


def test_menu_lists_coordinate_systems(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    panel = InfoPanel(scene, default_pages(scene, step_file=path))
    assert Menu("Coordinate Systems", ("Alignments", "Matrix")) in panel.menus()


def test_add_level_rotate_translate_and_save(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    assert page.editing is not None and page.editing.name == "Alignment 1"
    top = pick_of(scene, 0, "plane", (0, 0, 1))
    left, right = pick_of(scene, 1, "cylinder"), pick_of(scene, 2, "cylinder")
    # 1 Level: +Z onto the top face.
    d.click("level:axis:+Z")
    assert ("pick", "level") in d.click("level:pick")
    page.picked(top)
    assert ("pick", None) in d.frame()[1]
    # 2 Rotate: +X onto a typed direction.
    d.click("rotate:axis:+X")
    d.click("rotate:type")
    d.type("rotate:i", "1")
    d.type("rotate:j", "0")
    d.type("rotate:k", "0")
    # 3 Translate: X' and Y' from both cylinders, Z' from the top face.
    for n in (0, 1):
        assert ("pick", f"origin:{n}") in d.click(f"origin:{n}:pick")
        page.picked(left)
        page.picked(right)
        assert ("pick", None) in d.click(f"origin:{n}:done")
    d.click("origin:2:pick")
    page.picked(top)
    d.click("origin:2:done")
    d.type("align:name", "Fixture")
    actions = d.click("align:save")
    saved = [v for name, v in actions if name == "alignments"]
    assert len(saved) == 1 and isinstance(saved[0], list)
    (a,) = saved[0]
    assert isinstance(a, Alignment) and a.name == "Fixture"
    assert a.solved is not None
    assert np.allclose(a.solved.rotation, np.eye(3))
    assert np.allclose(a.solved.origin, [5, 1, 6])
    assert store_path(path).exists()
    assert page.editing is None and [x.name for x in page.alignments] == ["Fixture"]
    # The values are shown in the alignment's coordinates.
    assert page.shown() is not None


def test_pick_mode_actions(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    assert ("pick", "level") in d.click("level:pick")
    assert page.waiting == "level"
    page.cancel_pick()
    assert page.waiting is None and ("pick", None) in d.frame()[1]
    d.click("level:pick")
    page.picked(pick_of(scene, 0, "plane", (1, 0, 0)))
    assert page.waiting is None
    assert page.editing is not None and page.editing.level.source == "pick"
    assert page.editing.level.pick is not None
    assert page.faces() == [(0, page.editing.level.pick.face)]
    # A pick while nothing waits is ignored.
    page.picked(pick_of(scene, 0, "plane", (0, 1, 0)))
    assert page.faces() == [(0, page.editing.level.pick.face)]


def test_picking_a_face_twice_for_an_axis_removes_it(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("origin:0:pick")
    left = pick_of(scene, 1, "cylinder")
    page.picked(left)
    page.picked(left)
    assert page.editing is not None and page.editing.origin[0].picks == []
    page.picked(left)
    d.click("origin:0:clear")
    assert page.editing.origin[0].picks == []


def test_page_shows_step_errors(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("level:pick")
    page.picked(pick_of(scene, 0, "plane", (0, 0, 1)))
    d.click("level:axis-mode")
    assert "Level: plane has no axis" in d.texts()
    assert page.errors
    before = list(page.alignments)
    assert not [a for a, _ in d.click("align:save") if a == "alignments"]
    assert page.alignments == before and page.editing is not None
    d.click("level:vector")
    assert not page.errors


def test_typed_values_and_angle(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("rotate:angle")
    d.type("rotate:deg", "90")
    d.type("origin:2:value", "-1.5")
    result = page.shown()
    assert result is not None
    assert np.allclose(result.rotation[0], [0, 1, 0])
    assert np.allclose(result.rotation @ result.origin, [0, 0, -1.5])
    assert page.editing is not None and page.editing.origin[2].source == "type"
    # A bad number is refused and the value kept.
    d.type("origin:2:value", "nan")
    assert page.editing.origin[2].typed == -1.5
    # Editing a picked direction's numbers makes it typed.
    d.click("level:pick")
    page.picked(pick_of(scene, 0, "plane", (1, 0, 0)))
    d.type("level:k", "1")
    assert page.editing.level.source == "type"
    assert page.editing.level.typed == pytest.approx((1.0, 0.0, 1.0))


def test_rotate_offers_only_perpendicular_axes(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    assert "rotate:axis:+Z" not in d.ui.widgets and "rotate:axis:-Z" not in d.ui.widgets
    assert "rotate:axis:+Y" in d.ui.widgets
    d.click("level:axis:+X")  # +X levelled: the rotate axis moves off X
    assert page.editing is not None and page.editing.rotate_axis[1] != "X"
    assert "rotate:axis:+X" not in d.ui.widgets


def test_default_names(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    page.alignments.append(Alignment("Alignment 1"))
    d = Driver(page, scene)
    d.click("align:add")
    assert page.editing is not None and page.editing.name == "Alignment 2"
    d.click("align:save")
    d.click("align:add")
    assert page.editing is not None and page.editing.name == "Alignment 3"
    # A name taken by another alignment cannot be saved.
    d.type("align:name", "alignment 1")
    assert "exists" in d.texts()
    assert not [a for a, _ in d.click("align:save") if a == "alignments"]


def test_edit_and_remove(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    for _ in range(2):
        d.click("align:add")
        d.click("align:save")
    assert [a.name for a in page.alignments] == ["Alignment 1", "Alignment 2"]
    d.click("align:item:0")
    d.click("align:edit")
    assert page.editing is not None and page.editing.name == "Alignment 1"
    d.type("origin:0:value", "4")
    d.click("align:cancel")
    assert page.alignments[0].origin[0].source == "step"  # cancel keeps it
    d.click("align:edit")
    d.type("origin:0:value", "4")
    d.click("align:save")
    assert page.alignments[0].origin[0] == OriginInput(source="type", typed=4.0)
    assert len(page.alignments) == 2
    d.click("align:item:1")
    d.click("align:remove")
    assert len(page.alignments) == 2  # asks first
    actions = d.click("align:remove-yes")
    assert [a.name for a in page.alignments] == ["Alignment 1"]
    assert ("alignments", page.alignments) in actions
    # Stored and read back.
    again = AlignmentsPage(scene, path)
    assert [a.name for a in again.alignments] == ["Alignment 1"]


def test_editor_survives_a_rebuild(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("level:pick")
    page.picked(pick_of(scene, 0, "plane", (0, 1, 0)))
    before = page.shown()
    rebuilt = build_scene(
        step21.loads(path.read_text(encoding="ascii")), quality="fine"
    )
    page.rebuilt(rebuilt)
    after = page.shown()
    assert before is not None and after is not None
    assert np.allclose(before.rotation, after.rotation)
    assert page.editing is not None


def test_without_a_path(tmp_path: Path) -> None:
    _, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, None)
    d = Driver(page, scene)
    assert "not stored" in d.texts()
    d.click("align:add")
    assert not [a for a, _ in d.click("align:save") if a == "alignments"]


def test_stored_messages_are_shown(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    store = store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("{broken", encoding="utf-8")
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    assert "Alignments file ignored" in d.texts()


# --------------------------------------------------------------------------
# Review findings
# --------------------------------------------------------------------------
def test_saved_alignments_are_judged_on_the_loaded_scene(tmp_path: Path) -> None:
    from step21_render.alignment_store import DirectionInput, resolve, save_alignments
    from step21_render.scene import SceneStats

    path, scene = write_model(tmp_path)
    a = Alignment(
        "A",
        level=DirectionInput(source="pick", pick=pick_of(scene, 0, "plane", (0, 1, 0))),
    )
    a.solved = resolve(a, FeatureReader(scene))
    save_alignments(path, [a])
    # The viewer builds the page while the file still loads (no bodies yet).
    page = AlignmentsPage(Scene(name="part.stp", bodies=[], stats=SceneStats()), path)
    page.rebuilt(scene)
    assert not page.alignments[0].review and page.messages == []


def test_reverse_then_type_keeps_the_direction(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("level:pick")
    page.picked(pick_of(scene, 0, "plane", (0, 0, 1)))
    d.click("level:reverse")
    before = page.shown()
    d.click("level:type")
    after = page.shown()
    assert before is not None and after is not None
    assert np.allclose(before.rotation[2], [0, 0, -1])
    assert np.allclose(after.rotation[2], before.rotation[2])


def test_choosing_another_source_ends_pick_mode(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("level:pick")
    assert ("pick", None) in d.click("level:type")
    assert page.waiting is None
    page.picked(pick_of(scene, 0, "plane", (0, 1, 0)))
    assert page.editing is not None and page.editing.level.source == "type"
    d.click("origin:0:pick")
    d.click("origin:0:step")
    assert page.waiting is None
    page.picked(pick_of(scene, 1, "cylinder"))
    assert page.editing.origin[0].source == "step"


def test_a_failed_save_is_reported_not_raised(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)

    def broken(_: list[Alignment]) -> None:
        raise OSError("disk full")

    page = AlignmentsPage(scene, path, save=broken)
    page.alignments.append(Alignment("A"))
    d = Driver(page, scene)
    d.click("align:item:0")
    d.click("align:remove")
    d.click("align:remove-yes")
    assert "disk full" in d.texts()
    d.click("align:add")
    d.click("align:save")
    assert "disk full" in d.texts()


def test_angle_names_its_zero_and_warns_when_poorly_defined(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = AlignmentsPage(scene, path)
    d = Driver(page, scene)
    d.click("align:add")
    d.click("rotate:angle")
    assert "0 deg: X' along STEP +X, projected" in d.texts()
    assert "poorly defined" not in d.texts()
    d.click("level:type")
    for key, text in (("level:i", "1"), ("level:j", "0"), ("level:k", "0.01")):
        d.type(key, text)
    assert "poorly defined" in d.texts()
    d.type("level:k", "0")
    assert "0 deg: X' along STEP +Y, projected" in d.texts()
