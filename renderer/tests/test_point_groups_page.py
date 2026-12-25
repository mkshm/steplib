"""Operation > Point groups: the page that builds the exporter's groups."""

from __future__ import annotations

from pathlib import Path

import pytest

from step21_render.features import FacePick, FeatureReader
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.panel import (
    InfoPanel,
    PointGroupsPage,
    ViewState,
    default_pages,
)
from step21_render.point_groups import PointGroup, load_groups
from step21_render.scene import Scene, load_scene
from step21_render.surfaces import Cylinder, Plane

from render_support import Brep, add_box, add_split_cylinder

TALL = Rect(0, 0, 900, 6000)
BOX, CYL = 0, 1


def write_model(tmp_path: Path) -> tuple[Path, Scene]:
    b = Brep()
    b.rep([add_box(b, (20, 0, 0), (30, 10, 10)), add_split_cylinder(b, 10, 20)])
    path = tmp_path / "part.stp"
    path.write_text(b.text())
    return path, load_scene(path)


def halves(scene: Scene) -> list[int]:
    reader = FeatureReader(scene)
    return [
        f
        for f in reader.face_ids(CYL)
        if isinstance(reader.geometry(CYL, f).surface, Cylinder)
    ]


def planes(scene: Scene) -> list[int]:
    reader = FeatureReader(scene)
    return [
        f
        for f in reader.face_ids(BOX)
        if isinstance(reader.geometry(BOX, f).surface, Plane)
    ]


def pick(body: int, face: int) -> FacePick:
    return FacePick(body, face, (0.0, 0.0, 0.0))


class Driver:
    """Builds a panel showing the page, frame by frame."""

    def __init__(self, page: PointGroupsPage, scene: Scene) -> None:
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
        self.frame()
        r = self.ui.widgets[key]
        _, actions = self.frame((r.x + r.w / 2, r.y + r.h / 2))
        return actions + self.frame()[1]

    def type(self, key: str, text: str) -> list[tuple[str, object]]:
        self.click(key)
        self.frame(keys=("end",) + ("backspace",) * 40, chars=text)
        _, actions = self.frame(keys=("enter",))
        return actions + self.frame()[1]

    def has(self, key: str) -> bool:
        self.frame()
        return key in self.ui.widgets

    def texts(self) -> str:
        self.frame()  # what the page shows now
        return "\n".join(self.page.lines)


def test_menu_lists_point_groups(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    pages = default_pages(scene, step_file=path)
    labels = [(p.menu, p.label()) for p in pages if p.menu == "Operation"]
    assert labels == [("Operation", "Point groups"), ("Operation", "Surface points")]


def test_pick_both_halves_and_save(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    assert ("pick", "groups") in d.click("groups:pick")
    first, second = halves(scene)
    page.picked(pick(CYL, second))
    assert page.faces() == [(CYL, second), (CYL, first)]
    assert "cylinder (2 faces)" in d.texts()
    assert ("pick", None) in d.click("groups:done")
    actions = d.click("groups:save")
    assert any(a == "point-groups" for a, _ in actions)
    stored, messages = load_groups(path)
    assert messages == [] and len(stored) == 1
    assert stored[0].features == [[(CYL, second), (CYL, first)]]
    assert stored[0].name == "Group 1"


def test_picking_a_half_again_removes_both(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    d.click("groups:pick")
    first, second = halves(scene)
    page.picked(pick(CYL, first))
    page.picked(pick(CYL, second))
    assert page.faces() == []


def test_a_face_moves_between_groups(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    top = planes(scene)[0]
    page = PointGroupsPage(scene, path)
    page.groups = [PointGroup("Bore A", 1.0, 0.0, [[(BOX, top)]])]
    d = Driver(page, scene)
    d.click("groups:add")
    d.click("groups:pick")
    assert page.taken() == [(BOX, top)]
    page.picked(pick(BOX, top))
    assert page.faces() == [(BOX, top)] and page.taken() == []
    assert f"#{top} moved from Bore A" in d.texts()
    d.click("groups:save")
    stored, _ = load_groups(path)
    assert stored[0].features == [] and stored[1].features == [[(BOX, top)]]


def test_up_and_down_reorder(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    page.groups = [PointGroup(n, 1.0) for n in "ABC"]
    d = Driver(page, scene)
    d.click("groups:item:2")
    d.click("groups:up")
    assert [g.name for g in page.groups] == ["A", "C", "B"] and page.selected == 1
    d.click("groups:item:0")
    d.click("groups:down")
    assert [g.name for g in page.groups] == ["C", "A", "B"]
    assert [g.name for g in load_groups(path)[0]] == ["C", "A", "B"]


def test_errors_block_save(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    page.groups = [PointGroup("Bore", 1.0)]
    d = Driver(page, scene)
    d.click("groups:add")
    d.type("groups:name", "bore")
    assert "Name" in page.errors
    d.click("groups:save")
    assert len(page.groups) == 1 and page.editing is not None
    d.type("groups:name", "Top")
    assert page.errors == {}
    spacing = page.editing.spacing
    d.type("groups:spacing-value", "nan")
    assert page.editing.spacing == spacing  # refused, the value kept
    d.type("groups:spacing-value", "0")
    assert "Spacing" in page.errors
    d.click("groups:save")
    assert len(page.groups) == 1


def test_typed_values_beyond_the_slider(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    d.type("groups:spacing-value", "0.0001")
    d.type("groups:offset-value", "500")
    assert page.editing is not None
    assert page.editing.spacing == pytest.approx(0.0001)
    assert page.editing.offset == pytest.approx(500)


def test_minimum_points_slider_and_field(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    assert page.editing is not None and page.editing.min_points == 0
    assert "off" in d.texts() or d.has("groups:min-points")
    d.click("groups:min-points")  # the track's middle
    assert page.editing.min_points == 25
    d.type("groups:min-points-value", "400")  # beyond the slider
    assert page.editing.min_points == 400
    d.type("groups:min-points-value", "2.6")
    assert page.editing.min_points == 3
    d.type("groups:min-points-value", "20000")
    assert "Minimum" in page.errors
    assert "the minimum points must be" in d.texts()
    d.type("groups:min-points-value", "1e300")
    assert "Minimum" in page.errors
    d.type("groups:min-points-value", "7")
    assert not page.errors
    page.picked(pick(BOX, planes(scene)[0]))
    d.click("groups:save")
    stored, _ = load_groups(path)
    assert stored[0].min_points == 7


def test_the_estimate_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import step21_render.gui.panel.point_groups_page as module

    path, scene = write_model(tmp_path)
    monkeypatch.setattr(module, "WARN_POINTS", 10)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    page.picked(pick(BOX, planes(scene)[0]))
    d.frame()
    assert "may take a while" in d.texts()


def test_remove_with_confirm(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    page.groups = [PointGroup("A", 1.0), PointGroup("B", 1.0)]
    d = Driver(page, scene)
    d.click("groups:item:0")
    d.click("groups:remove")
    d.click("groups:remove-no")
    assert len(page.groups) == 2
    d.click("groups:remove")
    d.click("groups:remove-yes")
    assert [g.name for g in page.groups] == ["B"]


def test_a_failed_save_is_reported(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)

    def broken(_: list[PointGroup]) -> None:
        raise OSError("disk full")

    page = PointGroupsPage(scene, path, save=broken)
    d = Driver(page, scene)
    d.click("groups:add")
    d.click("groups:save")
    assert "disk full" in d.texts()


def test_missing_faces_are_listed(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    page.groups = [PointGroup("Old", 1.0, 0.0, [[(BOX, 99999)]])]
    d = Driver(page, scene)
    d.click("groups:item:0")
    d.click("groups:edit")
    assert "#99999 missing" in d.texts()


def test_rebuild_keeps_the_editor(tmp_path: Path) -> None:
    path, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    d.click("groups:add")
    page.picked(pick(BOX, planes(scene)[0]))
    again = load_scene(path)
    page.rebuilt(again)
    assert page.scene is again and page.faces() == [(BOX, planes(scene)[0])]


def test_no_step_file(tmp_path: Path) -> None:
    _, scene = write_model(tmp_path)
    page = PointGroupsPage(scene, None)
    d = Driver(page, scene)
    assert "not stored" in d.texts()
    d.click("groups:add")
    d.click("groups:save")
    assert page.groups == [] and page.editing is not None


def test_a_bad_file_is_reported(tmp_path: Path) -> None:
    from step21_render.point_groups import store_path

    path, scene = write_model(tmp_path)
    store = store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("{not json")
    page = PointGroupsPage(scene, path)
    d = Driver(page, scene)
    assert "Point groups file ignored" in d.texts()


# --------------------------------------------------------------------------
# Review findings
# --------------------------------------------------------------------------
def test_the_loaded_scene_sets_size_and_unit(tmp_path: Path) -> None:
    from step21_render.scene import SceneStats

    path, scene = write_model(tmp_path)
    page = PointGroupsPage(Scene(name="part.stp", bodies=[], stats=SceneStats()), path)
    page.rebuilt(scene)
    fresh = PointGroupsPage(scene, path)
    assert page.diagonal == fresh.diagonal and page.unit == fresh.unit == "mm"
    assert page._new_group().spacing == fresh._new_group().spacing


def test_tiny_values_are_refused_not_crashing(tmp_path: Path) -> None:
    import json

    from step21_render.gui.panel import PointsPage
    from step21_render.point_groups import store_path

    path, scene = write_model(tmp_path)
    store = store_path(path)
    store.parent.mkdir(parents=True, exist_ok=True)
    feature = [[BOX, planes(scene)[0]]]
    store.write_text(
        json.dumps(
            {
                "format": 1,
                "groups": [
                    {"name": "A", "spacing": 1e-200, "offset": 0, "features": [feature]}
                ],
            }
        )
    )
    groups = PointGroupsPage(scene, path)
    points = PointsPage(scene, tmp_path, groups=groups)
    panel = InfoPanel(scene, [points, groups])
    panel.show(PointsPage)
    ui = Ui(UiInput(), 2)
    panel.build(ui, TALL, ViewState())  # no ZeroDivisionError
    assert "Save .xyz file" not in ui.widgets
    assert any("spacing" in line for line in points.lines)
    d = Driver(groups, scene)
    d.click("groups:item:0")
    d.click("groups:edit")
    assert "Spacing" in groups.errors
    d.type("groups:spacing-value", "1")
    d.type("groups:offset-value", "1e-12")
    assert "Offset" in groups.errors
    d.type("groups:offset-value", "0")
    assert groups.errors == {}


def test_unsaved_edits_block_the_export(tmp_path: Path) -> None:
    from step21_render.gui.panel import PointsPage

    path, scene = write_model(tmp_path)
    groups = PointGroupsPage(scene, path)
    groups.groups = [PointGroup("A", 1.0, 0.0, [[(BOX, planes(scene)[0])]])]
    points = PointsPage(scene, tmp_path, groups=groups)
    panel = InfoPanel(scene, [points])
    ui = Ui(UiInput(), 2)
    panel.build(ui, TALL, ViewState())
    assert "Save .xyz file" in ui.widgets
    groups._begin(PointGroup("B", 1.0), None)
    ui = Ui(UiInput(), 2)
    panel.build(ui, TALL, ViewState())
    assert "Save .xyz file" not in ui.widgets
    assert any("being edited" in line for line in points.lines)


def test_faceted_faces_can_be_grouped(tmp_path: Path) -> None:
    import step21

    from step21_render.points import sample_groups
    from step21_render.scene import build_scene

    b = Brep()
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    pts = [b.point(c) for c in corners]
    faces = []
    for tri in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
        loop = b.add("POLY_LOOP('',(" + ",".join(f"#{pts[i]}" for i in tri) + "))")
        bound = b.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        faces.append(b.add(f"FACE('',(#{bound}))"))
    shell = b.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
    b.rep([b.add(f"FACETED_BREP('tet',#{shell})")])
    scene = build_scene(step21.loads(b.text()))
    ids = FeatureReader(scene).face_ids(0)
    page = PointGroupsPage(scene, None)
    page._begin(PointGroup("g", 0.05), None)
    page.picked(pick(0, ids[0]))
    assert page.faces() == [(0, ids[0])]
    cloud = sample_groups(scene, [PointGroup("g", 0.05, 0.0, [[(0, i)] for i in ids])])
    assert len(cloud.points) > 0 and not cloud.failed
