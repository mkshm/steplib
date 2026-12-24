"""The menu bar and the panel's pages, driven with synthetic input."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from step21_render import (
    Annotation,
    GLUnavailableError,
    Highlight,
    SavedView,
    Scene,
    SceneStats,
)
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui import widgets as w
from step21_render.gui.fonts.bitmap import BitmapFont
from step21_render.gui.panel import (
    DisplayPage,
    Frame,
    InfoPanel,
    MeshPage,
    ModelPage,
    PmiPage,
    SavedViewsPage,
    SectionViewsPage,
    SettingsPage,
    ViewState,
    default_pages,
)
from step21_render.settings import Settings
from step21_render.summary import GeometrySummary

SIZE = Rect(0, 0, InfoPanel.width(2), 900)


def _annotation(name: str, step_id: int, *semantics: str, **kw: object) -> Annotation:
    return Annotation(
        name,
        step_id,
        (0.0, 0.0, 0.0),
        np.zeros((1, 2, 3)),
        np.empty((0, 3, 3)),
        semantics=semantics,
        **kw,  # type: ignore[arg-type]
    )


def _view(name: str, *ids: int) -> SavedView:
    z = np.zeros(3)
    return SavedView(name, 1, z, z, z, 1.0, 1.0, True, frozenset(ids))


@pytest.fixture
def scene() -> Scene:
    tol = _annotation(
        "Flatness.1", 11, "FLATNESS_TOLERANCE", applies_to=Highlight(frozenset({1}))
    )
    size = _annotation("Size.1", 12, "DIMENSIONAL_SIZE", hidden=True)
    note = _annotation("", 13)
    many = [
        _annotation(f"Note.{i}", 100 + i, applies_to=Highlight(frozenset({1})))
        for i in range(60)
    ]
    return Scene(
        "part.stp",
        [],
        SceneStats(annotations=63, hidden_annotations=1, linked_annotations=61),
        annotations=[tol, size, note, *many],
        views=[_view("MBD_A", 11), _view("MBD_B", 12)],
        geometry=GeometrySummary(faces=1, face_types={1: "plane"}),
    )


def _show[T](panel: InfoPanel, kind: type[T]) -> T:
    found = panel.show(kind)
    assert found is not None
    return found


def frame(
    panel: InfoPanel,
    state: ViewState | None = None,
    *,
    click: str | None = None,
    scroll: float = 0.0,
    mouse: tuple[float, float] | None = None,
    size: Rect = SIZE,
) -> tuple[Ui, list[tuple[str, object]]]:
    """One frame; with `click`, a second one clicking that widget's centre."""
    state = state or ViewState()
    ui = Ui(UiInput(mouse=mouse, scroll=scroll), 2)
    actions = panel.build(ui, size, state)
    if click is None:
        return ui, actions
    r = ui.widgets[click]
    ui = Ui(UiInput(mouse=(r.x + r.w / 2, r.y + r.h / 2), clicked=True), 2)
    return ui, panel.build(ui, size, state)


BAR = Rect(0, 0, 1200, 28)


def menu_frame(
    panel: InfoPanel,
    *,
    click: str | None = None,
    mouse: tuple[float, float] | None = None,
) -> tuple[Ui, bool, UiInput]:
    """One menu bar frame; with `click`, a second one clicking that widget."""
    inp = UiInput(mouse=mouse)
    ui = Ui(inp, 2)
    chosen = panel.build_menu(ui, BAR)
    if click is None:
        return ui, chosen, inp
    r = ui.widgets[click]
    inp = UiInput(mouse=(r.x + r.w / 2, r.y + r.h / 2), clicked=True)
    ui = Ui(inp, 2)
    return ui, panel.build_menu(ui, BAR), inp


def test_menus_choose_pages(scene: Scene) -> None:
    panel = InfoPanel(scene)
    assert [(m.title, m.items) for m in panel.menus()] == [
        (
            "STEP Info",
            (
                "Model",
                "PMI (63)",
                "Mesh / watertight",
                "Saved views (2)",
                "Section views (0)",
            ),
        ),
        ("Operation", ("Point groups", "Surface points")),
        ("Coordinate Systems", ("Alignments", "Matrix")),
        ("Settings", ("Tessellation and watertight", "Display")),
    ]
    ui, chosen, _ = menu_frame(panel)
    assert not chosen and panel.bar.open is None
    assert {"menu:STEP Info", "menu:Settings"} <= set(ui.widgets)
    ui, chosen, inp = menu_frame(panel, click="menu:Settings")
    assert not chosen and panel.bar.open == 3 and not inp.clicked
    assert "menu:Settings/Display" in ui.widgets and inp.mouse is None  # covered
    ui, chosen, _ = menu_frame(panel, click="menu:Settings/Display")
    assert chosen and panel.bar.open is None
    assert isinstance(panel.pages[panel.page], DisplayPage)
    # Open, then hover the other title: it opens instead.
    _, _, _ = menu_frame(panel, click="menu:Settings")
    r = ui.widgets["menu:STEP Info"]
    ui, _, _ = menu_frame(panel, mouse=(r.x + 2, r.y + 2))
    assert panel.bar.open == 0 and "menu:STEP Info/PMI (63)" in ui.widgets
    ui, chosen, _ = menu_frame(panel, click="menu:STEP Info/PMI (63)")
    assert chosen and isinstance(panel.pages[panel.page], PmiPage)
    # A click on an open title closes it; a click elsewhere closes it too
    # and is consumed.
    menu_frame(panel, click="menu:STEP Info")
    menu_frame(panel, click="menu:STEP Info")
    assert panel.bar.open is None
    menu_frame(panel, click="menu:STEP Info")
    inp = UiInput(mouse=(900.0, 600.0), clicked=True)
    assert not panel.build_menu(Ui(inp, 2), BAR)
    assert panel.bar.open is None and not inp.clicked and inp.mouse is not None
    # Over the bar the cursor is hidden from what lies under it.
    _, _, inp = menu_frame(panel, mouse=(5.0, 5.0))
    assert inp.mouse is None


def test_pages_title_and_close(scene: Scene) -> None:
    panel = InfoPanel(scene)
    ui, actions = frame(panel)
    assert actions == [] and panel.page == 0 and not panel.redraw
    assert len(ui.vertices()) > 1000  # the report's text
    _, actions = frame(panel, click="close")
    assert actions == [("panel", False)]


@pytest.mark.parametrize(
    "kind", [ModelPage, PmiPage, MeshPage, SavedViewsPage, DisplayPage]
)
def test_scrolling_past_the_end_does_not_move_the_content(
    scene: Scene,
    kind: type[ModelPage | PmiPage | MeshPage | SavedViewsPage | DisplayPage],
) -> None:
    """No frame is drawn scrolled too far, to be put right by the next."""
    panel = InfoPanel(scene)
    page = _show(panel, kind)
    short = Rect(0, 0, SIZE.w, 120)
    wheel = {"mouse": (50.0, 118.0), "size": short}
    frame(panel, **wheel)  # type: ignore[arg-type]
    for steps in (-100.0, -1.0, -3.0, -0.2):
        ui, _ = frame(panel, scroll=steps, **wheel)  # type: ignore[arg-type]
        assert not panel.redraw
        still, _ = frame(panel, **wheel)  # type: ignore[arg-type]
        assert np.array_equal(ui.vertices(), still.vertices())
    assert kind is PmiPage or page.scroll.offset > 0


def test_empty_sections_and_scrolling(scene: Scene) -> None:
    scene.stats.unsupported["VECTOR"] += 1
    panel = InfoPanel(scene)  # its Surfaces/Edge curves sections are empty
    view = _show(panel, DisplayPage)
    short = Rect(0, 0, SIZE.w, 300)  # the Display page is taller than this
    frame(panel, scroll=-100, mouse=(50, 200), size=short)  # far down: clamped
    most = view.scroll.offset
    assert most > 0 and panel.redraw  # the first frame overshot
    frame(panel, scroll=-1, mouse=(50, 200), size=short)
    assert view.scroll.offset == most
    frame(panel, scroll=2, mouse=(50, 200), size=short)
    assert view.scroll.offset < most
    frame(panel, scroll=100, mouse=(50, 200), size=short)
    assert view.scroll.offset == 0
    frame(panel, scroll=-1, mouse=(SIZE.w + 50, 200), size=short)  # not over it
    assert view.scroll.offset == 0


def test_pmi_list_selection_filter_and_reveal(scene: Scene) -> None:
    panel = InfoPanel(scene)
    pmi = _show(panel, PmiPage)
    tol, size, _note = scene.annotations[:3]
    ui, _ = frame(panel)
    assert {"pmi:11", "pmi:12", "pmi:13", "kind", "Clear"} <= set(ui.widgets)
    assert "pmi:159" not in ui.widgets  # below the fold
    _, actions = frame(panel, click="pmi:12")
    assert actions == [("select", size)]
    selected = ViewState(selected=size, hover=tol)
    _, actions = frame(panel, selected, click="pmi:12")
    assert actions == [("select", None)]  # a second click deselects
    _, actions = frame(panel, selected, click="Clear")
    assert actions == [("select", None)]
    _, actions = frame(panel, click="Clear")
    assert actions == []  # nothing to clear

    # The filter cycles through the kinds present, then back to all.
    assert pmi.kinds == [None, "geometric tolerance", "note", "size dimension"]
    frame(panel, click="kind")
    assert panel.redraw
    ui, _ = frame(panel)
    assert {k for k in ui.widgets if k.startswith("pmi:")} == {"pmi:11"}
    for _ in range(3):
        frame(panel, click="kind")
    assert pmi.kind == 0

    # Selected in the 3D view: the PMI page opens, scrolled to the row.
    panel.page, pmi.kind = 0, 1
    last = scene.annotations[-1]
    panel.reveal(last)
    assert panel.pages[panel.page] is pmi and pmi.kind == 0
    ui, _ = frame(panel, ViewState(selected=last))
    assert f"pmi:{last.step_id}" in ui.widgets and pmi.scroll.offset > 0
    panel.reveal(None)  # a click on empty space changes nothing
    pmi.kind = 1
    panel.reveal(tol)  # its kind is the filter: kept
    assert pmi.kind == 1
    panel.reveal(_annotation("stranger", 999))
    assert pmi.kind == 0
    frame(panel)  # not in the list: nothing to scroll to


def test_display_controls(scene: Scene) -> None:
    panel = InfoPanel(scene)
    panel.show(DisplayPage)
    state = ViewState(edges=True, pmi=False, ortho=False, saved=1)
    expected: dict[str, tuple[str, object]] = {
        "Edges": ("edges", False),
        "PMI": ("pmi", True),
        "Origin (X red, Y green, Z blue)": ("origin", False),
        "Orthographic": ("ortho", True),
        "Top": ("view", "top"),
        "Fit": ("fit", None),
        "Save screenshot": ("screenshot", None),
    }
    for key, action in expected.items():
        _, actions = frame(panel, state, click=key)
        assert actions == [action], key


def test_saved_views_page(scene: Scene) -> None:
    panel = InfoPanel(scene)
    page = _show(panel, SavedViewsPage)
    assert page.label() == "Saved views (2)"
    for state, key, action in (
        (ViewState(saved=1), "saved:0", ("saved", None)),
        (ViewState(), "saved:1", ("saved", 0)),
        (ViewState(saved=0), "saved:1", ("saved", None)),  # a second click
        (ViewState(), "saved:2", ("saved", 1)),
    ):
        _, actions = frame(panel, state, click=key)
        assert actions == [action], key
    ui, _ = frame(panel, ViewState(saved=1))
    assert "Section" not in ui.widgets  # MBD_B does not cut
    _, actions = frame(panel, ViewState(), click="saved:0")
    assert actions == []  # already the default
    scene.views = []
    ui, _ = frame(panel)
    assert page.label() == "Saved views (0)" and "saved:1" not in ui.widgets
    _show(panel, SectionViewsPage)
    frame(panel)


def test_settings_page(scene: Scene, tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    pages = default_pages(scene, Settings(), path, ["sag: 'x' is not a number"])
    panel = InfoPanel(scene, pages)
    page = _show(panel, SettingsPage)
    ui, _ = frame(panel)
    assert "Apply and re-tessellate" in ui.widgets  # drawn, but disabled
    _, actions = frame(panel, click="Apply and re-tessellate")
    assert actions == []
    frame(panel, click="Fine")
    assert page.draft == Settings.preset("fine")
    frame(panel, click="sag:+")
    assert page.draft.sag == 2.5e-4 and page.draft.quality() is None
    frame(panel, click="angle:-")
    assert page.draft.angle == 5.0
    frame(panel, click="max_segments:+")
    assert page.draft.max_segments == 1024
    for _ in range(6):
        frame(panel, click="weld:-")
    assert page.draft.weld == 0.0  # the bottom of the ladder: "-" disabled
    _, actions = frame(panel, click="Apply and re-tessellate")
    assert actions == [("settings", page.draft)]
    frame(panel, click="Revert")
    assert page.draft == page.applied == Settings()
    frame(panel, click="Draft")
    frame(panel, click="Defaults")
    assert page.draft == Settings()
    ui, _ = frame(panel)
    assert "Defaults" in ui.widgets  # disabled now
    page.applied = Settings.preset("fine")
    frame(panel, click="Defaults")
    assert page.draft == Settings()


def test_settings_page_keeps_meshes_only_when_asked(scene: Scene) -> None:
    from step21_render.cache import BuiltItems, MeshCache, usage

    MeshCache(b"a file").store({}, BuiltItems())
    panel = InfoPanel(scene, default_pages(scene, Settings()))
    page = _show(panel, SettingsPage)
    assert page.draft.cache_meshes is False
    frame(panel, click="No")
    assert page.draft == page.applied
    frame(panel, click="Yes")
    _, actions = frame(panel, click="Apply")  # the meshes stay as they are
    assert actions == [("settings", Settings(cache_meshes=True))]
    frame(panel, click="Draft")
    ui, _ = frame(panel)
    assert page.draft.cache_meshes and "Apply" not in ui.widgets
    assert usage()[0] == 1
    frame(panel, click="Delete kept meshes")
    assert usage()[0] == 0
    _, actions = frame(panel, click="Delete kept meshes")  # disabled now
    assert actions == []


def test_settings_ladders() -> None:
    from step21_render.gui.panel.settings_page import ANGLE, WELD, step

    assert step(ANGLE, 15.0, 1) == 20.0 and step(ANGLE, 15.0, -1) == 12.5
    assert step(ANGLE, 16.0, -1) == 15.0 and step(ANGLE, 16.0, 1) == 20.0
    assert step(ANGLE, 60.0, 1) == 60.0 and step(WELD, 0.0, -1) == 0.0
    assert step(WELD, 0.0, 1) == 1e-9


def test_mesh_page(scene: Scene) -> None:
    from step21_render.mesh import TriangleMesh
    from step21_render.scene import Body

    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    z = np.zeros((4, 3))
    tetra = TriangleMesh(p, z, z, t)
    sheet = TriangleMesh(p, z, z, t[:1])
    scene.bodies = [
        Body("tetra", 1, "solid", True, tetra, np.empty((0, 2, 3))),
        Body("tetra", 1, "solid", True, tetra, np.empty((0, 2, 3))),
        Body("", 2, "shell", False, sheet, np.empty((0, 2, 3))),
    ]
    scene.stats.sewn_solids, scene.stats.sewn_gap = 1, 1e-7
    panel = InfoPanel(scene)
    page = _show(panel, MeshPage)
    ui, _ = frame(panel, size=Rect(0, 0, SIZE.w, 2000))
    assert [c.placements for c in page.checks] == [2, 1]
    assert [c.check.watertight for c in page.checks] == [True, False]
    assert len(ui.vertices()) > 1000
    scene.bodies = []
    empty = InfoPanel(scene)
    _show(empty, MeshPage)
    frame(empty)


class _OtherAtlas(BitmapFont):
    """The bitmap font with its own (blank, smooth) atlas."""

    smooth = True
    _blank = np.zeros((8, 8), dtype=np.uint8)

    def atlas(self) -> NDArray[np.uint8]:
        return self._blank


class _Counter:
    """A custom page: a button that counts its clicks."""

    menu = "Tools"
    name = "Count"

    def __init__(self) -> None:
        self.clicks = 0

    def label(self) -> str:
        return f"Count {self.clicks}"

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        ui.begin(body)
        if w.button(ui, "more"):
            self.clicks += 1
            frame.act("count", self.clicks)
        ui.end()


def test_custom_pages(scene: Scene) -> None:
    counter = _Counter()
    panel = InfoPanel(scene, [counter, DisplayPage(scene)])
    assert [m.title for m in panel.menus()] == ["Tools", "Settings"]
    assert panel.find(PmiPage) is None and panel.find(_Counter) is counter
    panel.reveal(scene.annotations[0])  # no PMI page: nothing happens
    assert panel.page == 0
    _, actions = frame(panel, click="more")
    assert actions == [("count", 1)]
    menu_frame(panel, click="menu:Settings")
    menu_frame(panel, click="menu:Settings/Display")
    assert panel.page == 1


def test_uirenderer_draws_the_panel(scene: Scene) -> None:
    from step21_render.gui.gl import UiRenderer
    from step21_render.render import create_offscreen_context

    try:
        ctx = create_offscreen_context()
    except GLUnavailableError as exc:
        pytest.skip(str(exc))
    w_, h = int(SIZE.w), int(SIZE.h)
    fbo = ctx.simple_framebuffer((w_, h))
    overlay = UiRenderer(ctx)
    try:
        fbo.use()
        fbo.clear(1.0, 1.0, 1.0, 1.0)
        overlay.draw(np.empty((0, 8), dtype=np.float32), w_, h)  # nothing
        ui, _ = frame(InfoPanel(scene))
        overlay.draw(ui.vertices(), w_, h)
        overlay.draw(ui.vertices()[:600], w_, h)  # reuses the buffer
        other = _OtherAtlas()
        overlay.draw(ui.vertices()[:6], w_, h, other)  # uploads its atlas
        overlay.draw(ui.vertices(), w_, h, ui.font)  # and the bitmap one again
        raw = np.frombuffer(cast(bytes, fbo.read(components=3)), dtype=np.uint8)
        image = raw.reshape(h, w_, 3)
        background = (image == image[h // 2, w_ - 4]).all(axis=2).mean()
        light = (image.min(axis=2) > 200).mean()  # the text
        assert background > 0.5 and 0.002 < light < 0.3
    finally:
        overlay.release()
        fbo.release()
        ctx.release()


def test_wants_keys_follows_the_focused_field(scene: Scene) -> None:
    from step21_render.gui import widgets as w
    from step21_render.gui.panel.base import Frame as PanelFrame

    class FieldPage:
        menu, name = "Test", "field"

        def __init__(self) -> None:
            self.state = w.TextState()

        def label(self) -> str:
            return "Field"

        def build(
            self, ui: Ui, body: Rect, state: ViewState, frame: PanelFrame
        ) -> None:
            ui.begin(body)
            w.text_field(ui, "f", self.state, 10)
            ui.end()

    page = FieldPage()
    panel = InfoPanel(scene, [page])
    ui, _ = frame(panel)
    assert panel.wants_keys is False
    frame(panel, click="f")
    assert page.state.focused and panel.wants_keys is True
    ui = Ui(UiInput(keys=("enter",)), 2)
    panel.build(ui, SIZE, ViewState())
    assert panel.wants_keys is False
