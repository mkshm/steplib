"""STEP Info > Saved views and Section views: the file's saved views.

A saved view is a draughting model with a `CAMERA_MODEL_D3`: a camera and the
annotations it shows (`pmi.SavedView`). A section (clipping) view cuts the
geometry: `CAMERA_MODEL_D3_MULTI_CLIPPING` planes (`section`) or the
camera's front, back and side planes (`limits`).
"""

from __future__ import annotations

from ...pmi import SavedView
from ...scene import Scene
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState


def _planes(region: tuple[tuple[object, ...], ...]) -> int:
    return sum(len(c) for c in region)


def clips(view: SavedView) -> bool:
    """Whether a saved view cuts the geometry."""
    return bool(view.section or view.limits)


def _details(ui: Ui, view: SavedView) -> None:
    """The chosen view's camera, PMI and clipping."""
    w.pair(ui, "Name", view.name or "(unnamed)")
    w.pair(ui, "STEP id", f"#{view.step_id}")
    w.pair(ui, "Projection", "orthographic" if view.orthographic else "perspective")
    w.pair(ui, "Window", f"{2 * view.half_width:.4g} x {2 * view.half_height:.4g}")
    w.pair(ui, "PMI shown", str(len(view.annotations)))
    if view.section:
        n, groups = _planes(view.section), len(view.section)
        w.pair(ui, "Section", f"{n} plane(s) in {groups} intersected group(s)")
    if view.limits:
        w.pair(ui, "Clipping", f"{_planes(view.limits)} plane(s) (front/back/sides)")
    if not clips(view):
        w.pair(ui, "Clipping", "none")


def _switches(ui: Ui, view: SavedView, state: ViewState, frame: Frame) -> None:
    """Section on/off and flip for the view shown."""
    if w.checkbox(ui, "Section", state.section):
        frame.act("section", not state.section)
    if view.section and w.checkbox(ui, "Flip section", state.flip):
        frame.act("flip", not state.flip)


class _ViewList:
    """A page listing some of `scene.views`; a click shows one."""

    menu = "STEP Info"
    name = ""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.scroll = w.ScrollArea()

    def indices(self) -> list[int]:
        """The views listed (indices into `scene.views`)."""
        raise NotImplementedError  # pragma: no cover - each page lists its own

    def label(self) -> str:
        """The page's menu text, with the number of views."""
        return f"{self.name} ({len(self.indices())})"

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the page out in `body`, scrolled."""
        frame.redraw |= self.scroll.layout(
            ui, body, lambda: self._content(ui, state, frame)
        )

    def _content(self, ui: Ui, state: ViewState, frame: Frame) -> None:
        raise NotImplementedError  # pragma: no cover - each page lays itself out

    def _rows(self, ui: Ui, prefix: str, state: ViewState, frame: Frame) -> None:
        views = self.scene.views
        for i in self.indices():
            v = views[i]
            tags = [
                t for t, on in (("section", v.section), ("clipped", v.limits)) if on
            ]
            text = (v.name or "(unnamed)") + (f" ({', '.join(tags)})" if tags else "")
            pmi = f"{len(v.annotations)} PMI"
            right = max(0.0, ui.inner_width - ui.text_width(pmi) - ui.pad)
            selected = state.saved == i
            if w.selectable(
                ui, f"{prefix}:{i + 1}", [(text, 0.0), (pmi, right)], selected=selected
            ):
                frame.act("saved", None if selected else i)


class SavedViewsPage(_ViewList):
    """Every saved view; a click shows it (a second click, the default PMI).

    Actions: `"saved"` (an index into `scene.views`, or None), `"section"`,
    `"flip"` (bools).
    """

    name = "Saved views"

    def indices(self) -> list[int]:
        """All the views."""
        return list(range(len(self.scene.views)))

    def _content(self, ui: Ui, state: ViewState, frame: Frame) -> None:
        w.heading(ui, "Saved views")
        if (
            w.selectable(
                ui, "saved:0", [("(default PMI)", 0.0)], selected=state.saved is None
            )
            and state.saved is not None
        ):
            frame.act("saved", None)
        self._rows(ui, "saved", state, frame)
        if not self.scene.views:
            w.label(ui, "The file has no saved views.", ui.theme.dim)
        if state.saved is None:
            w.label(
                ui,
                "The default PMI: every annotation that is not hidden. "
                "V / Shift+V step through the saved views.",
                ui.theme.dim,
            )
            return
        view = self.scene.views[state.saved]
        w.heading(ui, "Shown")
        _details(ui, view)
        if clips(view):
            _switches(ui, view, state, frame)


class SectionViewsPage(_ViewList):
    """The saved views that cut the geometry, with the section switches.

    Actions: as `SavedViewsPage`.
    """

    name = "Section views"

    def indices(self) -> list[int]:
        """The views with a section or clipping planes."""
        return [i for i, v in enumerate(self.scene.views) if clips(v)]

    def _content(self, ui: Ui, state: ViewState, frame: Frame) -> None:
        w.heading(ui, "Section and clipping views")
        if not self.indices():
            w.label(ui, "The file has no section or clipping views.", ui.theme.dim)
            return
        self._rows(ui, "clip", state, frame)
        view = None if state.saved is None else self.scene.views[state.saved]
        if view is None or not clips(view):
            w.label(ui, "Choose a view to cut the model with it.", ui.theme.dim)
            return
        w.heading(ui, "Shown")
        _details(ui, view)
        _switches(ui, view, state, frame)
        w.label(
            ui,
            "X / Shift+X switch the section off / flip it. Some files write "
            "a section's planes the wrong way round: flip it if the wrong "
            "half is kept.",
            ui.theme.dim,
        )
