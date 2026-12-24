"""Settings > Display: display switches, named views, screenshot, help.

Saved and section views are on the STEP Info pages (`views_page`).
"""

from __future__ import annotations

from ...scene import Scene
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState

#: Named views, in button order.
VIEWS = ("iso", "front", "back", "left", "right", "top", "bottom")

HELP = (
    "Mouse: left-drag orbits about the point under the cursor, "
    "right/middle-drag pans, wheel zooms. "
    "Hover over PMI to highlight what it applies to; click it to select it. "
    "While a Coordinate Systems step or a point group waits for faces, a "
    "click picks one (Esc cancels).\n"
    "Keys: 1-7 views, F fit, E edges, O ortho, P PMI, A origin, V / Shift+V saved "
    "views, X / Shift+X section off / flipped, S screenshot, Tab this panel, "
    "Esc close a menu, Q quit."
)


class DisplayPage:
    """The viewer's display controls.

    Actions: `"edges"`, `"pmi"`, `"origin"`, `"ortho"` (a bool), `"view"` (a name from
    `camera.VIEWS`), `"fit"`, `"screenshot"`.

    Args:
        scene: The scene shown.
    """

    menu = "Settings"
    name = "Display"

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.scroll = w.ScrollArea()

    def label(self) -> str:
        """The page's menu text."""
        return self.name

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the controls out in `body`, scrolled."""
        frame.redraw |= self.scroll.layout(
            ui, body, lambda: self._controls(ui, state, frame)
        )

    def _controls(self, ui: Ui, state: ViewState, frame: Frame) -> None:
        w.heading(ui, "Display")
        switches = [
            ("Edges", "edges", state.edges),
            ("PMI", "pmi", state.pmi),
            ("Origin (X red, Y green, Z blue)", "origin", state.origin),
            ("Orthographic", "ortho", state.ortho),
        ]
        for text, action, value in switches:
            if w.checkbox(ui, text, value):
                frame.act(action, not value)
        w.heading(ui, "Camera")
        clicked = w.buttons(ui, [v.capitalize() for v in VIEWS] + ["Fit"], 4)
        if clicked == "Fit":
            frame.act("fit")
        elif clicked is not None:
            frame.act("view", clicked.lower())
        ui.space()
        if w.button(ui, "Save screenshot"):
            frame.act("screenshot")
        w.heading(ui, "Help")
        w.label(ui, HELP, ui.theme.dim)
