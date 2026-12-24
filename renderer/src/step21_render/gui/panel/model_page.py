"""STEP Info > Model: `summary.report` as titled sections of rows."""

from __future__ import annotations

from ...scene import Scene
from ...summary import report
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState


class ModelPage:
    """What the model contains (bodies, faces per surface type, PMI counts...).

    Args:
        scene: The scene shown.
    """

    menu = "STEP Info"
    name = "Model"

    def __init__(self, scene: Scene) -> None:
        self._report = report(scene)
        self.scroll = w.ScrollArea()

    def label(self) -> str:
        """The page's menu text."""
        return self.name

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the report out in `body`, scrolled."""
        del state  # the report does not depend on it

        def content() -> None:
            for title, rows in self._report:
                w.heading(ui, title)
                if not rows:
                    w.label(ui, "none", ui.theme.dim)
                for key, value in rows:
                    w.pair(ui, key, value, key_chars=20)

        frame.redraw |= self.scroll.layout(ui, body, content)
