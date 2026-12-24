"""What the panel's pages share: the viewer state shown, actions and `Page`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ...pmi import Annotation
from ..core import Rect, Ui

type Action = tuple[str, object]


@dataclass(slots=True)
class ViewState:
    """What the panel shows of the viewer's state.

    Attributes:
        edges: Edges are drawn.
        pmi: PMI is drawn.
        origin: The file's origin is drawn (arrows along its axes).
        ortho: The projection is orthographic.
        saved: The saved view shown (index into `scene.views`), if any.
        selected: The selected annotation.
        hover: The annotation under the mouse in the 3D view.
        section: Section views cut the geometry.
        flip: They keep the other side.
    """

    edges: bool = True
    pmi: bool = True
    origin: bool = True
    ortho: bool = False
    saved: int | None = None
    selected: Annotation | None = None
    hover: Annotation | None = None
    section: bool = True
    flip: bool = False


@dataclass(slots=True)
class Frame:
    """What one frame of the panel produced.

    Attributes:
        actions: The user's requests, `(action, value)`, in order.
        redraw: The panel changed itself after drawing part of the frame
            (a page, a filter, a scroll clamp): draw another frame.
    """

    actions: list[Action] = field(default_factory=list)
    redraw: bool = False

    def act(self, action: str, value: object = None) -> None:
        """Ask the viewer for something."""
        self.actions.append((action, value))


class Page(Protocol):
    """One page of the panel, chosen from the menu bar.

    Attributes:
        menu: The menu it is listed in (e.g. `"STEP Info"`).
        name: Its identity within the menu.
    """

    menu: str
    name: str

    def label(self) -> str:
        """Its text in the menu and the panel's title."""
        ...

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the page out in `body` for one frame."""
        ...
