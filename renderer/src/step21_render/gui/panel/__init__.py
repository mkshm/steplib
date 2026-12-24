"""The viewer's side panel, its pages chosen from a menu bar.

`InfoPanel` holds `Page`s, each listed in a menu of the window's menu bar
(`InfoPanel.build_menu`) and shown, one at a time, in the panel
(`InfoPanel.build`). By default:

* **STEP Info**: `ModelPage` (what the file contains), `PmiPage` (annotation
  details and a filterable list), `MeshPage` (the tessellation and how
  watertight it is), `ValidityPage` (conformance to ISO 10303-21 and AP242;
  when the scene keeps its `model`), `SavedViewsPage` (the file's saved views:
  choose one, its camera, PMI and clipping), `SectionViewsPage` (the saved
  views that cut the geometry, with the section switches);
* **Operation**: `PointGroupsPage` (the faces to export, in named groups
  with their own spacing and edge offset) and `PointsPage` (exact points
  and normals on the grouped faces, written to a `.xyz` file);
* **Coordinate Systems**: `AlignmentsPage` (alignments built by level,
  rotate and translate on picked faces or typed numbers), `MatrixPage`
  (one alignment's 3x3 rotation and origin, copyable);
* **Settings**: `SettingsPage` (tessellation accuracy and watertight
  tolerance, applied with `("settings", Settings)`), `DisplayPage` (display
  switches, named views, screenshot, help).

Any object with `menu`, `name`, `label()` and `build(ui, body, state,
frame)` can be a page. `InfoPanel.build` returns what the user asked for as
`(action, value)` pairs: `"select"` (an `Annotation` or None), `"settings"`,
`"panel"` (False: the close button), `DisplayPage`'s actions and the views
pages' (`"saved"`, `"section"`, `"flip"`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from ...pmi import Annotation
from ...progress import Progress
from ...scene import Scene
from ...settings import Settings
from ...validity import Validator
from .. import widgets as w
from ..core import Rect, Ui
from ..fonts import Font, default_font
from ..menu import Menu, MenuBar
from .alignments_page import AlignmentsPage
from .base import Action, Frame, Page, ViewState
from .display_page import DisplayPage
from .matrix_page import MatrixPage
from .mesh_page import MeshPage
from .model_page import ModelPage
from .pmi_page import PmiPage
from .point_groups_page import PointGroupsPage
from .points_page import PointsPage
from .settings_page import SettingsPage
from .validity_page import ValidityPage
from .views_page import SavedViewsPage, SectionViewsPage

#: Panel width in characters.
_CHARS = 44


def default_pages(
    scene: Scene,
    settings: Settings | None = None,
    path: Path | None = None,
    messages: list[str] | None = None,
    validator: Validator | None = None,
    folder: Path | None = None,
    notify: Callable[[], None] | None = None,
    progress: Progress | None = None,
    step_file: Path | None = None,
    clipboard: Callable[[str], None] | None = None,
) -> list[Page]:
    """The standard pages for a scene.

    The Validity page checks `validator`, or a new one for `scene.model`
    (none without either). The Surface points page writes to `folder` (the
    current directory if None) and calls `notify` as its job progresses;
    the jobs report to `progress` (the status bar). The Alignments page
    stores the alignments of `step_file` (nothing is stored if None); the
    Matrix page copies with `clipboard` (no copy buttons if None).
    """
    settings = Settings() if settings is None else settings
    if validator is None and scene.model is not None:
        validator = Validator(scene.model, progress=progress)
    pages: list[Page] = [
        ModelPage(scene),
        PmiPage(scene),
        MeshPage(scene, settings.weld),
        SavedViewsPage(scene),
        SectionViewsPage(scene),
    ]
    if validator is not None:
        pages.append(ValidityPage(validator))
    alignments = AlignmentsPage(scene, step_file)
    groups = PointGroupsPage(scene, step_file)
    return [
        *pages,
        groups,
        PointsPage(scene, folder, notify, progress, alignments, groups),
        alignments,
        MatrixPage(alignments, clipboard),
        SettingsPage(settings, path, messages),
        DisplayPage(scene),
    ]


class InfoPanel:
    """The panel's persistent state (its pages, the one shown, the menu bar).

    Args:
        scene: The scene shown in the 3D view.
        pages: The pages, in menu order (`default_pages(scene)` if not given).

    Attributes:
        pages: The pages.
        page: The page shown (index into `pages`).
        bar: The menu bar's state.
        redraw: Set by `build` when the panel changed itself (a page, the
            filter, a scroll clamp) after drawing part of the frame: draw
            another frame.
        wants_keys: A text field had the keyboard when the panel was last
            built: the viewer sends keys to the panel, not to its shortcuts.
    """

    def __init__(self, scene: Scene, pages: Sequence[Page] | None = None) -> None:
        self.scene = scene
        self.pages: list[Page] = default_pages(scene) if pages is None else list(pages)
        self.page = 0
        self.bar = MenuBar()
        self.redraw = False
        self.wants_keys = False

    @staticmethod
    def width(scale: int, font: Font | None = None) -> int:
        """The panel's width in pixels at a content scale."""
        f = (default_font() if font is None else font).at(scale)
        return round(_CHARS * f.glyph("M").advance) + 8 * scale

    def find[T](self, kind: type[T]) -> T | None:
        """The first page of a type."""
        return next((p for p in self.pages if isinstance(p, kind)), None)

    def menus(self) -> list[Menu]:
        """The menus, in the order their pages first appear."""
        titles = list(dict.fromkeys(p.menu for p in self.pages))
        return [
            Menu(t, tuple(p.label() for p in self.pages if p.menu == t)) for t in titles
        ]

    def _located(self) -> list[tuple[int, int]]:
        """Each page's `(menu, item)`."""
        titles = list(dict.fromkeys(p.menu for p in self.pages))
        seen = dict.fromkeys(titles, 0)
        out = []
        for p in self.pages:
            out.append((titles.index(p.menu), seen[p.menu]))
            seen[p.menu] += 1
        return out

    def show[T](self, kind: type[T]) -> T | None:
        """Show the first page of a type; return it."""
        found = self.find(kind)
        if found is not None:
            self.page = next(i for i, p in enumerate(self.pages) if p is found)
        return found

    def reveal(self, annotation: Annotation | None) -> None:
        """Show an annotation's row (it was selected in the 3D view).

        Shows the PMI page, clears a filter that hides it and scrolls the
        list to it in the next frame.
        """
        if annotation is None:
            return
        pmi = self.show(PmiPage)
        if pmi is not None:
            pmi.reveal(annotation)

    def build_menu(self, ui: Ui, rect: Rect) -> bool:
        """Lay the menu bar out for one frame (see `menu.MenuBar`).

        Returns:
            Whether a page was chosen (it is now `page`).
        """
        located = self._located()
        chosen = self.bar.build(ui, rect, self.menus(), located[self.page])
        if chosen is None:
            return False
        self.page = located.index(chosen)
        return True

    def build(self, ui: Ui, rect: Rect, state: ViewState) -> list[Action]:
        """Lay the shown page out in `rect` for one frame, under its title.

        Returns:
            The actions the user took this frame.
        """
        frame = Frame()
        ui.rect(rect, ui.theme.background)
        page = self.pages[self.page]
        title_h = ui.row_h + 2 * ui.pad
        ui.begin(Rect(rect.x, rect.y, rect.w, title_h))
        r = ui.row()
        if r is not None:
            close = Rect(r.x + r.w - r.h, r.y, r.h, r.h)
            title = f"{page.menu} > {page.label()}"
            ui.text(r.x, ui.text_y(r), ui.fit(title, close.x - r.x), ui.theme.heading)
            if w.button(ui, "x", close, key="close"):
                frame.act("panel", False)
            line = Rect(r.x, r.y + r.h + ui.scale, r.w, ui.scale)
            ui.rect(line, ui.theme.accent)
        ui.end()
        body = Rect(rect.x, rect.y + title_h, rect.w, rect.h - title_h)
        page.build(ui, body, state, frame)
        self.redraw = frame.redraw
        self.wants_keys = ui.focused
        return frame.actions


__all__ = [
    "Action",
    "AlignmentsPage",
    "DisplayPage",
    "Frame",
    "InfoPanel",
    "MatrixPage",
    "MeshPage",
    "ModelPage",
    "Page",
    "PmiPage",
    "PointGroupsPage",
    "PointsPage",
    "SavedViewsPage",
    "SectionViewsPage",
    "SettingsPage",
    "ValidityPage",
    "ViewState",
    "default_pages",
]
