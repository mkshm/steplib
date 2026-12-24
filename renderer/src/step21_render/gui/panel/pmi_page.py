"""STEP Info > PMI: the selected annotation's details over a filterable list."""

from __future__ import annotations

from ...pmi import Annotation
from ...scene import Scene
from ...summary import annotation_details, pmi_kind
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState


class PmiPage:
    """Every annotation with its kind, filterable by kind.

    Clicking a row selects it (`("select", annotation)`), clicking it again
    deselects it; the annotation under the mouse in the 3D view is marked.

    Args:
        scene: The scene shown.

    Attributes:
        kinds: Filter choices: None (all kinds), then each kind present.
        kind: The filter chosen (index into `kinds`).
        scroll: The list's scroll state.
    """

    menu = "STEP Info"
    name = "PMI"

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self._kinds = [pmi_kind(a)[0] for a in scene.annotations]
        self.kinds: list[str | None] = [None, *sorted(set(self._kinds))]
        self.kind = 0
        self.scroll = w.ScrollArea()
        self._reveal: Annotation | None = None

    def label(self) -> str:
        """The page's menu text, with the number of annotations."""
        return f"PMI ({len(self.scene.annotations)})"

    def reveal(self, annotation: Annotation) -> None:
        """Scroll to an annotation's row in the next frame.

        Clears a filter that hides it.
        """
        if self.kinds[self.kind] not in (None, self._kind_of(annotation)):
            self.kind = 0
        self._reveal = annotation

    def _kind_of(self, annotation: Annotation) -> str:
        for a, kind in zip(self.scene.annotations, self._kinds, strict=True):
            if a is annotation:
                return kind
        return ""

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the filter, the selection's details and the list out in `body`."""
        annotations = self.scene.annotations
        wanted = self.kinds[self.kind]
        shown = [
            a
            for a, kind in zip(annotations, self._kinds, strict=True)
            if wanted in (None, kind)
        ]
        # The header: the filter and the selected annotation's details.
        ui.begin(body)
        row = ui.row()
        if row is not None:
            gap = 2 * ui.scale
            clear_w = ui.text_width("Clear") + 4 * ui.pad
            choice = Rect(row.x, row.y, row.w - clear_w - gap, row.h)
            if w.button(ui, f"Kind: {wanted or 'all'}", choice, key="kind"):
                self.kind = (self.kind + 1) % len(self.kinds)
                frame.redraw = True
            clear = Rect(row.x + row.w - clear_w, row.y, clear_w, row.h)
            if w.button(ui, "Clear", clear) and state.selected is not None:
                frame.act("select", None)
        w.label(ui, f"{len(shown)} of {len(annotations)} annotations", ui.theme.dim)
        w.heading(ui, "Selected")
        if state.selected is None:
            w.label(ui, "(none: click a row below or PMI in the 3D view)", ui.theme.dim)
        else:
            for key, value in annotation_details(self.scene, state.selected):
                w.pair(ui, key, value, key_chars=12)
        w.heading(ui, "Annotations")
        header = ui.end()
        listing = Rect(body.x, body.y + header, body.w, max(body.h - header, 0.0))
        if self._reveal is not None:
            # Last frame's height may be another filter's: use this list's.
            self.scroll.content = (len(shown) + 1) * ui.row_h + 2 * ui.pad
            if self._reveal in shown:
                top = shown.index(self._reveal) * ui.row_h
                view = listing.h - 2 * ui.pad
                offset = self.scroll.offset
                if not offset <= top <= offset + view - ui.row_h:
                    self.scroll.offset = top - view / 3
            self._reveal = None

        def rows() -> None:
            split = (listing.w - 2 * ui.pad) * 0.5
            for a in shown:
                name = a.name or f"#{a.step_id}"
                category, detail = pmi_kind(a)
                kind = (detail or category) + ("" if a.applies_to or a.datums else " *")
                if w.selectable(
                    ui,
                    f"pmi:{a.step_id}",
                    [(name, 0.0), (kind, split)],
                    selected=a is state.selected,
                    marked=a is state.hover,
                ):
                    frame.act("select", None if a is state.selected else a)
            if any(not (a.applies_to or a.datums) for a in shown):
                w.label(ui, "* not linked to geometry", ui.theme.dim)

        frame.redraw |= self.scroll.layout(ui, listing, rows)
