"""Coordinate Systems > Matrix: an alignment's transform, copyable.

Column-vector notation: a point `p` and a normal `n` in STEP coordinates
are `p' = R (p - T)` and `n' = R n` in the alignment, so the rows of `R`
are the alignment's axes in STEP coordinates; the other way, `p = Rᵀ p' +
T`, the columns of `Rᵀ` being those axes. The page shows `R` (STEP to
alignment) or, switched, `Rᵀ` (alignment to STEP), each under its
equation, with `T` (in the model's length unit) and the whole rotation as
one axis and angle. A 3x3 matrix holds no translation: `T` is given and
copied on its own line.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

from ...alignment import Solved, axis_angle
from .. import widgets as w
from ..core import Rect, Ui
from .alignments_page import AlignmentsPage
from .base import Frame, ViewState
from .points_page import unit_name

type Part = Literal["R", "T", "all"]

#: The equations, as printed and as the first line of a full copy.
FORWARD = "p' = R (p - T)"
INVERSE = "p = Rt p' + T"


def _row(values: object) -> str:
    return " ".join(f"{float(v): .12f}" for v in values)  # type: ignore[attr-defined]


def matrix_text(solved: Solved, inverse: bool, which: Part) -> str:
    """An alignment's matrix and origin as plain text to paste.

    Args:
        solved: The alignment.
        inverse: Give `Rᵀ` (alignment to STEP) instead of `R`.
        which: `"R"` (three lines), `"T"` (one line), or `"all"`: a
            `# column vectors: ...` line, the three of R and the one of T.
    """
    matrix = solved.rotation.T if inverse else solved.rotation
    rows = "\n".join(_row(r) for r in matrix)
    origin = _row(solved.origin)
    if which == "R":
        return rows
    if which == "T":
        return origin
    return f"# column vectors: {INVERSE if inverse else FORWARD}\n{rows}\n{origin}"


class MatrixPage:
    """Shows one alignment's 3x3 rotation and origin.

    Args:
        source: The Alignments page (its alignments are listed).
        copy: Puts text on the clipboard (no copy buttons if None).

    Attributes:
        chosen: The name of the alignment shown (the first if None or gone).
        inverse: Show `Rᵀ` (alignment to STEP) instead of `R`.
        lines: The texts drawn in the last frame (for tests).
    """

    menu = "Coordinate Systems"
    name = "matrix"

    def __init__(
        self, source: AlignmentsPage, copy: Callable[[str], None] | None = None
    ) -> None:
        self.source = source
        self.copy = copy
        self.chosen: str | None = None
        self.inverse = False
        self.lines: list[str] = []
        self.scroll = w.ScrollArea()

    def label(self) -> str:
        """The page's menu text."""
        return "Matrix"

    def _index(self) -> int | None:
        names = [a.name for a in self.source.alignments]
        if not names:
            return None
        return names.index(self.chosen) if self.chosen in names else 0

    def shown(self) -> Solved | None:
        """The alignment shown, if it is solved."""
        index = self._index()
        return None if index is None else self.source.alignments[index].solved

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the page out in `body`, scrolled."""
        del state
        self.lines = []
        frame.redraw |= self.scroll.layout(ui, body, lambda: self._content(ui, frame))

    def _say(self, ui: Ui, text: str, dim: bool = False) -> None:
        self.lines.append(text)
        w.label(ui, text, ui.theme.dim if dim else None, wrap=False)

    def _buttons(self, ui: Ui, items: list[tuple[str, str]]) -> str | None:
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is None:
            return None
        gap = ui.scale * 2
        width = (r.w - gap * (len(items) - 1)) / len(items)
        clicked = None
        for k, (key, text) in enumerate(items):
            cell = Rect(r.x + k * (width + gap), r.y, width, ui.row_h)
            if w.button(ui, text, cell, key=key):
                clicked = key
        return clicked

    def _content(self, ui: Ui, frame: Frame) -> None:
        w.heading(ui, "Alignment")
        alignments = self.source.alignments
        index = self._index()
        if index is None:
            self._say(ui, "No alignments yet: add one on the Alignments page.", True)
            return
        for i, a in enumerate(alignments):
            if w.selectable(
                ui, f"matrix:item:{i}", [(a.name, 0.0)], selected=i == index
            ):
                self.chosen = a.name
                frame.redraw = True
        solved = alignments[index].solved
        if solved is None:
            self._say(ui, "This alignment is not solved: edit and save it.", True)
            return
        choice = self._buttons(
            ui,
            [
                (
                    "matrix:forward",
                    (
                        "[STEP -> alignment]"
                        if not self.inverse
                        else "STEP -> alignment"
                    ),
                ),
                (
                    "matrix:inverse",
                    ("[alignment -> STEP]" if self.inverse else "alignment -> STEP"),
                ),
            ],
        )
        if choice is not None:
            self.inverse = choice == "matrix:inverse"
            frame.redraw = True
        name = "Rt" if self.inverse else "R"
        equation = f"Column vectors: {INVERSE if self.inverse else FORWARD}"
        self.lines.append(equation)
        w.heading(ui, equation)
        self._say(
            ui,
            "columns of Rt = alignment axes"
            if self.inverse
            else "rows of R = alignment axes",
            True,
        )
        self._say(ui, f"{name} (3x3)")
        for row in matrix_text(solved, self.inverse, "R").splitlines():
            self._say(ui, row)
        unit = unit_name(self.source.scene.length_unit)
        self._say(ui, f"T, the origin in STEP coordinates ({unit})")
        self._say(ui, matrix_text(solved, self.inverse, "T"))
        axis, angle = axis_angle(solved.rotation)
        self._say(
            ui,
            "Rotation: "
            + " ".join(f"{float(v):.9f}" for v in axis)
            + f" by {math.degrees(angle):.9f} deg",
            True,
        )
        if self.copy is not None:
            choice = self._buttons(
                ui,
                [
                    ("matrix:copy-r", f"Copy {name}"),
                    ("matrix:copy-t", "Copy T"),
                    ("matrix:copy-all", "Copy all"),
                ],
            )
            part: dict[str, Part] = {
                "matrix:copy-r": "R",
                "matrix:copy-t": "T",
                "matrix:copy-all": "all",
            }
            if choice is not None:
                self.copy(matrix_text(solved, self.inverse, part[choice]))
                self._say(ui, "Copied.", True)
