"""Coordinate Systems > Alignments: build, edit and remove alignments.

An alignment is built in three steps, each from picked faces or typed
numbers (see `alignment` and `alignment_store`):

1. **Level**: an axis (±X/±Y/±Z) is turned onto a picked face's surface
   vector or axis, or onto a typed vector.
2. **Rotate**: an axis perpendicular to it is turned about the levelling
   direction onto a picked face's vector or axis, or a typed vector, or by
   a typed angle.
3. **Translate**: each alignment axis takes the origin's coordinate along
   it from the mean of picked faces' centres, a typed value, or the STEP
   origin.

A step that waits for a face asks the viewer for pick mode with the
action `("pick", step)`; the viewer hands the face clicked to `picked`
and the page ends pick mode with `("pick", None)`. Picked values fill the
number fields; typing over one makes that input typed. Saved alignments
are written beside the settings (`alignment_store.save_alignments`) and
reported with `("alignments", list)`; the STEP file is only read.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

from ...alignment import (
    AXES,
    AlignmentError,
    AxisName,
    Solved,
    angle_reference,
    axis_vector,
    perpendicular_axes,
)
from ...alignment_store import (
    AXIS_LABELS,
    Alignment,
    DirectionInput,
    check_name,
    differs,
    load_alignments,
    resolve,
    save_alignments,
)
from ...features import FacePick, FeatureReader
from ...scene import Scene
from .. import widgets as w
from ..core import Rect, Ui
from ..theme import RGBA
from .base import Frame, ViewState

#: Below this projection length of the same-named STEP axis, a typed angle's
#: 0 deg turns more than 10 times as fast as the levelling direction.
ANGLE_WARNING = 0.1

#: The steps, as error keys.
_STEPS = ("Name", "Level", "Rotate", "Translate X'", "Translate Y'", "Translate Z'")


class AlignmentsPage:
    """The list of a file's alignments and the editor of one.

    Args:
        scene: The scene the faces are picked on.
        step_file: The STEP file (its alignments are stored by its
            content); None: nothing is stored.
        save: Writes the alignments (default `save_alignments` for
            `step_file`).

    Attributes:
        alignments: The file's alignments.
        selected: The one chosen in the list.
        editing: The alignment being built or edited (a copy until saved).
        waiting: The input waiting for a picked face: `"level"`,
            `"rotate"` or `"origin:<n>"`.
        errors: The editor's problems, by step (`"Level"`, `"Rotate"`,
            `"Translate X'"`, ..., `"Name"`).
        messages: What loading the stored alignments reported.
        lines: The texts the page drew in the last frame (for tests).
    """

    menu = "Coordinate Systems"
    name = "alignments"

    def __init__(
        self,
        scene: Scene,
        step_file: Path | None,
        save: Callable[[list[Alignment]], None] | None = None,
    ) -> None:
        self.scene = scene
        self.step_file = step_file
        self.reader = FeatureReader(scene)
        self._save = save
        self.alignments: list[Alignment] = []
        self._loaded: list[str] = []  # what reading the file reported
        if step_file is not None:
            self.alignments, self._loaded = load_alignments(step_file, None)
        self.messages: list[str] = []
        self._judge()
        self.selected: int | None = None
        self.editing: Alignment | None = None
        self._index: int | None = None  # of the alignment edited; None: new
        self.waiting: str | None = None
        self.errors: dict[str, str] = {}
        self.result: Solved | None = None
        self.lines: list[str] = []
        self._confirm = False
        self._announce: list[tuple[str, object]] = []
        self._name = w.TextState()
        self._numbers: dict[str, w.NumberState] = {}
        self.scroll = w.ScrollArea()

    def label(self) -> str:
        """The page's menu text."""
        return "Alignments"

    # ---------------------------------------------------------------- state
    def shown(self) -> Solved | None:
        """The alignment to draw: the editor's, else the selected one's."""
        if self.editing is not None:
            return self.result
        if self.selected is not None and self.selected < len(self.alignments):
            return self.alignments[self.selected].solved
        return None

    def faces(self) -> list[tuple[int, int]]:
        """`(body, face)` of every face the editor's inputs picked."""
        a = self.editing
        if a is None:
            return []
        picks = [d.pick for d in (a.level, a.rotate) if d.source == "pick" and d.pick]
        for o in a.origin:
            if o.source == "pick":
                picks += o.picks
        return list(dict.fromkeys((p.body, p.face) for p in picks))

    def rebuilt(self, scene: Scene) -> None:
        """The model was tessellated again: read faces from the new scene."""
        self.scene = scene
        self.reader = FeatureReader(scene)
        self._judge()
        self._solve()

    def _judge(self) -> None:
        """Resolve the saved alignments on this scene: which need review.

        One whose inputs fail, or no longer give its stored solution, is
        marked `review` (its stored numbers kept). Judged again whenever
        the scene changes: the viewer builds the page before the file has
        loaded, when no face can be read yet.
        """
        self.messages = list(self._loaded)
        if not self.scene.bodies:
            return
        for a in self.alignments:
            a.review = False
            try:
                solved = resolve(a, self.reader)
            except AlignmentError as exc:
                a.review = True
                self.messages.append(f"{a.name}: needs review ({exc})")
                continue
            if a.solved is None:
                a.solved = solved
            elif differs(a.solved, solved):
                a.review = True
                self.messages.append(f"{a.name}: needs review (the result differs)")

    def picked(self, pick: FacePick) -> None:
        """A face clicked in the view while an input waits for one."""
        a, step = self.editing, self.waiting
        if a is None or step is None:
            return
        if step in ("level", "rotate"):
            d = a.level if step == "level" else a.rotate
            d.source, d.pick = "pick", pick
            self._end_pick()
        else:
            o = a.origin[int(step.split(":")[1])]
            o.source = "pick"
            same = [p for p in o.picks if (p.body, p.face) == (pick.body, pick.face)]
            if same:  # picked again: taken back
                o.picks = [p for p in o.picks if p not in same]
            else:
                o.picks.append(pick)
        self._solve()

    def cancel_pick(self) -> None:
        """Stop waiting for a face (Escape in the view)."""
        if self.waiting is not None:
            self._end_pick()

    def _start_pick(self, step: str) -> None:
        self.waiting = step
        self._announce.append(("pick", step))

    def _end_pick(self) -> None:
        self.waiting = None
        self._announce.append(("pick", None))

    def _solve(self) -> None:
        a = self.editing
        self.errors = {}
        self.result = None
        if a is None:
            return
        if a.rotate_axis[1] == a.level_axis[1]:
            a.rotate_axis = perpendicular_axes(a.level_axis)[0]
        try:
            check_name(
                a.name,
                [x.name for i, x in enumerate(self.alignments) if i != self._index],
            )
        except AlignmentError as exc:
            self.errors["Name"] = str(exc)
        try:
            self.result = resolve(a, self.reader)
        except AlignmentError as exc:
            text = str(exc)
            step = next((s for s in _STEPS if text.startswith(s + ": ")), "Level")
            self.errors[step] = text

    def _new_name(self) -> str:
        taken = {a.name.casefold() for a in self.alignments}
        n = 1
        while f"alignment {n}" in taken:
            n += 1
        return f"Alignment {n}"

    def _begin(self, alignment: Alignment, index: int | None) -> None:
        self.editing, self._index = alignment, index
        self._name = w.TextState(text=alignment.name)
        self._numbers = {}
        self._confirm = False
        self._solve()

    def _store(self, frame: Frame) -> None:
        """Write the alignments; a failure is shown on the page."""
        try:
            if self._save is not None:
                self._save(list(self.alignments))
            elif self.step_file is not None:
                save_alignments(self.step_file, self.alignments)
        except OSError as exc:
            self.messages = [f"Could not save the alignments: {exc}"]
            return
        frame.act("alignments", list(self.alignments))

    def _finish(self, frame: Frame) -> None:
        a = self.editing
        if a is None or self.errors or (self.step_file is None and self._save is None):
            return
        a.name = a.name.strip()
        a.solved, a.review = self.result, False
        if self._index is None:
            self.alignments.append(a)
            self.selected = len(self.alignments) - 1
        else:
            self.alignments[self._index] = a
        self._close()
        self._store(frame)

    def _close(self) -> None:
        if self.waiting is not None:
            self._end_pick()
        self.editing, self._index = None, None
        self.errors, self.result = {}, None

    # --------------------------------------------------------------- layout
    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the page out in `body`, scrolled."""
        del state
        self.lines = []
        frame.actions.extend(self._announce)
        self._announce = []
        frame.redraw |= self.scroll.layout(ui, body, lambda: self._content(ui, frame))

    def _say(self, ui: Ui, text: str, color: RGBA | None = None) -> None:
        self.lines.append(text)
        w.label(ui, text, color)

    def _content(self, ui: Ui, frame: Frame) -> None:
        dim, error = ui.theme.dim, ui.theme.error
        w.heading(ui, "Alignments")
        if self.step_file is None and self._save is None:
            self._say(ui, "No STEP file: alignments are not stored.", dim)
        for m in self.messages:
            self._say(ui, m, error)
        if not self.alignments:
            self._say(ui, "No alignments yet.", dim)
        for i, a in enumerate(self.alignments):
            text = a.name + ("  (needs review)" if a.review else "")
            if w.selectable(
                ui, f"align:item:{i}", [(text, 0.0)], selected=i == self.selected
            ):
                self.selected = i
                self._confirm = False
                frame.redraw = True
        editing = self.editing is not None
        chosen = self.selected is not None and self.selected < len(self.alignments)
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is not None:
            third = (r.w - 2 * ui.scale) / 3
            cells = [
                Rect(r.x + k * (third + ui.scale), r.y, third, ui.row_h)
                for k in range(3)
            ]
            if w.button(ui, "Add", cells[0], key="align:add", enabled=not editing):
                self._begin(Alignment(self._new_name()), None)
                frame.redraw = True
            if w.button(
                ui, "Edit", cells[1], key="align:edit", enabled=chosen and not editing
            ):
                index = self.selected or 0
                self._begin(copy.deepcopy(self.alignments[index]), index)
                frame.redraw = True
            if w.button(
                ui,
                "Remove",
                cells[2],
                key="align:remove",
                enabled=chosen and not editing,
            ):
                self._confirm = True
                frame.redraw = True
        if self._confirm and chosen and not editing:
            index = self.selected or 0
            self._say(ui, f"Remove {self.alignments[index].name!r}?", error)
            choice = self._row_buttons(
                ui, [("align:remove-yes", "Yes, remove"), ("align:remove-no", "No")]
            )
            if choice == "align:remove-yes":
                del self.alignments[index]
                self.selected = None
                self._confirm = False
                self._store(frame)
                frame.redraw = True
            elif choice == "align:remove-no":
                self._confirm = False
                frame.redraw = True
        if self.editing is not None:
            self._editor(ui, frame, self.editing)

    def _row_buttons(self, ui: Ui, items: list[tuple[str, str]]) -> str | None:
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is None:
            return None
        gap = ui.scale * 2
        width = (r.w - gap * (len(items) - 1)) / len(items)
        clicked = None
        for k, (key, text) in enumerate(items):
            if w.button(
                ui, text, Rect(r.x + k * (width + gap), r.y, width, ui.row_h), key=key
            ):
                clicked = key
        return clicked

    def _segmented(
        self, ui: Ui, items: list[tuple[str, str]], current: str | None
    ) -> str | None:
        """A row of buttons, the current one marked; the key clicked."""
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is None:
            return None
        gap = ui.scale
        width = (r.w - gap * (len(items) - 1)) / len(items)
        clicked = None
        for k, (key, text) in enumerate(items):
            cell = Rect(r.x + k * (width + gap), r.y, width, ui.row_h)
            if key == current:
                ui.rect(
                    Rect(cell.x, cell.y + cell.h, cell.w, ui.scale), ui.theme.accent
                )
                text = f"[{text}]"
            if w.button(ui, text, cell, key=key):
                clicked = key
        return clicked

    def _number(self, key: str, value: float) -> w.NumberState:
        state = self._numbers.get(key)
        if state is None:
            state = self._numbers[key] = w.NumberState(value)
        state.show(value)
        return state

    def _numbers_row(
        self, ui: Ui, keys: list[str], values: list[float]
    ) -> list[float | None]:
        """Number fields side by side; each committed value (or None)."""
        r = ui.row(ui.row_h + ui.scale * 2)
        out: list[float | None] = [None] * len(keys)
        if r is None:
            return out
        gap = ui.scale * 2
        width = (r.w - gap * (len(keys) - 1)) / len(keys)
        for k, (key, value) in enumerate(zip(keys, values, strict=True)):
            state = self._number(key, value)
            cell = Rect(r.x + k * (width + gap), r.y, width, ui.row_h)
            if w.number_field(ui, key, state, r=cell):
                out[k] = state.value
        return out

    def _step_error(self, ui: Ui, step: str) -> None:
        if step in self.errors:
            self._say(ui, self.errors[step], ui.theme.error)

    def _editor(self, ui: Ui, frame: Frame, a: Alignment) -> None:
        dim = ui.theme.dim
        w.heading(ui, "Editing" if self._index is not None else "New alignment")
        self._say(ui, "Name", dim)
        if w.text_field(ui, "align:name", self._name, 40):
            a.name = self._name.text
            self._solve()
            frame.redraw = True
        self._step_error(ui, "Name")
        if self.waiting is not None:
            self._say(ui, "Click a face in the view (Esc cancels).", ui.theme.heading)
        changed = self._direction_step(ui, a, "level")
        changed |= self._direction_step(ui, a, "rotate")
        changed |= self._translate(ui, a)
        if changed:
            self._solve()
            frame.redraw = True
        ui.space()
        allowed = not self.errors and (
            self.step_file is not None or self._save is not None
        )
        choice = self._row_buttons(
            ui, [("align:save", "Save"), ("align:cancel", "Cancel")]
        )
        if choice == "align:save" and allowed:
            self._finish(frame)
            frame.redraw = True
        elif choice == "align:cancel":
            self._close()
            frame.redraw = True

    def _direction_step(self, ui: Ui, a: Alignment, step: str) -> bool:
        level = step == "level"
        d: DirectionInput = a.level if level else a.rotate
        w.heading(ui, "1 Level" if level else "2 Rotate")
        changed = False
        options: tuple[AxisName, ...] = (
            AXES if level else perpendicular_axes(a.level_axis)
        )
        current = f"{step}:axis:{a.level_axis if level else a.rotate_axis}"
        chosen = self._segmented(
            ui, [(f"{step}:axis:{x}", x) for x in options], current
        )
        if chosen is not None:
            axis = next(x for x in options if chosen.endswith(":" + x))
            if level:
                a.level_axis = axis
            else:
                a.rotate_axis = axis
            changed = True
        sources = [(f"{step}:pick", "Pick face"), (f"{step}:type", "Type")]
        if not level:
            sources.append(("rotate:angle", "Angle"))
        chosen = self._segmented(ui, sources, f"{step}:{d.source}")
        if chosen == f"{step}:pick":
            d.source = "pick"
            self._start_pick(step)
            changed = True
        elif chosen == f"{step}:type":
            if d.source == "pick" and self.result is not None:
                # The solved direction already has Reverse in it.
                d.typed = self._shown_direction(a, level)
            d.source, d.reverse = "type", False
            changed = True
        elif chosen == "rotate:angle":
            d.source = "angle"
            changed = True
        if chosen is not None and d.source != "pick" and self.waiting == step:
            self._end_pick()
        if d.source == "pick":
            changed |= self._pick_options(ui, d, step)
        if d.source == "angle":
            self._say(ui, "Degrees about the levelling direction", ui.theme.dim)
            self._angle_zero(ui, a)
            (deg,) = self._numbers_row(ui, ["rotate:deg"], [d.angle])
            if deg is not None:
                d.angle, changed = deg, True
        else:
            values = list(d.typed)
            if d.source == "pick" and self.result is not None:
                values = list(self._shown_direction(a, level))
            self._say(ui, "i j k (STEP coordinates)", ui.theme.dim)
            typed = self._numbers_row(
                ui, [f"{step}:i", f"{step}:j", f"{step}:k"], values
            )
            if any(v is not None for v in typed):
                d.typed = (
                    typed[0] if typed[0] is not None else values[0],
                    typed[1] if typed[1] is not None else values[1],
                    typed[2] if typed[2] is not None else values[2],
                )
                d.source, d.reverse, changed = "type", False, True
        self._step_error(ui, "Level" if level else "Rotate")
        return changed

    def _angle_zero(self, ui: Ui, a: Alignment) -> None:
        """Say where 0 degrees puts the rotate axis, warning when it is unsteady."""
        if self.result is None:
            return
        level = self.result.rotation.T @ axis_vector(a.level_axis)
        _, used, strength = angle_reference(a.rotate_axis, level)
        sign = "-" if a.rotate_axis[0] == "-" else ""
        name = sign + AXIS_LABELS["XYZ".index(a.rotate_axis[1])]
        self._say(ui, f"0 deg: {name} along STEP {used}, projected", ui.theme.dim)
        if strength < ANGLE_WARNING:
            self._say(
                ui,
                f"0 deg is poorly defined: STEP {a.rotate_axis} is nearly along"
                " the levelling direction, so a small change there turns it a lot."
                " Pick or type a rotate direction instead.",
                ui.theme.error,
            )

    def _shown_direction(self, a: Alignment, level: bool) -> tuple[float, float, float]:
        """The direction a picked input gives (the solved axis)."""
        result = self.result
        if result is None:
            d = a.level if level else a.rotate
            return d.typed
        axis = a.level_axis if level else a.rotate_axis
        row = result.rotation["XYZ".index(axis[1])] * (1.0 if axis[0] == "+" else -1.0)
        return (float(row[0]), float(row[1]), float(row[2]))

    def _pick_options(self, ui: Ui, d: DirectionInput, step: str) -> bool:
        changed = False
        if d.pick is None:
            self._say(ui, "No face picked yet.", ui.theme.dim)
        else:
            kind = self._kind(d.pick)
            self._say(ui, f"Face #{d.pick.face} ({kind})")
        mode = self._segmented(
            ui,
            [
                (f"{step}:vector", "Vector"),
                (f"{step}:axis-mode", "Axis"),
                (f"{step}:reverse", "Reverse" + (" (on)" if d.reverse else "")),
            ],
            f"{step}:vector" if d.mode == "vector" else f"{step}:axis-mode",
        )
        if mode == f"{step}:vector":
            d.mode, changed = "vector", True
        elif mode == f"{step}:axis-mode":
            d.mode, changed = "axis", True
        elif mode == f"{step}:reverse":
            d.reverse, changed = not d.reverse, True
        return changed

    def _kind(self, pick: FacePick) -> str:
        try:
            return self.reader.read(pick).kind
        except AlignmentError:
            return "unreadable"

    def _translate(self, ui: Ui, a: Alignment) -> bool:
        w.heading(ui, "3 Translate")
        changed = False
        coordinates = (
            self.result.rotation @ self.result.origin
            if self.result is not None
            else None
        )
        for n, o in enumerate(a.origin):
            label = AXIS_LABELS[n]
            current = f"origin:{n}:{o.source}"
            picking = self.waiting == f"origin:{n}"
            items = [
                (f"origin:{n}:pick", f"{label} Pick"),
                (f"origin:{n}:type", "Type"),
                (f"origin:{n}:step", "STEP"),
            ]
            chosen = self._segmented(ui, items, current)
            if chosen == f"origin:{n}:pick":
                if self.waiting is not None:
                    self._end_pick()
                o.source = "pick"
                self._start_pick(f"origin:{n}")
                changed = True
            elif chosen == f"origin:{n}:type":
                if coordinates is not None:
                    o.typed = float(coordinates[n])
                o.source, changed = "type", True
            elif chosen == f"origin:{n}:step":
                o.source, changed = "step", True
            if o.source != "pick" and picking:
                self._end_pick()
                picking = False
            if o.source == "pick":
                kinds = ", ".join(f"#{p.face} {self._kind(p)}" for p in o.picks)
                self._say(ui, f"Centres: {kinds or 'none picked'}", ui.theme.dim)
                buttons = [(f"origin:{n}:clear", "Clear")]
                if picking:
                    buttons.append((f"origin:{n}:done", "Done picking"))
                done = self._row_buttons(ui, buttons)
                if done == f"origin:{n}:clear":
                    o.picks, changed = [], True
                elif done == f"origin:{n}:done":
                    self._end_pick()
                    changed = True
            value = float(coordinates[n]) if coordinates is not None else o.typed
            (typed,) = self._numbers_row(ui, [f"origin:{n}:value"], [value])
            if typed is not None and math.isfinite(typed):
                o.source, o.typed, changed = "type", typed, True
            self._step_error(ui, f"Translate {label}")
        if self.result is not None:
            origin = " ".join(
                w.format_number(round(float(v), 12)) for v in self.result.origin
            )
            self._say(ui, f"Origin in STEP coordinates: {origin}", ui.theme.dim)
        return changed
