"""Operation > Point groups: the faces the surface point exporter covers.

A group is named and has its own point spacing, edge offset and minimum
points per face (for faces too small for the spacing); its faces
are picked in the view, a cylinder's or cone's faces together (see
`point_groups`). Groups are exported in the order listed here (Up/Down),
features in the order picked. Picking: `Pick faces`, then each click on a
face adds its feature or, clicked again, removes it, until `Done picking`
(Esc cancels); a face another group holds moves to this one when saved.
The page announces pick mode with the `("pick", "groups")` action and is
handed clicks through `picked`, like the Alignments page.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ...alignment import AlignmentError
from ...features import FacePick, FeatureReader
from ...point_groups import (
    WARN_POINTS,
    FaceRef,
    PointGroup,
    check_group,
    feature_of,
    load_groups,
    save_groups,
)
from ...points import estimate_group
from ...scene import Scene
from ...surfaces import (
    Cone,
    Cylinder,
    Extrusion,
    Plane,
    Revolution,
    Sphere,
    Surface,
    Torus,
)
from .. import widgets as w
from ..core import Rect, Ui
from ..theme import RGBA
from .base import Frame, ViewState
from .points_page import MIN_POINTS, OFFSET, SPACING, nice, unit_name

#: The editor's fields, as error keys.
_FIELDS = ("Name", "Spacing", "Offset", "Minimum")

__all__ = ["PointGroupsPage"]


def _kind(surface: Surface) -> str:
    kinds: list[tuple[type[Surface], str]] = [
        (Plane, "plane"),
        (Cylinder, "cylinder"),
        (Cone, "cone"),
        (Sphere, "sphere"),
        (Torus, "torus"),
        (Revolution, "revolution"),
        (Extrusion, "extrusion"),
    ]
    return next((name for cls, name in kinds if isinstance(surface, cls)), "surface")


class PointGroupsPage:
    """The list of a file's point groups and the editor of one.

    Args:
        scene: The scene the faces are picked on.
        step_file: The STEP file (its groups are stored by its content);
            None: nothing is stored.
        save: Writes the groups (default `save_groups` for `step_file`).

    Attributes:
        groups: The file's groups, in export order.
        selected: The one chosen in the list.
        editing: A copy of the group being edited (or the new one).
        waiting: Clicks in the view pick faces.
        errors: What blocks Save, by field (`"Name"`, `"Spacing"`,
            `"Offset"`, `"Minimum"`).
        messages: About the stored file (a bad file, a failed save).
        notes: About the last picks (a face moved from another group).
        lines: The texts of the last frame (for tests).
    """

    menu = "Operation"
    name = "point-groups"

    def __init__(
        self,
        scene: Scene,
        step_file: Path | None,
        save: Callable[[list[PointGroup]], None] | None = None,
    ) -> None:
        self.scene = scene
        self.step_file = step_file
        self.reader = FeatureReader(scene)
        self._save = save
        self.groups: list[PointGroup] = []
        self.messages: list[str] = []
        if step_file is not None:
            self.groups, self.messages = load_groups(step_file)
        self.selected: int | None = None
        self.editing: PointGroup | None = None
        self._index: int | None = None  # of the group edited; None: new
        self._moved: set[FaceRef] = set()  # taken from other groups on Save
        self.waiting = False
        self.errors: dict[str, str] = {}
        self.notes: list[str] = []
        self.lines: list[str] = []
        self._confirm = False
        self._announce: list[tuple[str, object]] = []
        self._name = w.TextState()
        self._numbers: dict[str, w.NumberState] = {}
        self.density = w.Slider()
        self.edge = w.Slider()
        self.least = w.Slider()
        self.scroll = w.ScrollArea()
        lo, hi = scene.bounds()
        self.diagonal = float(np.linalg.norm(hi - lo)) or 1.0
        self.unit = unit_name(scene.length_unit)

    def label(self) -> str:
        """The page's menu text."""
        return "Point groups"

    # ---------------------------------------------------------------- state
    def faces(self) -> list[FaceRef]:
        """The faces of the group being edited (none when not editing)."""
        return [] if self.editing is None else self.editing.faces()

    def taken(self) -> list[FaceRef]:
        """The faces other groups hold (those being moved excepted)."""
        return [
            ref
            for i, g in enumerate(self.groups)
            if i != self._index
            for ref in g.faces()
            if ref not in self._moved
        ]

    def rebuilt(self, scene: Scene) -> None:
        """Pick on another tessellation of the same file (faces keep their ids)."""
        self.scene = scene
        self.reader = FeatureReader(scene)
        lo, hi = scene.bounds()
        self.diagonal = float(np.linalg.norm(hi - lo)) or 1.0
        self.unit = unit_name(scene.length_unit)

    def picked(self, pick: FacePick) -> None:
        """A face clicked in the view: add its feature, or remove it."""
        group = self.editing
        if group is None:
            return
        ref = (pick.body, pick.face)
        for k, feature in enumerate(group.features):
            if ref in feature:
                del group.features[k]
                self._moved -= set(feature)
                self.notes = []
                return
        try:
            self.reader.geometry(*ref)
        except AlignmentError as exc:
            self.notes = [f"#{pick.face}: {exc}"]
            return
        feature = feature_of(self.reader, ref)
        self.notes = []
        for r in feature:
            holder = next(
                (
                    g
                    for i, g in enumerate(self.groups)
                    if i != self._index and r in g.faces()
                ),
                None,
            )
            if holder is not None and r not in self._moved:
                self._moved.add(r)
                self.notes.append(f"#{r[1]} moved from {holder.name}")
        group.features.append(feature)

    def cancel_pick(self) -> None:
        """Stop picking (Escape in the view)."""
        if self.waiting:
            self._end_pick()

    def _start_pick(self) -> None:
        self.waiting = True
        self._announce.append(("pick", "groups"))

    def _end_pick(self) -> None:
        self.waiting = False
        self._announce.append(("pick", None))

    def _check(self) -> None:
        group = self.editing
        if group is None:
            self.errors = {}
            return
        others = [g.name for i, g in enumerate(self.groups) if i != self._index]
        self.errors = check_group(group, others, self.diagonal)

    def _new_name(self) -> str:
        taken = {g.name.casefold() for g in self.groups}
        n = 1
        while f"group {n}" in taken:
            n += 1
        return f"Group {n}"

    def _new_group(self) -> PointGroup:
        lo, hi = (math.log(f * self.diagonal) for f in SPACING)
        return PointGroup(self._new_name(), nice(math.exp(lo + (hi - lo) * 0.6)))

    def _begin(self, group: PointGroup, index: int | None) -> None:
        self.editing, self._index = group, index
        self._name = w.TextState(text=group.name)
        self._numbers = {}
        self._moved = set()
        self._confirm = False
        self.notes = []
        self._check()

    def _store(self, frame: Frame) -> None:
        """Write the groups; a failure is shown on the page."""
        try:
            if self._save is not None:
                self._save(list(self.groups))
            elif self.step_file is not None:
                save_groups(self.step_file, self.groups)
        except OSError as exc:
            self.messages = [f"Could not save the point groups: {exc}"]
            return
        self.messages = []
        frame.act("point-groups", list(self.groups))

    def _can_store(self) -> bool:
        return self.step_file is not None or self._save is not None

    def _finish(self, frame: Frame) -> None:
        group = self.editing
        self._check()
        if group is None or self.errors or not self._can_store():
            return
        group.name = group.name.strip()
        for i, other in enumerate(self.groups):
            if i != self._index:
                other.features = [f for f in other.features if not set(f) & self._moved]
        if self._index is None:
            self.groups.append(group)
            self.selected = len(self.groups) - 1
        else:
            self.groups[self._index] = group
        self._close()
        self._store(frame)

    def _close(self) -> None:
        if self.waiting:
            self._end_pick()
        self.editing, self._index = None, None
        self._moved = set()
        self.errors, self.notes = {}, []

    def _move(self, frame: Frame, step: int) -> None:
        i = self.selected
        if i is None or not 0 <= i + step < len(self.groups):
            return
        g = self.groups
        g[i], g[i + step] = g[i + step], g[i]
        self.selected = i + step
        self._store(frame)
        frame.redraw = True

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

    def _buttons(self, ui: Ui, items: list[tuple[str, str, bool]]) -> str | None:
        """Buttons side by side: `(key, text, enabled)`; the key clicked."""
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is None:
            return None
        gap = ui.scale * 2
        width = (r.w - gap * (len(items) - 1)) / len(items)
        clicked = None
        for k, (key, text, enabled) in enumerate(items):
            cell = Rect(r.x + k * (width + gap), r.y, width, ui.row_h)
            if w.button(ui, text, cell, key=key, enabled=enabled):
                clicked = key
        return clicked

    def _content(self, ui: Ui, frame: Frame) -> None:
        dim, error = ui.theme.dim, ui.theme.error
        w.heading(ui, "Point groups (export order)")
        if not self._can_store():
            self._say(ui, "No STEP file: point groups are not stored.", dim)
        for m in self.messages:
            self._say(ui, m, error)
        if not self.groups:
            self._say(ui, "No groups yet: only grouped faces are exported.", dim)
        for i, g in enumerate(self.groups):
            faces = len(g.faces())
            text = f"{i + 1}. {g.name}  ({faces} face{'s' * (faces != 1)})"
            if w.selectable(
                ui, f"groups:item:{i}", [(text, 0.0)], selected=i == self.selected
            ):
                self.selected, self._confirm = i, False
                frame.redraw = True
        idle = self.editing is None
        chosen = self.selected is not None and self.selected < len(self.groups)
        top = chosen and self.selected == 0
        bottom = chosen and self.selected == len(self.groups) - 1
        clicked = self._buttons(
            ui,
            [
                ("groups:add", "Add", idle),
                ("groups:edit", "Edit", idle and chosen),
                ("groups:remove", "Remove", idle and chosen),
                ("groups:up", "Up", idle and chosen and not top),
                ("groups:down", "Down", idle and chosen and not bottom),
            ],
        )
        index = self.selected or 0
        if clicked == "groups:add":
            self._begin(self._new_group(), None)
        elif clicked == "groups:edit":
            self._begin(copy.deepcopy(self.groups[index]), index)
        elif clicked == "groups:remove":
            self._confirm = True
        elif clicked in ("groups:up", "groups:down"):
            self._move(frame, -1 if clicked == "groups:up" else 1)
        if clicked is not None:
            frame.redraw = True
        if self._confirm and chosen and idle:
            self._say(ui, f"Remove {self.groups[index].name!r}?", error)
            choice = self._buttons(
                ui,
                [
                    ("groups:remove-yes", "Yes, remove", True),
                    ("groups:remove-no", "No", True),
                ],
            )
            if choice == "groups:remove-yes":
                del self.groups[index]
                self.selected, self._confirm = None, False
                self._store(frame)
            elif choice == "groups:remove-no":
                self._confirm = False
            if choice is not None:
                frame.redraw = True
        if self.editing is not None:
            self._editor(ui, frame, self.editing)

    def _number(self, key: str, value: float) -> w.NumberState:
        state = self._numbers.get(key)
        if state is None:
            state = self._numbers[key] = w.NumberState(value)
        state.show(value)
        return state

    def _error(self, ui: Ui, field: str) -> None:
        if field in self.errors:
            self._say(ui, self.errors[field], ui.theme.error)

    def _editor(self, ui: Ui, frame: Frame, group: PointGroup) -> None:
        dim, u = ui.theme.dim, self.unit
        w.heading(ui, "Editing" if self._index is not None else "New group")
        self._say(ui, "Name", dim)
        changed = False
        if w.text_field(ui, "groups:name", self._name, 40):
            group.name = self._name.text
            changed = True
        self._error(ui, "Name")
        # Spacing: the slider (as density) and the exact value.
        lo, hi = (math.log(f * self.diagonal) for f in SPACING)
        spacing = group.spacing
        at = (math.log(spacing) - lo) / (hi - lo) if spacing > 0 else 0.0
        moved = self.density.layout(
            ui, "groups:spacing", "Point spacing", f"{spacing:g} {u}", 1.0 - at
        )
        if moved is not None:
            value = nice(math.exp(lo + (hi - lo) * (1.0 - moved)))
            if value != group.spacing:
                group.spacing, changed = value, True
        if w.number_field(ui, "groups:spacing-value", self._number("spacing", spacing)):
            group.spacing, changed = self._numbers["spacing"].value, True
        self._error(ui, "Spacing")
        # Edge offset.
        top = OFFSET * self.diagonal
        moved = self.edge.layout(
            ui,
            "groups:offset",
            "Edge offset",
            f"{group.offset:g} {u}",
            group.offset / top,
        )
        if moved is not None:
            value = nice(moved * top)
            if value != group.offset:
                group.offset, changed = value, True
        if w.number_field(
            ui, "groups:offset-value", self._number("offset", group.offset)
        ):
            group.offset, changed = self._numbers["offset"].value, True
        self._error(ui, "Offset")
        # Minimum points per face: the slider and the exact value.
        least = group.min_points
        moved = self.least.layout(
            ui,
            "groups:min-points",
            "Minimum points per face",
            f"{least:,}" if least else "off",
            least / MIN_POINTS,
        )
        if moved is not None:
            value = round(moved * MIN_POINTS)
            if value != group.min_points:
                group.min_points, changed = value, True
        if w.number_field(
            ui, "groups:min-points-value", self._number("min_points", least)
        ):
            typed = self._numbers["min_points"].value
            group.min_points = round(typed) if abs(typed) < 1e15 else -1
            changed = True
        self._error(ui, "Minimum")
        if changed:
            self._check()
            frame.redraw = True
        # The faces.
        w.heading(ui, "Faces (in export order)")
        if not group.features:
            self._say(ui, "None picked yet.", dim)
        for k, feature in enumerate(list(group.features)):
            if self._feature_row(ui, k, feature):
                del group.features[k]
                self._moved -= set(feature)
                frame.redraw = True
                break
        if group.features and "Spacing" not in self.errors:
            about = estimate_group(self.scene, group)
            self._say(ui, f"About {about:,} points", dim)
            if about > WARN_POINTS:
                self._say(
                    ui, "That many points may take a while to write.", ui.theme.error
                )
        for note in self.notes:
            self._say(ui, note, ui.theme.heading)
        if self.waiting:
            self._say(
                ui,
                "Click faces in the view to add or remove them (Esc cancels).",
                ui.theme.heading,
            )
            if w.button(ui, "Done picking", key="groups:done"):
                self._end_pick()
                frame.redraw = True
        elif w.button(ui, "Pick faces", key="groups:pick"):
            self._start_pick()
            frame.redraw = True
        ui.space()
        choice = self._buttons(
            ui,
            [
                ("groups:save", "Save", self._can_store() and not self.errors),
                ("groups:cancel", "Cancel", True),
            ],
        )
        if choice == "groups:save":
            self._finish(frame)
        elif choice == "groups:cancel":
            self._close()
        if choice is not None:
            frame.redraw = True

    def _feature_row(self, ui: Ui, k: int, feature: list[FaceRef]) -> bool:
        """One feature's line with its remove button; whether it was clicked."""
        r = ui.row(ui.row_h + ui.scale * 2)
        if r is None:
            return False
        body, face = feature[0]
        try:
            kind = _kind(self.reader.geometry(body, face).surface)
            text = f"#{face} {kind}"
            if len(feature) > 1:
                text += f" ({len(feature)} faces)"
        except AlignmentError:
            text = f"#{face} missing"
        self.lines.append(text)
        width = 8 * ui.char_w
        ui.text(r.x, ui.text_y(r), ui.fit(text, r.w - width - ui.char_w))
        cell = Rect(r.x + r.w - width, r.y, width, ui.row_h)
        return w.button(ui, "Remove", cell, key=f"groups:feature:{k}:remove")
