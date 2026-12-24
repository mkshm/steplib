"""Settings > Tessellation: accuracy and watertight tolerance, saved per user."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ... import cache
from ...settings import LIMITS, Settings
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState

#: The values the `-`/`+` buttons step through (a value off these, read from
#: the file, steps to the next one either way).
SAG = (5e-5, 1e-4, 1.5e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
ANGLE = (2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 45.0, 60.0)
SEGMENTS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
WELD = (0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)


def step(ladder: tuple[float, ...], value: float, direction: int) -> float:
    """The next value of `ladder` above (`direction` 1) or below (-1) `value`.

    `value` itself when there is none.
    """
    eps = 1e-9 * max(abs(value), 1e-300)
    if direction > 0:
        return next((v for v in ladder if v > value + eps), value)
    return next((v for v in reversed(ladder) if v < value - eps), value)


def _percent(fraction: float) -> str:
    return f"{fraction * 100:.3g} % of size"


class SettingsPage:
    """Edits a copy of the settings; Apply asks for them (`("settings", s)`).

    The viewer saves them to the per-user file and tessellates the model
    again.

    Args:
        settings: The settings in use.
        path: The settings file, shown on the page.
        messages: What could not be used from the file.

    Attributes:
        applied: The settings in use.
        draft: The settings being edited.
    """

    menu = "Settings"
    name = "Tessellation"

    def __init__(
        self,
        settings: Settings,
        path: Path | None = None,
        messages: list[str] | None = None,
    ) -> None:
        self.applied = settings
        self.draft = settings
        self.path = path
        self.messages = list(messages or [])
        self.scroll = w.ScrollArea()
        self._kept = cache.usage()

    def label(self) -> str:
        """The page's menu text."""
        return "Tessellation and watertight"

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the settings out in `body`, scrolled."""
        del state  # the settings do not depend on it
        frame.redraw |= self.scroll.layout(ui, body, lambda: self._content(ui, frame))

    def _stepper(
        self,
        ui: Ui,
        field: str,
        text: str,
        ladder: tuple[float, ...],
        shown: str,
    ) -> None:
        value = float(getattr(self.draft, field))
        low, high = LIMITS[field]
        down, up = step(ladder, value, -1), step(ladder, value, 1)
        clicked = w.stepper(
            ui,
            field,
            text,
            shown,
            down=down != value and down >= low,
            up=up != value and up <= high,
        )
        if clicked:
            new = up if clicked > 0 else down
            d = self.draft
            self.draft = {
                "sag": lambda: replace(d, sag=new),
                "angle": lambda: replace(d, angle=new),
                "max_segments": lambda: replace(d, max_segments=int(new)),
                "weld": lambda: replace(d, weld=new),
            }[field]()

    def _content(self, ui: Ui, frame: Frame) -> None:
        d = self.draft
        dim = ui.theme.dim
        w.heading(ui, "Quality")
        preset = w.buttons(ui, ["Draft", "Normal", "Fine"], 3)
        if preset is not None:
            self.draft = d = d.with_quality(preset.lower())
        quality = d.quality()
        w.label(ui, f"Preset: {quality or 'custom'}", dim)
        w.heading(ui, "Tessellation")
        self._stepper(ui, "sag", "Chordal deviation", SAG, _percent(d.sag))
        self._stepper(ui, "angle", "Angle per segment", ANGLE, f"{d.angle:g} deg")
        self._stepper(
            ui, "max_segments", "Segments per span", SEGMENTS, f"{d.max_segments}"
        )
        w.label(
            ui,
            "Smaller deviation and angle: smoother curves, more triangles, "
            "slower loading.",
            dim,
        )
        w.heading(ui, "Watertightness")
        weld = f"{d.weld:.0e} of size" if d.weld else "off"
        self._stepper(ui, "weld", "Sewing tolerance", WELD, weld)
        w.label(
            ui,
            "The widest gap sewn by position when a solid's faces do not share "
            "their edges (boolean operands), and the weld distance of the "
            "Mesh page's check.",
            dim,
        )
        w.heading(ui, "Reopening files")
        w.label(ui, f"Keep meshes on disk: {'yes' if d.cache_meshes else 'no'}")
        choice = w.buttons(ui, ["No", "Yes"], 2)
        if choice is not None:
            self.draft = d = replace(d, cache_meshes=choice == "Yes")
        w.label(
            ui,
            "Yes: a file opened again with the same settings loads from its "
            "kept mesh. It counts from the next time a file is opened.",
            dim,
        )
        count, size = self._kept
        w.label(ui, f"Kept: {count} ({size / 1e6:.0f} MB) in {cache.cache_dir()}", dim)
        if w.button(ui, "Delete kept meshes", enabled=count > 0):
            cache.clear()
            self._kept = cache.usage()
            frame.redraw = True
        ui.space()
        changed = self.draft != self.applied
        same = self.draft.same_meshes(self.applied)
        text = "Apply" if changed and same else "Apply and re-tessellate"
        if w.button(ui, text, enabled=changed):
            frame.act("settings", self.draft)
        r = ui.row()
        if r is not None:
            gap = 2 * ui.scale
            half = (r.w - gap) / 2
            if w.button(ui, "Revert", Rect(r.x, r.y, half, r.h), enabled=changed):
                self.draft = self.applied
            defaults = self.draft != Settings()
            right = Rect(r.x + half + gap, r.y, half, r.h)
            if w.button(ui, "Defaults", right, enabled=defaults):
                self.draft = Settings()
        w.heading(ui, "Settings file")
        w.label(ui, str(self.path) if self.path else "(not saved)", dim)
        for message in self.messages:
            w.label(ui, message, ui.theme.heading)
