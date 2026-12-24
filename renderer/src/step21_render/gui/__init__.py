"""A small immediate-mode GUI drawn with OpenGL in the viewer's own window.

No GUI toolkit: widgets append textured quads that one draw call renders, on
the window's own thread (Tk was tried: on Windows it shares the glfw thread's
message queue, which is fatal, and a Tk thread does not work on macOS).

Layers, each replaceable on its own:

* `core` — `Ui` (one frame: metrics, text, drawing, input, row layout),
  `Rect`, `UiInput`. numpy only.
* `widgets` — label, heading, pair, button(s), checkbox, selectable,
  stepper, `ScrollArea`: plain functions of a `Ui`.
* `menu` — `MenuBar`, a menu bar with drop-down `Menu`s.
* `status` — `build_status`, the status bar of background tasks
  (`progress.Progress`).
* `theme` — `Theme`, the colours (`DARK` by default).
* `fonts` — the `Font` protocol and `default_font()`, the embedded 5x7
  `fonts.bitmap.BitmapFont`.
* `gl` — `UiRenderer`, which draws a `Ui`'s vertices with moderngl.
* `panel` — the viewer's side panel (`InfoPanel`): `Page`s chosen from the
  menu bar.
"""

from __future__ import annotations

from .core import STRIDE, Rect, Ui, UiInput
from .fonts import Font, Glyph, default_font
from .menu import Menu, MenuBar, bar_height
from .status import build_status, status_height
from .theme import DARK, RGBA, Theme
from .widgets import ScrollArea

__all__ = [
    "DARK",
    "RGBA",
    "STRIDE",
    "Font",
    "Glyph",
    "Menu",
    "MenuBar",
    "Rect",
    "ScrollArea",
    "Theme",
    "Ui",
    "UiInput",
    "bar_height",
    "build_status",
    "default_font",
    "status_height",
]
