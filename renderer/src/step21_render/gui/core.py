"""The immediate-mode core: geometry, input, text, drawing and row layout.

Each frame the caller makes a `Ui` with that frame's mouse input and calls
widgets (`widgets`, or its own: a widget is any function that takes rows from
the `Ui`, draws into it and consumes input) in layout order. Drawing appends
textured quads to the `Ui`; `vertices()` returns them for `gl.UiRenderer` to
draw in one call. Nothing persists between frames except what the caller
keeps (scroll offsets, the open tab). This module needs only numpy, so layout
and hit testing are tested without OpenGL.

Coordinates are framebuffer pixels, origin at the top left. Text is drawn
with a `fonts.Font` at the `Ui`'s scale; colours come from its `theme.Theme`.

Widgets are laid out top to bottom inside a *region* (`begin` / `end`): a
rectangle with a vertical scroll offset. A widget wholly or partly outside the
region is not drawn and cannot be clicked, which is the region's clipping
(rows are small, so whole-row clipping is enough).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import FloatArray
from .fonts import Font, default_font
from .theme import DARK, RGBA, Theme

#: Floats per vertex: x, y, u, v, r, g, b, a.
STRIDE = 8

#: What a cut text ends with.
_ELLIPSIS = ".."


@dataclass(frozen=True, slots=True)
class Rect:
    """An axis-aligned rectangle in pixels (`x`, `y` = top left)."""

    x: float
    y: float
    w: float
    h: float

    def contains(self, px: float, py: float) -> bool:
        """Whether the point lies inside (left/top edges included)."""
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def inside(self, other: Rect) -> bool:
        """Whether this rectangle lies wholly within `other`."""
        return (
            self.x >= other.x
            and self.y >= other.y
            and self.x + self.w <= other.x + other.w
            and self.y + self.h <= other.y + other.h
        )


@dataclass(slots=True)
class UiInput:
    """One frame's mouse input, in framebuffer pixels.

    Attributes:
        mouse: The cursor, or None when it is not over the GUI.
        clicked: The left button went down since the last frame (consumed
            by the first widget under the cursor).
        scroll: Wheel steps since the last frame (positive = up).
        down: The left button is held after a press on the GUI (a drag);
            while it is, `mouse` follows the cursor anywhere in the window.
        chars: Text typed since the last frame (for a focused text field).
        keys: Editing keys pressed since the last frame, in order:
            `"backspace"`, `"delete"`, `"left"`, `"right"`, `"home"`,
            `"end"`, `"enter"`, `"escape"`, `"tab"`.
    """

    mouse: tuple[float, float] | None = None
    clicked: bool = False
    scroll: float = 0.0
    down: bool = False
    chars: str = ""
    keys: tuple[str, ...] = ()


@dataclass(slots=True)
class _Region:
    rect: Rect
    top: float
    cursor: float


@dataclass(slots=True)
class Ui:
    """One frame of GUI.

    Args:
        input: The frame's mouse input.
        scale: The content scale: pixels per font pixel of the default font,
            and the unit of paddings and gaps (1, 2, 3, ...).
        font: The font (`fonts.default_font()` if not given); kept as
            `font.at(scale)`.
        theme: The colours.

    Attributes:
        widgets: The rectangle of every widget drawn, by key (for tests and
            for callers that need to know where something went).
        focused: A text field has the keyboard after this frame (the viewer
            then sends keys to the GUI, not to its shortcuts).
        pressed: The frame began with a click (taken or not): a focused
            field loses focus when it fell elsewhere.
    """

    input: UiInput
    scale: int = 2
    font: Font = field(default_factory=default_font)
    theme: Theme = DARK
    widgets: dict[str, Rect] = field(default_factory=dict)
    focused: bool = False
    pressed: bool = False
    _quads: list[tuple[float, ...]] = field(default_factory=list)
    _regions: list[_Region] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.font = self.font.at(self.scale)
        self.pressed = self.input.clicked

    # ---------------------------------------------------------------- metrics
    @property
    def char_w(self) -> float:
        """A typical character's width (of `M`; every one's in a monospace font)."""
        return self.font.glyph("M").advance

    @property
    def text_h(self) -> int:
        """Height of a line of text (glyphs and spacing)."""
        return self.font.line_height

    @property
    def row_h(self) -> int:
        """Height of one widget row."""
        return self.text_h + 4 * self.scale

    @property
    def pad(self) -> int:
        """Inner padding."""
        return 4 * self.scale

    def text_width(self, text: str) -> float:
        """Width of `text` in pixels."""
        glyph = self.font.glyph
        return sum(glyph(c).advance for c in text)

    def _prefix(self, text: str, width: float, suffix: str = "") -> int:
        """The most characters of `text` that fit in `width` with `suffix`."""
        room = width - self.text_width(suffix)
        glyph, used = self.font.glyph, 0.0
        for i, char in enumerate(text):
            used += glyph(char).advance
            if used > room:
                return i
        return len(text)

    def fit(self, text: str, width: float) -> str:
        """`text` cut to `width` pixels, ending in `..` when cut."""
        if self.text_width(text) <= width:
            return text
        if self.text_width(_ELLIPSIS) <= width:
            return text[: self._prefix(text, width, _ELLIPSIS)] + _ELLIPSIS
        return text[: self._prefix(text, width)]

    def wrap(self, text: str, width: float) -> list[str]:
        """`text` broken into lines of at most `width` pixels.

        Lines break at spaces where possible and inside longer words (at
        least one character per line).
        """
        lines: list[str] = []
        for paragraph in text.split("\n"):
            line = ""
            for word in paragraph.split(" "):
                while self.text_width(word) > width:  # longer than a line
                    n = max(self._prefix(word, width), 1)
                    if n == len(word):  # one character, wider than a line
                        break
                    if line:
                        lines.append(line)
                        line = ""
                    lines.append(word[:n])
                    word = word[n:]
                candidate = f"{line} {word}" if line else word
                if self.text_width(candidate) <= width:
                    line = candidate
                else:
                    if line:
                        lines.append(line)
                    line = word
            lines.append(line)
        return lines

    # -------------------------------------------------------------- drawing
    def quad(self, r: Rect, uv: tuple[float, float, float, float], color: RGBA) -> None:
        """A textured rectangle: `uv` is its atlas rectangle."""
        x0, y0, x1, y1 = r.x, r.y, r.x + r.w, r.y + r.h
        u0, v0, u1, v1 = uv
        for x, y, u, v in (
            (x0, y0, u0, v0),
            (x1, y0, u1, v0),
            (x1, y1, u1, v1),
            (x0, y0, u0, v0),
            (x1, y1, u1, v1),
            (x0, y1, u0, v1),
        ):
            self._quads.append((x, y, u, v, *color))

    def rect(self, r: Rect, color: RGBA) -> None:
        """A filled rectangle."""
        u, v = self.font.solid
        self.quad(r, (u, v, u, v), color)

    def text(self, x: float, y: float, text: str, color: RGBA | None = None) -> None:
        """Text with its top left corner at (x, y), snapped to whole pixels."""
        color = self.theme.text if color is None else color
        pen: float = round(x)
        y = round(y)
        for char in text:
            g = self.font.glyph(char)
            if not char.isspace():
                self.quad(Rect(pen + g.dx, y + g.dy, g.w, g.h), g.uv, color)
            pen += g.advance

    def text_y(self, r: Rect) -> float:
        """The top of a line of text centred vertically in `r`."""
        return r.y + (r.h - self.text_h) / 2 + self.scale

    def vertices(self) -> FloatArray:
        """Everything drawn so far: (n, STRIDE) float32 triangle vertices."""
        if not self._quads:
            return np.empty((0, STRIDE), dtype=np.float32)
        return np.asarray(self._quads, dtype=np.float32)

    # -------------------------------------------------------------- input
    def hovered(self, r: Rect) -> bool:
        """Whether the cursor is over `r`."""
        m = self.input.mouse
        return m is not None and r.contains(*m)

    def take_click(self, r: Rect) -> bool:
        """Consume this frame's click if it fell on `r`."""
        if self.input.clicked and self.hovered(r):
            self.input.clicked = False
            return True
        return False

    def take_scroll(self, r: Rect) -> float:
        """Consume this frame's wheel steps if the cursor is over `r`."""
        if self.input.scroll and self.hovered(r):
            steps, self.input.scroll = self.input.scroll, 0.0
            return steps
        return 0.0

    # -------------------------------------------------------------- layout
    def begin(self, rect: Rect, scroll: float = 0.0) -> None:
        """Start laying out rows in `rect`, scrolled down by `scroll` pixels."""
        top = rect.y + self.pad - scroll
        self._regions.append(_Region(rect, top, top))

    def end(self) -> float:
        """Finish the current region; return the height of its content."""
        region = self._regions.pop()
        return region.cursor - region.top + self.pad

    @property
    def inner_width(self) -> float:
        """The current region's width inside its padding."""
        return self._regions[-1].rect.w - 2 * self.pad

    def row(self, height: float | None = None) -> Rect | None:
        """Take the next row; None when it falls outside the region."""
        region = self._regions[-1]
        h = self.row_h if height is None else height
        r = Rect(region.rect.x + self.pad, region.cursor, self.inner_width, h)
        region.cursor += h
        return r if r.inside(region.rect) else None

    def space(self, height: float | None = None) -> None:
        """Leave a gap (half a row by default)."""
        self._regions[-1].cursor += self.row_h / 2 if height is None else height
