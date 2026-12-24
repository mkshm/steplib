"""The standard widgets, as functions of a `core.Ui`.

Each takes the next row(s) of the current region, draws itself and returns
what the user did this frame. Widgets know nothing of each other: a new one
is a function written the same way (`ui.row()`, draw with `ui.rect` /
`ui.text`, `ui.take_click`), here or in the caller's code. Clickable widgets
record their rectangle in `ui.widgets` under their key.

`ScrollArea` keeps the scroll offset of a region across frames, with a
scroll bar; `TextState` and `NumberState` keep a text field's text, caret
and focus (`text_field`, `number_field`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from .core import Rect, Ui
from .theme import RGBA


def label(ui: Ui, text: str, color: RGBA | None = None, *, wrap: bool = True) -> None:
    """Text, wrapped to the region's width (or cut when `wrap=False`)."""
    width = ui.inner_width
    for line in ui.wrap(text, width) if wrap else [ui.fit(text, width)]:
        r = ui.row(ui.text_h + ui.scale * 2)
        if r is not None:
            ui.text(r.x, r.y + ui.scale, line, color)


def heading(ui: Ui, text: str) -> None:
    """A section heading with a rule under it."""
    ui.space(ui.scale * 3)
    r = ui.row()
    if r is not None:
        color = ui.theme.heading
        ui.text(r.x, ui.text_y(r), ui.fit(text, r.w), color)
        ui.rect(Rect(r.x, r.y + r.h - ui.scale, r.w, ui.scale), color)
    ui.space(ui.scale * 2)


def pair(ui: Ui, key: str, value: str, key_chars: int = 16) -> None:
    """A `key  value` row; the value wraps under itself."""
    inner = ui.inner_width
    split = min(key_chars * ui.char_w, inner / 2)
    lines = ui.wrap(value, inner - split) or [""]
    for i, line in enumerate(lines):
        r = ui.row(ui.text_h + ui.scale * 3)
        if r is None:
            continue
        if i == 0:
            ui.text(r.x, r.y + ui.scale, ui.fit(key, split - ui.char_w), ui.theme.dim)
        ui.text(r.x + split, r.y + ui.scale, line)


def button(
    ui: Ui,
    text: str,
    r: Rect | None = None,
    *,
    key: str | None = None,
    enabled: bool = True,
) -> bool:
    """A push button (a whole row unless `r` is given); True when clicked.

    A disabled button is drawn dimmed and cannot be clicked.
    """
    r = ui.row() if r is None else r
    if r is None:
        return False
    ui.widgets[key or text] = r
    theme = ui.theme
    if not enabled:
        ui.rect(r, theme.background)
        ui.rect(Rect(r.x, r.y + r.h - ui.scale, r.w, ui.scale), theme.widget)
    else:
        ui.rect(r, theme.hover if ui.hovered(r) else theme.widget)
    shown = ui.fit(text, r.w - 2 * ui.scale)
    color = theme.text if enabled else theme.dim
    ui.text(r.x + (r.w - ui.text_width(shown)) / 2, ui.text_y(r), shown, color)
    return enabled and ui.take_click(r)


def buttons(ui: Ui, labels: list[str], columns: int) -> str | None:
    """A grid of equal buttons; the label of the one clicked, if any."""
    clicked = None
    gap = ui.scale * 2
    for start in range(0, len(labels), columns):
        r = ui.row(ui.row_h + gap)
        for i, text in enumerate(labels[start : start + columns]):
            if r is None:
                continue
            w = (r.w - gap * (columns - 1)) / columns
            if button(ui, text, Rect(r.x + i * (w + gap), r.y, w, ui.row_h)):
                clicked = text
    return clicked


def checkbox(ui: Ui, text: str, value: bool) -> bool:
    """A check box; True when clicked (the caller flips the value)."""
    r = ui.row()
    if r is None:
        return False
    ui.widgets[text] = r
    theme, s = ui.theme, ui.scale
    if ui.hovered(r):
        ui.rect(r, theme.hover)
    box = ui.text_h - 2 * s
    y = r.y + (r.h - box) / 2
    ui.rect(Rect(r.x + s, y, box, box), theme.dim)
    inner = Rect(r.x + 2 * s, y + s, box - 2 * s, box - 2 * s)
    ui.rect(inner, theme.accent if value else theme.widget)
    x = r.x + box + 4 * s
    ui.text(x, ui.text_y(r), ui.fit(text, r.x + r.w - x))
    return ui.take_click(r)


def selectable(
    ui: Ui,
    key: str,
    columns: list[tuple[str, float]],
    *,
    selected: bool = False,
    marked: bool = False,
) -> bool:
    """A list row of text columns `(text, x offset)`; True when clicked.

    `selected` rows are filled with the theme's selection colour, `marked`
    ones tinted.
    """
    r = ui.row()
    if r is None:
        return False
    ui.widgets[key] = r
    theme = ui.theme
    if selected:
        ui.rect(r, theme.selected)
    elif marked:
        ui.rect(r, theme.marked)
    elif ui.hovered(r):
        ui.rect(r, theme.hover)
    if marked:
        ui.rect(Rect(r.x, r.y, 2 * ui.scale, r.h), theme.accent)
    offsets = [x for _, x in columns[1:]] + [r.w]
    for (text, x), end in zip(columns, offsets, strict=True):
        width = end - x - ui.char_w
        ui.text(r.x + 3 * ui.scale + x, ui.text_y(r), ui.fit(text, width))
    return ui.take_click(r)


def stepper(
    ui: Ui,
    key: str,
    text: str,
    value: str,
    *,
    down: bool = True,
    up: bool = True,
) -> int:
    """A labelled value with `-` and `+` buttons.

    Args:
        ui: The frame.
        key: Widget key; the buttons are `<key>:-` and `<key>:+`.
        text: The label.
        value: The value as shown.
        down: The `-` button is enabled.
        up: The `+` button is enabled.

    Returns:
        -1 or +1 when a button was clicked, else 0.
    """
    r = ui.row(ui.row_h + ui.scale)
    if r is None:
        return 0
    side = ui.row_h
    gap = ui.scale
    plus = Rect(r.x + r.w - side, r.y, side, ui.row_h)
    minus = Rect(plus.x - gap - side, r.y, side, ui.row_h)
    shown = ui.fit(value, r.w / 2 - 2 * side)
    value_x = minus.x - 2 * ui.scale - ui.text_width(shown)
    ui.text(r.x, ui.text_y(plus), ui.fit(text, value_x - r.x - ui.char_w))
    ui.text(value_x, ui.text_y(plus), shown, ui.theme.heading)
    step = 0
    if button(ui, "-", minus, key=f"{key}:-", enabled=down):
        step = -1
    if button(ui, "+", plus, key=f"{key}:+", enabled=up):
        step = 1
    return step


@dataclass(slots=True)
class ScrollArea:
    """A region scrolled with the wheel, kept across frames.

    Attributes:
        offset: How far down the content is scrolled, in pixels.
        content: The content's height in the last frame (0 before the first).
        wheel_rows: Rows scrolled per wheel step.
    """

    offset: float = 0.0
    content: float = 0.0
    wheel_rows: int = 3

    def layout(self, ui: Ui, rect: Rect, content: Callable[[], None]) -> bool:
        """Lay out `content` in `rect` at the current offset.

        Returns:
            Whether this frame showed too little and another must be drawn
            (the content shrank under the offset, which is now clamped).
        """
        wheel = ui.take_scroll(rect) * self.wheel_rows * ui.row_h
        self.offset = max(self.offset - wheel, 0.0)
        if self.content:  # stop at the end of what the last frame showed
            self.offset = min(self.offset, max(self.content - rect.h, 0.0))
        ui.begin(rect, self.offset)
        content()
        self.content = ui.end()
        # The content's height is only known now: if it shrank, this frame
        # may have shown too little.
        redraw = False
        most = max(self.content - rect.h, 0.0)
        if self.offset > most:
            self.offset = most
            redraw = True
        if self.content > rect.h:  # a scroll bar
            track = Rect(rect.x + rect.w - 2 * ui.scale, rect.y, 2 * ui.scale, rect.h)
            ui.rect(track, ui.theme.widget)
            h = rect.h * rect.h / self.content
            travel = (rect.h - h) * self.offset / (self.content - rect.h)
            ui.rect(Rect(track.x, rect.y + travel, track.w, h), ui.theme.dim)
        return redraw


@dataclass(slots=True)
class Slider:
    """A horizontal slider over a fraction 0..1, dragged with the mouse.

    Click anywhere on the track to jump there; keep the button down to drag
    (`UiInput.down`). Keep one `Slider` per control across frames.

    Attributes:
        dragging: A drag that started on this slider is in progress.
    """

    dragging: bool = False

    def layout(
        self, ui: Ui, key: str, text: str, shown: str, fraction: float
    ) -> float | None:
        """A label row (`text`, and `shown` on the right) and the track.

        Args:
            ui: The frame.
            key: Widget key of the track.
            text: The label.
            shown: The value as shown.
            fraction: The value's position, 0..1.

        Returns:
            The fraction under the mouse while clicked or dragged, else None.
        """
        r = ui.row()
        if r is not None:
            value = ui.fit(shown, r.w / 2)
            value_x = r.x + r.w - ui.text_width(value)
            ui.text(r.x, ui.text_y(r), ui.fit(text, value_x - r.x - ui.char_w))
            ui.text(value_x, ui.text_y(r), value, ui.theme.heading)
        t = ui.row(ui.row_h + ui.scale)
        if t is None:
            self.dragging = self.dragging and ui.input.down
            return None
        ui.widgets[key] = t
        theme, s = ui.theme, ui.scale
        fraction = min(1.0, max(0.0, fraction))
        knob_w = 3 * s
        mid = t.y + ui.row_h / 2
        span = t.w - knob_w
        ui.rect(Rect(t.x, mid - s, t.w, 2 * s), theme.widget)
        ui.rect(Rect(t.x, mid - s, knob_w / 2 + span * fraction, 2 * s), theme.accent)
        active = self.dragging or ui.hovered(t)
        knob = Rect(t.x + span * fraction, t.y + s, knob_w, ui.row_h - 2 * s)
        ui.rect(knob, theme.text if active else theme.dim)

        def at() -> float | None:
            mouse = ui.input.mouse
            if mouse is None or span <= 0:
                return None
            return min(1.0, max(0.0, (mouse[0] - t.x - knob_w / 2) / span))

        if ui.take_click(t):
            self.dragging = True
            return at()
        if self.dragging:
            if ui.input.down:
                return at()
            self.dragging = False
        return None


# --------------------------------------------------------------------------
# Text entry
# --------------------------------------------------------------------------
@dataclass(slots=True)
class TextState:
    """A text field's state across frames.

    Attributes:
        text: The text.
        caret: Where typing goes (characters from the start).
        focused: The field has the keyboard.
        saved: The text when it took focus (Escape restores it).
    """

    text: str = ""
    caret: int = 0
    focused: bool = False
    saved: str = ""


def _edit(state: TextState, chars: str, keys: tuple[str, ...]) -> str | None:
    """Apply typing to a focused field; `"commit"`/`"revert"` if it ends.

    Within one frame the editing keys go first, then the characters, then
    Enter, Tab or Escape (typing then Enter in one frame keeps the text).
    """
    t, c = state.text, min(max(state.caret, 0), len(state.text))
    ending = [k for k in keys if k in ("enter", "tab", "escape")]
    for key in [k for k in keys if k not in ending]:
        match key:
            case "backspace" if c > 0:
                t, c = t[: c - 1] + t[c:], c - 1
            case "delete":
                t = t[:c] + t[c + 1 :]
            case "left":
                c = max(c - 1, 0)
            case "right":
                c = min(c + 1, len(t))
            case "home":
                c = 0
            case "end":
                c = len(t)
            case _:
                pass
    for ch in chars:
        if ch.isprintable():
            t, c = t[:c] + ch + t[c:], c + 1
    for key in ending[:1]:
        match key:
            case "enter" | "tab":
                state.text, state.caret = t, c
                return "commit"
            case "escape":
                state.text, state.caret = state.saved, len(state.saved)
                return "revert"
            case _:
                pass
    state.text, state.caret = t, c
    return None


def text_field(
    ui: Ui,
    key: str,
    state: TextState,
    chars: int,
    r: Rect | None = None,
    *,
    color: RGBA | None = None,
) -> bool:
    """A one-line text field (a row of `chars` characters unless `r` is given).

    A click gives it the keyboard; Enter, Tab or a click elsewhere commits,
    Escape restores the text it had. Returns True on commit.
    """
    if r is None:
        row = ui.row()
        if row is None:
            return False
        r = Rect(row.x, row.y, min(row.w, chars * ui.char_w + 2 * ui.pad), row.h)
    ui.widgets[key] = r
    committed = False
    if ui.take_click(r):
        if not state.focused:
            state.focused, state.saved, state.caret = True, state.text, len(state.text)
    elif state.focused and ui.pressed and not ui.hovered(r):
        state.focused, committed = False, True
    if state.focused:
        ended = _edit(state, ui.input.chars, ui.input.keys)
        if ended is not None:
            state.focused, committed = False, ended == "commit"
    theme, s = ui.theme, ui.scale
    ui.rect(r, theme.accent if state.focused else theme.dim)
    inner = Rect(r.x + s, r.y + s, r.w - 2 * s, r.h - 2 * s)
    ui.rect(inner, theme.hover if ui.hovered(r) and not state.focused else theme.widget)
    room = inner.w - 2 * ui.pad
    shown, start = state.text, 0
    while shown and ui.text_width(shown) > room:  # keep the caret's end in view
        start += 1
        shown = state.text[start:]
    if state.focused and state.caret < start:
        start, shown = state.caret, ui.fit(state.text[state.caret :], room)
    x = inner.x + ui.pad
    ui.text(x, ui.text_y(r), shown, color)
    if state.focused:
        cx = x + ui.text_width(state.text[start : state.caret])
        ui.rect(
            Rect(min(cx, inner.x + inner.w - s), r.y + 2 * s, s, r.h - 4 * s),
            theme.text,
        )
    ui.focused = ui.focused or state.focused
    return committed


def format_number(value: float) -> str:
    """The shortest text that reads back as `value` (no trailing `.0`)."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def parse_number(text: str) -> float | None:
    """A finite number typed by the user, or None (never evaluated as code)."""
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass(slots=True)
class NumberState:
    """A number field's state: its value and the text being edited.

    Attributes:
        value: The last valid value committed (or shown).
        text: The field's text state.
        valid: The text reads as a finite number.
    """

    value: float
    text: TextState = field(default_factory=TextState)
    valid: bool = True

    def __post_init__(self) -> None:
        if not self.text.text:
            self.text.text = format_number(self.value)

    def show(self, value: float) -> None:
        """Show a value set by the program (left alone while being edited)."""
        if self.text.focused:
            return
        self.value, self.valid = value, True
        self.text.text = format_number(value)


def number_field(
    ui: Ui, key: str, state: NumberState, chars: int = 14, r: Rect | None = None
) -> bool:
    """A field for a finite number; True when a valid value was committed.

    Text that does not read as a finite number (`nan`, `inf`, `1e999`, ...)
    is shown in the error colour and keeps the last valid value.
    """
    color = None if state.valid else ui.theme.error
    if not text_field(ui, key, state.text, chars, r, color=color):
        return False
    value = parse_number(state.text.text)
    if value is None:
        state.valid = False
        return False
    state.value, state.valid = value, True
    return True
