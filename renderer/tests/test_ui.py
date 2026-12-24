"""The fonts and the immediate-mode GUI (no OpenGL needed)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from step21_render.gui import DARK, STRIDE, Rect, Theme, Ui, UiInput, default_font
from step21_render.gui import widgets as w
from step21_render.gui.fonts import Glyph
from step21_render.gui.fonts import bitmap as font
from step21_render.gui.fonts.bitmap import BitmapFont

ACCENT = DARK.accent


def test_font_atlas() -> None:
    a = font.atlas()
    assert a.shape == (font.ROWS * font.CELL_H, font.COLUMNS * font.CELL_W)
    assert not a.flags.writeable
    assert set(np.unique(a)) == {0, 255}
    # 'I' is a centred vertical bar with serifs: column 2 fully set.
    i = font.glyph_index("I")
    y0, x0 = (i // font.COLUMNS) * font.CELL_H, (i % font.COLUMNS) * font.CELL_W
    assert (a[y0 : y0 + 7, x0 + 2] == 255).all()
    assert not a[y0 : y0 + 8, x0 + 5].any()  # the spacing column
    assert not a[y0 + 7, x0 : x0 + 6].any()  # the spacing row
    # The space is empty, the solid block full; others fall back to '?'.
    assert not a[0:8, 0:6].any()
    s = font.SOLID - font.FIRST
    sy, sx = (s // font.COLUMNS) * font.CELL_H, (s % font.COLUMNS) * font.CELL_W
    assert (a[sy : sy + 8, sx : sx + 6] == 255).all()
    assert font.glyph_index("é") == font.glyph_index("?") == ord("?") - 32
    assert font.glyph_index("\x7f") == font.glyph_index("?")


def test_metrics_fit_and_wrap() -> None:
    ui = Ui(UiInput(), scale=2)
    assert (ui.char_w, ui.text_h, ui.row_h) == (12, 16, 24)
    assert ui.text_width("abc") == 36
    assert ui.fit("abcdef", 72) == "abcdef"
    assert ui.fit("abcdefgh", 72) == "abcd.."
    assert ui.fit("abc", 12) == "a"
    assert ui.wrap("one two three", 12 * 7) == ["one two", "three"]
    assert ui.wrap("abcdefghij", 12 * 4) == ["abcd", "efgh", "ij"]
    assert ui.wrap("ab cdefghij", 12 * 4) == ["ab", "cdef", "ghij"]
    assert ui.wrap("a\nb", 120) == ["a", "b"]
    assert ui.wrap("", 120) == [""]


def test_text_and_rect_vertices() -> None:
    ui = Ui(UiInput(), scale=1)
    assert ui.vertices().shape == (0, STRIDE)
    ui.text(10.4, 20.6, "A B")  # the space draws nothing
    ui.rect(Rect(0, 0, 4, 4), ACCENT)
    v = ui.vertices()
    assert v.shape == (18, STRIDE) and v.dtype == np.float32
    first = v[:6]
    corners = [float(first[:, i].min()) for i in (0, 1)]
    corners += [float(first[:, i].max()) for i in (0, 1)]
    assert corners == [10, 21, 16, 29]  # snapped to whole pixels
    b = v[6:12]
    assert b[:, 0].min() == 10 + 2 * font.CELL_W
    solid = v[12:]
    assert np.ptp(solid[:, 2]) == 0 and np.ptp(solid[:, 3]) == 0  # one texel
    assert tuple(solid[0, 4:]) == ACCENT


def test_widgets_click_hover_and_clipping() -> None:
    def frame(inp: UiInput) -> tuple[Ui, dict[str, bool]]:
        ui = Ui(inp, scale=1)
        hits: dict[str, bool] = {}
        ui.begin(Rect(0, 0, 200, 100))
        hits["go"] = w.button(ui, "go")
        hits["check"] = w.checkbox(ui, "check", True)
        hits["grid"] = w.buttons(ui, ["a", "b", "c"], 2) == "c"
        hits["row"] = w.selectable(ui, "row", [("x", 0.0), ("y", 50.0)], marked=True)
        w.heading(ui, "h")
        w.pair(ui, "key", "a long value that wraps " * 3)
        hits["cut"] = w.button(ui, "cut off")  # below the region
        hits["sel"] = w.selectable(ui, "sel", [("z", 0.0)], selected=True)
        hits["unhovered"] = w.checkbox(ui, "unhovered", False)
        hits["far"] = w.selectable(ui, "far", [("w", 0.0)])
        assert ui.end() > 100
        return ui, hits

    ui, hits = frame(UiInput())
    assert not any(hits.values())
    assert "cut off" not in ui.widgets  # clipped
    for key in ("go", "check", "c", "row"):
        r = ui.widgets[key]
        centre = (r.x + r.w / 2, r.y + r.h / 2)
        _, clicked = frame(UiInput(mouse=centre, clicked=True))
        expected = {"go": "go", "check": "check", "c": "grid", "row": "row"}[key]
        assert [k for k, v in clicked.items() if v] == [expected]
        _, hovered = frame(UiInput(mouse=centre))  # hover alone is no click
        assert not any(hovered.values())


def test_selectable_states_and_scrolled_region() -> None:
    ui = Ui(UiInput(mouse=(20, 15)), scale=1)
    ui.begin(Rect(0, 0, 100, 60), scroll=12)
    assert ui.row() is None  # scrolled above the top
    ui.space()
    r = ui.row()
    assert r is not None and r.y == 4 - 12 + 12 + 6
    assert w.selectable(ui, "hovered", [("x", 0.0)]) is False
    w.label(ui, "cut", wrap=False)
    assert ui.end() > 0


def test_scroll_is_taken_once_and_only_over_its_rect() -> None:
    ui = Ui(UiInput(mouse=(5, 5), scroll=2.0))
    assert ui.take_scroll(Rect(50, 50, 10, 10)) == 0.0
    assert ui.take_scroll(Rect(0, 0, 10, 10)) == 2.0
    assert ui.take_scroll(Rect(0, 0, 10, 10)) == 0.0
    assert not Ui(UiInput()).hovered(Rect(0, 0, 10, 10))
    assert Rect(0, 0, 10, 10).contains(0, 0) and not Rect(0, 0, 10, 10).contains(10, 5)


class _Proportional:
    """A fake outline font: `i` is narrow, `m` wide, everything else 10 px."""

    smooth = True

    def __init__(self, scale: int = 1) -> None:
        self.scale = scale
        self._atlas = np.full((4, 4), 255, dtype=np.uint8)

    def at(self, scale: int) -> _Proportional:
        return _Proportional(scale)

    @property
    def line_height(self) -> int:
        return 14 * self.scale

    @property
    def solid(self) -> tuple[float, float]:
        return (0.5, 0.5)

    def glyph(self, char: str) -> Glyph:
        advance = {"i": 4, "m": 16}.get(char, 10) * self.scale
        return Glyph((0.0, 0.0, 1.0, 1.0), advance - 1, 12, 1, 2, advance)

    def atlas(self) -> NDArray[np.uint8]:
        return self._atlas


def test_proportional_font_layout() -> None:
    ui = Ui(UiInput(), scale=1, font=_Proportional())
    assert (ui.char_w, ui.text_h, ui.row_h) == (10, 14, 18)  # "M" is 10 px
    assert ui.text_width("im") == 20
    assert ui.fit("iiiiii", 24) == "iiiiii"
    assert ui.fit("mmmm", 40) == "m.."  # 16 + 4 + 4 + 2 * 10 > 40 > 16 + 20
    assert ui.fit("mmmm", 10) == ""  # nothing fits, not even ".."
    assert ui.fit("ii", 6) == "i"
    assert ui.wrap("iii mm", 40) == ["iii", "mm"]
    assert ui.wrap("mmm", 20) == ["m", "m", "m"]
    assert ui.wrap("m", 5) == ["m"]  # at least one character per line
    ui.text(0, 0, "mi")
    v = ui.vertices()
    assert v.shape == (12, STRIDE)
    assert float(v[:6, 0].min()) == 1 and float(v[:6, 1].min()) == 2  # dx, dy
    assert v[6:, 0].min() == 16 + 1  # placed after the m's advance
    assert Ui(UiInput(), scale=2, font=_Proportional()).text_h == 28


def test_bitmap_font_scales_and_theme() -> None:
    assert BitmapFont().at(1).scale == 1 and BitmapFont().at(3).scale == 3
    f = default_font().at(2)
    g = f.glyph("A")
    assert f.glyph("A") is g and (g.w, g.h, g.advance) == (12, 16, 12)
    assert f.atlas() is font.atlas() and not f.smooth
    light = Theme(text=(0.0, 0.0, 0.0, 1.0))
    ui = Ui(UiInput(), scale=1, theme=light)
    ui.text(0, 0, "A")
    w.button(ui, "x", Rect(0, 0, 10, 10))
    v = ui.vertices()
    assert tuple(v[0, 4:]) == light.text
    assert tuple(v[6, 4:]) == light.widget


def test_wrap_leaves_no_empty_line_after_a_split_word() -> None:
    ui = Ui(UiInput(), scale=2)
    assert ui.wrap("abcdefgh", 12 * 4) == ["abcd", "efgh"]
    assert ui.wrap("x abcdefgh", 12 * 4) == ["x", "abcd", "efgh"]


# --------------------------------------------------------------------------
# Text entry
# --------------------------------------------------------------------------
BOX = Rect(0, 0, 400, 300)


def field_frame(
    state: w.TextState,
    *,
    click: tuple[float, float] | None = None,
    chars: str = "",
    keys: tuple[str, ...] = (),
) -> tuple[Ui, bool]:
    """One frame with a text field on the first row (and a button under it)."""
    ui = Ui(UiInput(mouse=click, clicked=click is not None, chars=chars, keys=keys), 2)
    ui.begin(BOX)
    committed = w.text_field(ui, "field", state, 20)
    w.button(ui, "other")
    ui.end()
    return ui, committed


def centre_of(ui: Ui, key: str) -> tuple[float, float]:
    r = ui.widgets[key]
    return (r.x + r.w / 2, r.y + r.h / 2)


def test_text_field_typing() -> None:
    state = w.TextState()
    ui, _ = field_frame(state)
    assert not state.focused and not ui.focused
    ui, _ = field_frame(state, click=centre_of(ui, "field"))
    assert state.focused and ui.focused
    for c in "12.5":
        field_frame(state, chars=c)
    assert state.text == "12.5" and state.caret == 4
    field_frame(state, keys=("left", "backspace"))
    assert state.text == "125" and state.caret == 2
    field_frame(state, keys=("home",), chars="-")
    assert state.text == "-125" and state.caret == 1
    field_frame(state, keys=("end", "delete", "right"))
    assert state.caret == 4
    field_frame(state, keys=("home", "delete"))
    assert state.text == "125"
    ui, committed = field_frame(state, keys=("enter",))
    assert committed and not state.focused and not ui.focused
    # Unfocused fields ignore typing.
    field_frame(state, chars="9", keys=("backspace",))
    assert state.text == "125"


def test_text_field_escape_reverts() -> None:
    state = w.TextState(text="abc", caret=0)
    ui, _ = field_frame(state)
    field_frame(state, click=centre_of(ui, "field"))
    field_frame(state, chars="xyz")
    assert state.text == "abcxyz"
    _, committed = field_frame(state, keys=("escape",))
    assert not committed and state.text == "abc" and not state.focused


def test_tab_commits() -> None:
    state = w.TextState()
    ui, _ = field_frame(state)
    field_frame(state, click=centre_of(ui, "field"), chars="7")
    _, committed = field_frame(state, keys=("tab",))
    assert committed and state.text == "7"


def test_click_elsewhere_commits_and_unfocuses() -> None:
    state = w.TextState()
    ui, _ = field_frame(state)
    field_frame(state, click=centre_of(ui, "field"), chars="4")
    ui, committed = field_frame(state, click=centre_of(ui, "other"))
    assert committed and not state.focused and state.text == "4"


def test_long_text_shows_its_end() -> None:
    state = w.TextState(text="x" * 200, caret=200, focused=True)
    ui = Ui(UiInput(), 2)
    ui.begin(BOX)
    w.text_field(ui, "field", state, 20)
    ui.end()
    r = ui.widgets["field"]
    quads = ui.vertices().reshape(-1, 6, STRIDE)
    assert (quads[:, :, 0] <= r.x + r.w + 1e-6).all()


def number_frame(
    state: w.NumberState,
    *,
    click: tuple[float, float] | None = None,
    chars: str = "",
    keys: tuple[str, ...] = (),
) -> tuple[Ui, bool]:
    ui = Ui(UiInput(mouse=click, clicked=click is not None, chars=chars, keys=keys), 2)
    ui.begin(BOX)
    committed = w.number_field(ui, "n", state)
    ui.end()
    return ui, committed


def test_number_field_refuses_non_finite() -> None:
    state = w.NumberState(2.0)
    ui, _ = number_frame(state)
    assert state.text.text == "2"
    for bad in ("nan", "inf", "-inf", "1e999", "", "1,5", "2*3"):
        number_frame(state, click=centre_of(ui, "n"))
        number_frame(state, keys=("home",) + ("delete",) * 20, chars=bad)
        _, committed = number_frame(state, keys=("enter",))
        assert not committed and not state.valid and state.value == 2.0, bad
    number_frame(state, click=centre_of(ui, "n"))
    number_frame(state, keys=("home",) + ("delete",) * 20, chars="-3.25e-2")
    _, committed = number_frame(state, keys=("enter",))
    assert committed and state.valid and state.value == -0.0325


def test_number_field_shows_values_set_while_unfocused() -> None:
    state = w.NumberState(0.0)
    state.show(1.5)
    assert state.text.text == "1.5" and state.value == 1.5
    state.text.focused = True
    state.show(9.0)  # being edited: left alone
    assert state.text.text == "1.5"
    state.text.focused = False
    state.valid = False
    state.show(0.1 + 0.2)
    assert state.valid and float(state.text.text) == 0.1 + 0.2
