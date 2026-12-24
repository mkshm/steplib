"""A menu bar with drop-down menus.

`MenuBar.build` draws the bar across its rectangle and, when a menu is open,
its drop-down list under the title. Clicking a title opens or closes its
menu; while one is open, hovering another title opens that one; clicking an
item chooses it and closes the menu; any other click closes the menu and is
consumed (it must not reach what lies under the list).

Build the bar into its own `Ui` *before* anything the list may cover, so it
takes the click first, and draw that `Ui`'s vertices *after* it, so the list
lies on top. The bar hides the cursor from later widgets (`ui.input.mouse =
None`) while it is over the bar or the list: pass each frame a copy of the
persistent input.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import Rect, Ui
from .fonts import Font, default_font


@dataclass(frozen=True, slots=True)
class Menu:
    """A drop-down menu: a title and its items."""

    title: str
    items: tuple[str, ...]


def bar_height(scale: int, font: Font | None = None) -> int:
    """The bar's height in pixels at a content scale."""
    f = (default_font() if font is None else font).at(scale)
    return f.line_height + 6 * scale


@dataclass(slots=True)
class MenuBar:
    """The bar's state across frames.

    Attributes:
        open: The open menu (index into the menus), if any.
    """

    open: int | None = None

    def build(
        self,
        ui: Ui,
        rect: Rect,
        menus: list[Menu],
        current: tuple[int, int] | None = None,
    ) -> tuple[int, int] | None:
        """Lay the bar (and the open list) out for one frame.

        Args:
            ui: The bar's own `Ui`.
            rect: The bar.
            menus: The menus, left to right.
            current: An item to mark as the current one `(menu, item)`.

        Returns:
            The item chosen `(menu, item)`, if any.
        """
        theme, s = ui.theme, ui.scale
        was_open = self.open is not None
        ui.rect(rect, theme.background)
        ui.rect(Rect(rect.x, rect.y + rect.h - s, rect.w, s), theme.widget)
        titles: list[Rect] = []
        x = rect.x + s * 2
        for i, menu in enumerate(menus):
            r = Rect(x, rect.y, ui.text_width(menu.title) + 2 * ui.pad, rect.h - s)
            titles.append(r)
            ui.widgets[f"menu:{menu.title}"] = r
            if ui.take_click(r):
                self.open = None if self.open == i else i
            elif self.open is not None and ui.hovered(r):
                self.open = i
            x += r.w
        for i, (menu, r) in enumerate(zip(menus, titles, strict=True)):
            if i == self.open:
                ui.rect(r, theme.selected)
            elif ui.hovered(r):
                ui.rect(r, theme.hover)
            ui.text(r.x + ui.pad, r.y + (r.h - ui.text_h) / 2 + s, menu.title)
        chosen = None
        covered = rect
        if self.open is not None:
            menu, under = menus[self.open], titles[self.open]
            width = max(ui.text_width(t) for t in menu.items) + 4 * ui.pad
            row = ui.row_h
            drop = Rect(under.x, rect.y + rect.h, width, len(menu.items) * row + 2 * s)
            ui.rect(drop, theme.background)
            ui.rect(Rect(drop.x, drop.y, drop.w, s), theme.accent)
            for k, item in enumerate(menu.items):
                r = Rect(drop.x, drop.y + s + k * row, drop.w, row)
                ui.widgets[f"menu:{menu.title}/{item}"] = r
                if ui.hovered(r):
                    ui.rect(r, theme.hover)
                if current == (self.open, k):
                    ui.rect(Rect(r.x, r.y, 2 * s, r.h), theme.accent)
                ui.text(r.x + 2 * ui.pad, ui.text_y(r), item)
                if ui.take_click(r):
                    chosen = (self.open, k)
            if chosen is not None:
                self.open = None
            covered = drop
        if was_open and ui.input.clicked:  # a click anywhere else closes it
            ui.input.clicked = False
            self.open = None
        m = ui.input.mouse
        if m is not None and (rect.contains(*m) or covered.contains(*m)):
            ui.input.mouse = None
        return chosen
