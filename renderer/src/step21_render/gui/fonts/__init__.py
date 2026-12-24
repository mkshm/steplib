"""Fonts for the GUI: what `Ui` needs of one, and the default.

A `Font` is a coverage atlas (one channel, uploaded once as a texture by
`gl.UiRenderer`) plus, per character, where its glyph sits in the atlas and
how to place it. Metrics are in screen pixels: `Ui` asks for `font.at(scale)`
and never scales glyphs itself, so a font rasterised from outlines can render
at the exact pixel size (sharp at any content scale) while the bitmap font
multiplies its pixels. Advances may differ per glyph; `Ui` measures text by
summing them, so proportional fonts lay out correctly.

`default_font()` is the embedded 5x7 `bitmap.BitmapFont`.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray


class Glyph(NamedTuple):
    """How to draw one character, in screen pixels.

    Attributes:
        uv: Its atlas rectangle `(u0, v0, u1, v1)` (texture coordinates,
            v down).
        w: Drawn width.
        h: Drawn height.
        dx: Offset of its left edge from the pen position.
        dy: Offset of its top edge from the top of the line.
        advance: How far the pen moves after it.
    """

    uv: tuple[float, float, float, float]
    w: float
    h: float
    dx: float
    dy: float
    advance: float


class Font(Protocol):
    """What the GUI needs of a font.

    Attributes:
        smooth: Sample the atlas linearly (anti-aliased outlines) rather
            than nearest (pixel fonts).
    """

    smooth: bool

    def at(self, scale: int) -> Font:
        """The font for a content scale (`Ui.scale`): metrics in screen pixels."""
        ...

    @property
    def line_height(self) -> int:
        """Height of a line of text, spacing included."""
        ...

    @property
    def solid(self) -> tuple[float, float]:
        """Texture coordinates of a fully covered texel (filled rectangles)."""
        ...

    def glyph(self, char: str) -> Glyph:
        """How to draw `char` (a fallback glyph when the font lacks it)."""
        ...

    def atlas(self) -> NDArray[np.uint8]:
        """The coverage atlas, (height, width), 0-255.

        Must return the same array object while it is unchanged:
        `gl.UiRenderer` uploads it again only when it is a new one.
        """
        ...


def default_font() -> Font:
    """The embedded 5x7 bitmap font."""
    from .bitmap import BitmapFont

    return BitmapFont()


__all__ = ["Font", "Glyph", "default_font"]
