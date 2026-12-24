"""The embedded 5x7 bitmap font (printable ASCII): the default `Font`.

The glyphs are the classic public-domain 5x7 LCD font: five column bytes per
character, least significant bit at the top. `atlas()` lays them out in a
16 x 6 grid of 6 x 8 pixel cells (one blank column and row of spacing), with
code 127 a solid block that solid rectangles sample. Any other character is
drawn as `?`. `BitmapFont(scale)` draws each font pixel as `scale` x `scale`
screen pixels, so text stays crisp (sampled `NEAREST`).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray

from . import Glyph

#: Cell size in atlas pixels (glyph 5 x 7 plus spacing).
CELL_W, CELL_H = 6, 8
#: Atlas grid.
COLUMNS, ROWS = 16, 6
#: First and last code in the atlas.
FIRST, LAST = 32, 127
#: The solid block (for rectangles).
SOLID = 127

_GLYPHS = bytes.fromhex(
    "0000000000"  # space
    "00005f0000"  # !
    "0007000700"  # "
    "147f147f14"  # #
    "242a7f2a12"  # $
    "2313086462"  # %
    "3649552250"  # &
    "0005030000"  # '
    "001c224100"  # (
    "0041221c00"  # )
    "082a1c2a08"  # *
    "08083e0808"  # +
    "0050300000"  # ,
    "0808080808"  # -
    "0060600000"  # .
    "2010080402"  # /
    "3e5149453e"  # 0
    "00427f4000"  # 1
    "4261514946"  # 2
    "2141454b31"  # 3
    "1814127f10"  # 4
    "2745454539"  # 5
    "3c4a494930"  # 6
    "0171090503"  # 7
    "3649494936"  # 8
    "064949291e"  # 9
    "0036360000"  # :
    "0056360000"  # ;
    "0008142241"  # <
    "1414141414"  # =
    "4122140800"  # >
    "0201510906"  # ?
    "324979413e"  # @
    "7e1111117e"  # A
    "7f49494936"  # B
    "3e41414122"  # C
    "7f4141221c"  # D
    "7f49494941"  # E
    "7f09090101"  # F
    "3e41415132"  # G
    "7f0808087f"  # H
    "00417f4100"  # I
    "2040413f01"  # J
    "7f08142241"  # K
    "7f40404040"  # L
    "7f0204027f"  # M
    "7f0408107f"  # N
    "3e4141413e"  # O
    "7f09090906"  # P
    "3e4151215e"  # Q
    "7f09192946"  # R
    "4649494931"  # S
    "01017f0101"  # T
    "3f4040403f"  # U
    "1f2040201f"  # V
    "7f2018207f"  # W
    "6314081463"  # X
    "0304780403"  # Y
    "6151494543"  # Z
    "007f414100"  # [
    "0204081020"  # backslash
    "0041417f00"  # ]
    "0402010204"  # ^
    "4040404040"  # _
    "0001020400"  # `
    "2054545478"  # a
    "7f48444438"  # b
    "3844444420"  # c
    "384444487f"  # d
    "3854545418"  # e
    "087e090102"  # f
    "081454543c"  # g
    "7f08040478"  # h
    "00447d4000"  # i
    "2040443d00"  # j
    "007f102844"  # k
    "00417f4000"  # l
    "7c04180478"  # m
    "7c08040478"  # n
    "3844444438"  # o
    "7c14141408"  # p
    "081414187c"  # q
    "7c08040408"  # r
    "4854545420"  # s
    "043f444020"  # t
    "3c4040207c"  # u
    "1c2040201c"  # v
    "3c4030403c"  # w
    "4428102844"  # x
    "0c5050503c"  # y
    "4464544c44"  # z
    "0008364100"  # {
    "00007f0000"  # |
    "0041360800"  # }
    "1008081008"  # ~
)


def glyph_index(char: str) -> int:
    """The atlas index of a character (`?` for anything not printable ASCII)."""
    code = ord(char)
    if not FIRST <= code < LAST:
        code = ord("?")
    return code - FIRST


@cache
def atlas() -> NDArray[np.uint8]:
    """The glyph atlas: (ROWS * CELL_H, COLUMNS * CELL_W) coverage, 0 or 255."""
    image = np.zeros((ROWS * CELL_H, COLUMNS * CELL_W), dtype=np.uint8)
    for index in range(LAST - FIRST):
        y0, x0 = (index // COLUMNS) * CELL_H, (index % COLUMNS) * CELL_W
        for column, bits in enumerate(_GLYPHS[5 * index : 5 * index + 5]):
            for row in range(7):
                if bits >> row & 1:
                    image[y0 + row, x0 + column] = 255
    solid = SOLID - FIRST
    y0, x0 = (solid // COLUMNS) * CELL_H, (solid % COLUMNS) * CELL_W
    image[y0 : y0 + CELL_H, x0 : x0 + CELL_W] = 255
    image.setflags(write=False)
    return image


def _cell(index: int) -> tuple[float, float, float, float]:
    """The texture coordinates of an atlas cell."""
    w, h = COLUMNS * CELL_W, ROWS * CELL_H
    x0, y0 = (index % COLUMNS) * CELL_W, (index // COLUMNS) * CELL_H
    return x0 / w, y0 / h, (x0 + CELL_W) / w, (y0 + CELL_H) / h


class BitmapFont:
    """The 5x7 font, each font pixel `scale` x `scale` screen pixels.

    Args:
        scale: Screen pixels per font pixel (1, 2, 3, ...).
    """

    smooth = False

    def __init__(self, scale: int = 1) -> None:
        self.scale = scale
        self._glyphs: dict[str, Glyph] = {}

    def at(self, scale: int) -> BitmapFont:
        """This font drawn `scale` times larger."""
        return self if scale == self.scale else BitmapFont(scale)

    @property
    def line_height(self) -> int:
        """Height of a line of text (glyphs and spacing)."""
        return CELL_H * self.scale

    @property
    def solid(self) -> tuple[float, float]:
        """The texture coordinates of a fully covered texel."""
        u0, v0, u1, v1 = _cell(SOLID - FIRST)
        return (u0 + u1) / 2, (v0 + v1) / 2

    def glyph(self, char: str) -> Glyph:
        """How to draw `char`."""
        found = self._glyphs.get(char)
        if found is None:
            w, h = CELL_W * self.scale, CELL_H * self.scale
            found = Glyph(_cell(glyph_index(char)), w, h, 0, 0, w)
            self._glyphs[char] = found
        return found

    def atlas(self) -> NDArray[np.uint8]:
        """The glyph atlas (shared by every scale)."""
        return atlas()
