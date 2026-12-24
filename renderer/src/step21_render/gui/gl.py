"""Draws a `core.Ui`'s vertices with moderngl (OpenGL 3.3)."""

from __future__ import annotations

from typing import Any

import moderngl
import numpy as np
from numpy.typing import NDArray

from ..geometry import FloatArray
from .fonts import Font, default_font

_UI_VS = """
#version 330
uniform vec2 u_size;
in vec2 in_pos;
in vec2 in_uv;
in vec4 in_color;
out vec2 v_uv;
out vec4 v_color;
void main() {
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = vec4(in_pos.x / u_size.x * 2.0 - 1.0,
                       1.0 - in_pos.y / u_size.y * 2.0, 0.0, 1.0);
}
"""

_UI_FS = """
#version 330
uniform sampler2D u_font;
in vec2 v_uv;
in vec4 v_color;
out vec4 f_color;
void main() {
    f_color = vec4(v_color.rgb, v_color.a * texture(u_font, v_uv).r);
}
"""


class UiRenderer:
    """Draws `Ui` vertices (text and rectangles) over the framebuffer.

    The font's atlas is uploaded on first use and again only when the font
    hands out a different atlas array.

    Args:
        ctx: The moderngl context.
    """

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._prog = ctx.program(vertex_shader=_UI_VS, fragment_shader=_UI_FS)
        self._atlas: NDArray[np.uint8] | None = None
        self._texture: Any = None
        self._capacity = 0
        self._vbo: Any = None
        self._vao: Any = None

    def _use_font(self, font: Font) -> None:
        image = font.atlas()
        if image is not self._atlas:
            if self._texture is not None:
                self._texture.release()
            data = np.ascontiguousarray(image, dtype=np.uint8)
            self._texture = self.ctx.texture(
                (data.shape[1], data.shape[0]), 1, data.tobytes()
            )
            self._atlas = image
        smooth = moderngl.LINEAR if font.smooth else moderngl.NEAREST
        self._texture.filter = (smooth, smooth)
        self._texture.use(0)

    def draw(
        self, vertices: FloatArray, width: int, height: int, font: Font | None = None
    ) -> None:
        """Draw over the bound framebuffer, `width` x `height` pixels.

        Args:
            vertices: `Ui.vertices()`, in pixels from the top left.
            width: Framebuffer width.
            height: Framebuffer height.
            font: The font they were laid out with (`Ui.font`; the default
                font if None).
        """
        if not len(vertices):
            return
        data = np.ascontiguousarray(vertices, dtype=np.float32).tobytes()
        if len(data) > self._capacity:  # grow (doubling) and rebuild the VAO
            self._release_buffers()
            self._capacity = max(len(data), 2 * self._capacity)
            self._vbo = self.ctx.buffer(reserve=self._capacity, dynamic=True)
            self._vao = self.ctx.vertex_array(
                self._prog,
                [(self._vbo, "2f 2f 4f", "in_pos", "in_uv", "in_color")],
            )
        self._vbo.write(data)
        ctx = self.ctx
        ctx.viewport = (0, 0, width, height)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._prog["u_size"].value = (float(width), float(height))
        self._use_font(default_font() if font is None else font)
        self._prog["u_font"].value = 0
        self._vao.render(moderngl.TRIANGLES, vertices=len(vertices))
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)

    def _release_buffers(self) -> None:
        for res in (self._vao, self._vbo):
            if res is not None:
                res.release()
        self._vao = self._vbo = None

    def release(self) -> None:
        """Free the GPU objects."""
        self._release_buffers()
        if self._texture is not None:
            self._texture.release()
            self._texture = self._atlas = None
        self._prog.release()
