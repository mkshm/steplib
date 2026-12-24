"""Exceptions raised by `step21_render`."""

from __future__ import annotations

from step21 import StepError


class RenderError(StepError):
    """Base class for renderer errors (a `step21.StepError`, so one handler fits)."""


class UnsupportedEntityError(RenderError):
    """A geometry entity the tessellator cannot (yet) interpret.

    Callers catch this to fall back (a straight edge, a planar face) and count
    the entity in the tessellation statistics instead of failing the model.

    Attributes:
        keyword: The entity keyword(s) that were not understood.
    """

    def __init__(self, keyword: str, message: str = "") -> None:
        self.keyword = keyword
        super().__init__(message or f"unsupported entity {keyword}")


class GLUnavailableError(RenderError):
    """No usable OpenGL 3.3 context could be created."""
