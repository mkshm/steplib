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


#: What malformed values in a file raise while they are read or computed
#: with: a `StepError`, or Python's and numpy's own errors for numbers out of
#: range (overflow, NaN), lists of the wrong length or kind, and references to
#: the wrong entities. Caught around one face, item, placement or annotation,
#: so one bad entity costs only itself (counted in `SceneStats`), never the
#: file. Never a bare `Exception`: `MemoryError`, `RecursionError` and bugs
#: such as an `AttributeError` still surface.
BAD_DATA: tuple[type[Exception], ...] = (
    StepError,
    ArithmeticError,
    ValueError,
    IndexError,
    KeyError,
    TypeError,
)
