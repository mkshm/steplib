"""OpenGL renderer for STEP models read with `step21`.

Tessellates B-rep (and AP242 tessellated) shape geometry into triangle meshes
and draws them with OpenGL 3.3 via moderngl, either offscreen to a PNG or in
an interactive glfw window with an info and controls panel drawn in it.

Example:
    >>> from step21_render import load_scene, OffscreenRenderer, write_png
    >>> scene = load_scene("part.stp")                      # doctest: +SKIP
    >>> image = OffscreenRenderer().render(scene)           # doctest: +SKIP
    >>> write_png("part.png", image)                        # doctest: +SKIP
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .camera import VIEWS, OrbitCamera
from .errors import GLUnavailableError, RenderError, UnsupportedEntityError
from .geometry import Tolerance
from .material import Classification, MaterialClassifier
from .mesh import TriangleMesh
from .pmi import Annotation, Highlight, SavedView
from .png import decode_png, encode_png, write_png
from .scene import Body, Scene, SceneStats, build_scene, load_scene
from .short_names import read_short_names
from .summary import GeometrySummary

if TYPE_CHECKING:
    from .render import GpuScene, OffscreenRenderer

__version__ = "0.19.1"

__all__ = [
    "VIEWS",
    "Annotation",
    "Body",
    "Classification",
    "GLUnavailableError",
    "GeometrySummary",
    "GpuScene",
    "Highlight",
    "MaterialClassifier",
    "OffscreenRenderer",
    "OrbitCamera",
    "RenderError",
    "SavedView",
    "Scene",
    "SceneStats",
    "Tolerance",
    "TriangleMesh",
    "UnsupportedEntityError",
    "__version__",
    "build_scene",
    "decode_png",
    "encode_png",
    "load_scene",
    "read_short_names",
    "write_png",
]


def __getattr__(name: str) -> Any:
    # The OpenGL side is imported lazily so tessellation works (and imports
    # fast) without touching moderngl.
    if name in ("GpuScene", "OffscreenRenderer"):
        from . import render

        return getattr(render, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
