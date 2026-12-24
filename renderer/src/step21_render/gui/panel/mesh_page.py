"""STEP Info > Mesh: how watertight the tessellated meshes are."""

from __future__ import annotations

from ...scene import Scene
from ...watertight import BodyCheck, check_scene, describe, report
from .. import widgets as w
from ..core import Rect, Ui
from .base import Frame, ViewState


class MeshPage:
    """The tessellation's size and each body's watertightness.

    The check runs the first time the page is shown (see `watertight`).

    Args:
        scene: The scene shown.
        weld: The watertight tolerance (`Settings.weld`).
    """

    menu = "STEP Info"
    name = "Mesh"

    def __init__(self, scene: Scene, weld: float) -> None:
        self.scene = scene
        self.weld = weld
        self.scroll = w.ScrollArea()
        self._checks: list[BodyCheck] | None = None

    def label(self) -> str:
        """The page's menu text."""
        return "Mesh / watertight"

    @property
    def checks(self) -> list[BodyCheck]:
        """Each drawn item's check (computed once)."""
        if self._checks is None:
            self._checks = check_scene(self.scene, self.weld)
        return self._checks

    def build(self, ui: Ui, body: Rect, state: ViewState, frame: Frame) -> None:
        """Lay the summary and the list of bodies out in `body`, scrolled."""
        del state  # the checks do not depend on it
        checks = self.checks
        bodies = self.scene.bodies
        triangles = sum(len(b.mesh.triangles) for b in bodies)
        vertices = sum(len(b.mesh.positions) for b in bodies)
        tol = f"{self.weld:.0e} of size" if self.weld else "identical positions"

        def content() -> None:
            w.heading(ui, "Tessellation")
            w.pair(ui, "Triangles", f"{triangles:,}", key_chars=20)
            w.pair(ui, "Mesh vertices", f"{vertices:,}", key_chars=20)
            w.pair(ui, "Welded within", tol, key_chars=20)
            for title, rows in report(self.scene, checks):
                w.heading(ui, title)
                for key, value in rows:
                    w.pair(ui, key, value, key_chars=20)
            w.heading(ui, f"Items ({len(checks)})")
            if not checks:
                w.label(ui, "none", ui.theme.dim)
            for c in checks:
                name = c.body.name or f"#{c.body.step_id}"
                times = f" x{c.placements}" if c.placements > 1 else ""
                w.pair(ui, f"{name}{times}", f"{c.body.kind}: {describe(c.check)}")
            w.label(
                ui,
                "Open: an edge of one triangle (a gap). Non-manifold: of more "
                "than two. Misoriented: two triangles facing the same way "
                "along it.",
                ui.theme.dim,
            )

        frame.redraw |= self.scroll.layout(ui, body, content)
