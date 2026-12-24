"""How watertight the tessellated meshes are.

A body's mesh is checked as drawn, after welding vertices closer than the
watertight tolerance (relative to the body's size; 0 welds identical
positions only, which the drawn meshes need: they repeat a vertex for every
face, or every crease, it lies on). Each edge between welded vertices should
be used by exactly two triangles, once in each direction:

* an **open** edge is used by one triangle (a gap or a missing face);
* a **non-manifold** edge by more than two;
* a **misoriented** edge twice in the same direction (a flipped face).

A mesh with triangles and none of these is watertight; its volume is then
well defined.

Solids are checked as the watertight algorithm builds them, by identity
(`scene.Body.solid_check`: B-rep faces joined by `stitch.stitch`, swept and
CSG solids as read). Their drawn meshes are not what to check: each B-rep
face keeps its own vertices (for highlighting) and neighbouring faces meet at
T-junctions, which welding cannot close. Shells, surfaces and triangulated
items are checked as drawn, welded within the watertight tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .geometry import FloatArray, IntArray
from .solids import _weld

if TYPE_CHECKING:
    from .scene import Body, Scene


@dataclass(frozen=True, slots=True)
class MeshCheck:
    """What a mesh's edges show.

    Attributes:
        vertices: Distinct vertices after welding.
        triangles: Triangles that are left (not collapsed by welding).
        collapsed: Triangles that welding reduced to a line or a point.
        edges: Distinct edges.
        open_edges: Edges used by one triangle.
        nonmanifold_edges: Edges used by more than two triangles.
        misoriented_edges: Edges used twice in the same direction.
        volume: Enclosed volume (model units cubed), when watertight.
    """

    vertices: int
    triangles: int
    collapsed: int
    edges: int
    open_edges: int
    nonmanifold_edges: int
    misoriented_edges: int
    volume: float | None

    @property
    def watertight(self) -> bool:
        """Every edge is shared by two triangles, in opposite directions."""
        return self.triangles > 0 and not (
            self.open_edges or self.nonmanifold_edges or self.misoriented_edges
        )

    @property
    def euler(self) -> int:
        """The Euler characteristic V - E + F (2 for a sphere-like solid)."""
        return self.vertices - self.edges + self.triangles


def weld(positions: FloatArray, tol: float) -> IntArray:
    """Each vertex's number, those within about `tol` of each other the same.

    With `tol` 0 only identical positions share a number.
    """
    if not len(positions):
        return np.empty(0, dtype=np.int64)
    numbers = (
        np.unique(positions, axis=0, return_inverse=True)[1]
        if tol <= 0
        else np.unique(_weld(positions, tol), return_inverse=True)[1]
    )
    return numbers.reshape(-1).astype(np.int64)


def check_mesh(
    positions: FloatArray, triangles: IntArray, tol: float | None = 0.0
) -> MeshCheck:
    """Check a triangle mesh.

    Args:
        positions: Vertices (n, 3).
        triangles: Vertex indices (k, 3), counter-clockwise seen from outside.
        tol: Weld distance in model units, or None to take the vertices as
            numbered (a mesh joined by identity, like `stitch.stitch`'s,
            may have distinct vertices at one position).
    """
    p = np.asarray(positions, dtype=np.float64)
    numbers = np.arange(len(p)) if tol is None else weld(p, tol)
    tris = numbers[triangles] if len(triangles) else np.empty((0, 3), np.int64)
    a, b, c = tris.T
    kept = (a != b) & (b != c) & (c != a)
    collapsed = int((~kept).sum())
    tris = tris[kept]
    vertices = len(np.unique(tris)) if len(tris) else 0
    directed = np.stack([tris, np.roll(tris, -1, axis=1)], axis=-1).reshape(-1, 2)
    undirected = np.sort(directed, axis=1)
    if len(directed):
        _, counts = np.unique(undirected, axis=0, return_counts=True)
        _, same_way = np.unique(directed, axis=0, return_counts=True)
    else:
        counts = same_way = np.empty(0, dtype=np.int64)
    check = MeshCheck(
        vertices=vertices,
        triangles=len(tris),
        collapsed=collapsed,
        edges=len(counts),
        open_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()),
        misoriented_edges=int((same_way > 1).sum()),
        volume=None,
    )
    if check.watertight:
        # Welded vertices take their representative's position.
        rep = np.zeros((int(numbers.max()) + 1, 3))
        rep[numbers] = p
        x, y, z = rep[tris[:, 0]], rep[tris[:, 1]], rep[tris[:, 2]]
        volume = float(np.einsum("ij,ij->i", x, np.cross(y, z)).sum() / 6.0)
        check = replace(check, volume=volume)
    return check


@dataclass(frozen=True, slots=True)
class BodyCheck:
    """A body and its mesh check.

    Attributes:
        body: The body (the first placement of its item).
        placements: How many times its item is placed.
        check: Its mesh's check.
        stitched: The check is of the solid as stitched (by identity), not
            of the drawn mesh.
    """

    body: Body
    placements: int
    check: MeshCheck
    stitched: bool = False


def check_body(body: Body, weld_tol: float) -> MeshCheck:
    """Check a body's mesh, welding within `weld_tol` of its size."""
    p = body.mesh.positions
    span = float(np.ptp(p, axis=0).max()) if len(p) else 0.0
    return check_mesh(p, body.mesh.triangles, weld_tol * span)


def check_scene(scene: Scene, weld_tol: float) -> list[BodyCheck]:
    """Check every drawn item once (placements do not change the mesh's edges).

    Solids use their `solid_check`; other items are checked as drawn.

    Args:
        scene: The scene.
        weld_tol: The watertight tolerance (`Settings.weld`).
    """
    first: dict[int, Body] = {}
    placements: dict[int, int] = {}
    for body in scene.bodies:
        first.setdefault(body.step_id, body)
        placements[body.step_id] = placements.get(body.step_id, 0) + 1
    out = []
    for i, body in first.items():
        if body.solid_check is not None:
            out.append(BodyCheck(body, placements[i], body.solid_check, True))
        else:
            out.append(BodyCheck(body, placements[i], check_body(body, weld_tol)))
    return out


def report(
    scene: Scene, checks: list[BodyCheck]
) -> list[tuple[str, list[tuple[str, str]]]]:
    """The checks as titled sections of `(label, value)` rows."""
    solids = [c for c in checks if c.body.closed]
    others = [c for c in checks if not c.body.closed]
    rows: list[tuple[str, str]] = []
    for label, group in (("Solids (stitched)", solids), ("Shells, surfaces", others)):
        if group:
            tight = sum(c.check.watertight for c in group)
            rows.append((label, f"{tight} of {len(group)} watertight"))
    total = [c.check for c in checks]
    rows += [
        ("Open edges", f"{sum(c.open_edges for c in total):,}"),
        ("Non-manifold edges", f"{sum(c.nonmanifold_edges for c in total):,}"),
        ("Misoriented edges", f"{sum(c.misoriented_edges for c in total):,}"),
        ("Collapsed triangles", f"{sum(c.collapsed for c in total):,}"),
    ]
    stats = scene.stats
    sewing = [
        ("Sewn by position", f"{stats.sewn_solids} solid(s)"),
        (
            "Widest gap sewn",
            f"{stats.sewn_gap:.0e} of size" if stats.sewn_solids else "-",
        ),
        ("Not watertight", f"{stats.unsewn_solids} solid(s)"),
    ]
    return [
        ("Watertightness", rows),
        ("Boolean operands", sewing),
    ]


def describe(check: MeshCheck) -> str:
    """One line about a mesh check."""
    if check.watertight:
        return f"watertight, Euler {check.euler}"
    parts = []
    if check.open_edges:
        parts.append(f"{check.open_edges:,} open")
    if check.nonmanifold_edges:
        parts.append(f"{check.nonmanifold_edges:,} non-manifold")
    if check.misoriented_edges:
        parts.append(f"{check.misoriented_edges:,} misoriented")
    return ", ".join(parts) + " edges" if parts else "no triangles"
