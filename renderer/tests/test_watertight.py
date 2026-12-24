"""The watertightness check of tessellated meshes."""

from __future__ import annotations

import numpy as np
import pytest

from step21_render import load_scene
from step21_render.settings import Settings
from step21_render.watertight import check_mesh, check_scene, describe, report, weld

from support import DATA_DIR

P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
T = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def test_a_tetrahedron_is_watertight() -> None:
    c = check_mesh(P, T)
    assert c.watertight and c.euler == 2
    assert (c.vertices, c.edges, c.triangles) == (4, 6, 4)
    assert c.volume == pytest.approx(1 / 6)
    assert describe(c) == "watertight, Euler 2"


def test_split_vertices_are_welded() -> None:
    # Every triangle has its own vertices, as the drawn meshes do.
    p = P[T.reshape(-1)]
    t = np.arange(12).reshape(4, 3)
    assert check_mesh(p, t).watertight
    gap = p + np.repeat(np.arange(4)[:, None] * 1e-7, 3, axis=0)[:, :1]
    assert not check_mesh(gap, t).watertight  # exact welding sees the gaps
    assert check_mesh(gap, t, 1e-5).watertight


def test_defects() -> None:
    c = check_mesh(P, T[:3])
    assert c.open_edges == 3 and c.volume is None
    assert describe(c) == "3 open edges"
    flipped = T.copy()
    flipped[0] = flipped[0][::-1]
    c = check_mesh(P, flipped)
    assert c.misoriented_edges == 3 and "3 misoriented" in describe(c)
    fin = np.vstack([T, [[0, 1, 2]]])
    c = check_mesh(P, fin)
    assert c.nonmanifold_edges == 3 and "non-manifold" in describe(c)
    collapsed = check_mesh(np.vstack([P, P[:1]]), np.vstack([T, [[0, 4, 1]]]))
    assert collapsed.collapsed == 1 and collapsed.watertight
    empty = check_mesh(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
    assert not empty.watertight and describe(empty) == "no triangles"
    assert len(weld(np.empty((0, 3)), 1.0)) == 0


def test_corpus_solids_are_watertight() -> None:
    scene = load_scene(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp", quality="draft")
    checks = check_scene(scene, Settings().weld)
    solids = [c for c in checks if c.body.closed]
    assert solids and all(c.check.watertight for c in solids)
    assert all(c.check.volume is not None and c.check.volume > 0 for c in solids)
    sections = dict(report(scene, checks))
    rows = dict(sections["Watertightness"])
    assert rows["Solids (stitched)"] == f"{len(solids)} of {len(solids)} watertight"
    assert all(c.stitched for c in solids)
    assert dict(sections["Boolean operands"])["Widest gap sewn"] == "-"
