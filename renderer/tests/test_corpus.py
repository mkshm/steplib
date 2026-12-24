"""Tessellate every NIST corpus file and check the meshes are sound.

The corpus (tests/data/NIST, shared with step21's own tests) has the same parts in
several encodings: AP242 editions 1-3, AP203 with graphical PMI, AP203
geometry-only (`_r[bcd]`), a fully tessellated AP242 file (`-tg`), and the
STC-06..10 parts which are the FTC-06..10 shapes again. That gives strong
checks without reference meshes:

* every solid is watertight and outward-oriented (its volume does not depend
  on the origin used to compute it);
* edge samples lie on the surfaces of the faces they bound;
* all encodings of one part enclose the same volume once converted to mm;
* the graphical PMI and saved views of every file are read, near the part,
  with the counts pinned below.
"""

from __future__ import annotations

import functools
import math
import re
from collections import defaultdict

import numpy as np
import pytest
from numpy.typing import NDArray

from step21_render import Scene, load_scene

from support import DATA_DIR

CORPUS = sorted(p.name for p in DATA_DIR.glob("*.stp"))


@functools.cache
def scene_of(name: str) -> Scene:
    return load_scene(DATA_DIR / name)


def part_number(name: str) -> str:
    """`nist_ftc_06_asme1_rd.stp` and `nist_stc_06_...` -> `06`."""
    match = re.match(r"nist_[cfs]tc_(\d+)_", name)
    assert match, name
    return match[1]


def mm3_volume(scene: Scene) -> float:
    assert scene.length_unit is not None
    return sum(b.mesh.volume() for b in scene.bodies if b.closed) * scene.length_unit**3


def test_corpus_is_present() -> None:
    assert len(CORPUS) >= 30


@pytest.mark.parametrize("name", CORPUS)
def test_file_tessellates_cleanly(name: str) -> None:
    scene = scene_of(name)
    stats = scene.stats
    solids = [b for b in scene.bodies if b.closed]
    assert solids, "every NIST part has at least one solid"
    assert stats.failed_faces == 0
    assert stats.fallback_faces == 0
    assert not stats.unsupported, stats.unsupported
    assert scene.length_unit in (1.0, 25.4)
    body_bounds = scene.mesh().bounds()  # the scene's bounds include the PMI
    assert body_bounds is not None
    lo, hi = body_bounds
    diagonal = float(np.linalg.norm(hi - lo))
    assert diagonal > 0
    # Edge samples sit on the face surfaces (frames, units, inversion all agree).
    # The bound is the files' own modelling tolerance: FTC-11 AP242 has
    # B-spline edges 0.014 mm off their (analytically projected) cylinders.
    assert stats.max_residual < 5e-4 * diagonal
    for body in solids:
        mesh = body.mesh
        assert mesh.triangle_count > 0
        assert np.isfinite(mesh.positions).all() and np.isfinite(mesh.normals).all()
        assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-6)
        v0 = mesh.volume()
        v1 = mesh.volume(origin=hi + (hi - lo))
        assert v0 > 0, "faces must point out of the material"
        assert abs(v0 - v1) <= 1e-3 * v0, "solid mesh is not closed"
        bb = mesh.bounds()
        assert bb is not None
        assert (bb[0] >= lo - 1e-9).all() and (bb[1] <= hi + 1e-9).all()
    # B-rep solids carry their edges; every edge point lies on the part.
    edges = scene.edges().reshape(-1, 3)
    if len(edges):
        slack = 1e-6 * diagonal
        assert (edges >= lo - slack).all() and (edges <= hi + slack).all()


def _groups() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for name in CORPUS:
        groups[part_number(name)].append(name)
    return {k: v for k, v in sorted(groups.items()) if len(v) > 1}


@pytest.mark.parametrize(
    ("part", "names"), list(_groups().items()), ids=list(_groups())
)
def test_encodings_of_a_part_enclose_the_same_volume(
    part: str, names: list[str]
) -> None:
    volumes = {n: mm3_volume(scene_of(n)) for n in names}
    reference = max(volumes.values())
    for name, volume in volumes.items():
        assert volume == pytest.approx(reference, rel=2e-3), name


def test_supplemental_and_hidden_geometry_is_skipped() -> None:
    """Construction shells (-tg file) and invisible shells are not drawn."""
    tg = scene_of("nist_ftc_08_asme1_ap242-e1-tg.stp")
    assert [b.kind for b in tg.bodies] == ["tessellated"]
    assert tg.stats.hidden_items >= 1
    assert scene_of("nist_ftc_10_asme1_ap242-e2.stp").stats.hidden_items == 12


def test_styled_colours_reach_the_mesh() -> None:
    """CTC-05 is styled; its faces are not all the default grey."""
    colours = scene_of("nist_ctc_05_asme1_ap242-e1.stp").mesh().colors
    assert len(np.unique(np.round(colours, 3), axis=0)) >= 1
    assert not np.allclose(colours, (0.72, 0.75, 0.80))


# (annotations, hidden by default, saved views, views that list annotations).
# The hidden ones are on an invisible layer and shown only by the views that
# list them; views that list none are plain orientations ("Top", "Front").
_PMI = {
    "nist_ctc_01_asme1_ap203.stp": (21, 0, 1, 1),
    "nist_ctc_01_asme1_ap242-e1.stp": (23, 0, 1, 1),
    "nist_ctc_02_asme1_ap203.stp": (46, 0, 3, 3),
    "nist_ctc_02_asme1_ap242-e2.stp": (46, 32, 3, 3),
    "nist_ctc_03_asme1_ap203.stp": (29, 0, 1, 1),
    "nist_ctc_03_asme1_ap242-e2.stp": (29, 0, 1, 1),
    "nist_ctc_04_asme1_ap203.stp": (23, 0, 1, 1),
    "nist_ctc_04_asme1_ap242-e1.stp": (27, 0, 1, 1),
    "nist_ctc_05_asme1_ap203.stp": (22, 0, 2, 2),
    "nist_ctc_05_asme1_ap242-e1.stp": (22, 0, 2, 2),
    "nist_ftc_06_asme1_ap242-e2.stp": (67, 35, 3, 3),
    "nist_ftc_07_asme1_ap242-e2.stp": (53, 32, 16, 4),
    "nist_ftc_08_asme1_ap242-e1-tg.stp": (60, 0, 4, 4),
    "nist_ftc_08_asme1_ap242-e2.stp": (52, 0, 12, 4),
    "nist_ftc_09_asme1_ap242-e1.stp": (62, 44, 23, 4),
    "nist_ftc_10_asme1_ap242-e2.stp": (91, 75, 18, 5),
    "nist_ftc_11_asme1_ap242-e2.stp": (14, 0, 10, 2),
    "nist_stc_06_asme1_ap242-e3.stp": (42, 19, 12, 4),
    "nist_stc_07_asme1_ap242-e3.stp": (42, 0, 4, 4),
    "nist_stc_08_asme1_ap242-e3.stp": (44, 29, 4, 4),
    "nist_stc_09_asme1_ap242-e3.stp": (58, 40, 5, 5),
    "nist_stc_10_asme1_ap242-e2.stp": (68, 0, 13, 5),
}


#: (annotations linked to geometry, of which with datum features)
_LINKS = {
    "nist_ctc_01_asme1_ap203.stp": (21, 0),
    "nist_ctc_01_asme1_ap242-e1.stp": (23, 5),
    "nist_ctc_02_asme1_ap203.stp": (45, 0),
    "nist_ctc_02_asme1_ap242-e2.stp": (45, 12),
    "nist_ctc_03_asme1_ap203.stp": (29, 0),
    "nist_ctc_03_asme1_ap242-e2.stp": (29, 11),
    "nist_ctc_04_asme1_ap203.stp": (23, 0),
    "nist_ctc_04_asme1_ap242-e1.stp": (27, 5),
    "nist_ctc_05_asme1_ap203.stp": (16, 0),
    "nist_ctc_05_asme1_ap242-e1.stp": (20, 3),
    "nist_ftc_06_asme1_ap242-e2.stp": (66, 21),
    "nist_ftc_07_asme1_ap242-e2.stp": (51, 19),
    "nist_ftc_08_asme1_ap242-e1-tg.stp": (56, 0),
    "nist_ftc_08_asme1_ap242-e2.stp": (51, 24),
    "nist_ftc_09_asme1_ap242-e1.stp": (61, 28),
    "nist_ftc_10_asme1_ap242-e2.stp": (90, 33),
    "nist_ftc_11_asme1_ap242-e2.stp": (12, 2),
    "nist_stc_06_asme1_ap242-e3.stp": (40, 18),
    "nist_stc_07_asme1_ap242-e3.stp": (39, 14),
    "nist_stc_08_asme1_ap242-e3.stp": (43, 23),
    "nist_stc_09_asme1_ap242-e3.stp": (57, 24),
    "nist_stc_10_asme1_ap242-e2.stp": (67, 30),
}


@pytest.mark.parametrize("name", CORPUS)
def test_graphical_pmi_and_saved_views(name: str) -> None:
    scene = scene_of(name)
    counts = (
        len(scene.annotations),
        scene.stats.hidden_annotations,
        len(scene.views),
        sum(1 for v in scene.views if v.annotations),
    )
    assert counts == _PMI.get(name, (0, 0, 0, 0))
    body_bounds = scene.mesh().bounds()
    assert body_bounds is not None
    lo, hi = body_bounds
    centre, diagonal = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    for a in scene.annotations:
        pts = a.points()
        assert len(pts), a.name  # every occurrence draws something
        assert np.isfinite(pts).all()
        # Notes and leaders stand off the part, but not by more than ~2 parts.
        assert np.linalg.norm(pts - centre, axis=1).max() < 2.0 * diagonal, a.name
    ids = {a.step_id for a in scene.annotations}
    for v in scene.views:
        assert v.annotations <= ids, v.name
        assert np.linalg.norm(v.forward) == pytest.approx(1.0)
        assert abs(float(v.up @ v.forward)) < 1e-6, v.name
        assert v.half_width > 0 and v.half_height > 0
        assert v.orthographic  # the corpus has no perspective views


@pytest.mark.parametrize("name", CORPUS)
def test_pmi_links_to_the_geometry_it_applies_to(name: str) -> None:
    scene = scene_of(name)
    linked = [a for a in scene.annotations if a.applies_to or a.datums]
    assert (len(linked), sum(1 for a in linked if a.datums)) == _LINKS.get(name, (0, 0))
    drawn = {i for b in scene.bodies for i in (*b.face_ranges, *b.edge_ranges)}
    lo, hi = scene.mesh().bounds() or (np.zeros(3), np.zeros(3))
    centre, diagonal = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    for a in linked:
        for h in (a.applies_to, a.datums):
            # Faces and edges are drawn by id; any other geometry is carried.
            assert h.items <= drawn, a.name
            for pts in (h.lines.reshape(-1, 3), h.points, h.triangles.reshape(-1, 3)):
                if len(pts):
                    assert np.linalg.norm(pts - centre, axis=1).max() < diagonal, a.name


def _highlighted_samples(name: str, n: int) -> tuple[NDArray[np.float64], float]:
    """`n` area-weighted random points on every face some PMI applies to."""
    scene = scene_of(name)
    ids = set().union(*(a.applies_to.items for a in scene.annotations))
    tris = np.concatenate(
        [
            b.mesh.positions[b.mesh.triangles[first : first + count]]
            for b in scene.bodies
            for i, (first, count) in b.face_ranges.items()
            if i in ids
        ]
    ) * (25.4 if "ctc_03" in name and "ap203" in name else 1.0)  # inches
    area = (
        np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
        )
        / 2
    )
    rng = np.random.default_rng(0)
    pick = tris[rng.choice(len(tris), n, p=area / area.sum())]
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = (
        pick[:, 0]
        + u[:, None] * (pick[:, 1] - pick[:, 0])
        + v[:, None] * (pick[:, 2] - pick[:, 0])
    )
    return pts, float(area.sum())


@pytest.mark.parametrize("part", ["01", "02", "03", "04", "05"])
def test_ap203_and_ap242_pmi_highlight_the_same_surfaces(part: str) -> None:
    """CTC-01..05 come in both encodings: AP203 links shape aspects to the
    occurrences, AP242 semantic PMI to callouts. Every bit of surface the
    AP242 PMI applies to is also what some AP203 PMI applies to (CTC-02's AP203
    file links a few more notes to large faces)."""
    (ap203,) = [n for n in CORPUS if f"ctc_{part}" in n and "ap203" in n]
    (ap242,) = [n for n in CORPUS if f"ctc_{part}" in n and "ap242" in n]
    n = 3000
    a, area_a = _highlighted_samples(ap203, n)
    b, area_b = _highlighted_samples(ap242, n)
    tol = 3 * math.sqrt(max(area_a, area_b) / n)

    def covered(p: NDArray[np.float64], q: NDArray[np.float64]) -> float:
        d = np.min(np.linalg.norm(p[:, None] - q[None], axis=2), axis=1)
        return float((d < tol).mean())

    assert covered(b, a) > 0.97
    assert covered(a, b) > (0.5 if part == "02" else 0.85)
