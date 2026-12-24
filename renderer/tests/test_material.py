"""Points of space classified against the exact B-rep (material.py)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import step21
from numpy.typing import NDArray

from step21_render.__main__ import main
from step21_render.material import (
    SOLID_ROOTS,
    MaterialClassifier,
    _quadratic,
    _shifts,
)
from step21_render.scene import Scene, build_scene
from test_corpus import CORPUS, scene_of

from render_support import (
    Brep,
    add_box,
    add_bspline_box,
    add_cone,
    add_cylinder,
    add_hemisphere,
    add_sphere,
    add_torus,
)
from support import DATA_DIR

type Points = NDArray[np.float64]


def build(make: Callable[[Brep], int | list[int]]) -> Scene:
    b = Brep()
    items = make(b)
    b.rep(items if isinstance(items, list) else [items])
    return build_scene(step21.loads(b.text()))


def _box(lo: Points, hi: Points) -> Callable[[Points], Points]:
    def signed(p: Points) -> Points:
        return np.minimum((p - lo).min(axis=1), (hi - p).min(axis=1))

    return signed


def _rho(p: Points) -> Points:
    return np.hypot(p[:, 0], p[:, 1])


#: name -> (solid, a function positive inside and negative outside)
PRIMITIVES: dict[str, tuple[Callable[[Brep], int], Callable[[Points], Points]]] = {
    "box": (
        lambda b: add_box(b, (0, 0, 0), (2, 1, 1)),
        _box(np.zeros(3), np.array([2.0, 1.0, 1.0])),
    ),
    "cylinder": (
        lambda b: add_cylinder(b, 1.0, 2.0),
        lambda p: np.minimum.reduce([1 - _rho(p), p[:, 2], 2 - p[:, 2]]),
    ),
    "sphere": (lambda b: add_sphere(b, 1.5), lambda p: 1.5 - np.linalg.norm(p, axis=1)),
    "cone": (
        lambda b: add_cone(b, 1.0, 2.0),
        lambda p: np.minimum(p[:, 2], (1 - p[:, 2] / 2) - _rho(p)),
    ),
    "torus": (
        lambda b: add_torus(b, 2.0, 0.5),
        lambda p: 0.5 - np.hypot(_rho(p) - 2, p[:, 2]),
    ),
    "hemisphere": (
        lambda b: add_hemisphere(b, 1.0),
        lambda p: np.minimum(1 - np.linalg.norm(p, axis=1), p[:, 2]),
    ),
    # Newton's method: the top face is a B-spline.
    "bspline": (add_bspline_box, _box(np.zeros(3), np.ones(3))),
}


def states(c: MaterialClassifier, points: Points) -> NDArray[np.str_]:
    return np.array(c.states(points))


@pytest.mark.parametrize("name", PRIMITIVES)
def test_primitives_against_their_closed_forms(name: str) -> None:
    make, signed = PRIMITIVES[name]
    scene = build(make)
    classifier = MaterialClassifier(scene)
    assert classifier.solids == 1 and not classifier.failed and not classifier.skipped
    lo, hi = scene.bounds()
    rng = np.random.default_rng(1)
    pts = (lo + hi) / 2 + rng.uniform(-0.7, 0.7, (300, 3)) * (hi - lo)
    got = states(classifier, pts)
    depth = signed(pts)
    clear = np.abs(depth) > 1e-6
    assert (got != "unknown").all()
    assert (got[clear] == np.where(depth > 0, "inside", "outside")[clear]).all()
    assert (got == "inside").any() and (got == "outside").any()


@pytest.mark.parametrize("gap", [1e-3, 1e-5])
def test_closer_than_the_mesh_can_tell(gap: float) -> None:
    """Exact surfaces, not the drawn mesh: its chords are far coarser than `gap`."""
    classifier = MaterialClassifier(build(lambda b: add_cylinder(b, 1.0, 2.0)))
    angles = np.linspace(0.05, 2 * math.pi, 40, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles), np.full(40, 1.3)])
    for radius, want in ((1 - gap, "inside"), (1 + gap, "outside")):
        pts = ring * [radius, radius, 1]
        assert set(classifier.states(pts)) == {want}
    sphere = MaterialClassifier(build(lambda b: add_sphere(b, 1.5)))
    rng = np.random.default_rng(3)
    unit = rng.normal(size=(30, 3))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    assert set(sphere.states(unit * (1.5 - gap))) == {"inside"}
    assert set(sphere.states(unit * (1.5 + gap))) == {"outside"}


def test_boundary_points() -> None:
    scene = build(lambda b: add_box(b, (0, 0, 0), (2, 1, 1)))
    classifier = MaterialClassifier(scene)
    tol = classifier.tolerance
    on = [
        (1, 0.5, 0),  # a face
        (2, 0.5, 0.5),
        (1, 0, 0),  # an edge
        (2, 1, 1),  # a vertex
        (1, 0.5, 1 + tol / 2),  # within the tolerance
    ]
    assert set(classifier.states(np.array(on, dtype=float))) == {"boundary"}
    result = classifier.classify((1, 0.5, 0))
    assert result.bodies == (0,)
    assert classifier.classify((1, 0.5, 1 - 20 * tol)).state == "inside"
    assert classifier.classify((1, 0.5, 1 + 20 * tol)).state == "outside"
    sphere = MaterialClassifier(build(lambda b: add_sphere(b, 1.5)))
    assert sphere.classify((0, 0.9, 1.2)).state == "boundary"
    cylinder = MaterialClassifier(build(lambda b: add_cylinder(b, 1.0, 2.0)))
    assert cylinder.classify((1, 0, 1)).state == "boundary"  # on the seam
    assert cylinder.classify((0, 0, 0)).state == "boundary"  # the bottom's centre


def test_points_near_edges_and_corners() -> None:
    """Rays meeting a face near its bounds are cast again, not trusted."""
    classifier = MaterialClassifier(build(lambda b: add_box(b, (0, 0, 0), (2, 1, 1))))
    near = classifier.margin / 3
    inner = [(1, near, near), (near, near, near), (2 - near, 1 - near, 0.5)]
    outer = [(1, -near, -near), (-near, -near, -near), (2 + near, 1 + near, 0.5)]
    results = classifier.classify_many(np.array(inner + outer, dtype=float))
    assert [r.state for r in results] == ["inside"] * 3 + ["outside"] * 3
    assert sum(r.rejected for r in results) > 0
    assert all(r.rays >= 3 for r in results)


def _hollow_box(b: Brep) -> int:
    add_box(b, (0, 0, 0), (4, 4, 4))
    outer = len(b.records) - 1  # its CLOSED_SHELL (the solid is the last record)
    add_box(b, (1, 1, 1), (3, 3, 3))
    inner = len(b.records) - 1
    void = b.add(f"ORIENTED_CLOSED_SHELL('',*,#{inner},.F.)")
    return b.add(f"BREP_WITH_VOIDS('hollow',#{outer},(#{void}))")


def test_voids_hold_no_material() -> None:
    scene = build(_hollow_box)
    assert len(scene.bodies) == 1
    classifier = MaterialClassifier(scene)
    got = classifier.states(np.array([(0.5, 2, 2), (2, 2, 2), (5, 2, 2), (1, 2, 2)]))
    assert got == ["inside", "outside", "outside", "boundary"]


def test_placed_items() -> None:
    """One item mapped twice is two solids, each in its own placement."""

    def make(b: Brep) -> list[int]:
        child = b.rep(
            [add_box(b, (0, 0, 0), (2, 1, 1))], keyword="SHAPE_REPRESENTATION"
        )
        rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{child})")
        turned = b.axis((0, 0, 20), z=(1, 0, 0), x=(0, 1, 0))
        return [
            b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((10, 0, 0))})"),
            b.add(f"MAPPED_ITEM('',#{rmap},#{turned})"),
        ]

    scene = build(make)
    assert len(scene.bodies) == 2
    classifier = MaterialClassifier(scene)
    assert classifier.solids == 2
    # The turned copy: its x runs along world y, its y along z, its z along x.
    found = classifier.classify_many(
        np.array([(11, 0.5, 0.5), (1, 0.5, 0.5), (0.5, 1.5, 20.5), (1.5, 0.5, 20.5)])
    )
    assert [r.state for r in found] == ["inside", "outside", "inside", "outside"]
    assert {found[0].bodies, found[2].bodies} == {(0,), (1,)}


def test_overlapping_solids_are_a_union() -> None:
    scene = build(
        lambda b: [add_box(b, (0, 0, 0), (2, 2, 2)), add_box(b, (1, 1, 1), (3, 3, 3))]
    )
    classifier = MaterialClassifier(scene)
    both = classifier.classify((1.5, 1.5, 1.5))
    assert both.state == "inside" and both.bodies == (0, 1)
    assert classifier.classify((2.5, 2.5, 2.5)).bodies == (1,)
    # On one solid's face, inside the other: inside the union.
    edge = classifier.classify((2, 1.5, 1.5))
    assert edge.state == "inside" and edge.bodies == (0, 1)


def test_face_orientation_does_not_matter() -> None:
    def make(b: Brep) -> int:
        solid = add_box(b, (0, 0, 0), (2, 1, 1))
        for i, rec in enumerate(b.records):
            if "ADVANCED_FACE" in rec:
                b.records[i] = rec.replace(",.T.);", ",.F.);")
                break
        return solid

    classifier = MaterialClassifier(build(make))
    assert classifier.states(np.array([(1, 0.5, 0.5), (3, 0.5, 0.5)])) == [
        "inside",
        "outside",
    ]


def test_one_body_and_which_way_a_vector_points() -> None:
    scene = build(
        lambda b: [add_box(b, (0, 0, 0), (2, 2, 2)), add_box(b, (1, 1, 1), (3, 3, 3))]
    )
    classifier = MaterialClassifier(scene)
    assert classifier.holds(0) and classifier.holds(1) and not classifier.holds(2)
    # On box 0's face, inside box 1: the union says inside, box 0 boundary.
    assert classifier.side(0, (2, 1.5, 1.5)) == "boundary"
    assert classifier.side(1, (2, 1.5, 1.5)) == "inside"
    assert classifier.side(0, (2.5, 2.5, 2.5)) == "outside"
    assert classifier.side(5, (0.5, 0.5, 0.5)) == "unknown"  # no such solid
    x = np.array([1.0, 0.0, 0.0])
    assert classifier.facing(0, (2, 1.5, 1.5), x, 0.1) == "out"
    assert classifier.facing(0, (2, 1.5, 1.5), -x, 0.1) == "in"
    assert classifier.facing(5, (2, 1.5, 1.5), x, 0.1) is None
    # A step longer than the box: halved until it lands either side.
    assert classifier.facing(0, (2, 1.5, 1.5), x, 50.0) == "out"
    # Along the face, never off it: undecided.
    assert classifier.facing(0, (2, 1.5, 1.5), np.array([0.0, 1.0, 0.0]), 0.1) is None
    with pytest.raises(ValueError, match="three"):
        classifier.side(0, (1.0, 2.0))


def _unsupported_surface(b: Brep) -> int:
    """A 20x2x2 bar whose x = 0 end (the first face add_box writes) is unreadable."""
    solid = add_box(b, (0, 0, 0), (20, 2, 2))
    for i, rec in enumerate(b.records):
        if "PLANE(" in rec:
            n = rec.split("=")[0]
            plane = b.plane((0, 0, 0), (0, 0, 1))
            b.records[i] = f"{n}=OFFSET_SURFACE('',#{plane},0.,.F.);"
            break
    return solid


def test_faces_that_cannot_be_read_make_points_unknown() -> None:
    classifier = MaterialClassifier(build(_unsupported_surface))
    assert classifier.failed == {"face without a supported surface": 1}
    # Near the unread end, every ray may cross it.
    near = classifier.classify((1, 1, 1))
    assert near.state == "unknown" and near.rays == 0 and near.rejected > 0
    # Away from it, rays that keep clear of it decide.
    got = classifier.states(np.array([(15, 1, 1), (15, 1, 2.5), (-10, 1, 1)]))
    assert got == ["inside", "outside", "outside"]


def test_a_face_without_bounds_makes_the_whole_solid_unknown() -> None:
    def make(b: Brep) -> int:
        solid = add_box(b, (0, 0, 0), (2, 2, 2))
        shell = solid - 1
        plane = b.plane((0, 0, 1), (0, 0, 1))
        bare = b.add(f"ADVANCED_FACE('',(),#{plane},.T.)")
        b.records[shell - 1] = b.records[shell - 1].replace("))", f",#{bare}))")
        return solid

    classifier = MaterialClassifier(build(make))
    assert classifier.failed == {"an unbounded surface needs a boundary": 1}
    assert classifier.states(np.array([(1, 1, 1), (10, 1, 1)])) == [
        "unknown",
        "outside",
    ]


def test_a_whole_sphere_bounded_by_a_vertex() -> None:
    """A face that is a whole closed surface has no edges and no rings."""

    def make(b: Brep) -> int:
        surface = b.add(f"SPHERICAL_SURFACE('',#{b.axis((0, 0, 0))},2.)")
        loop = b.vertex_loop(b.vertex((0, 0, 2)))
        bound = b.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        face = b.add(f"ADVANCED_FACE('',(#{bound}),#{surface},.T.)")
        return b.solid([face], "ball")

    classifier = MaterialClassifier(build(make))
    assert not classifier.failed
    got = classifier.states(np.array([(0.3, 0.2, 1.9), (1.5, 1.5, 0.5), (0, 2, 0)]))
    assert got == ["inside", "outside", "boundary"]


def test_an_unsupported_bound_is_named() -> None:
    def make(b: Brep) -> int:
        solid = add_box(b, (0, 0, 0), (2, 2, 2))
        for i, rec in enumerate(b.records):
            if rec.split("=", 1)[1].startswith("EDGE_CURVE"):
                n = rec.split("=")[0]
                b.records[i] = f"{n}=SUBEDGE('',#1,#1,#1);"
                break
        return solid

    classifier = MaterialClassifier(build(make))
    assert classifier.failed == {"SUBEDGE": 2}  # the two faces sharing the edge


def test_solids_that_are_not_breps() -> None:
    def make(b: Brep) -> list[int]:
        block = b.add(f"BLOCK('',#{b.axis((5, 5, 5))},1.,1.,1.)")
        sheet = add_box(b, (10, 0, 0), (11, 1, 1))
        b.records[sheet - 2] = b.records[sheet - 2].replace(
            "CLOSED_SHELL", "OPEN_SHELL"
        )
        b.records[sheet - 1] = f"#{sheet}=SHELL_BASED_SURFACE_MODEL('',(#{sheet - 1}));"
        return [add_box(b), b.add(f"CSG_SOLID('',#{block})"), sheet]

    scene = build(make)
    classifier = MaterialClassifier(scene)
    assert classifier.solids == 1
    assert classifier.skipped == {"CSG_SOLID": 1, "SHELL_BASED_SURFACE_MODEL": 1}
    got = classifier.states(
        np.array([(0.5, 0.5, 0.5), (5.5, 5.5, 5.5), (10.5, 0.5, 0.5)])
    )
    # Maybe inside the CSG block; a shell holds no material.
    assert got == ["inside", "unknown", "outside"]


def test_faceted_breps() -> None:
    def make(b: Brep) -> int:
        corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        pts = [b.point(c) for c in corners]
        faces = []
        for tri in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
            loop = b.add("POLY_LOOP('',(" + ",".join(f"#{pts[i]}" for i in tri) + "))")
            bound = b.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
            faces.append(b.add(f"FACE('',(#{bound}))"))
        shell = b.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
        return b.add(f"FACETED_BREP('tet',#{shell})")

    classifier = MaterialClassifier(build(make))
    got = classifier.states(np.array([(0.2, 0.2, 0.2), (0.4, 0.4, 0.4), (1 / 3,) * 3]))
    assert got == ["inside", "outside", "boundary"]


def test_reproducible_and_checked() -> None:
    scene = build(lambda b: add_torus(b, 2.0, 0.5))
    a, b = MaterialClassifier(scene), MaterialClassifier(scene)
    point = (2.1, 0.3, 0.1)
    assert a.classify(point) == b.classify(point) == a.classify(point)
    assert MaterialClassifier(scene, seed=5).classify(point).state == "inside"
    assert (
        MaterialClassifier(build(lambda b: [])).classify((0, 0, 0)).state == "outside"
    )
    with pytest.raises(ValueError, match="three finite"):
        a.classify((0, 0))
    with pytest.raises(ValueError, match="three finite"):
        a.classify((0, math.nan, 0))
    with pytest.raises(ValueError, match="positive"):
        MaterialClassifier(scene, tolerance=0.0)


def test_helpers() -> None:
    assert _quadratic(0.0, 2.0, -4.0) == [2.0]
    assert _quadratic(0.0, 0.0, 1.0) == []
    assert _quadratic(1.0, 0.0, 1.0) == []
    assert sorted(_quadratic(1.0, -3.0, 2.0)) == pytest.approx([1.0, 2.0])
    assert _quadratic(1.0, 0.0, 0.0) == [0.0]
    tau = 2 * math.pi
    assert _shifts(0.5, None, 3.0, 4.0) == [0.5]
    assert _shifts(0.5, tau, -math.pi, math.pi) == [0.5]
    assert _shifts(0.5, tau, 4.0, 4.0 + tau) == pytest.approx([0.5 + tau])
    assert _shifts(0.5, tau, 1.0, 2.0) == []


# --------------------------------------------------------------------------
# The corpus, against the drawn mesh's winding number
# --------------------------------------------------------------------------
def winding(points: Points, triangles: Points) -> Points:
    """Generalized winding number of a triangle soup (Van Oosterom-Strackee)."""
    total = np.zeros(len(points))
    for k in range(0, len(triangles), 4096):
        t = triangles[k : k + 4096][None] - points[:, None, None]
        a, b, c = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))

        def dot(x: Points, y: Points) -> Points:
            product: Points = np.einsum("ijk,ijk->ij", x, y)
            return product

        det = dot(a, np.cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        total += 2 * np.arctan2(det, den).sum(axis=1)
    return total / (4 * math.pi)


def test_corpus_parts_agree_with_their_meshes() -> None:
    """Away from the surface, the exact B-rep and the drawn mesh agree."""
    rng = np.random.default_rng(7)
    for name in ("nist_ctc_01_asme1_ap242-e1.stp", "nist_ftc_09_asme1_ap242-e1.stp"):
        scene = scene_of(name)
        classifier = MaterialClassifier(scene)
        (body,) = [
            b
            for b in scene.bodies
            if b.item is not None and any(b.item.has_type(k) for k in SOLID_ROOTS)
        ]
        triangles = body.mesh.positions[body.mesh.triangles]
        lo, hi = body.mesh.positions.min(axis=0), body.mesh.positions.max(axis=0)
        pts = lo + rng.uniform(-0.05, 1.05, (80, 3)) * (hi - lo)
        w = winding(pts, triangles)
        sure = np.abs(w - np.round(w)) < 1e-3  # far enough from the mesh
        got = np.array(classifier.states(pts))
        assert (got != "unknown").all()
        assert sure.sum() > 60
        assert (
            got[sure] == np.where(np.round(w) == 1, "inside", "outside")[sure]
        ).all()


def test_every_corpus_solid_is_read_whole() -> None:
    for name in CORPUS:
        scene = scene_of(name)
        classifier = MaterialClassifier(scene)
        assert not classifier.failed, name
        breps = sum(
            1
            for b in scene.bodies
            if b.item is not None and any(b.item.has_type(k) for k in SOLID_ROOTS)
        )
        assert classifier.solids == breps, name
        assert classifier.solids == (0 if name.endswith("-tg.stp") else 1), name


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    part = str(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp")
    assert main([part, "--classify", "0,0,0", "--classify", "1e4 0 0"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["0 0 0: inside (PartBody)", "10000 0 0: outside"]
    assert main([part, "--stats", "--classify", "0;0;0"]) == 0
    assert capsys.readouterr().out.endswith("0 0 0: inside (PartBody)\n")
    tessellated = str(DATA_DIR / "nist_ftc_08_asme1_ap242-e1-tg.stp")
    assert main([tessellated, "--classify", "0,0,0"]) == 1
    assert "no B-rep solid" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([part, "--classify", "1,2"])
    with pytest.raises(SystemExit):
        main([part, "--classify", "1,x,2"])


def test_cli_reports_unread_faces(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    b = Brep()
    b.rep([_unsupported_surface(b)])
    path = tmp_path / "part.stp"
    path.write_text(b.text(), encoding="utf-8")
    assert main([str(path), "--classify", "15,1,1"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "15 1 1: inside (box)\n"
    assert "1 face(s) not read: face without a supported surface" in captured.err
