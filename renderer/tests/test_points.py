"""Points on the exact B-rep surfaces (Operation > Surface points)."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import step21

from step21_render.errors import RenderError
from step21_render.features import FeatureReader
from step21_render.geometry import Frame
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.panel import (
    InfoPanel,
    PointGroupsPage,
    PointsPage,
    ViewState,
    default_pages,
)
from step21_render.gui.panel.points_page import nice, output_folder, unit_name
from step21_render.point_groups import PointGroup
from step21_render.points import (
    GroupCloud,
    PointCloud,
    PointJob,
    estimate,
    far_from,
    free_path,
    inside,
    sample_face,
    sample_scene,
    write_xyz,
)
from step21_render.scene import Scene, SceneStats, build_scene, load_scene
from step21_render.surfaces import Plane, Sphere

from render_support import (
    Brep,
    add_box,
    add_bspline_box,
    add_cone,
    add_cylinder,
    add_sphere,
    add_torus,
)
from support import DATA_DIR


def scene_of(build: Callable[[Brep], int | list[int]]) -> Scene:
    b = Brep()
    items = build(b)
    b.rep(items if isinstance(items, list) else [items])
    return build_scene(step21.loads(b.text()))


def test_a_box_gets_a_square_grid() -> None:
    scene = scene_of(lambda b: add_box(b, hi=(10, 10, 10)))
    cloud = sample_scene(scene, 1.0)
    assert len(cloud) == 600 and cloud.faces == 6 and not cloud.failed
    p, n = cloud.points, cloud.normals
    # Every point lies on its face's plane, its normal is the outward axis.
    on = np.isclose(p, 0.0, atol=1e-12) | np.isclose(p, 10.0, atol=1e-12)
    assert (on.sum(axis=1) == 1).all()
    axis = np.argmax(on, axis=1)
    rows = np.arange(len(p))
    assert np.allclose(np.abs(n[rows, axis]), 1.0)
    assert np.allclose(np.sign(n[rows, axis]), np.where(p[rows, axis] > 5, 1, -1))
    # The others are centred in their cells: 0.5, 1.5, ... 9.5.
    others = p[~on].reshape(-1, 2)
    assert np.allclose(others % 1.0, 0.5)
    # An offset keeps them that far from the edges: 8 x 8 per face.
    assert len(sample_scene(scene, 1.0, 1.0)) == 6 * 64
    assert len(sample_scene(scene, 1.0, 5.0)) == 0
    assert sample_scene(scene, 1.0, 5.0).empty_faces == 6


@pytest.mark.parametrize("spacing", [0.25, 0.1])
def test_a_cylinder(spacing: float) -> None:
    scene = scene_of(lambda b: add_cylinder(b, 2.0, 5.0))
    cloud = sample_scene(scene, spacing)
    p, n = cloud.points, cloud.normals
    side = ~np.isclose(np.abs(n[:, 2]), 1.0)
    radius = np.hypot(p[side, 0], p[side, 1])
    assert np.allclose(radius, 2.0, rtol=0, atol=1e-12)
    assert np.allclose(n[side, :2], p[side, :2] / 2.0, atol=1e-9)  # outward
    caps = ~side
    assert np.allclose(np.sign(n[caps, 2]), np.where(p[caps, 2] > 1, 1, -1))
    assert (np.hypot(p[caps, 0], p[caps, 1]) < 2.0).all()
    area = 2 * math.pi * 2 * 5 + 2 * math.pi * 4
    assert len(cloud) == pytest.approx(area / spacing**2, rel=0.05)
    assert estimate(scene, spacing) == pytest.approx(area / spacing**2, rel=0.01)


@pytest.mark.parametrize(
    ("build", "on_surface"),
    [
        (lambda b: add_sphere(b, 3.0), lambda p: np.linalg.norm(p, axis=1) - 3.0),
        (
            lambda b: add_torus(b, 5.0, 1.5),
            lambda p: np.hypot(np.hypot(p[:, 0], p[:, 1]) - 5.0, p[:, 2]) - 1.5,
        ),
    ],
    ids=["sphere", "torus"],
)
def test_curved_surfaces(
    build: Callable[[Brep], int], on_surface: Callable[[np.ndarray], np.ndarray]
) -> None:
    scene = scene_of(build)
    cloud = sample_scene(scene, 0.2)
    assert np.abs(on_surface(cloud.points)).max() < 1e-12
    assert np.allclose(np.linalg.norm(cloud.normals, axis=1), 1.0)
    # Outward: moving along the normal leaves the surface outwards.
    outside = on_surface(cloud.points + 1e-3 * cloud.normals)
    assert (outside > 0).all()
    area = scene.bodies[0].mesh.area()
    assert len(cloud) == pytest.approx(area / 0.04, rel=0.15)


def test_cone_and_bspline_faces_stay_on_the_part() -> None:
    for build in (lambda b: add_cone(b, 2.0, 3.0), add_bspline_box):
        scene = scene_of(build)
        cloud = sample_scene(scene, 0.1)
        assert len(cloud) and not cloud.failed and not cloud.empty_faces
        lo, hi = scene.bounds()
        assert (cloud.points >= lo - 1e-9).all() and (cloud.points <= hi + 1e-9).all()


def test_placed_items_and_skipped_ones() -> None:
    scene = scene_of(lambda b: add_box(b, hi=(1, 1, 1)))
    box = scene.bodies[0]
    moved = np.eye(4)
    moved[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # a quarter turn about z
    moved[:3, 3] = (10, 0, 0)
    scene.bodies.append(dataclasses.replace(box, matrix=moved))
    scene.bodies.append(dataclasses.replace(box, item=None, kind="tessellated"))
    cloud = sample_scene(scene, 0.5)
    assert len(cloud) == 2 * 24 and cloud.faces == 12
    assert cloud.skipped == {"tessellated": 1}
    second = cloud.points[24:]
    assert (second[:, 0] >= 9 - 1e-12).all() and (second[:, 0] <= 10 + 1e-12).all()
    # Normals turn with the item: +x faces now face +y.
    first_n, second_n = cloud.normals[:24], cloud.normals[24:]
    assert np.allclose(second_n, first_n @ moved[:3, :3].T)
    with pytest.raises(ValueError, match="positive"):
        sample_scene(scene, 0.0)


def _misoriented(b: Brep) -> int:
    """A 2x1x1 box whose first face's normal points into it (sense .F.)."""
    solid = add_box(b, (0, 0, 0), (2, 1, 1))
    for i, rec in enumerate(b.records):
        if "ADVANCED_FACE" in rec:
            b.records[i] = rec.replace(",.T.);", ",.F.);")
            break
    return solid


def _inward(cloud: PointCloud, centre: tuple[float, ...]) -> int:
    """Points whose normal points towards `centre` (into a convex solid)."""
    return int((((cloud.points - centre) * cloud.normals).sum(axis=1) < 0).sum())


def test_normals_pointing_into_the_material_are_reversed() -> None:
    scene = scene_of(_misoriented)
    as_read = sample_scene(scene, 0.25, orient=False)
    assert _inward(as_read, (1, 0.5, 0.5)) == 16  # the x = 0 end, 4x4 points
    assert as_read.reoriented == as_read.unverified == 0
    cloud = sample_scene(scene, 0.25)
    assert _inward(cloud, (1, 0.5, 0.5)) == 0
    assert (cloud.reoriented, cloud.unverified) == (1, 0)
    assert np.array_equal(cloud.points, as_read.points)
    # Placed, scaled and mirrored: still checked where the body is.
    box = scene.bodies[0]
    mirror = np.diag([-2.0, 2.0, 2.0, 1.0])
    mirror[:3, 3] = (10, 0, 0)
    scene.bodies[0] = dataclasses.replace(box, matrix=mirror)
    cloud = sample_scene(scene, 0.5)
    assert _inward(cloud, (8, 1, 1)) == 0 and cloud.reoriented == 1


def test_shells_are_not_checked() -> None:
    """A surface model holds no material: its normals are the file's."""

    def make(b: Brep) -> int:
        solid = _misoriented(b)
        b.records[solid - 1] = (
            b.records[solid - 1]
            .replace(
                "MANIFOLD_SOLID_BREP('box',#", "SHELL_BASED_SURFACE_MODEL('box',(#"
            )
            .replace(");", "));")
        )
        return solid

    scene = scene_of(make)
    assert scene.bodies[0].item is not None
    assert scene.bodies[0].item.has_type("SHELL_BASED_SURFACE_MODEL")
    cloud = sample_scene(scene, 0.25)
    assert _inward(cloud, (1, 0.5, 0.5)) == 16
    assert cloud.reoriented == cloud.unverified == 0


def test_faces_the_classifier_cannot_judge_keep_their_normals() -> None:
    """A solid with an unreadable face: rays meeting its box are not used."""

    def make(b: Brep) -> int:
        solid = add_box(b, (0, 0, 0), (20, 2, 2))
        for i, rec in enumerate(b.records):
            if "PLANE(" in rec:
                n = rec.split("=")[0]
                plane = b.plane((0, 0, 0), (0, 0, 1))
                b.records[i] = f"{n}=OFFSET_SURFACE('',#{plane},0.,.F.);"
                break
        return solid

    cloud = sample_scene(scene_of(make), 1.0)
    assert cloud.failed and cloud.reoriented == 0
    # The faces beside it cannot be checked; the far end and its neighbours'
    # middles can (rays that miss the unreadable face's box).
    assert 0 < cloud.unverified < cloud.faces - sum(cloud.failed.values())
    assert _inward(cloud, (10, 1, 1)) == 0


def test_csg_and_faceted_items() -> None:
    def build(b: Brep) -> list[int]:
        corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        pts = [b.point(c) for c in corners]
        faces = []
        for tri in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
            loop = b.add("POLY_LOOP('',(" + ",".join(f"#{pts[i]}" for i in tri) + "))")
            bound = b.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
            faces.append(b.add(f"FACE('',(#{bound}))"))
        shell = b.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
        block = b.add(f"BLOCK('',#{b.axis((5, 5, 5))},1.,1.,1.)")
        csg = b.add(f"CSG_SOLID('',#{block})")
        return [b.add(f"FACETED_BREP('tet',#{shell})"), csg]

    scene = scene_of(build)
    cloud = sample_scene(scene, 0.05)
    assert cloud.faces == 4 and not cloud.failed
    assert cloud.skipped == {"CSG_SOLID": 1}
    assert (cloud.points.sum(axis=1) <= 1 + 1e-12).all()
    slanted = ~np.isclose(np.abs(cloud.normals).max(axis=1), 1.0)
    assert slanted.any()
    assert np.allclose(cloud.normals[slanted], 1 / math.sqrt(3))  # outward
    assert np.allclose(cloud.points[slanted].sum(axis=1), 1.0, atol=1e-12)


def test_inside_and_far_from() -> None:
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    hole = np.array([[1, 1], [1, 3], [3, 3], [3, 1]], dtype=float)
    uv = np.array([[0.5, 0.5], [2, 2], [3.5, 2], [5, 2], [2, -1]], dtype=float)
    assert inside(uv, [square, hole]).tolist() == [True, False, True, False, False]
    assert not inside(uv, [square[:2]]).any()
    starts = np.array([[0.0, 0, 0]])
    ends = np.array([[1.0, 0, 0]])
    pts = np.array([[0.5, 0.5, 0], [2, 0, 0], [0.5, 2, 0]])
    assert far_from(pts, starts, ends, 0.6).tolist() == [False, True, True]
    assert far_from(pts, starts, ends, 0.0).all()


def test_unsupported_surfaces_are_counted() -> None:
    def build(b: Brep) -> int:
        solid = add_box(b, hi=(2, 2, 2))
        for i, rec in enumerate(b.records):
            if "PLANE(" in rec:
                n = rec.split("=")[0]
                plane = b.plane((0, 0, 0), (0, 0, 1))
                b.records[i] = f"{n}=OFFSET_SURFACE('',#{plane},0.,.F.);"
                break
        return solid

    cloud = sample_scene(scene_of(build), 0.5)
    assert cloud.failed == {"RenderError": 1} and cloud.faces == 6
    assert len(cloud) == 5 * 16


def test_far_from_matches_brute_force() -> None:
    """The grid finds exactly the points a full comparison finds."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = int(rng.integers(1, 300)), int(rng.integers(1, 40))
        scale = float(rng.choice([0.1, 1.0, 10.0]))
        pts = rng.normal(size=(n, 3)) * scale
        starts = rng.normal(size=(m, 3)) * scale
        stretch = float(rng.choice([0.01, 1.0, 5.0]))
        ends = starts + rng.normal(size=(m, 3)) * scale * stretch
        offset = float(rng.uniform(0.01, 2.0)) * scale
        d = ends - starts
        t = np.clip(((pts[:, None] - starts) * d).sum(2) / (d * d).sum(1), 0, 1)
        nearest = starts + t[..., None] * d
        gap = np.linalg.norm(pts[:, None] - nearest, axis=2).min(axis=1)
        clear = np.abs(gap - offset) > 1e-9 * scale
        got = far_from(pts, starts, ends, offset)
        assert (got == (gap >= offset))[clear].all()


def test_whole_and_unbounded_surfaces() -> None:
    whole = Sphere(Frame.identity(), 2.0)
    points, normals = sample_face(whole, [], True, 0.3)
    assert np.allclose(np.linalg.norm(points, axis=1), 2.0, rtol=0, atol=1e-12)
    assert np.allclose(normals, points / 2.0, atol=1e-8)
    assert len(points) == pytest.approx(4 * math.pi * 4 / 0.09, rel=0.15)
    plane = Plane(Frame.identity())
    with pytest.raises(RenderError, match="unbounded"):
        sample_face(plane, [], True, 1.0)


def test_writing_files(tmp_path: Path) -> None:
    cloud = PointCloud(np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 0.0, 1.0]]))
    path = free_path(tmp_path, "part")
    assert path.name == "part-points.xyz"
    write_xyz(path, cloud)
    assert path.read_text() == "1 2 3 0 0 1\n"
    assert free_path(tmp_path, "part").name == "part-points-2.xyz"


def test_the_job(tmp_path: Path) -> None:
    scene = scene_of(lambda b: add_box(b, hi=(2, 2, 2)))
    calls: list[int] = []
    faces = FeatureReader(scene).face_ids(0)
    groups = [PointGroup("Box", 1.0, 0.0, [[(0, f)] for f in faces])]
    job = PointJob(tmp_path / "box.xyz", groups)
    job.start(scene, lambda: calls.append(1))
    job.wait(30)
    assert job.status == "done" and job.cloud is not None and len(job.cloud) == 24
    assert len((tmp_path / "box.xyz").read_text().splitlines()) == 24
    # Six faces sampled and six checked, then the end.
    assert job.done == job.total == 12 and len(calls) == 13
    bad = PointJob(tmp_path / "missing" / "x.xyz", groups)
    bad.start(scene)
    bad.wait(30)
    assert bad.status == "failed" and "FileNotFoundError" in bad.error


def test_corpus_files_are_sampled_whole() -> None:
    """Every face of two corpus parts gets points; they are on the part."""
    for name in ("nist_ctc_01_asme1_ap242-e1.stp", "nist_ftc_08_asme1_ap242-e2.stp"):
        scene = load_scene(DATA_DIR / name)
        lo, hi = scene.bounds()
        size = float(np.linalg.norm(hi - lo))
        cloud = sample_scene(scene, size / 100)
        assert not cloud.failed and not cloud.skipped and cloud.empty_faces == 0
        # The files orient every face right, and every face can be checked.
        assert cloud.reoriented == cloud.unverified == 0
        assert len(cloud) == pytest.approx(estimate(scene, size / 100), rel=0.25)
        assert (cloud.points >= lo - 1e-6).all() and (cloud.points <= hi + 1e-6).all()


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------
SIZE = Rect(0, 0, InfoPanel.width(2), 1600)


def _frame(
    panel: InfoPanel, click: str | None = None, *, drag_to: float | None = None
) -> Ui:
    ui = Ui(UiInput(), 2)
    panel.build(ui, SIZE, ViewState())
    if click is None:
        return ui
    r = ui.widgets[click]
    y = r.y + r.h / 2
    ui = Ui(UiInput(mouse=(r.x + r.w / 2, y), clicked=True, down=True), 2)
    panel.build(ui, SIZE, ViewState())
    if drag_to is not None:
        x = r.x + drag_to * r.w
        ui = Ui(UiInput(mouse=(x, y), down=True), 2)
        panel.build(ui, SIZE, ViewState())
        ui = Ui(UiInput(mouse=(x, y)), 2)  # released
        panel.build(ui, SIZE, ViewState())
    return ui


def box_groups(scene: Scene, spacing: float = 1.0) -> PointGroupsPage:
    """A Point groups page with one group holding every face of body 0."""
    groups = PointGroupsPage(scene, None)
    faces = FeatureReader(scene).face_ids(0)
    groups.groups = [PointGroup("Box", spacing, 0.0, [[(0, f)] for f in faces])]
    return groups


def test_points_page(tmp_path: Path) -> None:
    scene = scene_of(lambda b: add_box(b, hi=(10, 10, 10)))
    scene.name = "box.stp"
    pages = default_pages(scene, folder=tmp_path)
    panel = InfoPanel(scene, pages)
    assert ("Operation", ("Point groups", "Surface points")) in [
        (m.title, m.items) for m in panel.menus()
    ]
    page = panel.show(PointsPage)
    assert page is not None and page.unit == "mm"
    ui = _frame(panel)
    assert "Save .xyz file" not in ui.widgets  # no groups yet
    assert "Add a group on the Point groups page to export points." in page.lines
    assert page.groups is not None
    page.groups.groups = box_groups(scene).groups
    page.groups.groups.append(PointGroup("Empty", 2.0, min_points=5))
    ui = _frame(panel)
    assert "Save .xyz file" in ui.widgets
    text = "\n".join(page.lines)
    assert "1. Box" in text and "2. Empty" in text and "~600 points" in text
    assert "at least 5 per face" in text
    _frame(panel, "Save .xyz file")
    job = page.job
    assert job is not None
    _frame(panel)  # running, or already done
    job.wait(30)
    assert job.status == "done" and job.path == tmp_path / "box-points.xyz"
    assert job.cloud is not None and job.cloud.counts == [600, 0]
    assert len(np.loadtxt(job.path)) == 600
    ui = _frame(panel)
    assert len(ui.vertices()) > 1000
    assert "Box: 600" in "\n".join(page.lines)
    job.status = "running"
    _frame(panel)
    job.status, job.cloud = "failed", None
    _frame(panel)
    job.status = "done"
    job.cloud = GroupCloud(
        failed=Counter(X=1), skipped=Counter(Y=2), missing=3, denser=2, short=1
    )
    _frame(panel)
    assert "3 picked faces are no longer in the model" in "\n".join(page.lines)
    assert "1 faces still have fewer than the minimum points." in page.lines


def test_points_page_without_breps() -> None:
    scene = Scene("x.stp", [], SceneStats())
    panel = InfoPanel(scene, [PointsPage(scene)])
    panel.show(PointsPage)
    ui = _frame(panel)
    assert "Save .xyz file" not in ui.widgets


def test_a_read_only_folder_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    blocked = tmp_path / "missing"  # nothing can be created in it
    assert output_folder(tmp_path) == tmp_path
    assert output_folder(blocked) == home / "Documents"
    (home / "Documents").rmdir()
    assert output_folder(blocked) == home
    scene = scene_of(lambda b: add_box(b, hi=(2, 2, 2)))
    scene.name = "box.stp"
    page = PointsPage(scene, blocked, groups=box_groups(scene))
    panel = InfoPanel(scene, [page])
    job = page.save()
    job.wait(30)
    assert job.status == "done" and job.path == home / "box-points.xyz"
    _frame(panel)


def test_helpers() -> None:
    assert nice(0.012345) == 0.012 and nice(1234.0) == 1200.0 and nice(0.0) == 0.0
    assert unit_name(1.0) == "mm" and unit_name(25.4) == "in"
    assert unit_name(None) == "units" and unit_name(3.0) == "units"


# --------------------------------------------------------------------------
# Export in an alignment (Coordinate Systems)
# --------------------------------------------------------------------------
def test_export_in_an_alignment(tmp_path: Path) -> None:
    from step21_render.alignment import Solved, rodrigues

    scene = scene_of(lambda b: add_box(b, hi=(2, 3, 4)))
    cloud = sample_scene(scene, 0.5)
    turned = Solved(rodrigues(np.array([1.0, 0, 0]), 0.3), np.array([1.0, 2, 3]))
    plain, aligned = tmp_path / "plain.xyz", tmp_path / "aligned.xyz"
    write_xyz(plain, cloud)
    write_xyz(aligned, cloud, turned)
    a = np.loadtxt(plain)
    b = np.loadtxt(aligned)
    r, t = turned.rotation, turned.origin
    assert np.allclose(b[:, :3], (a[:, :3] - t) @ r.T, atol=1e-9)
    assert np.allclose(b[:, 3:], a[:, 3:] @ r.T, atol=1e-9)
    # The STEP coordinates are untouched by writing.
    assert np.allclose(np.loadtxt(plain)[:, :3], cloud.points, atol=1e-9)


def test_export_file_name_is_sanitised(tmp_path: Path) -> None:
    from step21_render.points import safe_suffix

    assert safe_suffix("../Part A/b") == "Part_A_b"
    assert safe_suffix("con") == "con"
    assert safe_suffix("///") == "alignment"
    assert safe_suffix("x" * 100) == "x" * 40
    assert safe_suffix("Fixture-1_b") == "Fixture-1_b"
    path = free_path(tmp_path, "part", safe_suffix("../Part A/b"))
    assert path.parent == tmp_path and path.name == "part-points-Part_A_b.xyz"
    path.write_text("")
    assert free_path(tmp_path, "part", "Part_A_b").name == "part-points-Part_A_b-2.xyz"


def test_points_page_coordinates(tmp_path: Path) -> None:
    from step21_render.alignment import Solved, rodrigues
    from step21_render.alignment_store import Alignment
    from step21_render.gui.panel import AlignmentsPage

    scene = scene_of(lambda b: add_box(b, hi=(10, 10, 10)))
    scene.name = "box.stp"
    alignments = AlignmentsPage(scene, None)
    a = Alignment("Part A")
    a.solved = Solved(rodrigues(np.array([0.0, 0, 1]), 0.5), np.array([1.0, 1, 1]))
    alignments.alignments.append(a)
    page = PointsPage(scene, tmp_path, alignments=alignments, groups=box_groups(scene))
    panel = InfoPanel(scene, [page])
    ui = _frame(panel)
    assert {"points:coords:step", "points:coords:0"} <= set(ui.widgets)
    _frame(panel, "points:coords:0")
    assert page.coordinates == "Part A"
    _frame(panel, "Save .xyz file")
    job = page.job
    assert job is not None
    job.wait(30)
    assert job.status == "done" and job.path == tmp_path / "box-points-Part_A.xyz"
    assert job.alignment is not None and job.alignment[0] == "Part A"
    rows = np.loadtxt(job.path)
    assert job.cloud is not None
    assert np.allclose(rows[:, :3], a.solved.to_alignment(job.cloud.points), atol=1e-9)
    ui = _frame(panel)
    assert "Part A" in "\n".join(page.lines)
    _frame(panel, "points:coords:step")
    assert page.coordinates is None


def test_removed_alignment_falls_back(tmp_path: Path) -> None:
    from step21_render.alignment import Solved
    from step21_render.alignment_store import Alignment
    from step21_render.gui.panel import AlignmentsPage

    scene = scene_of(lambda b: add_box(b, hi=(10, 10, 10)))
    alignments = AlignmentsPage(scene, None)
    a = Alignment("A")
    a.solved = Solved(np.eye(3), np.zeros(3))
    alignments.alignments.append(a)
    unsolved = Alignment("B")
    alignments.alignments.append(unsolved)
    page = PointsPage(scene, tmp_path, alignments=alignments)
    panel = InfoPanel(scene, [page])
    ui = _frame(panel)
    assert "points:coords:1" not in ui.widgets  # unsolved: not offered
    _frame(panel, "points:coords:0")
    alignments.alignments.clear()
    _frame(panel)
    assert page.coordinates is None and page.chosen_alignment() is None


def test_the_chosen_alignment_is_kept_by_name(tmp_path: Path) -> None:
    from step21_render.alignment import Solved
    from step21_render.alignment_store import Alignment
    from step21_render.gui.panel import AlignmentsPage

    scene = scene_of(lambda b: add_box(b, hi=(10, 10, 10)))
    alignments = AlignmentsPage(scene, None)
    for name in "ABC":
        a = Alignment(name)
        a.solved = Solved(np.eye(3), np.zeros(3))
        alignments.alignments.append(a)
    page = PointsPage(scene, tmp_path, alignments=alignments)
    panel = InfoPanel(scene, [page])
    _frame(panel)
    _frame(panel, "points:coords:1")
    del alignments.alignments[0]
    _frame(panel)
    chosen = page.chosen_alignment()
    assert chosen is not None and chosen[0] == "B"
