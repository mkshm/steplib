"""Section views: clipping regions, cut faces, reading them and drawing them."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import numpy as np
import pytest
import step21
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from step21_render import (
    GLUnavailableError,
    Highlight,
    OrbitCamera,
    RenderError,
    SavedView,
    Scene,
    build_scene,
    load_scene,
)
from step21_render.geometry import FloatArray
from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.panel import (
    InfoPanel,
    SavedViewsPage,
    SectionViewsPage,
    ViewState,
)
from step21_render.render import OffscreenRenderer
from step21_render.section import (
    MAX_PLANES,
    Plane,
    Region,
    _loops,
    complement,
    cross_section,
    half_space,
    intersection,
    union,
)

from render_support import Brep, add_box
from support import DATA_DIR

X: Plane = (1.0, 0.0, 0.0, 0.0)  # x >= 0
Y: Plane = (0.0, 1.0, 0.0, 0.0)
Z: Plane = (0.0, 0.0, 1.0, 0.0)


def keeps(region: Region, p: tuple[float, ...]) -> bool:
    """Whether a region keeps a point, read literally."""
    return all(
        any(
            sum(a * b for a, b in zip(plane, (*p, 1.0), strict=True)) >= 0
            for plane in c
        )
        for c in region
    )


def area(triangles: FloatArray) -> float:
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return float(np.linalg.norm(cross, axis=1).sum()) / 2


# --------------------------------------------------------------------------
# Regions
# --------------------------------------------------------------------------
_regions: st.SearchStrategy[Region] = st.lists(
    st.lists(st.sampled_from([X, Y, Z]), min_size=1, max_size=2).map(tuple),
    min_size=1,
    max_size=2,
).map(tuple)


@settings(max_examples=60)
@given(_regions, _regions)
def test_region_algebra(a: Region, b: Region) -> None:
    corners = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    for p in corners:
        assert keeps(intersection([a, b]), p) == (keeps(a, p) and keeps(b, p))
        assert keeps(union([a, b]), p) == (keeps(a, p) or keeps(b, p))
        assert keeps(complement(a), p) == (not keeps(a, p))


def test_region_limits() -> None:
    planes: list[Region] = [
        ((half_space(np.full(3, float(i)), np.eye(3)[0]),),)
        for i in range(MAX_PLANES + 1)
    ]
    assert len(intersection(planes[:-1])) == MAX_PLANES
    with pytest.raises(RenderError, match="more than"):
        intersection(planes)
    with pytest.raises(RenderError, match="no normal"):
        half_space(np.zeros(3), np.zeros(3))


# --------------------------------------------------------------------------
# Cross-sections
# --------------------------------------------------------------------------
def scene_of(b: Brep) -> Scene:
    return build_scene(step21.loads(b.text()))


def cut(scene: Scene, plane: Plane) -> tuple[float, int]:
    """`(area, outline segments)` of a one-body scene's cross-section."""
    mesh = scene.bodies[0].mesh
    triangles, outline = cross_section(mesh.positions, mesh.triangles, plane)
    heights = triangles.reshape(-1, 3) @ np.array(plane[:3]) + plane[3]
    assert np.allclose(heights, 0.0, atol=1e-9)
    return area(triangles), len(outline)


def test_the_cross_section_of_a_box() -> None:
    b = Brep()
    b.rep([add_box(b, (0, 0, 0), (2, 3, 5))])
    scene = scene_of(b)
    assert cut(scene, (1, 0, 0, -0.5))[0] == pytest.approx(15)
    assert cut(scene, (0, 0, -1, 1.0))[0] == pytest.approx(6)
    assert cut(scene, (1, 0, 0, -2.5)) == (0.0, 0)
    slanted = half_space(np.array([1.0, 0, 0]), np.array([1.0, 1.0, 0]))
    assert cut(scene, slanted)[0] == pytest.approx(5 * np.sqrt(2))


@settings(max_examples=40, deadline=None)
@given(st.floats(0.05, 0.95))
def test_holes_and_islands_alternate(at: float) -> None:
    # Boxes inside one another: solid, hole, solid.
    def shell(size: float) -> tuple[FloatArray, NDArray[np.int64]]:
        b = Brep()
        b.rep([add_box(b, (-size,) * 3, (size,) * 3)])
        mesh = scene_of(b).bodies[0].mesh
        return mesh.positions, np.asarray(mesh.triangles, dtype=np.int64)

    parts, start = [], 0
    for k, size in enumerate((3.0, 2.0, 1.0)):
        pts, tri = shell(size)
        parts.append((pts, (tri[:, ::-1] if k == 1 else tri) + start))
        start += len(pts)
    positions = np.concatenate([p for p, _ in parts])
    triangles = np.concatenate([t for _, t in parts])
    filled, _ = cross_section(positions, triangles, (0.0, 0.0, 1.0, -at))
    assert area(filled) == pytest.approx(36 - 16 + 4)


def test_a_leaking_mesh_has_no_cross_section() -> None:
    b = Brep()
    b.rep([add_box(b, (0, 0, 0), (1, 1, 1))])
    mesh = scene_of(b).bodies[0].mesh
    z = mesh.positions[mesh.triangles][:, :, 0]
    leaking = mesh.triangles[~(z == 0).all(axis=1)]  # without its x = 0 face
    filled, outline = cross_section(mesh.positions, leaking, (0, 0, 1, -0.5))
    assert len(filled) == len(outline) == 0
    assert _loops([1, 2, 3], [2, 3, 1]) == [[1, 2, 3]]
    assert _loops([1, 2, 7], [2, 1, 7]) == []


@pytest.mark.parametrize(
    "name", ["nist_ctc_01_asme1_ap242-e1.stp", "nist_ftc_11_asme1_ap242-e2.stp"]
)
def test_corpus_cross_sections_integrate_to_the_volume(name: str) -> None:
    scene = load_scene(DATA_DIR / name, quality="draft", pmi=False)
    mesh = scene.bodies[0].mesh
    lo, hi = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
    n = 200
    step = (hi[0] - lo[0]) / n
    total = sum(
        area(
            cross_section(
                mesh.positions,
                mesh.triangles,
                (1.0, 0.0, 0.0, -float(lo[0] + (i + 0.5) * step)),
            )[0]
        )
        for i in range(n)
    )
    assert total * step == pytest.approx(mesh.volume(), rel=0.01)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def camera(
    b: Brep,
    clipping: str = "",
    *,
    volume: str = "0.,.F.,0.,.F.,.F.",
    projection: str = "PARALLEL",
    name: str = "cut",
) -> int:
    """A camera at z = 20 looking down at a 6 x 4 window at z = 0."""
    frame = b.axis((0, 0, 20), (0, 0, -1), (1, 0, 0))
    window = b.add(f"PLANAR_BOX('',6.,4.,#{b.axis((-3, -2, 20))})")
    vv = b.add(
        f"VIEW_VOLUME(.{projection}.,#{b.point((0, 0, 0))},20.,{volume},#{window})"
    )
    if clipping:
        return b.add(
            f"CAMERA_MODEL_D3_MULTI_CLIPPING('{name}',#{frame},#{vv},({clipping}))"
        )
    return b.add(f"CAMERA_MODEL_D3('{name}',#{frame},#{vv})")


def view_of(b: Brep, cam: int) -> tuple[SavedView, Scene]:
    shape = b.rep([add_box(b, (-2, -1, -1), (2, 1, 1))])
    dm = b.rep([cam], keyword="DRAUGHTING_MODEL")
    b.add(f"MECHANICAL_DESIGN_AND_DRAUGHTING_RELATIONSHIP('','',#{dm},#{shape})")
    scene = scene_of(b)
    return scene.views[0], scene


def test_planes_keep_the_side_of_their_normals() -> None:
    b = Brep()
    view, _ = view_of(b, camera(b, f"#{b.plane((1, 0, 0), (-1, 0, 0), (0, 1, 0))}"))
    assert view.section == (((-1.0, 0.0, 0.0, 1.0),),)
    assert keeps(view.region(), (0, 0, 0)) and not keeps(view.region(), (1.5, 0, 0))
    flipped = view.region(flip=True)
    assert keeps(flipped, (1.5, 0, 0)) and not keeps(flipped, (0, 0, 0))


def test_several_planes_intersect_and_unions_nest() -> None:
    def plane(b: Brep, n: tuple[float, float, float]) -> int:
        return b.plane((0, 0, 0), n, (0, 1, 0) if n[0] else (1, 0, 0))

    b = Brep()
    x, y, z = (plane(b, n) for n in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    inner = b.add(f"CAMERA_MODEL_D3_MULTI_CLIPPING_INTERSECTION('',(#{y},#{z}))")
    either = b.add(f"CAMERA_MODEL_D3_MULTI_CLIPPING_UNION('',(#{x},#{inner}))")
    view, scene = view_of(b, camera(b, f"#{either},#{z}"))
    for p in [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]:
        expected = p[2] > 0 and (p[0] > 0 or (p[1] > 0 and p[2] > 0))
        assert keeps(view.region(), p) == expected
    assert not scene.stats.unsupported


def test_union_items_of_a_model_are_not_cameras() -> None:
    b = Brep()
    planes = [b.plane((0, 0, 0), (0, 0, 1)) for _ in range(2)]
    either = b.add(
        f"CAMERA_MODEL_D3_MULTI_CLIPPING_UNION('',(#{planes[0]},#{planes[1]}))"
    )
    cam = camera(b, f"#{either}")
    b.rep([cam, either], keyword="DRAUGHTING_MODEL")
    scene = scene_of(b)
    assert len(scene.views) == 1 and not scene.stats.unsupported


def test_a_complex_section_camera() -> None:
    b = Brep()
    plane = b.plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
    simple = step21.loads(b.text())
    assert simple[plane].keyword == "PLANE"
    frame = b.axis((0, 0, 20), (0, 0, -1), (1, 0, 0))
    window = b.add(f"PLANAR_BOX('',6.,4.,#{b.axis((-3, -2, 20))})")
    vv = b.add(
        f"VIEW_VOLUME(.PARALLEL.,#{b.point((0, 0, 0))},20.,0.,.F.,0.,.F.,.F.,#{window})"
    )
    cam = b.add(
        f"(CAMERA_MODEL()CAMERA_MODEL_D3(#{frame},#{vv})"
        f"CAMERA_MODEL_D3_MULTI_CLIPPING((#{plane}))GEOMETRIC_REPRESENTATION_ITEM()"
        "REPRESENTATION_ITEM('cut'))"
    )
    view, _ = view_of(b, cam)
    assert view.name == "cut" and view.section == (((1.0, 0.0, 0.0, 0.0),),)


@pytest.mark.parametrize("broken", ["sphere", "empty", "dangling", "cycle", "many"])
def test_a_section_that_cannot_be_read_cuts_nothing(broken: str) -> None:
    b = Brep()
    if broken == "sphere":
        clipping = f"#{b.add(f"SPHERICAL_SURFACE('',#{b.axis((0, 0, 0))},1.)")}"
    elif broken == "empty":
        clipping = f"#{b.add("CAMERA_MODEL_D3_MULTI_CLIPPING_UNION('',())")}"
    elif broken == "dangling":
        clipping = "#9999"
    elif broken == "cycle":
        n = b._next
        clipping = f"#{b.add(f"CAMERA_MODEL_D3_MULTI_CLIPPING_UNION('',(#{n}))")}"
    else:
        clipping = ",".join(f"#{b.plane((0, 0, i), (0, 0, 1))}" for i in range(40))
    view, scene = view_of(b, camera(b, clipping))
    assert view.region() == () and view.name == "cut"
    assert sum(scene.stats.unsupported.values()) == 1


@pytest.mark.parametrize(
    ("volume", "inside", "outside"),
    [
        # Distances along the frame's z, which points down from z = 20.
        ("19.5,.T.,0.,.F.,.F.", [(0, 0, 0), (9, 9, -9)], [(0, 0, 0.9)]),
        ("0.,.F.,20.5,.T.,.F.", [(0, 0, 0), (9, 9, 9)], [(0, 0, -0.9)]),
        ("19.5,.T.,20.5,.T.,.F.", [(0, 0, 0)], [(0, 0, 0.9), (0, 0, -0.9)]),
        ("20.5,.T.,19.5,.T.,.F.", [(0, 0, 0)], [(0, 0, 0.9), (0, 0, -0.9)]),
        ("0.,.F.,0.,.F.,.T.", [(2.9, 1.9, 9)], [(3.1, 0, 0), (0, -2.1, 0)]),
    ],
)
def test_view_volume_clipping(
    volume: str,
    inside: list[tuple[float, ...]],
    outside: list[tuple[float, ...]],
) -> None:
    b = Brep()
    view, _ = view_of(b, camera(b, volume=volume))
    assert not view.section
    assert all(keeps(view.region(), p) for p in inside)
    assert not any(keeps(view.region(), p) for p in outside)
    assert view.region(flip=True) == view.region()  # only a section flips


def test_the_sides_of_a_perspective_volume_are_a_pyramid() -> None:
    b = Brep()
    view, _ = view_of(b, camera(b, volume="0.,.F.,0.,.F.,.T.", projection="CENTRAL"))
    region = view.region()
    assert keeps(region, (2.9, 0, 0)) and not keeps(region, (3.1, 0, 0))
    assert keeps(region, (1.4, 0, 10)) and not keeps(region, (1.6, 0, 10))
    assert keeps(region, (0, 2.9, -10)) and not keeps(region, (0, 3.1, -10))


def test_a_placed_section_moves_with_its_view() -> None:
    # The draughting model is related to the shape at (5, 0, 0).
    b = Brep()
    cam = camera(b, f"#{b.plane((0, 0, 0), (1, 0, 0), (0, 1, 0))}")
    start, end = b.axis((0, 0, 0)), b.axis((5, 0, 0))
    shape = b.rep([add_box(b, (4, 0, 0), (6, 1, 1)), end])
    dm = b.rep([cam, start], keyword="DRAUGHTING_MODEL")
    op = b.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{start},#{end})")
    b.add(
        f"(REPRESENTATION_RELATIONSHIP('','',#{dm},#{shape})"
        f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{op})"
        "SHAPE_REPRESENTATION_RELATIONSHIP())"
    )
    (view,) = scene_of(b).views
    assert view.target[0] == pytest.approx(5)
    assert view.section[0][0] == pytest.approx((1, 0, 0, -5))


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def renderer() -> Iterator[OffscreenRenderer]:
    try:
        r = OffscreenRenderer()
    except GLUnavailableError as exc:
        pytest.skip(str(exc))
    yield r
    r.release()


def colours(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
    return np.asarray((image != 255).any(axis=2))


def box_view(
    section: Region, *, rgb: tuple[float, float, float] = (0.9, 0.1, 0.1)
) -> tuple[Scene, SavedView]:
    """A red 4 x 2 x 2 box and a view down z at a 6 x 4 window."""
    b = Brep()
    solid = add_box(b, (-2, -1, -1), (2, 1, 1))
    b.rep([solid])
    b.paint(solid, rgb)
    view = SavedView(
        "cut",
        1,
        np.zeros(3),
        np.array([0.0, 0, -1]),
        np.array([0.0, 1, 0]),
        3.0,
        2.0,
        True,
        frozenset(),
        section,
    )
    return scene_of(b), view


@pytest.mark.gl
def test_drawing_discards_what_is_cut_away(renderer: OffscreenRenderer) -> None:
    scene, view = box_view(((X,),))
    plain = {"width": 120, "height": 80, "edges": False}
    image = colours(renderer.render(scene, saved_view=view, **plain))  # type: ignore[arg-type]
    cols = np.flatnonzero(image.any(axis=0))
    assert (cols[0], cols[-1]) == pytest.approx((60, 99), abs=1)  # x in 0..2
    flipped = renderer.render(scene, saved_view=view, flip_section=True, **plain)  # type: ignore[arg-type]
    cols = np.flatnonzero(colours(flipped).any(axis=0))
    assert (cols[0], cols[-1]) == pytest.approx((20, 59), abs=1)
    whole = renderer.render(scene, saved_view=view, section=False, **plain)  # type: ignore[arg-type]
    assert colours(whole).sum() == pytest.approx(2 * image.sum(), rel=0.05)
    # Edges too: none is drawn on the removed side.
    edges = renderer.render(scene, saved_view=view, width=120, height=80)
    assert not colours(edges)[:, :58].any()


def hatched(image: NDArray[np.uint8], y: int, x0: int, x1: int) -> bool:
    """Whether a row of pixels crosses the cut face's hatching."""
    return bool(np.ptp(image[y, x0:x1, 0].astype(int)) > 60)


@pytest.mark.gl
def test_a_cut_solid_is_closed_by_a_hatched_face(renderer: OffscreenRenderer) -> None:
    down: Plane = (0.0, 0.0, -1.0, 0.0)  # keeps z <= 0, seen from above
    scene, view = box_view(((down,),))
    image = renderer.render(scene, saved_view=view, width=120, height=80, edges=False)
    assert hatched(image, 40, 30, 90)
    # The other side hides its cut face behind the box.
    other = renderer.render(
        scene, saved_view=view, width=120, height=80, edges=False, flip_section=True
    )
    assert colours(other)[40, 60] and not hatched(other, 40, 30, 90)
    # A surface that is not a solid is cut, not closed.
    for body in scene.bodies:
        body.closed = False
    still = renderer.render(scene, saved_view=view, width=120, height=80, edges=False)
    assert not hatched(still, 40, 30, 90)


@pytest.mark.gl
def test_a_face_in_the_plane_gives_way_to_the_cut(renderer: OffscreenRenderer) -> None:
    top: Plane = (0.0, 0.0, -1.0, 1.0)  # z <= 1: the top face lies in the plane
    scene, view = box_view(((top,),))
    image = renderer.render(scene, saved_view=view, width=120, height=80, edges=False)
    assert colours(image)[25:55, 25:95].all()
    above: Plane = (0.0, 0.0, 1.0, -1.0)  # z >= 1: nothing is left
    scene, view = box_view(((above,),))
    gone = renderer.render(scene, saved_view=view, width=120, height=80)
    assert not colours(gone).any()


@pytest.mark.gl
def test_a_union_is_closed_only_on_its_boundary(renderer: OffscreenRenderer) -> None:
    # Kept: z <= 0, or x <= 0. Seen from above, the left half is whole (its
    # top face, not hatched), the right half is cut at z = 0.
    down: Plane = (0.0, 0.0, -1.0, 0.0)
    left: Plane = (-1.0, 0.0, 0.0, 0.0)
    scene, view = box_view(((down, left),))
    image = renderer.render(scene, saved_view=view, width=120, height=80, edges=False)
    assert colours(image)[30:50, 25:95].all()
    assert not hatched(image, 40, 25, 56) and hatched(image, 40, 64, 95)
    # An intersection, from the side: a quarter of the box is left.
    scene, view = box_view(((down,), (left,)))
    image = renderer.render(scene, saved_view=view, width=120, height=80, edges=False)
    assert hatched(image, 40, 25, 56) and not colours(image)[:, 64:].any()


@pytest.mark.gl
def test_annotations_are_not_cut_but_highlighted_faces_are(
    renderer: OffscreenRenderer,
) -> None:
    from step21_render import Annotation

    scene, view = box_view(((X,),))
    strip = np.array([[[-2.9, 1.5, 0], [-1.0, 1.5, 0], [-1.0, 1.9, 0]]])
    flap = np.array([[[-1.9, -1.9, 0], [-0.5, -1.9, 0], [-0.5, -1.2, 0]]])
    note = Annotation(
        "n",
        7,
        (0.0, 0.0, 1.0),
        np.empty((0, 2, 3)),
        strip,
        applies_to=Highlight(frozenset(scene.bodies[0].face_ranges), triangles=flap),
    )
    scene.annotations.append(note)
    view = dataclasses.replace(view, annotations=frozenset({7}))
    for highlight in (None, note):
        camera = OrbitCamera()
        view.apply(camera, 1.5, scene.bounds())
        image = colours(
            renderer.render(
                scene,
                saved_view=view,
                camera=camera,
                width=120,
                height=80,
                highlight=highlight,
            )
        )
        assert image[:15, :45].any()  # the note, on the removed side
        assert not image[20:, :57].any()  # the faces and the flap


@pytest.mark.gl
def test_the_corpus_section_view(renderer: OffscreenRenderer) -> None:
    # FTC-11's MBD_B is the corpus's only section. Its plane's normal points
    # to the viewer, so the standard keeps the near half, and the cut face is
    # at the back; NIST's drawing (PDF, page 2) shows the far half.
    scene = load_scene(DATA_DIR / "nist_ftc_11_asme1_ap242-e2.stp")
    assert [v.name for v in scene.views if v.section] == ["MBD_B"]
    assert not any(v.limits for v in scene.views)
    view = scene.view("MBD_B")
    assert view.section == (((1.0, 0.0, 0.0, 0.0),),)
    assert float(view.forward[0]) == pytest.approx(-1)
    size = {"width": 1000, "height": 500, "edges": False, "pmi": False}
    near = renderer.render(scene, saved_view=view, **size)  # type: ignore[arg-type]
    far = renderer.render(scene, saved_view=view, flip_section=True, **size)  # type: ignore[arg-type]
    rows = np.flatnonzero(colours(far).any(axis=1))
    y = int(rows[-1] - 8)  # just above the bottom of the ring
    cols = np.flatnonzero(colours(far)[y])
    x0, x1 = int(cols[0]), int(cols[-1])
    quarter = (x1 - x0) // 5
    assert hatched(far, y, x0 + 5, x0 + quarter)
    assert hatched(far, y, x1 - quarter, x1 - 5)
    middle = (x0 + x1) // 2
    assert not hatched(far, y, middle - 40, middle + 40)  # the bore's far wall
    assert not hatched(near, y, x0 + quarter, x1 - quarter)


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------
def test_the_panel_offers_the_section_switches() -> None:
    scene, view = box_view(((X,),))
    limited = dataclasses.replace(view, name="volume", section=(), limits=((X,),))
    plain = dataclasses.replace(view, name="plain", section=())
    scene.views = [view, limited, plain]
    panel = InfoPanel(scene)
    area_ = Rect(0, 0, InfoPanel.width(2), 900)
    labels = [p.label() for p in panel.pages]
    assert "Saved views (3)" in labels and "Section views (2)" in labels

    def widgets(saved: int | None) -> dict[str, Rect]:
        ui = Ui(UiInput(), 2)
        panel.build(ui, area_, ViewState(saved=saved))
        return ui.widgets

    both = {"Section", "Flip section"}
    for page in (SavedViewsPage, SectionViewsPage):
        panel.show(page)
        assert both & widgets(None).keys() == set() == both & widgets(2).keys()
        assert both & widgets(1).keys() == {"Section"}
        for name, action in (
            ("Section", ("section", False)),
            ("Flip section", ("flip", True)),
        ):
            r = widgets(0)[name]
            ui = Ui(UiInput(mouse=(r.x + 5, r.y + 5), clicked=True), 2)
            assert panel.build(ui, area_, ViewState(saved=0)) == [action]
    # The section page lists only the views that cut; a click shows one.
    assert {k for k in widgets(None) if k.startswith("clip:")} == {"clip:1", "clip:2"}
    r = widgets(None)["clip:2"]
    ui = Ui(UiInput(mouse=(r.x + 5, r.y + 5), clicked=True), 2)
    assert panel.build(ui, area_, ViewState()) == [("saved", 1)]
    scene.views = [plain]
    assert panel.pages[panel.page].label() == "Section views (0)"
    assert "clip:1" not in widgets(None)
