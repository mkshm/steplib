"""Graphical PMI and saved views: reading, placing, filtering and drawing."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest
import step21
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from step21_render import (
    Annotation,
    GLUnavailableError,
    OrbitCamera,
    SavedView,
    Scene,
    Tolerance,
    build_scene,
)
from step21_render.pmi import is_annotation
from step21_render.render import OffscreenRenderer

from render_support import Brep, add_box, real

TOL = Tolerance(sag=1e-3)


def build(b: Brep, **kwargs: object) -> Scene:
    return build_scene(step21.loads(b.text()), tolerance=TOL, **kwargs)  # type: ignore[arg-type]


def curve_style(b: Brep, rgb: tuple[float, float, float] = (0.0, 0.5, 1.0)) -> int:
    """A PRESENTATION_STYLE_ASSIGNMENT drawing curves in `rgb`."""
    colour = b.add("COLOUR_RGB(''," + ",".join(real(c) for c in rgb) + ")")
    font = b.add("DRAUGHTING_PRE_DEFINED_CURVE_FONT('continuous')")
    cs = b.add(f"CURVE_STYLE('',#{font},POSITIVE_LENGTH_MEASURE(0.1),#{colour})")
    return b.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{cs}))")


def tessellated_note(b: Brep, at: tuple[float, float, float]) -> int:
    """An AP242 note: 3 line segments and 2 triangles, repositioned to `at`."""
    coords = b.add(
        "COORDINATES_LIST('',4,((0.,0.,0.),(1.,0.,0.),(1.,1.,0.),(0.,1.,0.)))"
    )
    curves = b.add(f"TESSELLATED_CURVE_SET('',#{coords},((1,2,3),(3,4),(4)))")
    fill = b.add(
        f"COMPLEX_TRIANGULATED_SURFACE_SET('',#{coords},4,((0.,0.,1.)),(),"
        "((1,2,3,4)),())"
    )
    item = b.add(
        f"(GEOMETRIC_REPRESENTATION_ITEM()REPOSITIONED_TESSELLATED_ITEM(#{b.axis(at)})"
        f"REPRESENTATION_ITEM('note')TESSELLATED_GEOMETRIC_SET((#{curves},#{fill}))"
        "TESSELLATED_ITEM())"
    )
    return b.add(
        f"TESSELLATED_ANNOTATION_OCCURRENCE('Note.1',(#{curve_style(b)}),#{item})"
    )


def camera(
    b: Brep,
    name: str = "MBD_A",
    *,
    origin: tuple[float, float, float] = (5, 5, 100),
    z: tuple[float, float, float] = (0, 0, -1),
    distance: float = 95.0,
    projection: str = "PARALLEL",
    window_origin: tuple[float, float, float] = (-6, -4, 95),
    projection_point: tuple[float, float, float] = (0, 0, 0),
) -> int:
    """A CAMERA_MODEL_D3 with a 12 x 8 view window."""
    vrs = b.axis(origin, z, (1, 0, 0))
    window = b.add(f"PLANAR_BOX('w',12.,8.,#{b.axis(window_origin)})")
    volume = b.add(
        f"VIEW_VOLUME(.{projection}.,#{b.point(projection_point)},{real(distance)},"
        f"0.,.F.,0.,.F.,.F.,#{window})"
    )
    return b.add(f"CAMERA_MODEL_D3('{name}',#{vrs},#{volume})")


def part_with_pmi(b: Brep) -> tuple[int, int, int]:
    """A box with a note under a callout and annotation plane, and a saved view.

    Returns:
        `(shape representation, draughting model, annotation occurrence)`.
    """
    shape = b.rep([add_box(b, (0, 0, 0), (10, 10, 10))])
    occ = tessellated_note(b, (100, 0, 0))
    callout = b.add(f"DRAUGHTING_CALLOUT('',(#{occ}))")
    plane = b.add(
        f"ANNOTATION_PLANE('',(#{curve_style(b)}),#{b.plane((0, 0, 0), (0, 0, 1))},"
        f"(#{callout}))"
    )
    dm = b.rep([camera(b), plane], keyword="DRAUGHTING_MODEL")
    b.add(f"MECHANICAL_DESIGN_AND_DRAUGHTING_RELATIONSHIP('','',#{dm},#{shape})")
    return shape, dm, occ


# --------------------------------------------------------------------------
# Reading annotations
# --------------------------------------------------------------------------
def test_tessellated_annotation_is_read_and_repositioned() -> None:
    b = Brep()
    _, _, occ = part_with_pmi(b)
    scene = build(b)
    (note,) = scene.annotations
    assert isinstance(note, Annotation)
    assert note.name == "Note.1" and note.step_id == occ and not note.hidden
    assert note.color == (0.0, 0.5, 1.0)
    # Strips (1,2,3) and (3,4) give 3 segments; the 1-point strip (4) none.
    assert note.lines.shape == (3, 2, 3)
    assert np.allclose(note.lines[0], [[100, 0, 0], [101, 0, 0]])
    assert note.triangles.shape == (2, 3, 3)
    assert np.allclose(note.triangles.reshape(-1, 3).min(axis=0), (100, 0, 0))
    assert scene.stats.annotations == 1 and scene.stats.hidden_annotations == 0
    assert not scene.stats.unsupported
    # The annotation counts towards the bounds; the plane is not drawn.
    lo, hi = scene.bounds()
    assert np.allclose(lo, 0) and np.allclose(hi, (101, 10, 10))


def test_pmi_can_be_left_out() -> None:
    b = Brep()
    part_with_pmi(b)
    scene = build(b, pmi=False)
    assert scene.annotations == [] and scene.views == []
    assert scene.stats.annotations == 0
    assert np.allclose(scene.bounds()[1], 10)


def ap203_annotation(b: Brep, elements: list[int], name: str = "fcf") -> int:
    """An ANNOTATION_OCCURRENCE of a GEOMETRIC_CURVE_SET, in a draughting model."""
    gset = b.add(
        "GEOMETRIC_CURVE_SET('',(" + ",".join(f"#{e}" for e in elements) + "))"
    )
    occ = b.add(
        f"ANNOTATION_OCCURRENCE('{name}',(#{curve_style(b, (0, 0, 0))}),#{gset})"
    )
    b.rep([occ], keyword="DRAUGHTING_MODEL")
    return occ


def polyline(b: Brep, pts: list[tuple[float, float, float]]) -> int:
    return b.add("POLYLINE('',(" + ",".join(f"#{b.point(p)}" for p in pts) + "))")


def only_lines(scene: Scene) -> NDArray[np.float64]:
    (a,) = scene.annotations
    return a.lines


def test_polyline_circle_and_ignored_points() -> None:
    b = Brep()
    b.rep([add_box(b)])
    ap203_annotation(
        b,
        [
            polyline(b, [(0, 0, 0), (1, 0, 0), (1, 1, 0)]),
            b.circle((0, 0, 5), 2.0),
            b.point((9, 9, 9)),  # a text anchor: nothing to draw
            b.axis((0, 0, 0)),
        ],
    )
    scene = build(b)
    lines = only_lines(scene)
    pts = lines.reshape(-1, 3)
    on_circle = pts[np.isclose(pts[:, 2], 5)]
    assert len(on_circle) > 20
    assert np.allclose(np.linalg.norm(on_circle[:, :2], axis=1), 2.0)
    assert np.allclose(lines[:2], [[[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]]])
    assert not scene.stats.unsupported
    assert scene.annotations[0].color == (0.0, 0.0, 0.0)


def test_trimmed_curves_follow_their_trims_and_sense() -> None:
    b = Brep(degrees=True)
    b.rep([add_box(b)])
    circle = b.circle((0, 0, 0), 1.0)
    quarter = b.add(
        f"TRIMMED_CURVE('',#{circle},(PARAMETER_VALUE(0.)),(PARAMETER_VALUE(90.)),"
        ".T.,.PARAMETER.)"
    )
    ap203_annotation(b, [quarter])
    pts = only_lines(build(b)).reshape(-1, 3)
    # Degrees are converted: the arc runs from (1,0) to (0,1), in the first quadrant.
    assert np.allclose(pts[0], (1, 0, 0)) and np.allclose(pts[-1], (0, 1, 0))
    assert (pts[:, :2] >= -1e-9).all()


def test_trimmed_curve_against_its_sense_goes_the_long_way() -> None:
    b = Brep()
    b.rep([add_box(b)])
    circle = b.circle((0, 0, 0), 1.0)
    arc = b.add(
        f"TRIMMED_CURVE('',#{circle},(PARAMETER_VALUE(0.)),"
        f"(PARAMETER_VALUE({real(math.pi / 2)})),.F.,.PARAMETER.)"
    )
    ap203_annotation(b, [arc])
    pts = only_lines(build(b)).reshape(-1, 3)
    # Clockwise from (1,0) to (0,1): three quarters, through (0,-1) and (-1,0).
    assert np.allclose(pts[0], (1, 0, 0)) and np.allclose(pts[-1], (0, 1, 0))
    assert pts[:, 1].min() == pytest.approx(-1, abs=1e-3)
    assert pts[:, 0].min() == pytest.approx(-1, abs=1e-3)


def test_point_trims_composite_curves_and_fill_areas() -> None:
    b = Brep()
    b.rep([add_box(b)])
    line = polyline(b, [(0, 0, 0), (4, 0, 0)])
    trimmed = b.add(
        f"TRIMMED_CURVE('',#{line},(#{b.point((1, 0, 0))}),(#{b.point((3, 0, 0))}),"
        ".T.,.CARTESIAN.)"
    )
    seg = b.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{line})")
    composite = b.add(f"COMPOSITE_CURVE('',(#{seg},#{seg}),.F.)")
    fill = b.add(f"ANNOTATION_FILL_AREA('',(#{polyline(b, [(0, 5, 0), (1, 5, 0)])}))")
    ap203_annotation(b, [trimmed, composite, fill])
    lines = only_lines(build(b))
    assert np.allclose(lines[0], [[1, 0, 0], [3, 0, 0]])
    assert len(lines) == 1 + 2 + 1
    assert np.allclose(lines[-1], [[0, 5, 0], [1, 5, 0]])


def test_unsupported_and_malformed_annotation_geometry_is_counted() -> None:
    b = Brep()
    b.rep([add_box(b)])
    font = b.add("DRAUGHTING_PRE_DEFINED_TEXT_FONT('ISO-3098')")
    text = b.add(
        f"TEXT_LITERAL('','A',#{b.axis((0, 0, 0))},'baseline left',.RIGHT.,#{font})"
    )
    ap203_annotation(b, [text, b.line((0, 0, 0), (1, 0, 0))], name="text")
    circle = b.circle((0, 0, 0), 1.0)
    bad_trim = b.add(f"TRIMMED_CURVE('',#{circle},(),(),.T.,.UNSPECIFIED.)")
    ap203_annotation(b, [bad_trim], name="broken")
    occ = b.add("ANNOTATION_OCCURRENCE('',(),#999)")  # dangling item
    b.rep([occ], keyword="DRAUGHTING_MODEL")
    exotic = b.add("OFFSET_CURVE_3D('',$,1.,.F.,$)")
    ap203_annotation(b, [exotic], name="offset")
    scene = build(b)
    unsupported = scene.stats.unsupported
    assert unsupported["TEXT_LITERAL"] == 1 and unsupported["LINE"] == 1
    assert (
        unsupported["ANNOTATION_OCCURRENCE"] == 2
    )  # the broken trim, the dangling item
    assert unsupported["OFFSET_CURVE_3D"] == 1
    assert [a.name for a in scene.annotations] == ["text", "offset"]
    assert all(len(a.lines) == 0 for a in scene.annotations)


def test_placeholders_and_planes_are_not_annotations() -> None:
    b = Brep()
    gset = b.add(f"GEOMETRIC_SET('',(#{b.axis((0, 0, 0))}))")
    placeholder = b.add(
        f"ANNOTATION_PLACEHOLDER_OCCURRENCE('',(),#{gset},.ANNOTATION_TEXT.,1.)"
    )
    plane = b.add(f"ANNOTATION_PLANE('',(),#{b.plane((0, 0, 0), (0, 0, 1))},$)")
    curve = b.add(f"ANNOTATION_CURVE_OCCURRENCE('',(),#{b.circle((0, 0, 0), 1.0)})")
    model = step21.loads(b.text())
    assert not is_annotation(model[placeholder]) and not is_annotation(model[plane])
    assert is_annotation(model[curve])
    scene = build(b)
    (only,) = scene.annotations
    assert only.step_id == curve and only.color == (0.10, 0.10, 0.12)


# --------------------------------------------------------------------------
# Placement and visibility
# --------------------------------------------------------------------------
def test_annotations_follow_assembly_placements() -> None:
    b = Brep()
    part, _, _ = part_with_pmi(b)
    origin = b.axis((0, 0, 0))
    asm = b.add(f"SHAPE_REPRESENTATION('asm',(#{origin}),#{b.context()})")
    for at in ((0, 0, 50), (0, 0, 80)):
        idt = b.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{origin},#{b.axis(at)})")
        b.add(
            f"(REPRESENTATION_RELATIONSHIP('','',#{part},#{asm})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt})"
            "SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
    scene = build(b)
    assert len(scene.bodies) == 2
    (note,) = scene.annotations
    # One copy per placement of the part the draughting model belongs to.
    assert note.lines.shape == (6, 2, 3)
    assert sorted({round(z, 6) for z in note.lines[:, :, 2].ravel()}) == [50.0, 80.0]
    (view,) = scene.views
    assert view.target[2] == pytest.approx(55.0)  # the first placement


def test_annotation_outside_any_model_is_in_model_space() -> None:
    b = Brep()
    b.rep([add_box(b)])
    occ = tessellated_note(b, (0, 0, 7))
    (note,) = build(b).annotations
    assert note.step_id == occ and np.allclose(note.lines[:, :, 2], 7)


def test_invisible_annotations_are_kept_for_the_views_that_list_them() -> None:
    b = Brep()
    _, _, occ = part_with_pmi(b)
    layer = b.add(f"PRESENTATION_LAYER_ASSIGNMENT('-1','Layer -1',(#{occ}))")
    b.add(f"INVISIBILITY((#{layer}))")
    scene = build(b)
    (note,) = scene.annotations
    assert note.hidden and scene.stats.hidden_annotations == 1
    (view,) = scene.views
    assert view.shows(note)
    shown = build(b, show_hidden=True)
    assert not shown.annotations[0].hidden and shown.stats.hidden_annotations == 0


# --------------------------------------------------------------------------
# Saved views
# --------------------------------------------------------------------------
def test_saved_view_with_window_in_view_coordinates() -> None:
    b = Brep()
    _, _, occ = part_with_pmi(b)
    scene = build(b)
    view = scene.view("mbd_a")
    assert isinstance(view, SavedView) and view.name == "MBD_A"
    assert np.allclose(view.forward, (0, 0, -1))
    assert np.allclose(view.up, (0, -1, 0))  # z x x of the view reference system
    assert np.allclose(view.target, (5, 5, 5))
    assert (view.half_width, view.half_height) == (6.0, 4.0)
    assert view.orthographic and view.annotations == frozenset({occ})
    with pytest.raises(KeyError):
        scene.view("MBD_Z")


def test_saved_view_window_not_in_view_coordinates() -> None:
    b = Brep()
    b.rep([add_box(b)])
    cam = camera(b, window_origin=(-6, -4, 0), projection="CENTRAL")
    b.rep([cam], keyword="DRAUGHTING_MODEL")
    (view,) = build(b).views
    # The window's centre is not on the view plane: the plane's centre is used.
    assert np.allclose(view.target, (5, 5, 5)) and not view.orthographic
    assert view.annotations == frozenset()


def test_saved_view_with_the_eye_on_plus_z() -> None:
    """AP203 files: zero view-plane distance, looking along -z at the origin."""
    b = Brep()
    b.rep([add_box(b)])
    cam = camera(b, origin=(1, 2, 3), z=(0, 1, 0), distance=0.0)
    b.rep([cam], keyword="DRAUGHTING_MODEL")
    (view,) = build(b).views
    assert np.allclose(view.forward, (0, -1, 0)) and np.allclose(view.target, (1, 2, 3))


def test_a_camera_in_two_models_is_one_view_and_bad_cameras_are_counted() -> None:
    b = Brep()
    b.rep([add_box(b)])
    cam = camera(b)
    b.rep([cam], keyword="DRAUGHTING_MODEL")
    b.rep([cam], keyword="DRAUGHTING_MODEL")
    bad_volume = b.add(f"VIEW_VOLUME(.PARALLEL.,#{b.point((0, 0, 0))},1.,0.,.F.)")
    broken = b.add(f"CAMERA_MODEL_D3('broken',#{b.axis((0, 0, 0))},#{bad_volume})")
    odd = b.add(f"CAMERA_MODEL_D3('odd',#{b.add('CARTESIAN_POINT($,(0.,0.,0.))')},$)")
    b.rep([broken, odd], keyword="DRAUGHTING_MODEL")
    scene = build(b)
    assert [v.name for v in scene.views] == ["MBD_A"]
    assert scene.stats.unsupported["CAMERA_MODEL_D3"] == 1
    assert scene.stats.unsupported["CARTESIAN_POINT"] == 1


def test_applying_a_view_sets_the_camera() -> None:
    b = Brep()
    part_with_pmi(b)
    scene = build(b)
    view = scene.views[0]
    cam = OrbitCamera()
    view.apply(cam, 2.0, scene.bounds())
    assert np.allclose(-cam.direction(), view.forward)
    assert np.allclose(cam.up() @ view.forward, 0) and cam.up() @ view.up > 0.999
    assert np.allclose(cam.target, view.target) and cam.orthographic
    half = cam.distance * math.tan(math.radians(cam.fov) / 2)
    assert half == pytest.approx(4.0)  # the height fits at aspect 2 (12 / 2 < 8)
    view.apply(cam, 1.0, scene.bounds())
    half = cam.distance * math.tan(math.radians(cam.fov) / 2)
    assert half == pytest.approx(6.0)  # now the width decides
    assert cam.radius > np.linalg.norm(scene.bounds()[1] - scene.bounds()[0]) / 2


# --------------------------------------------------------------------------
# Camera poses
# --------------------------------------------------------------------------
unit = (
    st.lists(st.floats(-1, 1), min_size=3, max_size=3)
    .map(lambda v: np.array(v, dtype=np.float64))
    .filter(lambda v: bool(np.linalg.norm(v) > 0.1))
)


@settings(max_examples=200, deadline=None)
@given(forward=unit, up=unit)
def test_set_pose_looks_along_forward_with_up_up(
    forward: NDArray[np.float64], up: NDArray[np.float64]
) -> None:
    f = forward / np.linalg.norm(forward)
    u = up - (up @ f) * f
    if np.linalg.norm(u) < 1e-3:
        return
    u = u / np.linalg.norm(u)
    cam = OrbitCamera()
    cam.set_pose(forward, up, np.array([1.0, 2.0, 3.0]), 5.0, orthographic=False)
    view = cam.view()
    assert np.allclose(view[2, :3], -f, atol=1e-6)  # the camera looks down its -z
    assert np.allclose(view[1, :3], u, atol=1e-6)  # its y is the requested up
    assert np.allclose(cam.target, (1, 2, 3)) and not cam.orthographic


def test_set_pose_rejects_degenerate_directions_and_named_views_reset_roll() -> None:
    cam = OrbitCamera()
    with pytest.raises(ValueError, match="zero"):
        cam.set_pose(np.zeros(3), np.ones(3), np.zeros(3), 1.0, orthographic=True)
    with pytest.raises(ValueError, match="parallel"):
        cam.set_pose(
            np.array([0, 0, 1.0]), np.array([0, 0, 2.0]), np.zeros(3), 1.0,
            orthographic=True,
        )  # fmt: skip
    cam.set_pose(
        np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.zeros(3), 1.0,
        orthographic=True,
    )  # fmt: skip
    assert cam.roll != 0.0
    cam.set_view("front")
    assert cam.roll == 0.0 and np.allclose(cam.up(), (0, 0, 1))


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


def note_scene(rgb: tuple[float, float, float]) -> tuple[Scene, int]:
    """A white box with a big note of colour `rgb` in front of it, and a view."""
    b = Brep()
    solid = add_box(b, (0, 0, 0), (10, 10, 1))
    shape = b.rep([solid])
    b.paint(solid, (1, 1, 1))
    coords = b.add(
        "COORDINATES_LIST('',4,((1.,1.,2.),(9.,1.,2.),(9.,9.,2.),(1.,9.,2.)))"
    )
    fill = b.add(
        f"COMPLEX_TRIANGULATED_SURFACE_SET('',#{coords},4,((0.,0.,1.)),(),"
        "((1,2,4,3)),())"
    )
    item = b.add(f"TESSELLATED_GEOMETRIC_SET('',(#{fill}))")
    occ = b.add(
        f"TESSELLATED_ANNOTATION_OCCURRENCE('',(#{curve_style(b, rgb)}),#{item})"
    )
    looking = camera(b, "with", origin=(5, 5, 100), distance=95.0)
    empty = camera(b, "without", origin=(5, 5, 100), distance=95.0)
    dm = b.rep([looking, occ], keyword="DRAUGHTING_MODEL")
    b.rep([empty], keyword="DRAUGHTING_MODEL")
    b.add(f"MECHANICAL_DESIGN_AND_DRAUGHTING_RELATIONSHIP('','',#{dm},#{shape})")
    return build(b), occ


def red(img: NDArray[np.uint8]) -> bool:
    """Whether the image centre is (anti-aliasing aside) pure red."""
    r, g, bl = (int(c) for c in img[45, 60])
    return r > 200 and g < 60 and bl < 60


@pytest.mark.gl
def test_annotations_are_drawn_and_filtered_by_view(
    renderer: OffscreenRenderer,
) -> None:
    scene, _ = note_scene((1.0, 0.0, 0.0))
    with_view = renderer.render(
        scene, width=120, height=90, edges=False, saved_view=scene.view("with")
    )
    assert red(with_view)
    # The same camera, but a view that lists no annotations.
    without = renderer.render(
        scene, width=120, height=90, edges=False, saved_view=scene.view("without")
    )
    assert not red(without)
    default = renderer.render(scene, width=120, height=90, view="top")
    no_pmi = renderer.render(scene, width=120, height=90, view="top", pmi=False)
    assert red(default) and not red(no_pmi)


@pytest.mark.gl
def test_annotations_keep_contrast_with_the_background(
    renderer: OffscreenRenderer,
) -> None:
    scene, _ = note_scene((1.0, 1.0, 1.0))  # white PMI, as CAD systems write it
    view = scene.view("with")
    on_white = renderer.render(scene, width=120, height=90, saved_view=view)
    assert tuple(on_white[45, 60]) == (0, 0, 0)
    on_black = renderer.render(
        scene, width=120, height=90, saved_view=view, background=(0.0, 0.0, 0.0)
    )
    assert tuple(on_black[45, 60]) == (255, 255, 255)


def test_draw_ranges_merge() -> None:
    from step21_render.render import _ranges

    assert _ranges([(0, 4), (4, 2), (6, 0), (10, 3), (13, 1)]) == [(0, 6), (10, 4)]
    assert _ranges([]) == []


def test_complex_instances_cycles_and_malformed_structures() -> None:
    b = Brep()
    b.rep([add_box(b)])
    psa = curve_style(b, (1.0, 0.0, 0.0))
    circle = b.circle((0, 0, 0), 1.0)
    # A complex annotation occurrence and a complex camera.
    occ = b.add(
        f"(ANNOTATION_CURVE_OCCURRENCE()ANNOTATION_OCCURRENCE()"
        f"GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('arc')"
        f"STYLED_ITEM((#{psa}),#{circle}))"
    )
    vrs = b.axis((0, 0, 10), (0, 0, -1))
    window = b.add(f"PLANAR_BOX('',4.,4.,#{b.axis((-2, -2, 10))})")
    volume = b.add(
        f"VIEW_VOLUME(.PARALLEL.,#{b.point((0, 0, 0))},10.,0.,.F.,0.,.F.,.F.,#{window})"
    )
    cam = b.add(
        f"(CAMERA_MODEL()CAMERA_MODEL_D3(#{vrs},#{volume})"
        "GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('complex'))"
    )
    # A callout that contains itself, and an empty one.
    loop = b.add(f"DRAUGHTING_CALLOUT('',(#{occ},#0))")
    b.records[-1] = b.records[-1].replace("#0", f"#{loop}")
    empty = b.add("(DRAUGHTING_CALLOUT()GEOMETRIC_REPRESENTATION_ITEM())")
    b.rep([cam, loop, empty], keyword="DRAUGHTING_MODEL")
    # A set that contains itself, a too-short styled item, a trim that is not
    # a set, a short camera, and a wrapped curve the renderer cannot sample.
    nest = b.add("GEOMETRIC_SET('',(#0))")
    b.records[-1] = b.records[-1].replace("#0", f"#{nest}")
    b.add(f"ANNOTATION_OCCURRENCE('nest',(),#{nest})")
    b.add("ANNOTATION_OCCURRENCE('short',())")
    bad = b.add(f"TRIMMED_CURVE('',#{circle},$,$,.T.,.UNSPECIFIED.)")
    b.add(f"ANNOTATION_OCCURRENCE('trim',(),#{bad})")
    short_cam = b.add("CAMERA_MODEL_D3('short')")
    b.rep([short_cam], keyword="DRAUGHTING_MODEL")
    offset = b.add("OFFSET_CURVE_3D('',$,1.,.F.,$)")
    wrapped = b.add(f"SURFACE_CURVE('',#{offset},(),.CURVE_3D.)")
    b.add(f"ANNOTATION_OCCURRENCE('wrapped',(),#{wrapped})")
    scene = build(b)
    (arc,) = scene.annotations
    assert arc.name == "arc" and arc.color == (1.0, 0.0, 0.0) and len(arc.lines)
    (view,) = scene.views
    assert view.name == "complex" and view.annotations == frozenset({occ})
    assert np.allclose(view.target, 0) and np.allclose(view.forward, (0, 0, -1))
    unsupported = scene.stats.unsupported
    # nest, short and trim are malformed, so are the empty callout and the
    # short camera; the wrapped curve is unsupported.
    assert unsupported["ANNOTATION_OCCURRENCE"] == 3
    assert unsupported["DRAUGHTING_CALLOUT+GEOMETRIC_REPRESENTATION_ITEM"] == 1
    assert unsupported["CAMERA_MODEL_D3"] == 1
    assert unsupported["OFFSET_CURVE_3D"] == 1
