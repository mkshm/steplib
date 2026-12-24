"""Which geometry each piece of PMI applies to, and drawing it highlighted."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import step21
from numpy.typing import NDArray

from step21_render import (
    Annotation,
    GLUnavailableError,
    Highlight,
    Scene,
    build_scene,
)
from step21_render.render import OffscreenRenderer
from test_pmi import TOL, ap203_annotation, polyline

from render_support import Brep, add_box


class Part:
    """A 10 mm box with annotations linked to its geometry in every way."""

    def __init__(self) -> None:
        b = self.b = Brep()
        self.solid = add_box(b, (0, 0, 0), (10, 10, 10))
        self.shape = b.rep([self.solid])
        self.pds = b.add("PRODUCT_DEFINITION_SHAPE('','',$)")
        model = step21.loads(b.text())
        self.faces = sorted(i.id for i in model.by_type("ADVANCED_FACE"))
        self.edges = sorted(i.id for i in model.by_type("EDGE_CURVE"))

    def note(self, name: str) -> int:
        """A short line above the box, one height step per note."""
        self.notes = getattr(self, "notes", 0) + 1
        z = 12.0 + 2.0 * self.notes
        return ap203_annotation(
            self.b, [polyline(self.b, [(0, 0, z), (5, 0, z)])], name
        )

    def aspect(self, keyword: str = "SHAPE_ASPECT", *items: int) -> int:
        a = self.b.add(f"{keyword}('','',#{self.pds},.T.)")
        for item in items:
            self.uses(a, item)
        return a

    def uses(self, aspect: int, item: int) -> None:
        self.b.add(
            f"GEOMETRIC_ITEM_SPECIFIC_USAGE('','',#{aspect},#{self.shape},#{item})"
        )

    def member(self, whole: int, part: int) -> None:
        self.b.add(f"SHAPE_ASPECT_RELATIONSHIP('',$,#{whole},#{part})")

    def presents(self, definition: int, shown: int) -> None:
        self.b.add(
            f"DRAUGHTING_MODEL_ITEM_ASSOCIATION('','',#{definition},#{self.shape},"
            f"#{shown})"
        )

    def build(self) -> Scene:
        return build_scene(step21.loads(self.b.text()), tolerance=TOL)


def by_name(scene: Scene, name: str) -> Annotation:
    return next(a for a in scene.annotations if a.name == name)


@pytest.fixture(scope="module")
def part() -> tuple[Part, Scene]:
    p = Part()
    b, f, e = p.b, p.faces, p.edges
    # AP203: the association names a shape aspect and the occurrence itself.
    p.presents(p.aspect("SHAPE_ASPECT", f[0]), p.note("plain"))

    # AP242: a callout presenting a position tolerance on a composite aspect,
    # with a datum system A -> datum feature -> face.
    tolerance_note = p.note("position")
    callout = b.add(f"DRAUGHTING_CALLOUT('',(#{tolerance_note}))")
    composite = p.aspect("COMPOSITE_SHAPE_ASPECT")
    p.member(composite, p.aspect("SHAPE_ASPECT", f[1]))
    second = p.aspect()
    b.add(
        f"ITEM_IDENTIFIED_REPRESENTATION_USAGE('',$,#{second},#{p.shape},"
        f"SET_REPRESENTATION_ITEM((#{f[2]},#{e[0]})))"
    )
    p.member(composite, second)
    p.member(second, composite)  # a cycle is harmless
    feature = p.aspect("DATUM_FEATURE", f[5])  # the top face
    datum = b.add(f"DATUM('',$,#{p.pds},.F.,'A')")
    p.member(feature, datum)
    compartment = b.add(f"DATUM_REFERENCE_COMPARTMENT('',$,#{p.pds},.F.,#{datum},$)")
    system = b.add(f"DATUM_SYSTEM('',$,#{p.pds},.F.,(#{compartment}))")
    measure = b.add("LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.1),$)")
    tolerance = b.add(
        f"(GEOMETRIC_TOLERANCE('t','',#{measure},#{composite})"
        f"GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE((#{system}))"
        "POSITION_TOLERANCE())"
    )
    p.presents(tolerance, callout)

    # The datum symbol: the datum's features.
    p.presents(datum, b.add(f"DRAUGHTING_CALLOUT('',(#{p.note('datum A')}))"))

    # A location between an edge and points/curves; a size of the whole solid.
    oriented = b.add(f"ORIENTED_EDGE('',*,*,#{e[1]},.F.)")
    here = p.aspect("SHAPE_ASPECT", oriented, b.point((1, 2, 3)))
    there = p.aspect(
        "SHAPE_ASPECT",
        b.axis((4, 5, 6)),
        polyline(b, [(0, 0, 0), (0, 0, 10), (0, 10, 10)]),
        b.add(f"VECTOR('',#{b.direction((1, 0, 0))},1.)"),  # not geometry we draw
        99999,  # dangling
    )
    p.presents(
        b.add(f"DIMENSIONAL_LOCATION('','',#{here},#{there})"), p.note("location")
    )
    whole = p.aspect("SHAPE_ASPECT", p.solid)
    p.presents(b.add(f"DIMENSIONAL_SIZE(#{whole},'size')"), p.note("size"))

    # Geometry the scene does not draw (a box in no representation).
    before = step21.loads(b.text())
    add_box(b, (3, 3, 12), (7, 7, 13), name="construction")
    after = step21.loads(b.text())
    loose_face = min(
        {i.id for i in after.by_type("ADVANCED_FACE")}
        - {i.id for i in before.by_type("ADVANCED_FACE")}
    )
    loose_edge = min(
        {i.id for i in after.by_type("EDGE_CURVE")}
        - {i.id for i in before.by_type("EDGE_CURVE")}
    )
    p.presents(p.aspect("SHAPE_ASPECT", loose_face, loose_edge), p.note("loose"))

    # Nothing to link: a note on the product, an association with no occurrence.
    p.presents(p.pds, p.note("general"))
    p.presents(p.aspect("SHAPE_ASPECT", f[4]), p.shape)
    return p, p.build()


def test_ap203_aspect_presented_by_the_occurrence(part: tuple[Part, Scene]) -> None:
    p, scene = part
    a = by_name(scene, "plain")
    assert a.applies_to.items == {p.faces[0]}
    assert not a.datums
    assert a.semantics == ("SHAPE_ASPECT",)


def test_tolerance_through_callout_composite_and_datum_system(
    part: tuple[Part, Scene],
) -> None:
    p, scene = part
    a = by_name(scene, "position")
    assert a.applies_to.items == {p.faces[1], p.faces[2], p.edges[0]}
    assert a.datums.items == {p.faces[5]}
    assert a.semantics == (
        "GEOMETRIC_TOLERANCE+GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE"
        "+POSITION_TOLERANCE",
    )
    assert by_name(scene, "datum A").applies_to.items == {p.faces[5]}


def test_locations_sizes_points_and_curves(part: tuple[Part, Scene]) -> None:
    p, scene = part
    loc = by_name(scene, "location").applies_to
    assert loc.items == {p.edges[1]}
    assert sorted(map(tuple, loc.points)) == [(1, 2, 3), (4, 5, 6)]
    assert loc.lines.shape == (2, 2, 3)
    np.testing.assert_allclose(loc.lines[1], [[0, 0, 10], [0, 10, 10]])
    assert scene.stats.unsupported["VECTOR"] == 1
    assert scene.stats.unsupported["GEOMETRIC_ITEM_SPECIFIC_USAGE"] == 1
    assert by_name(scene, "size").applies_to.items == set(p.faces)


def test_geometry_the_scene_does_not_draw_is_tessellated(
    part: tuple[Part, Scene],
) -> None:
    _, scene = part
    h = by_name(scene, "loose").applies_to
    assert not h.items
    assert len(h.triangles) == 2 and np.allclose(h.triangles[..., 0], 3.0)
    assert h.lines.shape == (1, 2, 3)
    assert np.allclose(h.lines[..., 0], 3.0)


def test_unlinked_annotations(part: tuple[Part, Scene]) -> None:
    _, scene = part
    assert not by_name(scene, "general").applies_to
    assert by_name(scene, "general").semantics == ("PRODUCT_DEFINITION_SHAPE",)
    assert scene.stats.linked_annotations == 6
    assert not Highlight()


def test_bodies_know_where_each_face_and_edge_is(part: tuple[Part, Scene]) -> None:
    p, scene = part
    (body,) = scene.bodies
    assert sorted(body.face_ranges) == p.faces
    assert sorted(body.edge_ranges) == p.edges
    assert sum(n for _, n in body.face_ranges.values()) == body.mesh.triangle_count
    assert sum(n for _, n in body.edge_ranges.values()) == len(body.edges)
    first, count = body.face_ranges[p.faces[0]]  # the x = 0 face
    tris = body.mesh.positions[body.mesh.triangles[first : first + count]]
    np.testing.assert_allclose(tris[..., 0], 0.0)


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


def orange(img: NDArray[np.uint8]) -> int:
    """How many pixels are orange (`HIGHLIGHT_COLOR`, shaded)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return int(((r > 100) & (r > g * 3 // 2) & (g > b * 3 // 2 + 10)).sum())


def green(img: NDArray[np.uint8]) -> int:
    """How many pixels are green (`DATUM_COLOR`, shaded)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    return int(((g > 60) & (g > r * 3 // 2 + 10) & (g > b + 20)).sum())


@pytest.mark.gl
def test_highlighted_faces_edges_and_markers_are_drawn(
    renderer: OffscreenRenderer, part: tuple[Part, Scene]
) -> None:
    _, scene = part
    plain = renderer.render(scene, width=160, height=120, pmi=False)
    assert orange(plain) == 0 and green(plain) == 0
    size = renderer.render(
        scene, width=160, height=120, pmi=False, highlight=by_name(scene, "size")
    )
    assert orange(size) > 1000  # the whole box
    position = renderer.render(
        scene, width=160, height=120, pmi=False, highlight=by_name(scene, "position")
    )
    assert orange(position) > 0 and green(position) > 0
    location = renderer.render(
        scene, width=160, height=120, pmi=False, highlight=by_name(scene, "location")
    )
    assert orange(location) > 0  # an edge, markers and a curve
    again = renderer.render(
        scene, width=160, height=120, pmi=False, highlight=by_name(scene, "location")
    )
    assert np.array_equal(location, again)  # cached arrays are reused
    loose = renderer.render(
        scene, width=160, height=120, pmi=False, highlight=by_name(scene, "loose")
    )
    assert orange(loose) > 0


# --------------------------------------------------------------------------
# Picking (hover in the viewer)
# --------------------------------------------------------------------------
def test_picking_lines_triangles_and_candidates(part: tuple[Part, Scene]) -> None:
    from step21_render import OrbitCamera
    from step21_render.picking import AnnotationPicker, _screen
    from test_pmi import note_scene

    _, scene = part
    camera = OrbitCamera()
    lo, hi = scene.bounds()
    camera.fit(lo, hi, 4 / 3)
    picker = AnnotationPicker(scene.annotations)
    w, h = 800.0, 600.0
    matrix = camera.projection(w / h) @ camera.view()
    target = scene.annotations.index(by_name(scene, "position"))
    seg = scene.annotations[target].lines[0]
    (px,), _ = _screen(matrix, seg.mean(axis=0)[None], w, h)
    assert picker.pick(camera, w, h, px[0], px[1] + 3) == target  # within 6 px
    others = [i for i in range(len(scene.annotations)) if i != target]
    assert picker.pick(camera, w, h, px[0], px[1], others) != target
    assert picker.pick(camera, w, h, 1.0, 1.0) is None  # a corner
    assert picker.pick(camera, 0, h, px[0], px[1]) is None
    assert AnnotationPicker([]).pick(camera, w, h, 1.0, 1.0) is None

    # A filled (tessellated) note is picked anywhere inside it.
    note, _ = note_scene((1.0, 0.0, 0.0))
    view = note.view("with")
    view.apply(camera, w / h, note.bounds())
    picker = AnnotationPicker(note.annotations)
    assert picker.pick(camera, w, h, w / 2, h / 2) == 0


@pytest.mark.gl
def test_the_highlighted_annotation_is_drawn_in_the_highlight_colour(
    renderer: OffscreenRenderer,
) -> None:
    from test_pmi import note_scene

    scene, _ = note_scene((1.0, 0.0, 0.0))
    view = scene.view("with")
    (note,) = scene.annotations
    plain = renderer.render(scene, width=120, height=90, saved_view=view)
    lit = renderer.render(scene, width=120, height=90, saved_view=view, highlight=note)
    assert orange(plain) == 0 and orange(lit) > 1000
    # Not shown in that view, or PMI off: drawn anyway, it was asked for
    # (picked from the panel's list).
    hidden = renderer.render(
        scene, width=120, height=90, saved_view=scene.view("without"), highlight=note
    )
    assert orange(hidden) == orange(lit)
    off = renderer.render(scene, width=120, height=90, pmi=False, highlight=note)
    assert orange(off) > 1000
