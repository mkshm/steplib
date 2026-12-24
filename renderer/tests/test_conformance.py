"""Conformance: ISO 10303-21:2016 encodings and ISO 10303-42/-43/-46 meanings.

Clause numbers are those of ISO 10303-21:2016 (docs/C063141e-html); entity
semantics are those of the integrated resources published with ISO
10303-242:2025 (docs/C084300e-html).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import step21
from step21 import EntityRef, Schema, SimpleRecord, StepModel

from step21_render import Scene, Tolerance, build_scene
from step21_render.geometry import INHERITED, Frame
from step21_render.pmi import collect_pmi

from render_support import Brep, add_box, add_cone, add_cylinder, real

TOL = Tolerance(sag=1e-4, angle=math.radians(4))
ROOT = Path(__file__).parents[2]


def scene_of(text: str) -> Scene:
    return build_scene(step21.loads(text), tolerance=TOL)


def with_sections(b: Brep, sections: str) -> str:
    """The document of `b` with ANCHOR/REFERENCE sections before its data."""
    return b.text().replace("DATA;", sections + "DATA;", 1)


def bounds(scene: Scene) -> tuple[list[float], list[float]]:
    lo, hi = scene.bounds()
    return np.round(lo, 6).tolist(), np.round(hi, 6).tolist()


# --------------------------------------------------------------------------
# Clauses 9 and 10: anchor and reference sections
# --------------------------------------------------------------------------
def test_local_references_resolve_to_anchors() -> None:
    """10.2.3: `#n = <#name>` is the item anchored as `name` in this file."""
    b = Brep()
    solid = add_box(b)
    b.rep([9000])
    text = with_sections(
        b, f"ANCHOR;<part>=#{solid};ENDSEC;REFERENCE;#9000=<#part>;ENDSEC;"
    )
    (body,) = scene_of(text).bodies
    assert body.step_id == solid and body.mesh.volume() == pytest.approx(1.0)


def test_references_chain_through_anchors() -> None:
    """10.2: an anchor that is itself a URI repeats the process."""
    b = Brep()
    solid = add_box(b)
    b.rep([9000])
    text = with_sections(
        b,
        f"ANCHOR;<a>=<#b>;<b>=#9001;<c>=#{solid};ENDSEC;"
        "REFERENCE;#9000=<#a>;#9001=<#c>;ENDSEC;",
    )
    assert [x.step_id for x in scene_of(text).bodies] == [solid]


def test_value_references_supply_numbers() -> None:
    """10.2.6, 12.1.1.5: a REAL may be a value instance name."""
    b = Brep()
    b.rep([add_cylinder(b, 2.0, 5.0)])
    text = with_sections(
        b, "ANCHOR;<size>=2.;ENDSEC;REFERENCE;@7=<#size>;ENDSEC;"
    ).replace(",2.);", ",@7);")
    assert "@7);" in text
    scene = scene_of(text)
    assert scene.bodies[0].mesh.volume() == pytest.approx(20 * math.pi, rel=2e-3)


@pytest.mark.parametrize(
    "uri", ["other.stp#part", "other.stp", "#missing", "#loop", "#value"]
)
def test_unresolved_references_are_null(uri: str) -> None:
    """10.2, 10.2.1: what cannot be resolved is `$`, not an error."""
    b = Brep()
    solid = add_box(b)
    b.rep([solid, 9000])
    text = with_sections(
        b,
        "ANCHOR;<loop>=#9000;<value>=(1,(2,@3));ENDSEC;"
        f"REFERENCE;#9000=<{uri}>;ENDSEC;",
    )
    scene = scene_of(text)
    assert [x.step_id for x in scene.bodies] == [solid]
    assert scene.stats.unsupported["unresolved reference"] == 1


def test_numeric_fragment_names_an_instance() -> None:
    """10.2.7: a numeric fragment is an entity instance name."""
    b = Brep()
    solid = add_box(b)
    b.rep([9000])
    text = with_sections(b, f"REFERENCE;#9000=<#{solid}>;ENDSEC;")
    assert [x.step_id for x in scene_of(text).bodies] == [solid]


def test_dangling_references_do_not_lose_the_rest_of_the_model() -> None:
    b = Brep()
    good = add_box(b)
    bad = add_box(b, (5, 5, 5), (6, 6, 6), name="bad")
    b.rep([good, bad, 9999])
    b.add("STYLED_ITEM('',(#9999),#9998)")
    b.add("INVISIBILITY((#9999))")
    face = b.add("ADVANCED_FACE('',(#9999),#9999,.T.)")
    shell = b.add(f"OPEN_SHELL('',(#{face},#9999))")
    b.rep([b.add(f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))")])
    scene = scene_of(b.text())
    assert {"box", "bad"} <= {x.name for x in scene.bodies}
    # A dangling surface fails its face, not the model.
    text = b.text()
    for rec in b.records:
        if "ADVANCED_FACE" in rec:
            head, _, _ = rec.rpartition(",#")
            text = text.replace(rec, head + ",#9999,.T.);")
            break
    scene = scene_of(text)
    assert scene.stats.failed_faces >= 1 and len(scene.bodies) >= 2


# --------------------------------------------------------------------------
# Clause 12.2.5: internal and external mapping
# --------------------------------------------------------------------------
_OWN: dict[str, int] = {
    "REPRESENTATION_ITEM": 1, "PLACEMENT": 1, "CONIC": 1, "SURFACE_CURVE": 3,
    "ELEMENTARY_SURFACE": 1, "SWEPT_SURFACE": 1, "TOROIDAL_SURFACE": 2, "EDGE": 2,
    "PATH": 1, "FACE": 1, "FACE_BOUND": 2, "FACE_SURFACE": 2,
    "CONNECTED_FACE_SET": 1, "MANIFOLD_SOLID_BREP": 1, "STYLED_ITEM": 2,
    "TESSELLATED_FACE": 4, "TESSELLATED_SURFACE_SET": 3, "PLANAR_EXTENT": 2,
    "COLOUR_SPECIFICATION": 1, "HALF_SPACE_SOLID": 2, "FACETED_PRIMITIVE": 1,
    "SWEPT_AREA_SOLID": 1, "SWEPT_FACE_SOLID": 1, "COMPOSITE_CURVE": 2,
}  # fmt: skip


def externally_mapped(model: StepModel) -> StepModel:
    """Rewrite the instances `INHERITED` knows in the external mapping."""
    for inst in model:
        if inst.is_complex or inst.keyword not in INHERITED:
            continue
        values = list(inst.parameters)
        records = []
        for name in INHERITED[inst.keyword]:
            n = _OWN[name]
            records.append(SimpleRecord(name, values[:n]))
            values = values[n:]
        records.append(SimpleRecord(inst.keyword, values))
        inst.records = sorted(records, key=lambda r: r.keyword)
    return model


@pytest.mark.parametrize(
    ("build", "volume"),
    [
        (add_box, 1.0),
        (lambda b: add_cylinder(b, 2.0, 5.0), 20 * math.pi),
        (lambda b: add_cone(b, 2.0, 3.0), 4 * math.pi),
    ],
    ids=["box", "cylinder", "cone"],
)
def test_external_mapping_reads_like_the_internal_one(
    build: Callable[[Brep], int], volume: float
) -> None:
    """12.2.5.3: inherited attributes are in their own partial records."""
    b = Brep()
    solid = build(b)
    b.paint(solid, (1.0, 0.0, 0.0))
    b.rep([solid])
    internal = scene_of(b.text())
    model = externally_mapped(step21.loads(b.text()))
    assert model[solid].is_complex
    scene = build_scene(step21.loads(step21.dumps(model)), tolerance=TOL)
    (body,) = scene.bodies
    assert body.mesh.volume() == pytest.approx(volume, rel=2e-3)
    assert body.name == internal.bodies[0].name
    assert np.allclose(body.mesh.colors, (1, 0, 0))
    assert scene.stats.fallback_faces == scene.stats.failed_faces == 0
    assert scene.geometry.surfaces == internal.geometry.surfaces


def test_complex_brep_keeps_its_voids() -> None:
    """A faceted B-rep with voids has two leaf types, so is externally mapped."""
    b = Brep()
    solid = add_box(b, (0, 0, 0), (4, 4, 4))
    hole = add_box(b, (1, 1, 1), (2, 2, 2))
    model = step21.loads(b.text())
    outer, inner = (model[i].deref(model[i][1]) for i in (solid, hole))
    flipped = b.add(f"ORIENTED_CLOSED_SHELL('',*,#{inner.id},.F.)")
    brep = b.add(
        f"(BREP_WITH_VOIDS((#{flipped}))FACETED_BREP()GEOMETRIC_REPRESENTATION_ITEM()"
        f"MANIFOLD_SOLID_BREP(#{outer.id})REPRESENTATION_ITEM('hollow')SOLID_MODEL())"
    )
    b.rep([brep])
    (body,) = scene_of(b.text()).bodies
    assert body.name == "hollow"
    assert body.mesh.volume() == pytest.approx(63.0)


def test_complex_oriented_face_is_reversed() -> None:
    """Its FACE record's bounds are `*` (12.2.6); the face element counts."""
    b = Brep()
    add_box(b)
    model = step21.loads(b.text())
    face = next(model.by_type("ADVANCED_FACE"))
    reverse = b.add(
        f"(FACE(*)ORIENTED_FACE(#{face.id},.F.)REPRESENTATION_ITEM('')"
        "TOPOLOGICAL_REPRESENTATION_ITEM())"
    )
    for f in (face.id, reverse):
        b.rep([b.add(f"OPEN_SHELL('',(#{f}))")])
    plain, flipped = scene_of(b.text()).bodies
    assert np.allclose(plain.mesh.normals[0], -flipped.mesh.normals[0])


def test_inherited_attributes_match_the_ap242_schema() -> None:
    schema = Schema.from_express((ROOT / "docs" / "mim_lf.exp").read_text("utf-8"))
    for keyword, records in INHERITED.items():
        flat = schema.flat_attributes(keyword)
        assert flat is not None, keyword
        want = []
        for name in (*records, keyword):
            own = schema.own_attributes(name)
            assert own is not None, name
            want += [a.name for a in own]
        assert [a.name for a in flat] == want, keyword


# --------------------------------------------------------------------------
# ISO 10303-42: placements, curves, surfaces
# --------------------------------------------------------------------------
def test_default_ref_direction_follows_first_proj_axis() -> None:
    """The default x axis is X, or Y when the axis is along X."""
    for sign in (1.0, -1.0):
        f = Frame.from_axes(np.zeros(3), np.array([sign, 0.0, 0.0]))
        assert np.allclose(f.x, [0, 1, 0])
    f = Frame.from_axes(np.zeros(3), np.array([0.0, 1.0, 0.0]))
    assert np.allclose(f.x, [1, 0, 0])


def _planar_strip(
    b: Brep, curve: int, p: tuple[float, ...], q: tuple[float, ...]
) -> int:
    """A planar shell between `curve` (from p to q) and the chord q-p."""
    vp, vq = b.vertex(p), b.vertex(q)
    arc, chord = b.edge(vp, vq, curve), b.line_edge(vp, vq, p, q)
    face = b.face(
        b.plane((0, 0, 0), (0, 0, 1)), [b.loop([(arc, True), (chord, False)])]
    )
    return b.add(f"OPEN_SHELL('',(#{face}))")


def test_parabola_edges() -> None:
    """sigma(u) = C + F(u^2 x + 2u y): the segment at x = F has area 8/3 F^2."""
    b = Brep()
    f = 1.5
    curve = b.add(f"PARABOLA('',#{b.axis((0, 0, 0))},{real(f)})")
    b.rep([_planar_strip(b, curve, (f, -2 * f, 0), (f, 2 * f, 0))])
    scene = scene_of(b.text())
    assert not scene.stats.unsupported
    assert scene.mesh().area() == pytest.approx(8 / 3 * f * f, rel=1e-3)
    assert scene.geometry.curves["parabola"] == 1


def test_hyperbola_edges() -> None:
    """sigma(u) = C + a cosh(u) x + b sinh(u) y."""
    b = Brep()
    a, c, u = 2.0, 1.0, 1.0
    curve = b.add(f"HYPERBOLA('',#{b.axis((0, 0, 0))},{real(a)},{real(c)})")
    x, y = a * math.cosh(u), c * math.sinh(u)
    b.rep([_planar_strip(b, curve, (x, -y, 0), (x, y, 0))])
    scene = scene_of(b.text())
    assert not scene.stats.unsupported
    assert scene.mesh().area() == pytest.approx(x * y - a * c * u, rel=1e-3)


@pytest.mark.parametrize("keyword", ["BEZIER", "QUASI_UNIFORM", "UNIFORM"])
@pytest.mark.parametrize("rational", [False, True])
def test_b_splines_with_implicit_knots(keyword: str, rational: bool) -> None:
    """The subtypes without knots use default_b_spline_knots."""
    b = Brep()
    cps = [b.point(p) for p in ((0, 0, 0), (1, -2, 0), (2, 0, 0))]
    refs = ",".join(f"#{c}" for c in cps)
    tail = ".UNSPECIFIED.,.F.,.F."
    if rational:
        curve = b.add(
            f"(B_SPLINE_CURVE(2,({refs}),{tail}){keyword}_CURVE()BOUNDED_CURVE()CURVE()"
            "GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE((1.,1.,1.))"
            "REPRESENTATION_ITEM(''))"
        )
    else:
        curve = b.add(f"{keyword}_CURVE('',2,({refs}),{tail})")
    # A single uniform span runs between the legs' midpoints.
    ends = (
        ((0.5, -1, 0), (1.5, -1, 0)) if keyword == "UNIFORM" else ((0, 0, 0), (2, 0, 0))
    )
    b.rep([_planar_strip(b, curve, *ends)])
    scene = scene_of(b.text())
    assert not scene.stats.unsupported
    # Parabolic segments: two thirds of the control triangle.
    height = 1.0 if keyword == "UNIFORM" else 2.0
    width = 1.0 if keyword == "UNIFORM" else 2.0
    expected = 2 / 3 * 0.5 * width * height
    assert scene.mesh().area() == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("keyword", ["BEZIER", "QUASI_UNIFORM"])
@pytest.mark.parametrize("rational", [False, True])
def test_b_spline_surfaces_with_implicit_knots(keyword: str, rational: bool) -> None:
    b = Brep()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    grid = [[b.point((x, y, 0)) for y in (0, 1)] for x in (0, 1)]
    net = ",".join("(" + ",".join(f"#{p}" for p in row) + ")" for row in grid)
    tail = ".UNSPECIFIED.,.F.,.F.,.F."
    if rational:
        surface = b.add(
            f"(B_SPLINE_SURFACE(1,1,({net}),{tail}){keyword}_SURFACE()BOUNDED_SURFACE()"
            "GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(((1.,1.),(1.,1.)))"
            "REPRESENTATION_ITEM('')SURFACE())"
        )
    else:
        surface = b.add(f"{keyword}_SURFACE('',1,1,({net}),{tail})")
    vs = [b.vertex(c) for c in corners]
    edges = [
        b.line_edge(vs[i], vs[(i + 1) % 4], corners[i], corners[(i + 1) % 4])
        for i in range(4)
    ]
    face = b.face(surface, [b.loop([(e, True) for e in edges])])
    b.rep([b.add(f"OPEN_SHELL('',(#{face}))")])
    scene = scene_of(b.text())
    assert not scene.stats.unsupported and scene.stats.fallback_faces == 0
    assert scene.mesh().area() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("surface", "vertex", "volume"),
    [
        ("SPHERICAL_SURFACE('',#{},3.)", (0, 0, 3), 36 * math.pi),
        ("TOROIDAL_SURFACE('',#{},5.,1.5)", (6.5, 0, 0), 2 * math.pi**2 * 5 * 2.25),
    ],
    ids=["sphere", "torus"],
)
@pytest.mark.parametrize("same_sense", [True, False])
def test_vertex_loop_bounds_a_whole_closed_surface(
    surface: str, vertex: tuple[float, ...], volume: float, same_sense: bool
) -> None:
    """A face whose only bound is a VERTEX_LOOP covers its closed surface."""
    b = Brep()
    s = b.add(surface.format(b.axis((0, 0, 0))))
    face = b.face(s, [b.vertex_loop(b.vertex(vertex))], same_sense)
    b.rep([b.solid([face])])
    scene = scene_of(b.text())
    (body,) = scene.bodies
    assert scene.stats.failed_faces == scene.stats.fallback_faces == 0
    sign = 1 if same_sense else -1
    assert body.mesh.volume() == pytest.approx(sign * volume, rel=3e-3)
    far = body.mesh.volume(origin=np.array([50.0, -70.0, 90.0]))
    assert far == pytest.approx(body.mesh.volume(), rel=1e-9)


@pytest.mark.parametrize("outer", [True, False], ids=["apple", "lemon"])
@pytest.mark.parametrize("bound", ["vertex", "seam"])
def test_degenerate_torus_selects_apple_or_lemon(outer: bool, bound: str) -> None:
    """select_outer picks the part of the self-intersecting torus; N points out."""
    major, minor = 1.0, 2.0
    top = math.sqrt(minor**2 - major**2)
    b = Brep()
    flag = ".T." if outer else ".F."
    s = b.add(f"DEGENERATE_TOROIDAL_SURFACE('',#{b.axis((0, 0, 0))},1.,2.,{flag})")
    south, north = b.vertex((0, 0, -top)), b.vertex((0, 0, top))
    if bound == "vertex":
        loop = b.vertex_loop(north)
    else:
        # The meridian at y = 0 on +x: part of the circle centred at +/-R.
        centre = (major if outer else -major, 0, 0)
        seam = b.edge(south, north, b.circle(centre, minor, z=(0, -1, 0)))
        loop = b.loop([(seam, True), (seam, False)])
    b.rep([b.solid([b.face(s, [loop])])])
    scene = scene_of(b.text())
    (body,) = scene.bodies
    assert scene.stats.fallback_faces == scene.stats.failed_faces == 0
    z = np.linspace(-top, top, 20001)
    inside = np.sqrt(minor**2 - z**2)
    r = inside + major if outer else inside - major
    if outer:  # beyond the apexes the apple bulges: integrate by angle instead
        phi = math.acos(-major / minor)
        v = np.linspace(-phi, phi, 20001)
        r, z = major + minor * np.cos(v), minor * np.sin(v)
    volume = math.pi * float(np.trapezoid(r**2, z))
    assert body.mesh.volume() == pytest.approx(volume, rel=5e-3)


# --------------------------------------------------------------------------
# ISO 10303-43: mapped items, transformations, contexts
# --------------------------------------------------------------------------
def _operator(b: Brep, scale: str, axis3: str = "$") -> int:
    return b.add(
        f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('','',$,$,$,#{b.point((10, 0, 0))},"
        f"{scale},{axis3})"
    )


def test_mapped_item_with_transformation_operator() -> None:
    b = Brep()
    part = b.rep([add_box(b)])
    rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{part})")
    b.rep([b.add(f"MAPPED_ITEM('',#{rmap},#{_operator(b, '2.')})")])
    scene = scene_of(b.text())
    (body,) = scene.bodies
    assert bounds(scene) == ([10, 0, 0], [12, 2, 2])
    assert body.mesh.volume() == pytest.approx(8.0)
    assert np.allclose(np.linalg.norm(body.mesh.normals, axis=1), 1.0)


def test_mirrored_operator_keeps_the_solid_outside_out() -> None:
    """axis3 = -z with the default axis2 is left handed: a reflection."""
    b = Brep()
    part = b.rep([add_box(b)])
    rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{part})")
    op = _operator(b, "$", f"#{b.direction((0, 0, -1))}")
    b.rep([b.add(f"MAPPED_ITEM('',#{rmap},#{op})")])
    scene = scene_of(b.text())
    assert bounds(scene) == ([10, 0, -1], [11, 1, 0])
    assert scene.bodies[0].mesh.volume() == pytest.approx(1.0)


def test_unreadable_mapping_target_skips_only_that_item() -> None:
    b = Brep()
    part = b.rep([add_box(b)])
    rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{part})")
    box = b.add(f"PLANAR_BOX('',1.,1.,#{b.axis((0, 0, 0))})")
    b.rep([b.add(f"MAPPED_ITEM('',#{rmap},#{box})"), add_box(b, name="kept")])
    scene = scene_of(b.text())
    assert "kept" in [x.name for x in scene.bodies]
    assert scene.stats.unsupported["PLANAR_BOX"]


def _placed(b: Brep, child: int, parent_context: int, operator: str) -> None:
    origin = b.axis((0, 0, 0))
    parent = b.add(f"SHAPE_REPRESENTATION('asm',(#{origin}),#{parent_context})")
    b.add(
        f"(REPRESENTATION_RELATIONSHIP('','',#{child},#{parent})"
        f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({operator})"
        "SHAPE_REPRESENTATION_RELATIONSHIP())"
    )


def test_components_in_other_units_are_scaled() -> None:
    """An inch part in a millimetre assembly is 25.4 times as large."""
    b = Brep(inches=True)
    child = b.rep([add_box(b)])
    b.inches, b._context = False, None
    idt = b.add(
        f"ITEM_DEFINED_TRANSFORMATION('','',#{b.axis((0, 0, 0))},"
        f"#{b.axis((100, 0, 0))})"
    )
    _placed(b, child, b.context(), f"#{idt}")
    scene = scene_of(b.text())
    assert bounds(scene) == ([100, 0, 0], [125.4, 25.4, 25.4])
    assert scene.length_unit == pytest.approx(1.0)


def test_relationship_with_transformation_operator_and_set() -> None:
    b = Brep()
    child = b.rep([add_box(b)])
    _placed(b, child, b.context(), f"#{_operator(b, '3.')}")
    assert bounds(scene_of(b.text())) == ([10, 0, 0], [13, 3, 3])
    b = Brep()
    child = b.rep([add_box(b)])
    a = b.axis((0, 0, 0))
    idt = b.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{a},#{a})")
    _placed(b, child, b.context(), f"SET_ITEM_DEFINED_TRANSFORMATION((#{idt}))")
    scene = scene_of(b.text())
    assert len(scene.bodies) == 1 and scene.stats.unsupported


# --------------------------------------------------------------------------
# ISO 10303-46: visibility, styles, cameras
# --------------------------------------------------------------------------
def _note(b: Brep) -> int:
    pts = f"(#{b.point((0, 0, 0))},#{b.point((1, 0, 0))})"
    line = b.add(f"POLYLINE('',{pts})")
    curves = b.add(f"GEOMETRIC_CURVE_SET('',(#{line}))")
    return b.add(f"ANNOTATION_CURVE_OCCURRENCE('note',(),#{curves})")


def _camera(b: Brep, eye: float, distance: float) -> int:
    window = b.add(f"PLANAR_BOX('',12.,8.,#{b.axis((-6, -4, distance))})")
    volume = b.add(
        f"VIEW_VOLUME(.PARALLEL.,#{b.point((0, 0, eye))},{real(distance)},0.,.F.,0.,"
        f".F.,.F.,#{window})"
    )
    return b.add(f"CAMERA_MODEL_D3('v',#{b.axis((0, 0, 0))},#{volume})")


def test_invisible_representation_and_callout() -> None:
    """invisible_item also selects representations and draughting callouts."""
    b = Brep()
    hidden = b.rep([add_box(b)])
    b.rep([add_box(b, name="kept")])
    note = _note(b)
    callout = b.add(f"DRAUGHTING_CALLOUT('',(#{note}))")
    b.rep([callout], keyword="DRAUGHTING_MODEL")
    b.add(f"INVISIBILITY((#{hidden},#{callout}))")
    scene = scene_of(b.text())
    assert [x.name for x in scene.bodies] == ["kept"]
    assert [a.hidden for a in scene.annotations] == [True]
    shown = build_scene(step21.loads(b.text()), tolerance=TOL, show_hidden=True)
    assert len(shown.bodies) == 2


def test_context_dependent_invisibility_applies_in_its_context_only() -> None:
    b = Brep()
    box, note, other = add_box(b), _note(b), _note(b)
    b.rep([box])
    model = b.rep([note, other, _camera(b, 0, 5)], keyword="DRAUGHTING_MODEL")
    b.add(f"CONTEXT_DEPENDENT_INVISIBILITY((#{note},#{box}),#{model})")
    scene = scene_of(b.text())
    assert len(scene.bodies) == 1
    assert [a.hidden for a in scene.annotations] == [False, False]
    (view,) = scene.views
    assert view.annotations == {other}


def test_negative_side_style_does_not_colour_the_outside() -> None:
    b = Brep()
    box = add_box(b)
    b.rep([box])
    usages = []
    for side, rgb in (("NEGATIVE", "1.,0.,0."), ("POSITIVE", "0.,1.,0.")):
        colour = b.add(f"COLOUR_RGB('',{rgb})")
        render = b.add(f"SURFACE_STYLE_RENDERING(.NORMAL_SHADING.,#{colour})")
        style = b.add(f"SURFACE_SIDE_STYLE('',(#{render}))")
        usages.append(b.add(f"SURFACE_STYLE_USAGE(.{side}.,#{style})"))
    psa = b.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{usages[0]},#{usages[1]}))")
    b.add(f"STYLED_ITEM('',(#{psa}),#{box})")
    assert np.allclose(scene_of(b.text()).bodies[0].mesh.colors, (0, 1, 0))


@pytest.mark.parametrize(
    ("eye", "distance", "z"), [(0, 5, 1), (0, -5, -1), (100, 5, -1), (-9, -5, 1)]
)
def test_view_looks_from_the_projection_point(
    eye: float, distance: float, z: float
) -> None:
    """The projection runs from projection_point towards the view window."""
    b = Brep()
    b.rep([_camera(b, eye, distance)], keyword="DRAUGHTING_MODEL")
    (view,) = scene_of(b.text()).views
    assert np.allclose(view.forward, (0, 0, z))


def test_trimmed_curve_prefers_its_master_representation() -> None:
    """trimming_preference .CARTESIAN. means the points win."""
    b = Brep()
    circle = b.circle((0, 0, 0), 1.0)
    p, q = b.point((1, 0, 0)), b.point((0, 1, 0))
    for master in ("CARTESIAN", "PARAMETER"):
        arc = b.add(
            f"TRIMMED_CURVE('',#{circle},(PARAMETER_VALUE(0.),#{p}),"
            f"(PARAMETER_VALUE(3.),#{q}),.T.,.{master}.)"
        )
        curves = b.add(f"GEOMETRIC_CURVE_SET('',(#{arc}))")
        b.add(f"ANNOTATION_CURVE_OCCURRENCE('{master}',(),#{curves})")
    model = step21.loads(b.text())
    found = collect_pmi(
        model, {}, lambda _: [np.eye(4)], lambda _: 1.0, TOL, set(), Counter()
    )
    ends = {a.name: a.lines[-1, 1] for a in found.annotations}
    assert np.allclose(ends["CARTESIAN"], (0, 1, 0))
    assert np.allclose(ends["PARAMETER"], (math.cos(3), math.sin(3), 0))


def test_source_model_is_not_changed() -> None:
    b = Brep()
    solid = add_box(b)
    rep = b.rep([9000])
    model = step21.loads(
        with_sections(b, f"ANCHOR;<p>=#{solid};ENDSEC;REFERENCE;#9000=<#p>;ENDSEC;")
    )
    build_scene(model, tolerance=TOL)
    assert model[rep].parameters[1] == [EntityRef(9000)]
