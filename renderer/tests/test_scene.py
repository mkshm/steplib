"""Scene construction: which items are drawn, where, and in what colour."""

from __future__ import annotations

import numpy as np
import pytest
import step21

from step21_render import Scene, Tolerance, build_scene, load_scene
from step21_render.scene import DEFAULT_COLOR, hidden_items
from step21_render.style import styled_colours

from render_support import Brep, add_box

TOL = Tolerance(sag=1e-3)


def build(b: Brep, **kwargs: object) -> Scene:
    return build_scene(step21.loads(b.text()), tolerance=TOL, **kwargs)  # type: ignore[arg-type]


def test_load_scene_from_path_and_model(tmp_path: object) -> None:
    b = Brep()
    b.rep([add_box(b)])
    path = tmp_path / "box.stp"  # type: ignore[operator]
    path.write_text(b.text())
    from_path = load_scene(path, tolerance=TOL)
    assert from_path.name == "box.stp"
    from_model = load_scene(step21.loads(b.text()), tolerance=TOL)
    assert from_model.name == ""
    assert from_path.mesh().triangle_count == from_model.mesh().triangle_count


def test_empty_model_has_unit_bounds() -> None:
    scene = build(Brep())
    assert scene.bodies == [] and scene.mesh().triangle_count == 0
    assert scene.edges().shape == (0, 2, 3)
    lo, hi = scene.bounds()
    assert np.allclose(lo, 0) and np.allclose(hi, 1)
    assert scene.length_unit is None


def test_units_are_reported() -> None:
    b = Brep(inches=True)
    b.rep([add_box(b)])
    assert build(b).length_unit == pytest.approx(25.4)
    b = Brep()
    b.rep([add_box(b)])
    assert build(b).length_unit == pytest.approx(1.0)


def test_draughting_and_presentation_items_are_not_drawn() -> None:
    b = Brep()
    solid = add_box(b)
    b.rep([solid], keyword="DRAUGHTING_MODEL")
    b.rep([solid], keyword="MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION")
    assert build(b).bodies == []


def test_constructive_geometry_is_hidden_unless_asked() -> None:
    b = Brep()
    part = add_box(b)
    helper = add_box(b, (5, 5, 5), (6, 6, 6), name="helper")
    b.rep([part, helper])
    b.rep([helper], keyword="CONSTRUCTIVE_GEOMETRY_REPRESENTATION")
    scene = build(b)
    assert [body.name for body in scene.bodies] == ["box"]
    assert scene.stats.hidden_items == 1
    assert len(build(b, show_hidden=True).bodies) == 2


def test_invisibility_via_styled_item_layer_and_direct() -> None:
    b = Brep()
    boxes = [
        add_box(b, (i * 2, 0, 0), (i * 2 + 1, 1, 1), name=f"b{i}") for i in range(4)
    ]
    b.rep(boxes)
    psa = b.style(b.add("COLOUR_RGB('',0.,0.,1.)"))
    styled = b.add(f"STYLED_ITEM('',(#{psa}),#{boxes[0]})")
    layer = b.add(f"PRESENTATION_LAYER_ASSIGNMENT('L','',(#{boxes[1]}))")
    b.add(f"INVISIBILITY((#{styled},#{layer},#{boxes[2]}))")
    model = step21.loads(b.text())
    assert hidden_items(model) == set(boxes[:3])
    scene = build(b)
    assert [body.name for body in scene.bodies] == ["b3"]
    assert scene.stats.hidden_items == 3


def test_colours_body_face_override_and_predefined() -> None:
    b = Brep()
    solid = add_box(b)
    b.rep([solid])
    red = b.style(b.add("COLOUR_RGB('',1.,0.,0.)"))
    b.add(f"STYLED_ITEM('',(#{red}),#{solid})")
    face = int(next(r for r in b.records if "ADVANCED_FACE" in r).split("=")[0][1:])
    green = b.add("DRAUGHTING_PRE_DEFINED_COLOUR('green')")
    render = b.add(f"SURFACE_STYLE_RENDERING(.CONSTANT_SHADING.,#{green})")
    sss = b.add(f"SURFACE_SIDE_STYLE('',(#{render}))")
    ssu = b.add(f"SURFACE_STYLE_USAGE(.BOTH.,#{sss})")
    psa = b.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{ssu}))")
    b.add(f"OVER_RIDING_STYLED_ITEM('',(#{psa}),#{face},#{solid})")
    # A curve style alone does not colour faces.
    curve_colour = b.add("COLOUR_RGB('',0.,0.,1.)")
    cs = b.add(f"CURVE_STYLE('',$,$,#{curve_colour})")
    curve_psa = b.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{cs}))")
    b.add(f"STYLED_ITEM('',(#{curve_psa}),#{face + 1})")
    colours = styled_colours(step21.loads(b.text()))
    assert colours[solid] == (1.0, 0.0, 0.0)
    assert colours[face] == (0.0, 1.0, 0.0)
    assert face + 1 not in colours
    unique = {tuple(c) for c in build(b).bodies[0].mesh.colors}
    assert unique == {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)}


def test_unstyled_geometry_uses_the_default_colour() -> None:
    b = Brep()
    b.rep([add_box(b)])
    colours = build(b, default_color=(0.1, 0.2, 0.3)).bodies[0].mesh.colors
    assert np.allclose(colours, (0.1, 0.2, 0.3))
    assert np.allclose(build(b).bodies[0].mesh.colors, DEFAULT_COLOR)


def _assembly(
    b: Brep,
    placements: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> int:
    """A part rep placed in an assembly rep once per (origin, x-axis)."""
    child = b.rep([add_box(b)])
    child_origin = b.axis((0, 0, 0))
    parent = b.add(f"SHAPE_REPRESENTATION('asm',(#{child_origin}),#{b.context()})")
    for origin, x_axis in placements:
        target = b.axis(origin, (0, 0, 1), x_axis)
        idt = b.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{child_origin},#{target})")
        b.add(
            f"(REPRESENTATION_RELATIONSHIP('','',#{child},#{parent})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt})"
            "SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
    return parent


def test_assembly_transformations_place_each_instance() -> None:
    b = Brep()
    _assembly(b, [((100, 0, 0), (0, 1, 0)), ((0, 50, 0), (1, 0, 0))])
    scene = build(b)
    assert len(scene.bodies) == 2
    boxes = sorted(
        (tuple(np.round(bb[0], 9)), tuple(np.round(bb[1], 9)))
        for bb in (body.mesh.bounds() for body in scene.bodies)
        if bb is not None
    )
    # Rotated 90 degrees about z: x' = -y, y' = x.
    assert boxes == [((0, 50, 0), (1, 51, 1)), ((99, 0, 0), (100, 1, 1))]
    # Edges follow their body.
    for body in scene.bodies:
        bb = body.mesh.bounds()
        assert bb is not None
        assert (body.edges.reshape(-1, 3) >= bb[0] - 1e-9).all()
    # Volume is preserved by rigid placements.
    assert all(body.mesh.volume() == pytest.approx(1.0) for body in scene.bodies)


def test_nested_assembly_composes_transformations() -> None:
    b = Brep()
    sub = _assembly(b, [((10, 0, 0), (1, 0, 0))])
    sub_origin = b.axis((0, 0, 0))
    top = b.add(f"SHAPE_REPRESENTATION('top',(#{sub_origin}),#{b.context()})")
    target = b.axis((0, 0, 7))
    idt = b.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{sub_origin},#{target})")
    b.add(
        f"(REPRESENTATION_RELATIONSHIP('','',#{sub},#{top})"
        f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt})"
        "SHAPE_REPRESENTATION_RELATIONSHIP())"
    )
    (body,) = build(b).bodies
    bb = body.mesh.bounds()
    assert bb is not None
    assert np.allclose(bb[0], (10, 0, 7)) and np.allclose(bb[1], (11, 1, 8))


def test_plain_relationship_shares_coordinates_and_unknown_operator() -> None:
    b = Brep()
    part = b.rep([add_box(b)])
    shape = b.add(f"SHAPE_REPRESENTATION('',(#{b.axis((0, 0, 0))}),#{b.context()})")
    b.add(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',#{shape},#{part})")
    op = b.add("FUNCTIONALLY_DEFINED_TRANSFORMATION('','')")
    b.add(
        f"(REPRESENTATION_RELATIONSHIP('','',#{part},#{shape})"
        f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{op})"
        "SHAPE_REPRESENTATION_RELATIONSHIP())"
    )
    scene = build(b)
    assert len(scene.bodies) == 1
    assert scene.stats.unsupported["FUNCTIONALLY_DEFINED_TRANSFORMATION"] == 1


def test_mapped_item_instances_a_representation_once() -> None:
    b = Brep()
    child = b.rep([add_box(b)], keyword="SHAPE_REPRESENTATION")
    origin = b.axis((0, 0, 0))
    rmap = b.add(f"REPRESENTATION_MAP(#{origin},#{child})")
    item = b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 20))})")
    b.rep([item], keyword="SHAPE_REPRESENTATION")
    (body,) = build(b).bodies
    bb = body.mesh.bounds()
    assert bb is not None and np.allclose(bb[0], (0, 0, 20))


def test_mapped_items_in_pmi_views_are_ignored() -> None:
    """A representation mapped only into a draughting model is drawn as itself."""
    b = Brep()
    part = b.rep([add_box(b)])
    rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{part})")
    item = b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 20))})")
    b.rep([item], keyword="DRAUGHTING_MODEL")
    (body,) = build(b).bodies
    bb = body.mesh.bounds()
    assert bb is not None and np.allclose(bb[0], 0)


def test_same_item_in_two_representations_is_drawn_once() -> None:
    b = Brep()
    solid = add_box(b)
    b.rep([solid])
    b.rep([solid], keyword="SHAPE_REPRESENTATION")
    assert len(build(b).bodies) == 1


def test_placements_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each level placing the next ten times: 10^7 paths, cut at the budget."""
    import time

    from step21_render import scene as scene_module

    monkeypatch.setattr(scene_module, "MAX_PLACEMENTS", 5_000)  # keeps the test quick
    MAX_PLACEMENTS = scene_module.MAX_PLACEMENTS
    b = Brep()
    rep = b.rep([add_box(b)], keyword="SHAPE_REPRESENTATION")
    for _ in range(7):
        rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{rep})")
        items = [
            b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 0))})") for _ in range(10)
        ]
        rep = b.rep(items, keyword="SHAPE_REPRESENTATION")
    start = time.perf_counter()
    scene = build(b)
    assert time.perf_counter() - start < 10.0
    assert len(scene.bodies) == 1  # every placement is the same
    assert scene.stats.unsupported[f"placements beyond {MAX_PLACEMENTS:,}"] == 1


def test_item_lists_are_read_once_and_not_after_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the placement limit no representation's items are listed again."""
    from step21.model import EntityInstance

    from step21_render import scene as scene_module

    monkeypatch.setattr(scene_module, "MAX_PLACEMENTS", 2_000)
    calls: list[int] = []
    listed = scene_module._Placement._item_list

    def counted(self: scene_module._Placement, rep_id: int) -> list[EntityInstance]:
        calls.append(rep_id)
        return listed(self, rep_id)

    monkeypatch.setattr(scene_module._Placement, "_item_list", counted)
    b = Brep()
    rep = b.rep([add_box(b)], keyword="SHAPE_REPRESENTATION")
    for _ in range(5):
        rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{rep})")
        items = [
            b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 0))})") for _ in range(10)
        ]
        rep = b.rep(items, keyword="SHAPE_REPRESENTATION")
    for k in range(30):  # parts drawn on their own, after the limit is reached
        b.rep([add_box(b, (k + 2.0, 0, 0), (k + 3.0, 1, 1))])
    build(b)
    assert len(calls) == len(set(calls))


def test_placed_triangles_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A part placed many ways: copies stop at the triangle budget."""
    from step21_render import scene as scene_module

    monkeypatch.setattr(scene_module, "MAX_TRIANGLES", 50)
    b = Brep()
    child = b.rep([add_box(b)], keyword="SHAPE_REPRESENTATION")
    rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{child})")
    items = [
        b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 5.0 * k))})") for k in range(10)
    ]
    b.rep(items, keyword="SHAPE_REPRESENTATION")
    scene = build(b)
    triangles = sum(body.mesh.triangle_count for body in scene.bodies)
    assert 0 < triangles <= 50 and len(scene.bodies) < 10
    assert scene.stats.unsupported["triangles beyond 50"] == 1


def test_nothing_is_tessellated_past_the_triangle_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from step21_render import scene as scene_module
    from step21_render.brep import BrepTessellator

    monkeypatch.setattr(scene_module, "MAX_TRIANGLES", 20)
    made: list[int] = []
    tessellate = BrepTessellator.tessellate

    def counted(self: BrepTessellator, item: Any) -> Any:
        made.append(item.id)
        return tessellate(self, item)

    monkeypatch.setattr(BrepTessellator, "tessellate", counted)
    b = Brep()
    b.rep([add_box(b, (3.0 * k, 0, 0), (3.0 * k + 1, 1, 1)) for k in range(5)])
    scene = build(b)
    assert len(scene.bodies) == 1  # 12 triangles; a second box would make 24
    assert len(made) == 2  # the one past the budget is the last one built
