"""What a model contains: topology, surface types, PMI kinds, the report."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import step21

from step21_render import Annotation, Highlight, SavedView, Scene, SceneStats
from step21_render.scene import load_scene
from step21_render.summary import (
    GeometrySummary,
    annotation_details,
    curve_type,
    pmi_kind,
    pmi_label,
    report,
    surface_type,
)

from support import DATA_DIR, step_text

CTC01 = DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp"


@pytest.fixture(scope="module")
def ctc01() -> Scene:
    return load_scene(CTC01, quality="draft")


def test_corpus_topology_is_counted_once_per_item(ctc01: Scene) -> None:
    g = ctc01.geometry
    assert (g.faces, g.edges, g.vertices) == (117, 318, 206)
    assert g.surfaces == Counter({"cylinder": 57, "plane": 56, "cone": 4})
    assert sum(g.curves.values()) == g.edges
    assert set(g.curves) <= {"line", "circle", "ellipse", "B-spline curve"}
    assert len(g.face_types) == g.faces == ctc01.stats.faces


def _model(data: str) -> step21.StepModel:
    return step21.loads(step_text(data))


def test_surface_and_curve_types_of_unusual_entities() -> None:
    m = _model(
        """
#1=CARTESIAN_POINT('',(0.,0.,0.));
#2=DIRECTION('',(0.,0.,1.));
#3=AXIS2_PLACEMENT_3D('',#1,#2,$);
#4=FACE_SURFACE('',(),$,.T.);
#5=FACE('',());
#6=TRIANGULATED_FACE('',$,0,(),$,(),());
#7=DEGENERATE_TOROIDAL_SURFACE('',#3,1.,2.,.T.);
#8=ADVANCED_FACE('',(),#7,.T.);
#9=(BOUNDED_SURFACE()B_SPLINE_SURFACE(1,1,((#1,#1),(#1,#1)),.UNSPECIFIED.,
   .F.,.F.,.F.)B_SPLINE_SURFACE_WITH_KNOTS((2,2),(2,2),(0.,1.),(0.,1.),
   .UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(
   ((1.,1.),(1.,1.)))REPRESENTATION_ITEM('')SURFACE());
#10=ADVANCED_FACE('',(),#9,.T.);
#11=CURVE_BOUNDED_SURFACE('',#7,(),.T.);
#12=ADVANCED_FACE('',(),#11,.T.);
#20=VECTOR('',#2,1.);
#21=LINE('',#1,#20);
#22=SURFACE_CURVE('',#21,(),.CURVE_3D.);
#23=SEAM_CURVE('',#22,(),.CURVE_3D.);
#24=VERTEX_POINT('',#1);
#25=EDGE_CURVE('',#24,#24,#23,.T.);
#26=B_SPLINE_CURVE_WITH_KNOTS('',1,(#1,#1),.UNSPECIFIED.,.F.,.F.,(2,2),
   (0.,1.),.UNSPECIFIED.);
#27=EDGE_CURVE('',#24,#24,#26,.T.);
#28=EDGE_CURVE('',#24,#24,$,.T.);
#29=SURFACE_CURVE('',#30,(),.CURVE_3D.);
#30=SURFACE_CURVE('',#29,(),.CURVE_3D.);
#31=EDGE_CURVE('',#24,#24,#29,.T.);
#32=PCURVE('',$,$);
#33=EDGE_CURVE('',#24,#24,#32,.T.);
"""
    )
    assert surface_type(m[4]) == "unknown"
    assert surface_type(m[5]) == "planar (faceted)"
    assert surface_type(m[6]) == "triangulated"
    assert surface_type(m[8]) == "torus"
    assert surface_type(m[10]) == "B-spline surface"
    assert surface_type(m[12]) == "curve bounded surface"  # no display name
    assert curve_type(m[25]) == "line"  # through a seam and a surface curve
    assert curve_type(m[27]) == "B-spline curve"  # a subtype's keyword
    assert curve_type(m[28]) == "unknown"
    assert curve_type(m[31]) == "unknown"  # a cycle of wrappers
    assert curve_type(m[33]) == "pcurve"


def _annotation(*semantics: str, **kwargs: object) -> Annotation:
    return Annotation(
        "A.1",
        7,
        (0.0, 0.0, 0.0),
        np.zeros((1, 2, 3)),
        np.empty((0, 3, 3)),
        semantics=semantics,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("semantics", "kind"),
    [
        (
            (
                "GEOMETRIC_TOLERANCE+GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE"
                "+POSITION_TOLERANCE",
                "COMPOSITE_SHAPE_ASPECT",
            ),
            ("geometric tolerance", "position"),
        ),
        (
            ("SHAPE_ASPECT", "TOTAL_RUNOUT_TOLERANCE"),
            ("geometric tolerance", "total runout"),
        ),
        (("GEOMETRIC_TOLERANCE",), ("geometric tolerance", "")),
        (("DIMENSIONAL_SIZE", "PLUS_MINUS_TOLERANCE"), ("size dimension", "")),
        (("ANGULAR_LOCATION",), ("location dimension", "")),
        (("PLACED_DATUM_TARGET_FEATURE", "SHAPE_ASPECT"), ("datum target", "")),
        (("COMPOSITE_SHAPE_ASPECT+DATUM_FEATURE+SHAPE_ASPECT",), ("datum feature", "")),
        (("SHAPE_ASPECT",), ("note", "")),
        ((), ("note", "")),
    ],
)
def test_pmi_kinds(semantics: tuple[str, ...], kind: tuple[str, str]) -> None:
    a = _annotation(*semantics)
    assert pmi_kind(a) == kind
    assert pmi_label(a) == (f"{kind[0]} ({kind[1]})" if kind[1] else kind[0])


def _view(name: str, *ids: int) -> SavedView:
    z = np.zeros(3)
    return SavedView(name, 1, z, z, z, 1.0, 1.0, True, frozenset(ids))


def test_annotation_details_name_the_linked_surfaces() -> None:
    geometry = GeometrySummary(face_types={1: "plane", 2: "cylinder", 3: "plane"})
    linked = _annotation(
        "FLATNESS_TOLERANCE",
        applies_to=Highlight(
            frozenset({1, 2, 3, 40}), np.zeros((2, 2, 3)), np.zeros((1, 3))
        ),
        datums=Highlight(frozenset({41})),
        hidden=True,
    )
    alone = _annotation()
    scene = Scene(
        "s",
        [],
        SceneStats(),
        annotations=[linked, alone],
        views=[_view("MBD_A", 7), _view("MBD_B")],
        geometry=geometry,
    )
    rows = dict(annotation_details(scene, linked))
    assert rows["type"] == "geometric tolerance (flatness)"
    assert rows["applies to"] == (
        "3 faces (plane 2, cylinder 1), 1 edge, 2 curve segments, 1 point"
    )
    assert rows["datums"] == "1 edge"
    assert rows["visible"] == "no (hidden by default)"
    assert rows["saved views"] == "MBD_A"
    alone.name, alone.step_id = "", 8
    rows = dict(annotation_details(scene, alone))
    assert rows["name"] == "(unnamed)" and rows["semantics"] == "none"
    assert rows["applies to"] == "nothing" and "datums" not in rows
    assert rows["visible"] == "yes" and rows["saved views"] == "none"


def test_report_sections(ctc01: Scene) -> None:
    sections = dict(report(ctc01))
    assert list(sections) == [
        "File",
        "Geometry",
        "Surfaces",
        "Edge curves",
        "Tessellation",
        "PMI",
    ]
    geometry = dict(sections["Geometry"])
    assert geometry["bodies"] == "1 (solid 1)"
    assert (geometry["faces (surfaces)"], geometry["edges"]) == ("117", "318")
    assert geometry["vertices"] == "206"
    assert dict(sections["Surfaces"]) == {"cylinder": "57", "plane": "56", "cone": "4"}
    tess = dict(sections["Tessellation"])
    assert tess["triangles"] == f"{ctc01.mesh().triangle_count:,}"
    pmi = dict(sections["PMI"])
    assert pmi["annotations"] == "23" and pmi["linked to geometry"] == "23"
    assert sum(int(v) for k, v in pmi.items() if k.startswith("  ")) == 23
    assert "position" in pmi["tolerance types"]
    assert pmi["saved views"] == "MBD_0"
    assert dict(sections["File"])["length unit"] == "1 mm"


def test_report_of_an_empty_scene() -> None:
    stats = SceneStats()
    stats.unsupported["OFFSET_CURVE_3D"] += 2
    sections = dict(report(Scene("", [], stats)))
    assert dict(sections["File"]) == {
        "name": "(model)",
        "length unit": "unknown",
        "size": "1 x 1 x 1",
    }
    assert dict(sections["Geometry"])["bodies"] == "0 (none)"
    assert sections["Surfaces"] == [] and sections["Edge curves"] == []
    pmi = dict(sections["PMI"])
    assert pmi["saved views"] == "none" and "tolerance types" not in pmi
    assert sections["Unsupported"] == [("OFFSET_CURVE_3D", "2")]
