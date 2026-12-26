"""What a model contains, for people: topology, surface types and PMI.

`summarize_geometry` counts the B-rep topology of the drawn items (each item
once, however often an assembly places it): faces by surface type, edges by
curve type and the vertices the edges meet at. `report` turns a `Scene` into
titled sections of `(label, value)` rows (the viewer's panel and `--stats`
show them); `pmi_kind` and `annotation_details` describe one annotation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from step21 import EntityInstance, EntityRef, StepModel

from .curves import WRAPPERS
from .errors import BAD_DATA
from .geometry import params, ref

if TYPE_CHECKING:
    from .pmi import Annotation
    from .scene import Body, Scene

#: Display names of surface types (a keyword also names the subtypes whose
#: keyword extends it, e.g. `B_SPLINE_SURFACE_WITH_KNOTS`).
_SURFACES = (
    ("PLANE", "plane"),
    ("CYLINDRICAL_SURFACE", "cylinder"),
    ("CONICAL_SURFACE", "cone"),
    ("SPHERICAL_SURFACE", "sphere"),
    ("TOROIDAL_SURFACE", "torus"),
    ("DEGENERATE_TOROIDAL_SURFACE", "torus"),
    ("SURFACE_OF_REVOLUTION", "surface of revolution"),
    ("SURFACE_OF_LINEAR_EXTRUSION", "linear extrusion"),
    ("B_SPLINE_SURFACE", "B-spline surface"),
    ("BEZIER_SURFACE", "B-spline surface"),
    ("UNIFORM_SURFACE", "B-spline surface"),
    ("QUASI_UNIFORM_SURFACE", "B-spline surface"),
    ("OFFSET_SURFACE", "offset surface"),
    ("RECTANGULAR_TRIMMED_SURFACE", "trimmed surface"),
)

#: Display names of curve types (matched like `_SURFACES`).
_CURVES = (
    ("LINE", "line"),
    ("CIRCLE", "circle"),
    ("ELLIPSE", "ellipse"),
    ("PARABOLA", "parabola"),
    ("HYPERBOLA", "hyperbola"),
    ("POLYLINE", "polyline"),
    ("B_SPLINE_CURVE", "B-spline curve"),
    ("BEZIER_CURVE", "B-spline curve"),
    ("UNIFORM_CURVE", "B-spline curve"),
    ("QUASI_UNIFORM_CURVE", "B-spline curve"),
    ("TRIMMED_CURVE", "trimmed curve"),
    ("OFFSET_CURVE_3D", "offset curve"),
)

#: Face entity types whose third attribute is the face's surface.
_SURFACE_FACES = ("ADVANCED_FACE", "FACE_SURFACE")

#: Readable names of the dimension semantics.
_DIMENSIONS = {
    "DIMENSIONAL_SIZE": "size dimension",
    "ANGULAR_SIZE": "size dimension",
    "DIMENSIONAL_LOCATION": "location dimension",
    "ANGULAR_LOCATION": "location dimension",
    "DIMENSIONAL_LOCATION_WITH_PATH": "location dimension",
}


#: `*_TOLERANCE` entity types that do not name a geometric tolerance's type
#: (plus/minus tolerances belong to dimensions).
_NOT_TYPES = frozenset(
    {
        "GEOMETRIC_TOLERANCE",
        "MODIFIED_GEOMETRIC_TOLERANCE",
        "UNEQUALLY_DISPOSED_GEOMETRIC_TOLERANCE",
        "PLUS_MINUS_TOLERANCE",
    }
)


@dataclass(slots=True)
class GeometrySummary:
    """B-rep topology of the drawn items, each counted once.

    Attributes:
        faces: Faces (B-rep and triangulated).
        edges: Edges (EDGE_CURVEs) bounding the B-rep faces.
        vertices: Vertices (VERTEX_POINTs) the edges start or end at.
        surfaces: Faces by surface type (`"plane"`, `"cylinder"`, ...;
            `"triangulated"` for tessellated faces, `"planar (faceted)"` for
            a plain FACE).
        curves: Edges by curve type (`"line"`, `"circle"`, ...).
        face_types: The surface type of each face, by the face's id.
    """

    faces: int = 0
    edges: int = 0
    vertices: int = 0
    surfaces: Counter[str] = field(default_factory=Counter)
    curves: Counter[str] = field(default_factory=Counter)
    face_types: dict[int, str] = field(default_factory=dict)


def _named(inst: EntityInstance, names: tuple[tuple[str, str], ...]) -> str:
    for keyword, label in names:
        if any(k == keyword or k.startswith(keyword + "_") for k in inst.keywords):
            return label
    # Complex instances list their records alphabetically: name the last
    # (usually most specific) one.
    return inst.keywords[-1].lower().replace("_", " ")


def surface_type(face: EntityInstance) -> str:
    """The display name of a face's surface type."""
    for keyword in _SURFACE_FACES:
        if face.has_type(keyword):
            geometry = params(face, keyword)[2]
            try:
                return _named(ref(face, geometry), _SURFACES)
            except BAD_DATA:  # a face that could not be read
                return "unknown"
    if face.has_type("FACE"):
        return "planar (faceted)"
    return "triangulated"


def curve_type(edge: EntityInstance) -> str:
    """The display name of an EDGE_CURVE's curve type."""
    curve = params(edge, "EDGE_CURVE")[3]
    seen: set[int] = set()
    while isinstance(curve, EntityRef) and curve.id not in seen:
        seen.add(curve.id)
        inst = edge.deref(curve)
        wrapper = next((k for k in WRAPPERS if inst.has_type(k)), None)
        if wrapper is None:
            return _named(inst, _CURVES)
        curve = params(inst, wrapper)[1]
    return "unknown"


def summarize_geometry(model: StepModel, bodies: Iterable[Body]) -> GeometrySummary:
    """Count the topology of the bodies' items (each item once).

    Args:
        model: The model the bodies were built from.
        bodies: The drawn bodies.

    Returns:
        The summary.
    """
    out = GeometrySummary()
    faces: set[int] = set()
    edges: set[int] = set()
    for body in bodies:
        faces.update(body.face_ranges)
        edges.update(body.edge_ranges)
    vertices: set[int] = set()
    for face_id in sorted(faces):
        out.face_types[face_id] = surface_type(model[face_id])
    for edge_id in sorted(edges):
        edge = model[edge_id]
        out.curves[curve_type(edge)] += 1
        p = params(edge, "EDGE_CURVE")
        vertices.update(v.id for v in p[1:3] if isinstance(v, EntityRef))
    out.surfaces.update(out.face_types.values())
    out.faces, out.edges, out.vertices = len(faces), len(edges), len(vertices)
    return out


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"{name} {n}" for name, n in counter.most_common()) or "none"


def pmi_kind(annotation: Annotation) -> tuple[str, str]:
    """`(category, detail)` of an annotation from the semantics it presents.

    The category is one of `"geometric tolerance"`, `"size dimension"`,
    `"location dimension"`, `"datum target"`, `"datum feature"` and
    `"note"` (nothing semantic, or only a shape aspect); the detail names the
    tolerance type (e.g. `"position"`) or is empty.
    """
    keywords = {k for s in annotation.semantics for k in s.split("+")}
    tolerances = sorted(
        k for k in keywords if k.endswith("_TOLERANCE") and k not in _NOT_TYPES
    )
    if tolerances:
        detail = ", ".join(
            t.removesuffix("_TOLERANCE").lower().replace("_", " ") for t in tolerances
        )
        return "geometric tolerance", detail
    if any(k.startswith("GEOMETRIC_TOLERANCE") for k in keywords):
        return "geometric tolerance", ""
    for keyword, category in _DIMENSIONS.items():
        if keyword in keywords:
            return category, ""
    if keywords & {"DATUM_TARGET", "PLACED_DATUM_TARGET_FEATURE"}:
        return "datum target", ""
    if keywords & {"DATUM_FEATURE", "DATUM"}:
        return "datum feature", ""
    return "note", ""


def pmi_label(annotation: Annotation) -> str:
    """`pmi_kind` as one string, e.g. `"geometric tolerance (position)"`."""
    category, detail = pmi_kind(annotation)
    return f"{category} ({detail})" if detail else category


def _linked(scene: Scene, h_items: Iterable[int], segments: int, points: int) -> str:
    types: Counter[str] = Counter()
    other = 0
    for i in h_items:
        name = scene.geometry.face_types.get(i)
        if name is None:
            other += 1
        else:
            types[name] += 1
    parts = []
    if types:
        n = sum(types.values())
        parts.append(f"{n} face{'s' * (n != 1)} ({_counts(types)})")
    if other:
        parts.append(f"{other} edge{'s' * (other != 1)}")
    if segments:
        parts.append(f"{segments} curve segment{'s' * (segments != 1)}")
    if points:
        parts.append(f"{points} point{'s' * (points != 1)}")
    return ", ".join(parts) or "nothing"


def annotation_details(scene: Scene, annotation: Annotation) -> list[tuple[str, str]]:
    """`(label, value)` rows describing one annotation and what it applies to."""
    a = annotation
    h, d = a.applies_to, a.datums
    views = [v.name for v in scene.views if v.shows(a)]
    rows = [
        ("name", a.name or "(unnamed)"),
        ("instance", f"#{a.step_id}"),
        ("type", pmi_label(a)),
        ("semantics", " / ".join(a.semantics) or "none"),
        ("applies to", _linked(scene, h.items, len(h.lines), len(h.points))),
    ]
    if d:
        rows.append(("datums", _linked(scene, d.items, len(d.lines), len(d.points))))
    rows += [
        ("visible", "no (hidden by default)" if a.hidden else "yes"),
        ("saved views", ", ".join(views) or "none"),
    ]
    rows += [("UUID", f"{u.value} ({u.source}; {u.role} #{u.item})") for u in a.uuids]
    return rows


def report(scene: Scene) -> list[tuple[str, list[tuple[str, str]]]]:
    """The scene's characteristics as titled sections of `(label, value)` rows.

    Sections: `"File"`, `"Geometry"`, `"Surfaces"` (faces per surface type),
    `"Edge curves"`, `"Tessellation"` and `"PMI"` (annotations per kind,
    links, saved views).
    """
    s, g = scene.stats, scene.geometry
    mesh = scene.mesh()
    lo, hi = scene.bounds()
    size = hi - lo
    kinds: Counter[str] = Counter(b.kind for b in scene.bodies)
    unit = f"{scene.length_unit:g} mm" if scene.length_unit else "unknown"
    sections: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "File",
            [
                ("name", scene.name or "(model)"),
                ("length unit", unit),
                ("size", " x ".join(f"{v:.4g}" for v in size)),
            ],
        ),
        (
            "Geometry",
            [
                ("bodies", f"{len(scene.bodies)} ({_counts(kinds)})"),
                ("faces (surfaces)", str(g.faces)),
                ("edges", str(g.edges)),
                ("vertices", str(g.vertices)),
                ("hidden items", str(s.hidden_items)),
            ],
        ),
        ("Surfaces", [(n, str(c)) for n, c in g.surfaces.most_common()]),
        ("Edge curves", [(n, str(c)) for n, c in g.curves.most_common()]),
        (
            "Tessellation",
            [
                ("triangles", f"{mesh.triangle_count:,}"),
                ("mesh vertices", f"{mesh.vertex_count:,}"),
                ("edge segments", f"{len(scene.edges()):,}"),
                ("fallback faces", str(s.fallback_faces)),
                ("failed faces", str(s.failed_faces)),
                ("time", f"{s.seconds:.2f} s"),
            ],
        ),
    ]
    by_kind = Counter(pmi_kind(a)[0] for a in scene.annotations)
    tolerances = Counter(
        detail
        for a in scene.annotations
        for category, detail in [pmi_kind(a)]
        if category == "geometric tolerance" and detail
    )
    pmi = [
        ("annotations", str(s.annotations)),
        *((f"  {k}", str(n)) for k, n in by_kind.most_common()),
    ]
    if tolerances:
        pmi.append(("tolerance types", _counts(tolerances)))
    pmi += [
        ("hidden by default", str(s.hidden_annotations)),
        ("linked to geometry", str(s.linked_annotations)),
        ("with UUIDs", str(s.uuid_annotations)),
        ("saved views", ", ".join(v.name for v in scene.views) or "none"),
    ]
    sections.append(("PMI", pmi))
    if s.unsupported:
        sections.append(
            ("Unsupported", [(k, str(n)) for k, n in s.unsupported.most_common()])
        )
    return sections
