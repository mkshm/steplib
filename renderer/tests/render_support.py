"""Build small B-rep STEP documents (box, cylinder, sphere, cone, torus...).

Each primitive is a closed MANIFOLD_SOLID_BREP oriented the way ISO 10303-42
requires (face normals out of the material, bounds counter-clockwise seen
from the face normal), so tests can compare tessellated volumes and areas
with closed-form values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from support import step_text

type Vec = Sequence[float] | NDArray[np.float64]


def real(x: float) -> str:
    """Format a REAL the way Part 21 requires (always with a decimal point)."""
    text = f"{float(x):.15G}"
    mantissa, _, exponent = text.partition("E")
    if "." not in mantissa:
        mantissa += "."
    return mantissa + (f"E{exponent}" if exponent else "")


def _vec(v: Vec) -> str:
    return "(" + ",".join(real(c) for c in v) + ")"


class Brep:
    """Accumulates DATA-section records and hands out instance ids."""

    def __init__(self, *, degrees: bool = False, inches: bool = False) -> None:
        self.records: list[str] = []
        self._next = 1
        self.degrees = degrees
        self.inches = inches
        self._context: int | None = None

    # ------------------------------------------------------------- basics
    def add(self, body: str) -> int:
        """Add `#n=body;` and return n."""
        n = self._next
        self._next += 1
        self.records.append(f"#{n}={body};")
        return n

    def point(self, p: Vec) -> int:
        return self.add(f"CARTESIAN_POINT('',{_vec(p)})")

    def direction(self, d: Vec) -> int:
        return self.add(f"DIRECTION('',{_vec(d)})")

    def axis(self, origin: Vec, z: Vec = (0, 0, 1), x: Vec = (1, 0, 0)) -> int:
        o, zz, xx = self.point(origin), self.direction(z), self.direction(x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{o},#{zz},#{xx})")

    def vertex(self, p: Vec) -> int:
        return self.add(f"VERTEX_POINT('',#{self.point(p)})")

    def line(self, p: Vec, d: Vec) -> int:
        v = self.add(f"VECTOR('',#{self.direction(d)},1.)")
        return self.add(f"LINE('',#{self.point(p)},#{v})")

    def circle(
        self, origin: Vec, r: float, z: Vec = (0, 0, 1), x: Vec = (1, 0, 0)
    ) -> int:
        return self.add(f"CIRCLE('',#{self.axis(origin, z, x)},{real(r)})")

    def edge(self, v0: int, v1: int, curve: int, same: bool = True) -> int:
        flag = ".T." if same else ".F."
        return self.add(f"EDGE_CURVE('',#{v0},#{v1},#{curve},{flag})")

    def line_edge(self, v0: int, v1: int, p0: Vec, p1: Vec) -> int:
        d = np.subtract(p1, p0)
        return self.edge(v0, v1, self.line(p0, d / np.linalg.norm(d)))

    def loop(self, oriented: Sequence[tuple[int, bool]]) -> int:
        oes = [
            self.add(f"ORIENTED_EDGE('',*,*,#{e},{'.T.' if fwd else '.F.'})")
            for e, fwd in oriented
        ]
        return self.add("EDGE_LOOP('',(" + ",".join(f"#{o}" for o in oes) + "))")

    def vertex_loop(self, vertex: int) -> int:
        return self.add(f"VERTEX_LOOP('',#{vertex})")

    def face(self, surface: int, loops: Sequence[int], same_sense: bool = True) -> int:
        bounds = [
            self.add(f"{'FACE_OUTER_BOUND' if i == 0 else 'FACE_BOUND'}('',#{lp},.T.)")
            for i, lp in enumerate(loops)
        ]
        flag = ".T." if same_sense else ".F."
        refs = ",".join(f"#{b}" for b in bounds)
        return self.add(f"ADVANCED_FACE('',({refs}),#{surface},{flag})")

    def plane(self, origin: Vec, z: Vec, x: Vec = (1, 0, 0)) -> int:
        return self.add(f"PLANE('',#{self.axis(origin, z, x)})")

    def solid(self, faces: Sequence[int], name: str = "body") -> int:
        shell = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
        return self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")

    # --------------------------------------------------------- documents
    def context(self) -> int:
        """The geometric context with mm (or inch) and radian (or degree) units."""
        if self._context is not None:
            return self._context
        mm = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        length = mm
        if self.inches:
            factor = self.add(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#{mm})")
            length = self.add(
                f"(CONVERSION_BASED_UNIT('INCH',#{factor})LENGTH_UNIT()NAMED_UNIT(*))"
            )
        rad = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        angle = rad
        if self.degrees:
            factor = self.add(
                f"PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(0.0174532925199433),#{rad})"
            )
            angle = self.add(
                f"(CONVERSION_BASED_UNIT('DEGREE',#{factor})NAMED_UNIT(*)PLANE_ANGLE_UNIT())"
            )
        sr = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        self._context = self.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{sr}))"
            "REPRESENTATION_CONTEXT('',''))"
        )
        return self._context

    def rep(
        self, items: Sequence[int], keyword: str = "ADVANCED_BREP_SHAPE_REPRESENTATION"
    ) -> int:
        refs = ",".join(f"#{i}" for i in items)
        return self.add(f"{keyword}('',({refs}),#{self.context()})")

    def text(self) -> str:
        """The complete Part 21 document."""
        return step_text("".join(self.records))

    def style(self, colour: int) -> int:
        """A PRESENTATION_STYLE_ASSIGNMENT filling surfaces with `colour`."""
        fasc = self.add(f"FILL_AREA_STYLE_COLOUR('',#{colour})")
        fas = self.add(f"FILL_AREA_STYLE('',(#{fasc}))")
        ssfa = self.add(f"SURFACE_STYLE_FILL_AREA(#{fas})")
        sss = self.add(f"SURFACE_SIDE_STYLE('',(#{ssfa}))")
        ssu = self.add(f"SURFACE_STYLE_USAGE(.BOTH.,#{sss})")
        return self.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{ssu}))")

    def paint(self, item: int, rgb: tuple[float, float, float]) -> int:
        """Give `item` a STYLED_ITEM with an RGB surface colour."""
        colour = self.add("COLOUR_RGB(''," + ",".join(real(c) for c in rgb) + ")")
        return self.add(f"STYLED_ITEM('',(#{self.style(colour)}),#{item})")


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def add_box(
    b: Brep, lo: Vec = (0, 0, 0), hi: Vec = (1, 1, 1), name: str = "box"
) -> int:
    """An axis-aligned box; returns the solid id."""
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    corners = [np.where([i & 1, i & 2, i & 4], hi_a, lo_a) for i in range(8)]
    verts = [b.vertex(c) for c in corners]
    edges: dict[frozenset[int], tuple[int, int]] = {}
    faces = []
    for axis in range(3):
        for side in (0, 1):
            normal = np.zeros(3)
            normal[axis] = 1.0 if side else -1.0
            idx = [i for i in range(8) if bool(i & (1 << axis)) == bool(side)]
            center = np.mean([corners[i] for i in idx], axis=0)
            a = np.roll(normal, 1)
            c = np.cross(normal, a)
            idx.sort(
                key=lambda i: math.atan2(
                    (corners[i] - center) @ c, (corners[i] - center) @ a
                )
            )
            oriented = []
            for k in range(4):
                i, j = idx[k], idx[(k + 1) % 4]
                key = frozenset((i, j))
                if key not in edges:
                    edges[key] = (
                        b.line_edge(verts[i], verts[j], corners[i], corners[j]),
                        i,
                    )
                e, start = edges[key]
                oriented.append((e, start == i))
            faces.append(b.face(b.plane(center, normal, a), [b.loop(oriented)]))
    return b.solid(faces, name)


def add_cylinder(
    b: Brep, r: float, h: float, at: Vec = (0, 0, 0), axis: Vec = (0, 0, 1)
) -> int:
    """A cylinder standing on `at` along `axis`, one seam edge; the solid id."""
    o, z = np.asarray(at, float), np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    hint = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = hint - (hint @ z) * z
    x /= np.linalg.norm(x)
    top_o = o + h * z
    p0, p1 = o + r * x, top_o + r * x

    def vec(v: np.ndarray) -> Vec:
        return (float(v[0]), float(v[1]), float(v[2]))

    v0, v1 = b.vertex(vec(p0)), b.vertex(vec(p1))
    bottom = b.edge(v0, v0, b.circle(vec(o), r, vec(z), vec(x)))
    top = b.edge(v1, v1, b.circle(vec(top_o), r, vec(z), vec(x)))
    seam = b.line_edge(v0, v1, vec(p0), vec(p1))
    frame = b.axis(vec(o), vec(z), vec(x))
    side = b.add(f"CYLINDRICAL_SURFACE('',#{frame},{real(r)})")
    faces = [
        b.face(
            side, [b.loop([(bottom, True), (seam, True), (top, False), (seam, False)])]
        ),
        b.face(
            b.plane(vec(o), vec(z), vec(x)),
            [b.loop([(bottom, False)])],
            same_sense=False,
        ),
        b.face(b.plane(vec(top_o), vec(z), vec(x)), [b.loop([(top, True)])]),
    ]
    return b.solid(faces, "cylinder")


def add_sphere(b: Brep, r: float) -> int:
    """A full sphere: one face bounded by a pole-to-pole seam used twice."""
    south, north = b.vertex((0, 0, -r)), b.vertex((0, 0, r))
    meridian = b.circle((0, 0, 0), r, z=(0, -1, 0), x=(1, 0, 0))
    seam = b.edge(south, north, meridian)
    surface = b.add(f"SPHERICAL_SURFACE('',#{b.axis((0, 0, 0))},{real(r)})")
    return b.solid([b.face(surface, [b.loop([(seam, True), (seam, False)])])], "sphere")


def add_hemisphere(b: Brep, r: float) -> int:
    """The upper half ball: a spherical face closed at the north pole + a disc."""
    v = b.vertex((r, 0, 0))
    equator = b.edge(v, v, b.circle((0, 0, 0), r))
    surface = b.add(f"SPHERICAL_SURFACE('',#{b.axis((0, 0, 0))},{real(r)})")
    faces = [
        b.face(surface, [b.loop([(equator, True)])]),
        b.face(
            b.plane((0, 0, 0), (0, 0, 1)),
            [b.loop([(equator, False)])],
            same_sense=False,
        ),
    ]
    return b.solid(faces, "hemisphere")


def add_cone(b: Brep, r: float, h: float) -> int:
    """A cone with its apex above the base disc (axis pointing down)."""
    v = b.vertex((r, 0, 0))
    apex = b.vertex((0, 0, h))
    base = b.edge(v, v, b.circle((0, 0, 0), r))
    semi = math.atan2(r, h)
    angle = math.degrees(semi) if b.degrees else semi
    frame = b.axis((0, 0, 0), z=(0, 0, -1))
    surface = b.add(f"CONICAL_SURFACE('',#{frame},{real(r)},{real(angle)})")
    faces = [
        b.face(surface, [b.loop([(base, True)]), b.vertex_loop(apex)]),
        b.face(
            b.plane((0, 0, 0), (0, 0, 1)), [b.loop([(base, False)])], same_sense=False
        ),
    ]
    return b.solid(faces, "cone")


def add_torus(b: Brep, major: float, minor: float) -> int:
    """A full torus: one face bounded by its u-seam and v-seam, each used twice."""
    v = b.vertex((major + minor, 0, 0))
    outer = b.edge(v, v, b.circle((0, 0, 0), major + minor))
    tube = b.edge(v, v, b.circle((major, 0, 0), minor, z=(0, -1, 0), x=(1, 0, 0)))
    frame = b.axis((0, 0, 0))
    surface = b.add(f"TOROIDAL_SURFACE('',#{frame},{real(major)},{real(minor)})")
    loop = b.loop([(outer, True), (tube, True), (outer, False), (tube, False)])
    return b.solid([b.face(surface, [loop])], "torus")


def add_bspline_box(b: Brep) -> int:
    """A unit cube whose top face is a bilinear B_SPLINE_SURFACE_WITH_KNOTS."""
    solid = add_box(b)
    # Re-point the top face (normal +z, the last face added) at a B-spline.
    pts = [[b.point((x, y, 1)) for y in (0, 1)] for x in (0, 1)]
    net = ",".join("(" + ",".join(f"#{p}" for p in row) + ")" for row in pts)
    surf = b.add(
        f"B_SPLINE_SURFACE_WITH_KNOTS('',1,1,({net}),.UNSPECIFIED.,.F.,.F.,.F.,"
        "(2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.)"
    )
    for i, rec in enumerate(b.records):
        if rec.startswith("#") and "ADVANCED_FACE" in rec and ",.T.);" in rec:
            last_face = i
    head, _, _ = b.records[last_face].rpartition(",#")
    b.records[last_face] = f"{head},#{surf},.T.);"
    return solid


type Placement = tuple[Vec, Vec, Vec]


def _vec3(v: NDArray[np.float64]) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def add_split_cylinder(
    b: Brep,
    r: float,
    h: float,
    *,
    frames: tuple[Placement, Placement] | None = None,
    arc: float = 2 * math.pi,
) -> int:
    """A cylinder (or a sector of one) whose side is two faces; the solid id.

    The axis is Z from the origin, the side covers angles `[0, arc]` in two
    faces split at `arc / 2`. With `arc < 2π` two planar walls through the
    axis close the missing section. `frames` gives each half's
    CYLINDRICAL_SURFACE its own placement `(origin, z, x)` (it must describe
    the same cylinder: shifted along the axis, z reversed, x turned).
    """
    full = arc >= 2 * math.pi - 1e-12
    angles = [0.0, arc / 2, 0.0 if full else arc]

    def rim(a: float, z: float) -> NDArray[np.float64]:
        return np.array([r * math.cos(a), r * math.sin(a), z])

    vb = [b.vertex(_vec3(rim(a, 0.0))) for a in angles[:2]]
    vt = [b.vertex(_vec3(rim(a, h))) for a in angles[:2]]
    if full:
        vb.append(vb[0])
        vt.append(vt[0])
    else:
        vb.append(b.vertex(_vec3(rim(angles[2], 0.0))))
        vt.append(b.vertex(_vec3(rim(angles[2], h))))
    bottom_circle = b.circle((0, 0, 0), r)
    top_circle = b.circle((0, 0, h), r)
    barc = [b.edge(vb[k], vb[k + 1], bottom_circle) for k in (0, 1)]
    tarc = [b.edge(vt[k], vt[k + 1], top_circle) for k in (0, 1)]
    vert = [
        b.line_edge(vb[k], vt[k], _vec3(rim(angles[k], 0.0)), _vec3(rim(angles[k], h)))
        for k in range(2 if full else 3)
    ]
    if full:
        vert.append(vert[0])
    canonical: Placement = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
    placements = frames or (canonical, canonical)
    faces = []
    for k in (0, 1):
        origin, z, x = placements[k]
        side = b.add(f"CYLINDRICAL_SURFACE('',#{b.axis(origin, z, x)},{real(r)})")
        loop = b.loop(
            [(barc[k], True), (vert[k + 1], True), (tarc[k], False), (vert[k], False)]
        )
        faces.append(b.face(side, [loop]))
    plane_b, plane_t = b.plane((0, 0, 0), (0, 0, 1)), b.plane((0, 0, h), (0, 0, 1))
    if full:
        faces.append(
            b.face(
                plane_b,
                [b.loop([(barc[1], False), (barc[0], False)])],
                same_sense=False,
            )
        )
        faces.append(b.face(plane_t, [b.loop([(tarc[0], True), (tarc[1], True)])]))
        return b.solid(faces, "split cylinder")
    cb, ct = b.vertex((0, 0, 0)), b.vertex((0, 0, h))
    axis = b.line_edge(cb, ct, (0, 0, 0), (0, 0, h))
    br = [b.line_edge(cb, vb[k], (0, 0, 0), _vec3(rim(angles[k], 0.0))) for k in (0, 2)]
    tr = [b.line_edge(ct, vt[k], (0, 0, h), _vec3(rim(angles[k], h))) for k in (0, 2)]
    faces.append(
        b.face(
            plane_b,
            [
                b.loop(
                    [(br[1], True), (barc[1], False), (barc[0], False), (br[0], False)]
                )
            ],
            same_sense=False,
        )
    )
    faces.append(
        b.face(
            plane_t,
            [b.loop([(tr[0], True), (tarc[0], True), (tarc[1], True), (tr[1], False)])],
        )
    )
    a0, a2 = angles[0], angles[2]
    wall0 = b.plane(
        (0, 0, 0), (math.sin(a0), -math.cos(a0), 0), (math.cos(a0), math.sin(a0), 0)
    )
    faces.append(
        b.face(
            wall0,
            [b.loop([(br[0], True), (vert[0], True), (tr[0], False), (axis, False)])],
        )
    )
    wall2 = b.plane(
        (0, 0, 0), (-math.sin(a2), math.cos(a2), 0), (math.cos(a2), math.sin(a2), 0)
    )
    faces.append(
        b.face(
            wall2,
            [b.loop([(axis, True), (tr[1], True), (vert[2], False), (br[1], False)])],
        )
    )
    return b.solid(faces, "split cylinder")


def add_split_cone(
    b: Brep, r: float, h: float, *, frames: tuple[Placement, Placement] | None = None
) -> int:
    """`add_cone`'s cone (apex above the base disc) with its side in two halves.

    `frames` gives each half's CONICAL_SURFACE its own placement `(origin, z,
    x)`: an origin on the axis (the radius there follows) and z pointing
    down, from the apex towards the base.
    """
    rim = [np.array([r, 0.0, 0.0]), np.array([-r, 0.0, 0.0])]
    vb = [b.vertex(_vec3(p)) for p in rim]
    apex = b.vertex((0, 0, h))
    circle = b.circle((0, 0, 0), r)
    arcs = [b.edge(vb[0], vb[1], circle), b.edge(vb[1], vb[0], circle)]
    lines = [b.line_edge(vb[k], apex, _vec3(rim[k]), (0, 0, h)) for k in (0, 1)]
    semi = math.atan2(r, h)
    angle = math.degrees(semi) if b.degrees else semi
    canonical: Placement = ((0, 0, 0), (0, 0, -1), (1, 0, 0))
    placements = frames or (canonical, canonical)
    faces = []
    for k in (0, 1):
        origin, z, x = placements[k]
        radius = r * (1.0 - float(np.asarray(origin, float)[2]) / h)
        surface = b.add(
            f"CONICAL_SURFACE('',#{b.axis(origin, z, x)},{real(radius)},{real(angle)})"
        )
        nxt = 1 - k
        loop = b.loop([(arcs[k], True), (lines[nxt], True), (lines[k], False)])
        faces.append(b.face(surface, [loop]))
    faces.append(
        b.face(
            b.plane((0, 0, 0), (0, 0, 1)),
            [b.loop([(arcs[1], False), (arcs[0], False)])],
            same_sense=False,
        )
    )
    return b.solid(faces, "split cone")
