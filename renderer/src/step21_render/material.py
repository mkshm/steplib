"""Which points of space hold material: point classification on the exact B-rep.

`MaterialClassifier(scene).classify(p)` says whether a point is inside a
solid of the scene, outside every solid, on a solid's boundary, or cannot be
decided (`"unknown"`).

The algorithm is ray parity (the Jordan-Brouwer separation theorem): a ray
from a point that is not on the boundary of a closed solid crosses that
boundary an odd number of times exactly when the point is inside. Every
crossing is computed on the exact geometry; the tessellated mesh is not used.

1. Each face of a B-rep solid (MANIFOLD_SOLID_BREP, BREP_WITH_VOIDS,
   FACETED_BREP) is read as its surface plus its bounds in the surface's
   parameter space: the rings the tessellator and the surface points use
   (`tessellate.face_rings`), from edges sampled to `edge_sag`. A void's
   shell is just more faces, so voids hold no material without special
   handling, and since parity ignores orientation, misoriented faces do not
   matter either.
2. The ray `o + t d` meets a face's surface where `S(u, v) = o + t d`.
   Planes, cylinders, cones, spheres and tori are intersected in closed form
   (a quadratic; a quartic for tori). Every other surface (B-splines,
   extrusions, revolutions) is intersected by Newton's method from a grid of
   starts over the face's parameter box. Each meeting point is checked on
   the surface (`invert`, then `evaluate`). It is a crossing when `t > 0`
   and its parameters lie inside the face's rings, by the even-odd rule
   (each period of a closed surface is tried).
3. A ray is used only when nothing about it is doubtful. Otherwise it is
   cast again in another direction. Doubtful means it meets a surface within
   `margin` of the face's bounds (which of two neighbouring faces holds the
   point would then depend on sampling), grazes a surface
   (|cos(normal, ray)| < `GRAZING`: a tangent ray meets twice or not at all),
   passes a pole or an apex, or enters the box of a face that could not be
   read. The directions are random but reproducible: they are seeded by the
   point. Three clean rays decide; if they disagree, the majority of seven.
4. A point within `tolerance` of a face (the perpendicular distance, taken
   along the ray as |t cos|) or of an edge is on the boundary.

A scene's bodies are placed items: the point is taken into each item's own
coordinates (`Body.matrix`), so an item placed twice is two solids. A point
is inside when any solid holds it (the union of the bodies; overlapping
bodies are fine). Items that are not B-rep solids are not classified and are
counted in `skipped`: shells and surface models (no material), swept and CSG
solids, booleans and triangulated items. Those that are solids still matter:
a point no B-rep solid holds that lies within one's bounds is `"unknown"`,
not `"outside"`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from step21 import EntityInstance, StepError

from .brep import BrepTessellator
from .errors import RenderError
from .geometry import FloatArray, Tolerance, kind
from .points import inside, plane_of
from .scene import Scene
from .surfaces import Box, Cone, Cylinder, Plane, Sphere, Surface, Torus
from .tessellate import FaceLoop, face_rings

type State = Literal["inside", "outside", "boundary", "unknown"]
#: Which way a vector at a point of a face points (`MaterialClassifier.facing`).
type Facing = Literal["out", "in"]

#: Items whose faces bound material.
SOLID_ROOTS = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP")
#: A ray meeting a surface at a smaller |cos(normal, ray)| grazes it.
GRAZING = 1e-2
#: Newton starts per parameter direction on a free-form face, and iterations.
_STARTS, _NEWTON = 12, 20
#: Clean rays that decide, at most this many when they disagree, attempts.
_VOTES, _MAX_VOTES, _ATTEMPTS = 3, 7, 64
#: Samples per direction of a face's parameter box for its 3-D box.
_BOX_SAMPLES = 17

type _Cast = int | Literal["boundary", "reject"]


@dataclass(slots=True, frozen=True)
class Classification:
    """Where a point is, relative to the material of a scene.

    Attributes:
        state: `"inside"` (in the material of some solid), `"outside"`,
            `"boundary"` (within the tolerance of a face or an edge) or
            `"unknown"` (no ray could decide it: a face that could not be
            read is in the way).
        bodies: Indices in `Scene.bodies` of the solids holding the point
            (inside or on their boundary).
        rays: Clean rays cast.
        rejected: Rays cast again in another direction.
    """

    state: State
    bodies: tuple[int, ...] = ()
    rays: int = 0
    rejected: int = 0


@dataclass(slots=True)
class _Face:
    """One face: its surface, its bounds in parameter space and in 3-D."""

    surface: Surface
    rings: list[FloatArray]  # empty: the whole (bounded) surface
    box: Box  # the rings' parameter box (or the surface's domain)
    starts: FloatArray  # the bounds as 3-D segments
    ends: FloatArray
    lo: FloatArray  # 3-D box
    hi: FloatArray


@dataclass(slots=True)
class _Solid:
    """One B-rep item, in its own coordinates."""

    faces: list[_Face]
    lo: FloatArray  # (n, 3) face boxes, padded
    hi: FloatArray
    blocked_lo: FloatArray  # (k, 3) boxes of the faces that could not be read
    blocked_hi: FloatArray
    starts: FloatArray  # every bound segment of every face
    ends: FloatArray
    box_lo: FloatArray
    box_hi: FloatArray
    scale: float  # the diagonal of its box
    unreadable: bool  # a face without bounds could not be read


# --------------------------------------------------------------------------
# Reading faces
# --------------------------------------------------------------------------
def _segments(loops: Iterable[FaceLoop]) -> tuple[FloatArray, FloatArray]:
    """The bounds in 3-D as segments `(starts, ends)`."""
    starts, ends = [], []
    for loop in loops:
        pts, _ = loop.points()
        if len(pts) >= 2:
            starts.append(pts)
            ends.append(np.roll(pts, -1, axis=0))
    if not starts:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(starts), np.concatenate(ends)


def _face(surface: Surface, loops: list[FaceLoop], same_sense: bool) -> _Face:
    """Read one face.

    Raises:
        RenderError: If the bounds cannot be arranged in parameter space or
            the face is a whole unbounded surface.
    """
    rings: list[FloatArray] = []
    if loops:
        rings = [r for r in face_rings(surface, loops, same_sense) if len(r) >= 3]
        rings = [r for r in rings if np.isfinite(r).all()]
        if not rings:
            raise RenderError("face has no usable bounds")
        uv = np.concatenate(rings)
        box: Box = (
            float(uv[:, 0].min()),
            float(uv[:, 0].max()),
            float(uv[:, 1].min()),
            float(uv[:, 1].max()),
        )
    else:
        box = surface.domain()
        if not np.isfinite(box).all():
            raise RenderError("an unbounded surface needs a boundary")
    us = np.linspace(box[0], box[1], _BOX_SAMPLES)
    vs = np.linspace(box[2], box[3], _BOX_SAMPLES)
    gu, gv = np.meshgrid(us, vs)
    pts = surface.evaluate(gu.ravel(), gv.ravel())
    starts, ends = _segments(loops)
    pts = np.concatenate([pts[np.isfinite(pts).all(axis=1)], starts])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.05 * float(np.linalg.norm(hi - lo))  # bulges between the samples
    return _Face(surface, rings, box, starts, ends, lo - pad, hi + pad)


def _surface_face(face: EntityInstance) -> bool:
    """Whether the face carries a surface (a plain FACE does not)."""
    return face.has_type("ADVANCED_FACE") or face.has_type("FACE_SURFACE")


def _read_solid(
    item: EntityInstance, tess: BrepTessellator, failed: Counter[str]
) -> _Solid:
    """Read every face of a B-rep item."""
    faces: list[_Face] = []
    blocked: list[tuple[FloatArray, FloatArray]] = []
    unreadable = False
    for face, _ in tess.faces_of(item):
        loops: list[FaceLoop] = []
        try:
            loops = tess.face_loops(face, set())
            surface, same_sense = tess._face_surface(face)
            if surface is None:
                if _surface_face(face) or not loops:
                    raise RenderError("face without a supported surface")
                surface, same_sense = plane_of(loops), True
            faces.append(_face(surface, loops, same_sense))
        except (StepError, RenderError, ValueError, IndexError) as exc:
            if hasattr(exc, "keyword"):
                reason = str(exc.keyword)
            else:
                reason = (
                    str(exc) if isinstance(exc, RenderError) else type(exc).__name__
                )
            failed[reason] += 1
            starts, _ = _segments(loops)
            if len(starts):
                # The surface may bulge anywhere near its bounds.
                lo, hi = starts.min(axis=0), starts.max(axis=0)
                pad = float(np.linalg.norm(hi - lo))
                blocked.append((lo - pad, hi + pad))
            else:
                unreadable = True
    boxes = [(f.lo, f.hi) for f in faces] + blocked
    box_lo: FloatArray = np.zeros(3)
    box_hi: FloatArray = np.zeros(3)
    if boxes:
        box_lo = np.vstack([b[0] for b in boxes]).min(axis=0)
        box_hi = np.vstack([b[1] for b in boxes]).max(axis=0)
    else:
        unreadable = True
    starts, ends = (
        (
            np.concatenate([f.starts for f in faces]),
            np.concatenate([f.ends for f in faces]),
        )
        if faces
        else (np.empty((0, 3)), np.empty((0, 3)))
    )
    return _Solid(
        faces,
        np.array([f.lo for f in faces]).reshape(-1, 3),
        np.array([f.hi for f in faces]).reshape(-1, 3),
        np.array([b[0] for b in blocked]).reshape(-1, 3),
        np.array([b[1] for b in blocked]).reshape(-1, 3),
        starts,
        ends,
        box_lo,
        box_hi,
        float(np.linalg.norm(box_hi - box_lo)) or 1.0,
        unreadable,
    )


# --------------------------------------------------------------------------
# A ray and a surface
# --------------------------------------------------------------------------
def _quadratic(a: float, b: float, c: float) -> list[float]:
    """Real roots of `a t² + b t + c` (a linear equation when `a` vanishes)."""
    if abs(a) <= 1e-12 * (abs(b) + abs(c)):
        return [-c / b] if b != 0.0 else []
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    return [q / a, c / q] if q != 0.0 else [0.0]


def _quartic(coeffs: Sequence[float]) -> list[float]:
    """Real roots of a monic quartic, polished by Newton's method."""
    poly = np.array(coeffs, dtype=np.float64)
    roots = np.roots(poly)
    real = roots.real[np.abs(roots.imag) <= 1e-6]
    deriv = np.polyder(poly)
    for _ in range(3):
        slope = np.polyval(deriv, real)
        step = np.where(
            slope != 0.0,
            np.polyval(poly, real) / np.where(slope != 0.0, slope, 1.0),
            0.0,
        )
        real = real - step
    return [float(t) for t in real]


def _local_ray(
    frame_surface: Plane | Cylinder | Cone | Sphere | Torus,
    o: FloatArray,
    d: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    f = frame_surface.frame
    return f.to_local(o[None, :])[0], np.array([d @ f.x, d @ f.y, d @ f.z])


def _analytic(
    surface: Surface, o: FloatArray, d: FloatArray, scale: float
) -> list[float] | None:
    """Ray parameters where a unit ray meets an elementary surface (None: not one)."""
    match surface:
        case Plane():
            q, e = _local_ray(surface, o, d)
            return [-q[2] / e[2]] if abs(e[2]) > 1e-15 else []
        case Cylinder():
            q, e = _local_ray(surface, o, d)
            r = surface.radius
            q = q / r
            ts = _quadratic(
                e[0] ** 2 + e[1] ** 2,
                2.0 * (q[0] * e[0] + q[1] * e[1]),
                q[0] ** 2 + q[1] ** 2 - 1.0,
            )
            return [t * r for t in ts]
        case Cone():
            q, e = _local_ray(surface, o, d)
            q = q / scale
            k, r = surface.tan, surface.radius / scale
            w = r + q[2] * k  # the radius at the ray's origin
            ts = _quadratic(
                e[0] ** 2 + e[1] ** 2 - (e[2] * k) ** 2,
                2.0 * (q[0] * e[0] + q[1] * e[1] - w * e[2] * k),
                q[0] ** 2 + q[1] ** 2 - w * w,
            )
            return [t * scale for t in ts]
        case Sphere():
            q, e = _local_ray(surface, o, d)
            r = surface.radius
            q = q / r
            return [
                t * r for t in _quadratic(1.0, 2.0 * float(q @ e), float(q @ q) - 1.0)
            ]
        case Torus():
            q, e = _local_ray(surface, o, d)
            s = abs(surface.major) + abs(surface.minor)
            q = q / s
            big, small = surface.major / s, surface.minor / s
            m = float(q @ e)
            k = float(q @ q) + big * big - small * small
            a2 = e[0] ** 2 + e[1] ** 2
            b2 = 2.0 * (q[0] * e[0] + q[1] * e[1])
            c2 = q[0] ** 2 + q[1] ** 2
            four = 4.0 * big * big
            ts = _quartic(
                [
                    1.0,
                    4.0 * m,
                    4.0 * m * m + 2.0 * k - four * a2,
                    4.0 * m * k - four * b2,
                    k * k - four * c2,
                ]
            )
            return [t * s for t in ts]
    return None


def _perpendicular(d: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Two unit vectors completing `d` to an orthonormal basis."""
    helper = np.eye(3)[int(np.argmin(np.abs(d)))]
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _newton(
    face: _Face, o: FloatArray, d: FloatArray, scale: float
) -> tuple[FloatArray, FloatArray]:
    """Where a ray meets a free-form surface: `(t, uv)`, from a grid of starts."""
    s = face.surface
    u0, u1, v0, v1 = face.box
    gu, gv = np.meshgrid(np.linspace(u0, u1, _STARTS), np.linspace(v0, v1, _STARTS))
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
    e1, e2 = _perpendicular(d)
    du0, du1, dv0, dv1 = s.domain()
    reach = np.array([max(u1 - u0, 1e-12), max(v1 - v0, 1e-12)]) * 0.5
    hu, hv = s.steps()
    # A start stops when its step is this small (it stays where it is).
    still = reach * 1e-13
    live = np.arange(len(uv))
    for _ in range(_NEWTON):
        if not len(live):
            break
        u, v = uv[live, 0], uv[live, 1]
        # The point and the derivatives' stencil (as `Surface.derivatives`),
        # in one call: on small batches the call costs more than the points.
        stencil = s.evaluate(
            np.concatenate([u, u + hu, u - hu, u, u]),
            np.concatenate([v, v, v, v + hv, v - hv]),
        ).reshape(5, len(live), 3)
        p = stencil[0] - o
        su = (stencil[1] - stencil[2]) / (2 * hu)
        sv = (stencil[3] - stencil[4]) / (2 * hv)
        f1, f2 = p @ e1, p @ e2
        a, b, c, g = su @ e1, sv @ e1, su @ e2, sv @ e2
        det = a * g - b * c
        ok = np.abs(det) > 1e-300
        safe = np.where(ok, det, 1.0)
        step = np.stack([(g * f1 - b * f2) / safe, (a * f2 - c * f1) / safe], axis=1)
        step = np.where(ok[:, None], np.clip(step, -reach, reach), 0.0)
        moved = uv[live] - step
        if s.period_u is None:
            moved[:, 0] = np.clip(moved[:, 0], du0, du1)
        if s.period_v is None:
            moved[:, 1] = np.clip(moved[:, 1], dv0, dv1)
        uv[live] = moved
        live = live[(np.abs(step) > still).any(axis=1) & ok]
    p = s.evaluate(uv[:, 0], uv[:, 1]) - o
    miss = np.hypot(p @ e1, p @ e2)
    good = np.isfinite(miss) & (miss <= 1e-9 * scale)
    t, uv = p[good] @ d, uv[good]
    order = np.argsort(t)
    t, uv = t[order], uv[order]
    # The same meeting point, reached from several starts.
    distinct = (
        np.concatenate([[True], np.diff(t) > 1e-7 * scale])
        if len(t)
        else np.zeros(0, dtype=bool)
    )
    return t[distinct], uv[distinct]


def _meet(
    face: _Face, o: FloatArray, d: FloatArray, scale: float
) -> tuple[FloatArray, FloatArray]:
    """Where a unit ray meets the face's surface: `(t, uv)`, on the surface."""
    s = face.surface
    ts = _analytic(s, o, d, scale)
    if ts is None:
        return _newton(face, o, d, scale)
    if not ts:
        return np.empty(0), np.empty((0, 2))
    t = np.array(ts)
    pts = o + t[:, None] * d
    uv = s.invert(pts)
    back = s.evaluate(uv[:, 0], uv[:, 1])
    # Off the surface: a cone's other nappe, the rest of a degenerate torus.
    on = np.linalg.norm(back - pts, axis=1) <= 1e-7 * scale
    return t[on], uv[on]


def _shifts(x: float, period: float | None, lo: float, hi: float) -> list[float]:
    """`x` moved by whole periods into `[lo, hi]` (unmoved if not periodic)."""
    if period is None:
        return [x]
    pad = 1e-9 * period
    first = math.ceil((lo - pad - x) / period)
    last = math.floor((hi + pad - x) / period)
    return [x + k * period for k in range(first, last + 1)]


def _contains(face: _Face, uv: FloatArray) -> bool:
    """Whether surface parameters `uv` (2,) lie on the face."""
    if not face.rings:
        return True
    s = face.surface
    u0, u1, v0, v1 = face.box
    candidates = [
        (u, v)
        for u in _shifts(float(uv[0]), s.period_u, u0, u1)
        for v in _shifts(float(uv[1]), s.period_v, v0, v1)
    ]
    if not candidates:
        return False
    return bool(inside(np.array(candidates), face.rings).any())


def _distance(p: FloatArray, starts: FloatArray, ends: FloatArray) -> float:
    """Distance from `p` to the nearest segment."""
    if not len(starts):
        return math.inf
    ab = ends - starts
    length2 = (ab * ab).sum(axis=1)
    t = ((p - starts) * ab).sum(axis=1) / np.where(length2 > 0, length2, 1.0)
    nearest = starts + np.clip(t, 0.0, 1.0)[:, None] * ab
    return float(np.linalg.norm(nearest - p, axis=1).min())


def _entered(
    lo: FloatArray, hi: FloatArray, o: FloatArray, d: FloatArray, tol: float
) -> FloatArray:
    """Which boxes `(lo, hi)` (n, 3) the ray `o + t d`, `t >= -tol`, enters."""
    if not len(lo):
        return np.zeros(0, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1, t2 = (lo - o) * inv, (hi - o) * inv
        near = np.nanmax(np.minimum(t1, t2), axis=1)
        far = np.nanmin(np.maximum(t1, t2), axis=1)
    return np.asarray(far >= np.maximum(near, -tol))


# --------------------------------------------------------------------------
# The classifier
# --------------------------------------------------------------------------
@dataclass(slots=True)
class _Placed:
    index: int  # in Scene.bodies
    solid: _Solid
    inverse: FloatArray  # model -> item coordinates (4x4)
    local: float  # item lengths per model length


class MaterialClassifier:
    """Classifies points of space against the B-rep solids of a scene.

    Args:
        scene: A scene built by `build_scene` (its bodies keep their items).
        tolerance: How close to a face or an edge a point is on the boundary
            (model units; default a ten-millionth of the model's size).
        edge_sag: Accuracy of the sampled face bounds (model units; default
            a millionth of the model's size). Rays meeting a face within
            `margin` = max(100 `edge_sag`, 10 `tolerance`) of its bounds are
            cast again.
        seed: Seeds the ray directions (with the point's coordinates).

    Attributes:
        tolerance: As given, or the default.
        edge_sag: As given, or the default.
        margin: See `edge_sag`.
        failed: Faces that could not be read, by reason.
        skipped: Bodies that are not B-rep solids, by entity type.

    Raises:
        ValueError: If `tolerance` or `edge_sag` is not positive.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        tolerance: float | None = None,
        edge_sag: float | None = None,
        seed: int = 0,
    ) -> None:
        lo, hi = scene.bounds()
        size = float(np.linalg.norm(hi - lo)) or 1.0
        self.tolerance = size * 1e-7 if tolerance is None else tolerance
        self.edge_sag = size * 1e-6 if edge_sag is None else edge_sag
        if not (self.tolerance > 0.0 and self.edge_sag > 0.0):
            raise ValueError("the tolerance and the edge sag must be positive")
        self.margin = max(100.0 * self.edge_sag, 10.0 * self.tolerance)
        self.seed = seed
        self.failed: Counter[str] = Counter()
        self.skipped: Counter[str] = Counter()
        self._placed: list[_Placed] = []
        # Solids that are not B-reps: their bounds, where nothing is decided.
        self._opaque: list[tuple[FloatArray, FloatArray]] = []
        tessellators: dict[float, BrepTessellator] = {}
        solids: dict[tuple[int, float], _Solid] = {}
        for index, body in enumerate(scene.bodies):
            item = body.item
            if item is None or not any(item.has_type(k) for k in SOLID_ROOTS):
                self.skipped[body.kind if item is None else kind(item)] += 1
                bounds = body.mesh.bounds()
                if body.closed and bounds is not None:
                    self._opaque.append(bounds)
                continue
            matrix = body.matrix
            local = abs(float(np.linalg.det(matrix[:3, :3]))) ** (-1.0 / 3.0)
            key = (item.id, body.angle_unit)
            if key not in solids:
                if body.angle_unit not in tessellators:
                    accuracy = Tolerance(self.edge_sag * local, math.radians(2.0), 4096)
                    tessellators[body.angle_unit] = BrepTessellator(
                        accuracy, body.angle_unit
                    )
                solids[key] = _read_solid(
                    item, tessellators[body.angle_unit], self.failed
                )
            self._placed.append(
                _Placed(index, solids[key], np.linalg.inv(matrix), local)
            )

    @property
    def solids(self) -> int:
        """How many placed B-rep solids are classified against."""
        return len(self._placed)

    def classify(self, point: Sequence[float] | FloatArray) -> Classification:
        """Where `point` (model coordinates) is (see the module).

        Raises:
            ValueError: If `point` is not three finite coordinates.
        """
        p = np.asarray(point, dtype=np.float64).reshape(-1)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("a point is three finite coordinates")
        words = np.frombuffer(p.tobytes(), dtype=np.uint32)
        rng = np.random.default_rng([self.seed, *(int(w) for w in words)])
        holding: list[int] = []
        states: list[State] = []
        rays = rejected = 0
        for placed in self._placed:
            q = placed.inverse[:3, :3] @ p + placed.inverse[:3, 3]
            state, r, j = self._solid(placed, q, rng)
            rays, rejected = rays + r, rejected + j
            states.append(state)
            if state in ("inside", "boundary"):
                holding.append(placed.index)
        if "inside" in states:
            final: State = "inside"
        elif "boundary" in states:
            final = "boundary"
        elif "unknown" in states:
            final = "unknown"
        elif any(
            (p >= lo - self.tolerance).all() and (p <= hi + self.tolerance).all()
            for lo, hi in self._opaque
        ):
            final = "unknown"  # possibly inside a solid that is not a B-rep
        else:
            final = "outside"
        return Classification(final, tuple(holding), rays, rejected)

    def holds(self, index: int) -> bool:
        """Whether `scene.bodies[index]` is one of the classified solids."""
        return any(p.index == index for p in self._placed)

    def side(self, index: int, point: Sequence[float] | FloatArray) -> State:
        """Where `point` (model coordinates) is relative to one body's solid.

        Other solids are ignored: a point on this body's face that another
        body overlaps is still on its boundary. `"unknown"` if the body is
        not a classified solid.
        """
        p = np.asarray(point, dtype=np.float64).reshape(-1)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("a point is three finite coordinates")
        placed = next((x for x in self._placed if x.index == index), None)
        if placed is None:
            return "unknown"
        words = np.frombuffer(p.tobytes(), dtype=np.uint32)
        rng = np.random.default_rng([self.seed, *(int(w) for w in words)])
        q = placed.inverse[:3, :3] @ p + placed.inverse[:3, 3]
        return self._solid(placed, q, rng)[0]

    def facing(
        self,
        index: int,
        point: Sequence[float] | FloatArray,
        vector: Sequence[float] | FloatArray,
        step: float,
    ) -> Facing | None:
        """Whether `vector` at `point`, on a face of body `index`, leaves it.

        A point `step` ahead along the unit `vector` must be outside the
        body's solid and one `step` behind inside it (`"out"`), or the other
        way round (`"in"`). Where both land on the same side (material thinner
        than the step) the step is halved, down to 20 times the tolerance.
        None when it cannot be told: a point is on the boundary or unknown.
        """
        p = np.asarray(point, dtype=np.float64).reshape(-1)
        v = np.asarray(vector, dtype=np.float64).reshape(-1)
        floor = 20.0 * self.tolerance
        while step >= floor:
            ahead, behind = (
                self.side(index, p + step * v),
                self.side(index, p - step * v),
            )
            if ahead == behind and ahead in ("inside", "outside"):
                step /= 2.0
                continue
            if (ahead, behind) == ("outside", "inside"):
                return "out"
            if (ahead, behind) == ("inside", "outside"):
                return "in"
            return None
        return None

    def classify_many(
        self, points: Iterable[Sequence[float]] | FloatArray
    ) -> list[Classification]:
        """`classify` for each of `points`."""
        return [
            self.classify(p)
            for p in np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ]

    def states(self, points: Iterable[Sequence[float]] | FloatArray) -> list[State]:
        """Just the state of each of `points`."""
        return [c.state for c in self.classify_many(points)]

    # ------------------------------------------------------------ one solid
    def _solid(
        self, placed: _Placed, q: FloatArray, rng: np.random.Generator
    ) -> tuple[State, int, int]:
        solid = placed.solid
        tol = self.tolerance * placed.local
        if (q < solid.box_lo - tol).any() or (q > solid.box_hi + tol).any():
            return "outside", 0, 0
        if solid.unreadable:
            return "unknown", 0, 0
        sag = self.edge_sag * placed.local
        if _distance(q, solid.starts, solid.ends) <= tol + sag:
            return "boundary", 0, 0
        margin = self.margin * placed.local
        votes: list[int] = []
        rejected = 0
        for _ in range(_ATTEMPTS):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            result = self._cast(solid, q, d, tol, margin)
            if result == "boundary":
                return "boundary", len(votes), rejected
            if result == "reject":
                rejected += 1
                continue
            votes.append(result % 2)
            if len(votes) >= _VOTES and (
                len(set(votes)) == 1 or len(votes) >= _MAX_VOTES
            ):
                break
        if not votes or 2 * sum(votes) == len(votes):
            return "unknown", len(votes), rejected
        return (
            ("inside" if 2 * sum(votes) > len(votes) else "outside"),
            len(votes),
            rejected,
        )

    @staticmethod
    def _cast(
        solid: _Solid, o: FloatArray, d: FloatArray, tol: float, margin: float
    ) -> _Cast:
        """Crossings of the ray `o + t d`, `t > 0`, or why it cannot be used."""
        if _entered(solid.blocked_lo, solid.blocked_hi, o, d, tol).any():
            return "reject"
        crossings = 0
        for i in np.flatnonzero(_entered(solid.lo, solid.hi, o, d, tol)):
            face = solid.faces[i]
            ts, uvs = _meet(face, o, d, solid.scale)
            for t, uv in zip(ts.tolist(), uvs, strict=True):
                normal = face.surface.normals(uv[:1], uv[1:])[0]
                cos = abs(float(normal @ d))
                member = _contains(face, uv)
                if member and (
                    abs(t) <= tol or (cos >= GRAZING and abs(t) * cos <= tol)
                ):
                    return "boundary"
                if t < 0.0:
                    continue
                if _distance(o + t * d, face.starts, face.ends) < margin:
                    return "reject"
                if not member:
                    continue
                if cos < GRAZING:  # grazing, or a pole or an apex (no normal)
                    return "reject"
                crossings += 1
        return crossings
