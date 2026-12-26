"""3-D curves used as edge geometry, with parameter inversion and sampling."""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from typing import Any, override

import numpy as np
from step21 import EntityInstance, Enumeration, TypedParameter

from .bspline import (
    Basis,
    curve_points,
    curve_tangents,
    default_knots,
    file_knots,
    homogeneous,
)
from .errors import RenderError, UnsupportedEntityError
from .geometry import (
    FloatArray,
    Frame,
    Tolerance,
    is_true,
    kind,
    number,
    params,
    point,
    ref,
    refs,
    vector,
)

TAU = 2.0 * math.pi

#: Curves that only wrap another (their 3D curve is what is drawn).
WRAPPERS = (
    "SURFACE_CURVE",
    "SEAM_CURVE",
    "INTERSECTION_CURVE",
    "BOUNDED_SURFACE_CURVE",
)


class Curve(ABC):
    """A parametric curve `C(t)`.

    Attributes:
        period: The parameter period of a closed periodic curve, else None.
    """

    period: float | None = None

    @abstractmethod
    def evaluate(self, t: FloatArray) -> FloatArray:
        """Points (m, 3) at parameters `t` (m,)."""

    @abstractmethod
    def domain(self) -> tuple[float, float]:
        """The natural parameter interval."""

    def tangents(self, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        """`(C, C')` at parameters `t`, each (m, 3); `C'` by central differences."""
        lo, hi = self.domain()
        h = (hi - lo) * 1e-6
        derivative = (self.evaluate(t + h) - self.evaluate(t - h)) / (2 * h)
        return self.evaluate(t), derivative

    def parameter(self, pts: FloatArray) -> FloatArray:
        """Parameters of the curve points closest to `pts` (m, 3).

        The default is a dense search followed by Newton steps (`tangents`);
        a point is done once a step no longer moves it, 12 steps at most.
        Analytic curves override it with a closed form.
        """
        lo, hi = self.domain()
        grid = np.linspace(lo, hi, 257)
        samples = self.evaluate(grid)
        d2 = ((pts[:, None, :] - samples[None, :, :]) ** 2).sum(axis=-1)
        t = grid[np.argmin(d2, axis=1)]
        still = (hi - lo) * 1e-12
        live = np.arange(len(pts))
        for _ in range(12):
            if not len(live):
                break
            c, d1 = self.tangents(t[live])
            num = ((c - pts[live]) * d1).sum(axis=1)
            den = (d1 * d1).sum(axis=1)
            new = np.clip(t[live] - num / np.where(den == 0.0, 1.0, den), lo, hi)
            moved = np.abs(new - t[live]) > still
            t[live] = new
            live = live[moved]
        return t

    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        """Parameters at which to sample `[t0, t1]` within `tol`."""
        return np.linspace(t0, t1, 33)

    def sample(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        """Points (n, 3) approximating the curve from `t0` to `t1`."""
        return self.evaluate(self.sample_parameters(t0, t1, tol))


class Line(Curve):
    """LINE: `origin + t * dir` (dir carries the VECTOR magnitude)."""

    def __init__(self, origin: FloatArray, dir_: FloatArray) -> None:
        self.origin, self.dir = origin, dir_

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        return self.origin + np.asarray(t)[:, None] * self.dir

    @override
    def domain(self) -> tuple[float, float]:
        return -1e9, 1e9

    @override
    def parameter(self, pts: FloatArray) -> FloatArray:
        return np.asarray(((pts - self.origin) @ self.dir) / (self.dir @ self.dir))

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        return np.array([t0, t1])


class Conic(Curve):
    """CIRCLE / ELLIPSE: `o + a cos t x + b sin t y` in a placement frame."""

    period = TAU

    def __init__(self, frame: Frame, a: float, b: float) -> None:
        self.frame, self.a, self.b = frame, a, b

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t)[:, None]
        f = self.frame
        return f.origin + self.a * np.cos(t) * f.x + self.b * np.sin(t) * f.y

    @override
    def domain(self) -> tuple[float, float]:
        return 0.0, TAU

    @override
    def parameter(self, pts: FloatArray) -> FloatArray:
        local = self.frame.to_local(pts)
        return np.mod(np.arctan2(local[:, 1] / self.b, local[:, 0] / self.a), TAU)

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        n = tol.segments(max(self.a, self.b), t1 - t0)
        return np.linspace(t0, t1, n + 1)


class Parabola(Curve):
    """PARABOLA: `o + f(t^2 x + 2t y)` in a placement frame."""

    def __init__(self, frame: Frame, focal: float) -> None:
        self.frame, self.focal = frame, focal

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t)[:, None]
        f = self.frame
        return f.origin + self.focal * (t * t * f.x + 2.0 * t * f.y)

    @override
    def domain(self) -> tuple[float, float]:
        return -100.0, 100.0

    @override
    def parameter(self, pts: FloatArray) -> FloatArray:
        return np.asarray(self.frame.to_local(pts)[:, 1] / (2.0 * self.focal))

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        turn = abs(math.atan(t1) - math.atan(t0))
        radius = 2.0 * abs(self.focal) * (1.0 + max(abs(t0), abs(t1)) ** 2)
        n = max(tol.segments(radius, turn), 16)
        return np.linspace(t0, t1, n + 1)


class Hyperbola(Curve):
    """HYPERBOLA: `o + a cosh t x + b sinh t y` in a placement frame."""

    def __init__(self, frame: Frame, a: float, b: float) -> None:
        self.frame, self.a, self.b = frame, a, b

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t)[:, None]
        f = self.frame
        return f.origin + self.a * np.cosh(t) * f.x + self.b * np.sinh(t) * f.y

    @override
    def domain(self) -> tuple[float, float]:
        return -10.0, 10.0

    @override
    def parameter(self, pts: FloatArray) -> FloatArray:
        return np.asarray(np.arcsinh(self.frame.to_local(pts)[:, 1] / self.b))

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        size = max(self.a, self.b) * math.cosh(max(abs(t0), abs(t1)))
        n = max(tol.segments(size, t1 - t0), 16)
        return np.linspace(t0, t1, n + 1)


class Polyline(Curve):
    """POLYLINE, parameterised 0..n-1 through its vertices."""

    def __init__(self, vertices: FloatArray) -> None:
        self.vertices = vertices

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        t = np.clip(np.asarray(t, dtype=np.float64), 0.0, len(self.vertices) - 1.0)
        i = np.minimum(np.floor(t).astype(np.int64), len(self.vertices) - 2)
        f = (t - i)[:, None]
        out: FloatArray = self.vertices[i] * (1.0 - f) + self.vertices[i + 1] * f
        return out

    @override
    def domain(self) -> tuple[float, float]:
        return 0.0, float(len(self.vertices) - 1)

    @override
    def parameter(self, pts: FloatArray) -> FloatArray:
        a, b = self.vertices[:-1], self.vertices[1:]
        ab = b - a
        len2 = np.where((ab * ab).sum(axis=1) == 0.0, 1.0, (ab * ab).sum(axis=1))
        rel = pts[:, None, :] - a[None, :, :]
        f = np.clip((rel * ab[None]).sum(axis=-1) / len2, 0.0, 1.0)
        proj = a[None] + f[..., None] * ab[None]
        d2 = ((pts[:, None, :] - proj) ** 2).sum(axis=-1)
        seg = np.argmin(d2, axis=1)
        return np.asarray(seg + f[np.arange(len(pts)), seg])

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        lo, hi = min(t0, t1), max(t0, t1)
        inner = [float(k) for k in range(math.floor(lo) + 1, math.ceil(hi))]
        ts = np.array([lo, *inner, hi])
        return ts if t0 <= t1 else ts[::-1]


class BSplineCurve(Curve):
    """B_SPLINE_CURVE (any knots), optionally rational."""

    def __init__(self, basis: Basis, ctrl: FloatArray) -> None:
        self.basis, self.ctrl = basis, ctrl

    @override
    def evaluate(self, t: FloatArray) -> FloatArray:
        return curve_points(self.basis, self.ctrl, np.asarray(t, dtype=np.float64))

    @override
    def tangents(self, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Exact, at about the cost of one `evaluate` (differences take three)."""
        return curve_tangents(self.basis, self.ctrl, np.asarray(t, dtype=np.float64))

    @override
    def domain(self) -> tuple[float, float]:
        return self.basis.domain

    @override
    def sample_parameters(self, t0: float, t1: float, tol: Tolerance) -> FloatArray:
        lo, hi = min(t0, t1), max(t0, t1)
        k = self.basis.breakpoints()
        inner = k[(k > lo) & (k < hi)]
        if self.basis.degree == 1:
            ts = np.concatenate([[lo], inner, [hi]])
            return ts if t0 <= t1 else ts[::-1]
        # Dense probe: four pieces per knot span, refined by local turning.
        cuts = np.concatenate([[lo], inner, [hi]])
        dense = np.unique(
            np.concatenate([np.linspace(a, b, 5) for a, b in itertools.pairwise(cuts)])
        )
        pts = self.evaluate(dense)
        chords = np.diff(pts, axis=0)
        lengths = np.linalg.norm(chords, axis=1)
        unit = chords / np.where(lengths == 0.0, 1.0, lengths)[:, None]
        turn = np.zeros(len(dense))
        cosines = np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1.0, 1.0)
        turn[1:-1] = np.arccos(cosines)
        out: list[FloatArray] = []
        for i in range(len(dense) - 1):
            piece_turn = 0.5 * (turn[i] + turn[i + 1])
            radius = lengths[i] / max(piece_turn, 1e-12)
            n = tol.segments(radius, piece_turn) if piece_turn > 1e-9 else 1
            out.append(np.linspace(dense[i], dense[i + 1], n + 1)[:-1])
        out.append(np.array([hi]))
        ts = np.concatenate(out)
        return ts if t0 <= t1 else ts[::-1]


# --------------------------------------------------------------------------
# Construction from STEP entities
# --------------------------------------------------------------------------
#: B-spline curves without explicit knots -> the form of their default knots.
IMPLICIT_KNOTS = {
    "BEZIER_CURVE": "BEZIER",
    "QUASI_UNIFORM_CURVE": "QUASI_UNIFORM",
    "UNIFORM_CURVE": "UNIFORM",
}


def _bspline_curve(inst: EntityInstance, keyword: str) -> BSplineCurve:
    own = params(inst, keyword)
    if inst.is_complex:
        head = params(inst, "B_SPLINE_CURVE")
    else:
        head, own = own[1:6], own[6:]
    degree, cps = int(head[0]), head[1]
    ctrl_pts = np.array([point(c) for c in refs(inst, cps)])
    weights = None
    if inst.has_type("RATIONAL_B_SPLINE_CURVE"):
        weights = np.array(
            [number(w) for w in params(inst, "RATIONAL_B_SPLINE_CURVE")[0]]
        )
    if keyword in IMPLICIT_KNOTS:
        knots = default_knots(IMPLICIT_KNOTS[keyword], degree, len(ctrl_pts))
    else:
        mults, values = [int(m) for m in own[0]], [number(x) for x in own[1]]
        knots = file_knots(degree, len(ctrl_pts), mults, values)
    return BSplineCurve(Basis(degree, knots), homogeneous(ctrl_pts, weights))


def curve_from_entity(inst: EntityInstance) -> Curve:
    """Build a `Curve` for a STEP curve entity.

    Wrappers (SURFACE_CURVE, SEAM_CURVE, INTERSECTION_CURVE, TRIMMED_CURVE)
    resolve to their underlying 3-D curve; trimmed curves keep the basis
    curve's parameterisation, which is what edge vertices are matched on.

    Raises:
        UnsupportedEntityError: For curve types not handled here.
    """
    if inst.has_type("LINE"):
        p = params(inst, "LINE")
        return Line(point(ref(inst, p[1])), vector(ref(inst, p[2])))
    if inst.has_type("CIRCLE"):
        p = params(inst, "CIRCLE")
        r = number(p[2])
        return Conic(Frame.from_entity(ref(inst, p[1])), r, r)
    if inst.has_type("ELLIPSE"):
        p = params(inst, "ELLIPSE")
        return Conic(Frame.from_entity(ref(inst, p[1])), number(p[2]), number(p[3]))
    if inst.has_type("PARABOLA"):
        p = params(inst, "PARABOLA")
        return Parabola(Frame.from_entity(ref(inst, p[1])), number(p[2]))
    if inst.has_type("HYPERBOLA"):
        p = params(inst, "HYPERBOLA")
        return Hyperbola(Frame.from_entity(ref(inst, p[1])), number(p[2]), number(p[3]))
    for spline in ("B_SPLINE_CURVE_WITH_KNOTS", *IMPLICIT_KNOTS):
        if inst.has_type(spline):
            return _bspline_curve(inst, spline)
    if inst.has_type("POLYLINE"):
        pts = np.array([point(c) for c in refs(inst, params(inst, "POLYLINE")[1])])
        return Polyline(pts)
    for wrapper in WRAPPERS:
        if inst.has_type(wrapper):
            return curve_from_entity(ref(inst, params(inst, wrapper)[1]))
    if inst.has_type("TRIMMED_CURVE"):
        return curve_from_entity(ref(inst, params(inst, "TRIMMED_CURVE")[1]))
    raise UnsupportedEntityError(kind(inst))


def trim_range(item: EntityInstance, angle_unit: float) -> tuple[Curve, float, float]:
    """`(basis curve, start, end)` of a TRIMMED_CURVE, in its sense.

    Args:
        item: The TRIMMED_CURVE.
        angle_unit: Radians per plane-angle unit (conics are trimmed by angles).

    Raises:
        RenderError: For malformed trims.
    """
    # (basis_curve, trim_1, trim_2, sense_agreement, master_representation)
    p = params(item, "TRIMMED_CURVE")[-5:]
    trims, sense = (p[1], p[2]), is_true(p[3])
    curve = curve_from_entity(ref(item, p[0]))
    by_point = isinstance(p[4], Enumeration) and p[4].name.upper() == "CARTESIAN"
    t0, t1 = (_trim(item, curve, t, angle_unit, by_point) for t in trims)
    if curve.period is not None:
        if sense and t1 <= t0:
            t1 += curve.period
        elif not sense and t1 >= t0:
            t1 -= curve.period
    return curve, t0, t1


def _trim(
    item: EntityInstance, curve: Curve, values: Any, angle_unit: float, by_point: bool
) -> float:
    """A trim's parameter: the preferred of its parameter value and point."""
    if not isinstance(values, list):
        raise RenderError(f"#{item.id}: a trim must be a set")
    found: list[float] = []
    for v in values:
        if isinstance(v, TypedParameter) and v.keyword.upper() == "PARAMETER_VALUE":
            scale = angle_unit if isinstance(curve, Conic) else 1.0
            found.append(number(v) * scale)
    for target in refs(item, values):
        if target.has_type("CARTESIAN_POINT"):
            found.append(float(curve.parameter(point(target)[None, :])[0]))
    if found:
        return found[-1 if by_point else 0]
    raise RenderError(f"#{item.id}: a trim has neither a parameter nor a point")
