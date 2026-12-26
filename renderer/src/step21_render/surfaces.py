"""Parametric surfaces used as face geometry: evaluation, inversion, grids."""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import override

import numpy as np
from step21 import EntityInstance

from .bspline import (
    Basis,
    default_knots,
    file_knots,
    homogeneous,
    surface_points,
    surface_second,
    surface_tangents,
)
from .curves import Curve, curve_from_entity
from .errors import UnsupportedEntityError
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
INF = math.inf

#: (umin, umax, vmin, vmax)
type Box = tuple[float, float, float, float]


def grid_values(lo: float, hi: float, step: float, limit: int = 512) -> FloatArray:
    """Multiples of `step` strictly inside `(lo, hi)` (at most `limit`)."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo or step <= 0:
        return np.empty(0)
    step = max(step, (hi - lo) / limit)
    margin = step * 1e-6
    first = math.floor((lo + margin) / step) + 1
    last = math.ceil((hi - margin) / step) - 1
    return np.arange(first, last + 1, dtype=np.float64) * step


def _along(g: FloatArray, a: FloatArray) -> FloatArray:
    """The Newton step `-g / a` in one parameter (0 where `a` vanishes)."""
    usable = a > 1e-300
    return np.where(usable, -g / np.where(usable, a, 1.0), 0.0)


def _largest_curvature(
    su: FloatArray, sv: FloatArray, suu: FloatArray, suv: FloatArray, svv: FloatArray
) -> FloatArray:
    """Largest absolute principal curvature from the fundamental forms (m,).

    NaN where the normal is degenerate.
    """
    n = np.cross(su, sv)
    length = np.linalg.norm(n, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = n / length[:, None]
        e, g, fm = (su * su).sum(1), (sv * sv).sum(1), (su * sv).sum(1)
        ll, m, nn = (suu * n).sum(1), (suv * n).sum(1), (svv * n).sum(1)
        den = e * g - fm * fm
        gauss = (ll * nn - m * m) / den
        mean = (e * nn - 2 * fm * m + g * ll) / (2 * den)
        spread = np.sqrt(np.maximum(mean * mean - gauss, 0.0))
        result = np.abs(mean) + spread
    degenerate = ~(length > 1e-9 * np.sqrt(e * g) + 1e-300)
    return np.where(degenerate, np.nan, result)


class Surface(ABC):
    """A parametric surface `S(u, v)`.

    Attributes:
        period_u: Period of `u` for closed surfaces, else None.
        period_v: Period of `v` for closed surfaces, else None.
        planar: True for planes (no interior refinement needed).
    """

    period_u: float | None = None
    period_v: float | None = None
    planar = False

    @abstractmethod
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        """Points (m, 3) for parameter arrays `u`, `v` (m,)."""

    @abstractmethod
    def domain(self) -> Box:
        """Parameter bounds (infinite where the surface is unbounded)."""

    @abstractmethod
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        """Interior `u` and `v` lines that refine a face spanning `box`."""

    def steps(self) -> tuple[float, float]:
        """Finite-difference steps for the two parameters."""
        return 1e-6, 1e-6

    def singular(self, uv: FloatArray) -> FloatArray:
        """Boolean mask of points where `u` is undefined (poles, apex)."""
        return np.zeros(len(uv), dtype=bool)

    def initial_guess(self, pts: FloatArray) -> FloatArray:
        """Starting parameters for `invert` (nearest point of a sample grid)."""
        u0, u1, v0, v1 = self.domain()
        mu, mv = np.meshgrid(np.linspace(u0, u1, 41), np.linspace(v0, v1, 41))
        gu, gv = mu.ravel(), mv.ravel()
        samples = self.evaluate(gu, gv)
        best = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), 256):
            chunk = pts[start : start + 256]
            d2 = ((chunk[:, None, :] - samples[None, :, :]) ** 2).sum(axis=-1)
            best[start : start + 256] = np.argmin(d2, axis=1)
        return np.stack([gu[best], gv[best]], axis=1)

    def invert(self, pts: FloatArray) -> FloatArray:
        """Parameters (m, 2) of the surface points closest to `pts` (m, 3)."""
        return self._refine(pts, self.initial_guess(pts), self.tangents)

    def tangents(
        self, u: FloatArray, v: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """`(S, S_u, S_v)`, each (m, 3)."""
        return self.evaluate(u, v), *self.derivatives(u, v)

    def _refine(
        self,
        pts: FloatArray,
        guess: FloatArray,
        tangents: Callable[
            [FloatArray, FloatArray], tuple[FloatArray, FloatArray, FloatArray]
        ],
    ) -> FloatArray:
        """Gauss-Newton steps from `guess` towards the points closest to `pts`.

        A point is done when a step no longer moves it (by a millionth of the
        finite-difference step: rounding); the rest go on, 16 steps at most.
        """
        found = np.array(guess, dtype=np.float64)
        u0, u1, v0, v1 = self.domain()
        still = 1e-6 * np.array(self.steps())
        live = np.arange(len(pts))
        for _ in range(16):
            if not len(live):
                break
            uv = found[live]
            s, su, sv = tangents(uv[:, 0], uv[:, 1])
            r = s - pts[live]
            a = (su * su).sum(1)
            b = (su * sv).sum(1)
            c = (sv * sv).sum(1)
            gu, gv = (su * r).sum(1), (sv * r).sum(1)
            det = a * c - b * b
            ok = np.abs(det) > 1e-12 * a * c
            safe = np.where(ok, det, 1.0)
            # On a collapsed side (a pole of a B-spline) one derivative
            # vanishes: step along the other alone, which leaves that side.
            du = np.where(ok, -(c * gu - b * gv) / safe, _along(gu, a))
            dv = np.where(ok, -(a * gv - b * gu) / safe, _along(gv, c))
            new = uv + np.stack([du, dv], axis=1)
            if self.period_u is None:
                new[:, 0] = np.clip(new[:, 0], u0, u1)
            if self.period_v is None:
                new[:, 1] = np.clip(new[:, 1], v0, v1)
            found[live] = new
            live = live[(np.abs(new - uv) > still).any(axis=1)]
        return found

    def derivatives(
        self, u: FloatArray, v: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Central-difference partial derivatives `(S_u, S_v)`, each (m, 3)."""
        hu, hv = self.steps()
        su = (self.evaluate(u + hu, v) - self.evaluate(u - hu, v)) / (2 * hu)
        sv = (self.evaluate(u, v + hv) - self.evaluate(u, v - hv)) / (2 * hv)
        return su, sv

    def curvature(self, u: FloatArray, v: FloatArray) -> FloatArray:
        """Largest absolute principal curvature (m,); NaN where degenerate.

        From the fundamental forms with central differences (steps a hundred
        times `steps()`, kept inside a bounded domain), so it serves every
        surface type; accurate to about a percent, which is what sampling
        needs.
        """
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        hu, hv = (100.0 * h for h in self.steps())
        u0, u1, v0, v1 = self.domain()
        if self.period_u is None and u1 - u0 > 2 * hu:
            u = np.clip(u, u0 + hu, u1 - hu)
        if self.period_v is None and v1 - v0 > 2 * hv:
            v = np.clip(v, v0 + hv, v1 - hv)
        f = self.evaluate
        p = f(u, v)
        east, west, north, south = (
            f(u + hu, v),
            f(u - hu, v),
            f(u, v + hv),
            f(u, v - hv),
        )
        su, sv = (east - west) / (2 * hu), (north - south) / (2 * hv)
        suu = (east - 2 * p + west) / (hu * hu)
        svv = (north - 2 * p + south) / (hv * hv)
        suv = (
            f(u + hu, v + hv)
            - f(u + hu, v - hv)
            - f(u - hu, v + hv)
            + f(u - hu, v - hv)
        ) / (4 * hu * hv)
        return _largest_curvature(su, sv, suu, suv, svv)

    def normals(self, u: FloatArray, v: FloatArray) -> FloatArray:
        """Unit normals `S_u x S_v` (m, 3); zero rows where degenerate."""
        su, sv = self.derivatives(u, v)
        n = np.cross(su, sv)
        length = np.linalg.norm(n, axis=1)
        scale = np.linalg.norm(su, axis=1) * np.linalg.norm(sv, axis=1)
        good = length > 1e-9 * scale + 1e-300
        return np.where(good[:, None], n / np.where(good, length, 1.0)[:, None], 0.0)


# --------------------------------------------------------------------------
# Elementary surfaces
# --------------------------------------------------------------------------
class Plane(Surface):
    """PLANE: `o + u x + v y`."""

    planar = True

    def __init__(self, frame: Frame) -> None:
        self.frame = frame

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        f = self.frame
        return f.origin + np.asarray(u)[:, None] * f.x + np.asarray(v)[:, None] * f.y

    @override
    def domain(self) -> Box:
        return -INF, INF, -INF, INF

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        return self.frame.to_local(pts)[:, :2]

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        return np.empty(0), np.empty(0)

    @override
    def normals(self, u: FloatArray, v: FloatArray) -> FloatArray:
        return np.tile(self.frame.z, (len(np.asarray(u)), 1))


class Cylinder(Surface):
    """CYLINDRICAL_SURFACE: `o + r(cos u x + sin u y) + v z`."""

    period_u = TAU

    def __init__(self, frame: Frame, radius: float) -> None:
        self.frame, self.radius = frame, radius

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        f, u, v = self.frame, np.asarray(u)[:, None], np.asarray(v)[:, None]
        return f.origin + self.radius * (np.cos(u) * f.x + np.sin(u) * f.y) + v * f.z

    @override
    def domain(self) -> Box:
        return 0.0, TAU, -INF, INF

    @override
    def steps(self) -> tuple[float, float]:
        return 1e-6, 1e-6 * max(self.radius, 1e-3)

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        local = self.frame.to_local(pts)
        return np.stack([np.arctan2(local[:, 1], local[:, 0]), local[:, 2]], axis=1)

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        return grid_values(box[0], box[1], tol.angle_step(self.radius)), np.empty(0)


class Cone(Surface):
    """CONICAL_SURFACE: `o + (r + v tan a)(cos u x + sin u y) + v z`."""

    period_u = TAU

    def __init__(self, frame: Frame, radius: float, semi_angle: float) -> None:
        self.frame, self.radius = frame, radius
        self.tan = math.tan(semi_angle)

    def _r(self, v: FloatArray) -> FloatArray:
        return self.radius + np.asarray(v) * self.tan

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        f = self.frame
        r = self._r(v)[:, None]
        u = np.asarray(u)[:, None]
        return (
            f.origin
            + r * (np.cos(u) * f.x + np.sin(u) * f.y)
            + np.asarray(v)[:, None] * f.z
        )

    @override
    def domain(self) -> Box:
        if self.tan == 0.0:
            return 0.0, TAU, -INF, INF
        apex = -self.radius / self.tan
        return (0.0, TAU, apex, INF) if self.tan > 0 else (0.0, TAU, -INF, apex)

    @override
    def steps(self) -> tuple[float, float]:
        return 1e-6, 1e-6 * max(self.radius, 1e-3)

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        local = self.frame.to_local(pts)
        return np.stack([np.arctan2(local[:, 1], local[:, 0]), local[:, 2]], axis=1)

    @override
    def singular(self, uv: FloatArray) -> FloatArray:
        scale = max(abs(self.radius), 1e-3)
        return np.asarray(np.abs(self._r(uv[:, 1])) < 1e-7 * scale)

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        rmax = float(np.max(np.abs(self._r(np.array([box[2], box[3]])))))
        return grid_values(box[0], box[1], tol.angle_step(rmax)), np.empty(0)


class Sphere(Surface):
    """SPHERICAL_SURFACE: `o + R cos v (cos u x + sin u y) + R sin v z`."""

    period_u = TAU

    def __init__(self, frame: Frame, radius: float) -> None:
        self.frame, self.radius = frame, radius

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        f, u, v = self.frame, np.asarray(u)[:, None], np.asarray(v)[:, None]
        ring = np.cos(u) * f.x + np.sin(u) * f.y
        return f.origin + self.radius * (np.cos(v) * ring + np.sin(v) * f.z)

    @override
    def domain(self) -> Box:
        return 0.0, TAU, -math.pi / 2, math.pi / 2

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        local = self.frame.to_local(pts)
        rho = np.hypot(local[:, 0], local[:, 1])
        return np.stack(
            [np.arctan2(local[:, 1], local[:, 0]), np.arctan2(local[:, 2], rho)], axis=1
        )

    @override
    def singular(self, uv: FloatArray) -> FloatArray:
        return np.asarray(np.abs(np.abs(uv[:, 1]) - math.pi / 2) < 1e-6)

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        step = tol.angle_step(self.radius)
        return grid_values(box[0], box[1], step), grid_values(box[2], box[3], step)


class Torus(Surface):
    """TOROIDAL_SURFACE: `o + (R + r cos v)(cos u x + sin u y) + r sin v z`."""

    period_u = TAU
    period_v: float | None = TAU

    def __init__(self, frame: Frame, major: float, minor: float) -> None:
        self.frame, self.major, self.minor = frame, major, minor

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        f, u, v = self.frame, np.asarray(u)[:, None], np.asarray(v)[:, None]
        ring = np.cos(u) * f.x + np.sin(u) * f.y
        return (
            f.origin
            + (self.major + self.minor * np.cos(v)) * ring
            + (self.minor * np.sin(v) * f.z)
        )

    @override
    def domain(self) -> Box:
        return 0.0, TAU, 0.0, TAU

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        local = self.frame.to_local(pts)
        u = np.arctan2(local[:, 1], local[:, 0])
        radial = np.hypot(local[:, 0], local[:, 1]) - self.major
        return np.stack([u, np.arctan2(local[:, 2], radial)], axis=1)

    @override
    def singular(self, uv: FloatArray) -> FloatArray:
        if self.major > self.minor:
            return np.zeros(len(uv), dtype=bool)
        ring = self.major + self.minor * np.cos(uv[:, 1])
        return np.asarray(np.abs(ring) < 1e-7 * max(self.minor, 1e-3))

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        return (
            grid_values(box[0], box[1], tol.angle_step(self.major + self.minor)),
            grid_values(box[2], box[3], tol.angle_step(self.minor)),
        )


class DegenerateTorus(Torus):
    """DEGENERATE_TOROIDAL_SURFACE: the part of a spindle torus between its apexes.

    The apple (outer) part for a positive major radius, the lemon (inner) part
    for a negative one; `v` runs from apex to apex, so it is not periodic.
    """

    period_v = None

    @override
    def domain(self) -> Box:
        phi = math.acos(max(-1.0, min(1.0, -self.major / self.minor)))
        return 0.0, TAU, -phi, phi


# --------------------------------------------------------------------------
# Free-form and swept surfaces
# --------------------------------------------------------------------------
def _turning(net: FloatArray) -> tuple[float, float]:
    """Max turning angle and length along axis 0 of a control net (n, k, 3)."""
    legs = np.diff(net, axis=0)
    lengths = np.linalg.norm(legs, axis=-1)
    unit = legs / np.where(lengths == 0.0, 1.0, lengths)[..., None]
    cos = np.clip((unit[:-1] * unit[1:]).sum(-1), -1.0, 1.0)
    turn = np.arccos(cos).sum(axis=0) if len(cos) else np.zeros(net.shape[1])
    return float(turn.max(initial=0.0)), float(lengths.sum(axis=0).max(initial=0.0))


class BSplineSurface(Surface):
    """B_SPLINE_SURFACE (any knots), optionally rational."""

    def __init__(self, bu: Basis, bv: Basis, ctrl: FloatArray) -> None:
        self.bu, self.bv, self.ctrl = bu, bv, ctrl
        pts = ctrl[..., :3] / ctrl[..., 3:4]
        scale = float(np.ptp(pts.reshape(-1, 3), axis=0).max()) or 1.0
        # Closed directions are detected by evaluation: clamped closed splines
        # repeat the first control row, periodic (unclamped) ones wrap p rows.
        (u0, u1), (v0, v1) = bu.domain, bv.domain
        probe_u, probe_v = np.linspace(u0, u1, 9), np.linspace(v0, v1, 9)
        gap_u = surface_points(bu, bv, ctrl, np.full(9, u0), probe_v) - surface_points(
            bu, bv, ctrl, np.full(9, u1), probe_v
        )
        gap_v = surface_points(bu, bv, ctrl, probe_u, np.full(9, v0)) - surface_points(
            bu, bv, ctrl, probe_u, np.full(9, v1)
        )
        if np.abs(gap_u).max() < 1e-7 * scale:
            self.period_u = u1 - u0
        if np.abs(gap_v).max() < 1e-7 * scale:
            self.period_v = v1 - v0
        self._scale = scale
        # The sample grid `initial_guess` starts from (made when first needed).
        self._grid: tuple[FloatArray, FloatArray, FloatArray] | None = None
        self._turn_u = _turning(pts)
        self._turn_v = _turning(pts.transpose(1, 0, 2))

    def _wrap(self, t: FloatArray, basis: Basis, period: float | None) -> FloatArray:
        if period is None:
            return np.asarray(t, dtype=np.float64)
        lo = basis.domain[0]
        return lo + np.mod(np.asarray(t, dtype=np.float64) - lo, period)

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        u = self._wrap(u, self.bu, self.period_u)
        v = self._wrap(v, self.bv, self.period_v)
        return surface_points(self.bu, self.bv, self.ctrl, u, v)

    @override
    def tangents(
        self, u: FloatArray, v: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Exact, at about the cost of two `evaluate`s (differences take five).

        A derivative that is only rounding (a side collapsed to a pole) is 0.
        """
        s, su, sv = surface_tangents(
            self.bu,
            self.bv,
            self.ctrl,
            self._wrap(u, self.bu, self.period_u),
            self._wrap(v, self.bv, self.period_v),
        )
        (u0, u1), (v0, v1) = self.bu.domain, self.bv.domain
        for d, span in ((su, u1 - u0), (sv, v1 - v0)):
            d[np.linalg.norm(d, axis=1) * span < 1e-10 * self._scale] = 0.0
        return s, su, sv

    @override
    def invert(self, pts: FloatArray) -> FloatArray:
        """As `Surface.invert`, trying points that met a pole again.

        From a pole, where every parameter along the collapsed side is the
        same point, the exact derivatives cannot tell which way the point
        lies; differences reach past the pole and often can. Whichever
        result is closer is kept.
        """
        guess = self.initial_guess(pts)
        uv = self._refine(pts, guess, self.tangents)
        s, su, sv = self.tangents(uv[:, 0], uv[:, 1])
        gap = np.linalg.norm(s - pts, axis=1)
        _, gu, gv = self.tangents(guess[:, 0], guess[:, 1])
        pole = np.zeros(len(pts), dtype=bool)
        for d in (su, sv, gu, gv):
            pole |= ~d.any(axis=1)
        off = np.flatnonzero(pole & (gap > 1e-9 * self._scale))
        if len(off):
            again = self._refine(pts[off], guess[off], super().tangents)
            there = self.evaluate(again[:, 0], again[:, 1])
            closer = np.linalg.norm(there - pts[off], axis=1) < gap[off]
            uv[off[closer]] = again[closer]
        return uv

    @override
    def curvature(self, u: FloatArray, v: FloatArray) -> FloatArray:
        """Exact, from the basis' second derivatives.

        At the points `Surface.curvature` uses: as far inside a bounded
        domain, so off a collapsed side.
        """
        hu, hv = (100.0 * h for h in self.steps())
        (u0, u1), (v0, v1) = self.bu.domain, self.bv.domain
        u = self._wrap(u, self.bu, self.period_u)
        v = self._wrap(v, self.bv, self.period_v)
        if self.period_u is None and u1 - u0 > 2 * hu:
            u = np.clip(u, u0 + hu, u1 - hu)
        if self.period_v is None and v1 - v0 > 2 * hv:
            v = np.clip(v, v0 + hv, v1 - hv)
        _, su, sv, suu, suv, svv = surface_second(self.bu, self.bv, self.ctrl, u, v)
        return _largest_curvature(su, sv, suu, suv, svv)

    @override
    def domain(self) -> Box:
        return (*self.bu.domain, *self.bv.domain)

    @override
    def steps(self) -> tuple[float, float]:
        (u0, u1), (v0, v1) = self.bu.domain, self.bv.domain
        return 1e-6 * (u1 - u0 or 1.0), 1e-6 * (v1 - v0 or 1.0)

    @override
    def initial_guess(self, pts: FloatArray) -> FloatArray:
        def axis(basis: Basis) -> FloatArray:
            k = basis.breakpoints()
            per = max(2, min(8, 48 // max(len(k) - 1, 1)))
            vals = [np.linspace(a, b, per + 1)[:-1] for a, b in itertools.pairwise(k)]
            return np.concatenate([*vals, k[-1:]])

        if self._grid is None:
            mu, mv = np.meshgrid(axis(self.bu), axis(self.bv))
            gu, gv = mu.ravel(), mv.ravel()
            self._grid = gu, gv, self.evaluate(gu, gv)
        gu, gv, samples = self._grid
        best = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), 256):
            chunk = pts[start : start + 256]
            d2 = ((chunk[:, None, :] - samples[None, :, :]) ** 2).sum(axis=-1)
            best[start : start + 256] = np.argmin(d2, axis=1)
        return np.stack([gu[best], gv[best]], axis=1)

    def _lines(
        self,
        basis: Basis,
        turn: tuple[float, float],
        lo: float,
        hi: float,
        tol: Tolerance,
    ) -> FloatArray:
        k = basis.breakpoints()
        spans = max(len(k) - 1, 1)
        if basis.degree == 1:
            per = 1
        else:
            # Spread the segments the control net's turning needs over the
            # spans (at least two segments across a curved direction).
            angle, length = turn
            radius = length / max(angle, 1e-12)
            need = max(tol.segments(radius, angle), 2) if angle > 1e-9 else 1
            per = max(1, min(64, math.ceil(need / spans)))
        lines = np.concatenate(
            [np.linspace(a, b, per + 1)[:-1] for a, b in itertools.pairwise(k)]
            + [k[-1:]]
        )
        span = hi - lo
        return lines[(lines > lo + 1e-9 * span) & (lines < hi - 1e-9 * span)]

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        return (
            self._lines(self.bu, self._turn_u, box[0], box[1], tol),
            self._lines(self.bv, self._turn_v, box[2], box[3], tol),
        )


class Extrusion(Surface):
    """SURFACE_OF_LINEAR_EXTRUSION: `C(u) + v d`."""

    def __init__(self, curve: Curve, dir_: FloatArray) -> None:
        self.curve, self.dir = curve, dir_
        self.period_u = curve.period
        self._unit = dir_ / float(np.linalg.norm(dir_))

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        return self.curve.evaluate(np.asarray(u)) + np.asarray(v)[:, None] * self.dir

    @override
    def domain(self) -> Box:
        return (*self.curve.domain(), -INF, INF)

    @override
    def steps(self) -> tuple[float, float]:
        lo, hi = self.curve.domain()
        return 1e-6 * min(hi - lo, 1e6), 1e-6

    @override
    def initial_guess(self, pts: FloatArray) -> FloatArray:
        lo, hi = self.curve.domain()
        grid = np.linspace(lo, hi, 257)
        samples = self.curve.evaluate(grid)
        flat = samples - np.outer(samples @ self._unit, self._unit)
        flat_p = pts - np.outer(pts @ self._unit, self._unit)
        d2 = ((flat_p[:, None, :] - flat[None, :, :]) ** 2).sum(-1)
        u = grid[np.argmin(d2, axis=1)]
        v = ((pts - self.curve.evaluate(u)) @ self.dir) / float(self.dir @ self.dir)
        return np.stack([u, v], axis=1)

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        ts = self.curve.sample_parameters(box[0], box[1], tol)
        return ts[1:-1], np.empty(0)


class Revolution(Surface):
    """SURFACE_OF_REVOLUTION: `C(v)` rotated by `u` about an axis."""

    period_u = TAU

    def __init__(self, curve: Curve, axis: Frame) -> None:
        self.curve, self.axis = curve, axis
        self.period_v = curve.period

    @override
    def evaluate(self, u: FloatArray, v: FloatArray) -> FloatArray:
        o, a = self.axis.origin, self.axis.z
        p = self.curve.evaluate(np.asarray(v)) - o
        h = (p @ a)[:, None]
        q = p - h * a
        u = np.asarray(u)[:, None]
        return o + h * a + q * np.cos(u) + np.cross(a, q) * np.sin(u)

    @override
    def domain(self) -> Box:
        return (0.0, TAU, *self.curve.domain())

    @override
    def steps(self) -> tuple[float, float]:
        lo, hi = self.curve.domain()
        return 1e-6, 1e-6 * min(hi - lo, 1e6)

    def _cylindrical(
        self, pts: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        local = self.axis.to_local(pts)
        return (
            np.hypot(local[:, 0], local[:, 1]),
            local[:, 2],
            np.arctan2(local[:, 1], local[:, 0]),
        )

    @override
    def initial_guess(self, pts: FloatArray) -> FloatArray:
        lo, hi = self.curve.domain()
        grid = np.linspace(lo, hi, 257)
        cr, ch, ca = self._cylindrical(self.curve.evaluate(grid))
        pr, ph, pa = self._cylindrical(pts)
        d2 = (pr[:, None] - cr[None]) ** 2 + (ph[:, None] - ch[None]) ** 2
        best = np.argmin(d2, axis=1)
        return np.stack([pa - ca[best], grid[best]], axis=1)

    @override
    def singular(self, uv: FloatArray) -> FloatArray:
        r, _, _ = self._cylindrical(self.curve.evaluate(uv[:, 1]))
        return np.asarray(r < 1e-9)

    @override
    def grid_lines(self, box: Box, tol: Tolerance) -> tuple[FloatArray, FloatArray]:
        r, _, _ = self._cylindrical(self.curve.evaluate(np.linspace(box[2], box[3], 9)))
        us = grid_values(box[0], box[1], tol.angle_step(float(r.max(initial=0.0))))
        return us, self.curve.sample_parameters(box[2], box[3], tol)[1:-1]


# --------------------------------------------------------------------------
# Construction from STEP entities
# --------------------------------------------------------------------------
#: B-spline surfaces without explicit knots -> the form of their default knots.
_IMPLICIT_KNOTS = {
    "BEZIER_SURFACE": "BEZIER",
    "QUASI_UNIFORM_SURFACE": "QUASI_UNIFORM",
    "UNIFORM_SURFACE": "UNIFORM",
}


def _bspline_surface(inst: EntityInstance, keyword: str) -> BSplineSurface:
    own = params(inst, keyword)
    if inst.is_complex:
        head = params(inst, "B_SPLINE_SURFACE")
    else:
        head, own = own[1:8], own[8:]
    degrees, cps = (int(head[0]), int(head[1])), head[2]
    net = np.array([[point(c) for c in refs(inst, row)] for row in cps])
    weights = None
    if inst.has_type("RATIONAL_B_SPLINE_SURFACE"):
        rows = params(inst, "RATIONAL_B_SPLINE_SURFACE")[0]
        weights = np.array([[number(w) for w in row] for row in rows])
    bases = []
    for axis, degree in enumerate(degrees):
        if keyword in _IMPLICIT_KNOTS:
            knots = default_knots(_IMPLICIT_KNOTS[keyword], degree, net.shape[axis])
        else:
            mults = [int(m) for m in own[axis]]
            values = [number(x) for x in own[2 + axis]]
            knots = file_knots(degree, net.shape[axis], mults, values)
        bases.append(Basis(degree, knots))
    return BSplineSurface(bases[0], bases[1], homogeneous(net, weights))


def surface_from_entity(inst: EntityInstance, angle_unit: float = 1.0) -> Surface:
    """Build a `Surface` for a STEP surface entity.

    Args:
        inst: The surface instance.
        angle_unit: Radians per unit of the context's plane angle unit (for
            CONICAL_SURFACE's semi-angle).

    Returns:
        The surface.

    Raises:
        UnsupportedEntityError: For surface types not handled here.
    """
    if inst.has_type("PLANE"):
        return Plane(Frame.from_entity(ref(inst, params(inst, "PLANE")[1])))
    if inst.has_type("CYLINDRICAL_SURFACE"):
        p = params(inst, "CYLINDRICAL_SURFACE")
        return Cylinder(Frame.from_entity(ref(inst, p[1])), number(p[2]))
    if inst.has_type("CONICAL_SURFACE"):
        p = params(inst, "CONICAL_SURFACE")
        frame = Frame.from_entity(ref(inst, p[1]))
        return Cone(frame, number(p[2]), number(p[3]) * angle_unit)
    if inst.has_type("SPHERICAL_SURFACE"):
        p = params(inst, "SPHERICAL_SURFACE")
        return Sphere(Frame.from_entity(ref(inst, p[1])), number(p[2]))
    if inst.has_type("DEGENERATE_TOROIDAL_SURFACE"):
        p = params(inst, "DEGENERATE_TOROIDAL_SURFACE")
        frame = Frame.from_entity(ref(inst, p[1]))
        # The lemon is the torus of the opposite major radius (u + pi, pi - v),
        # whose normal S_u x S_v points out, as ISO 10303-42 defines it.
        major = number(p[2]) if is_true(p[4]) else -number(p[2])
        return DegenerateTorus(frame, major, number(p[3]))
    if inst.has_type("TOROIDAL_SURFACE"):
        p = params(inst, "TOROIDAL_SURFACE")
        frame = Frame.from_entity(ref(inst, p[1]))
        return Torus(frame, number(p[2]), number(p[3]))
    for spline in ("B_SPLINE_SURFACE_WITH_KNOTS", *_IMPLICIT_KNOTS):
        if inst.has_type(spline):
            return _bspline_surface(inst, spline)
    if inst.has_type("SURFACE_OF_LINEAR_EXTRUSION"):
        p = params(inst, "SURFACE_OF_LINEAR_EXTRUSION")
        return Extrusion(curve_from_entity(ref(inst, p[1])), vector(ref(inst, p[2])))
    if inst.has_type("SURFACE_OF_REVOLUTION"):
        p = params(inst, "SURFACE_OF_REVOLUTION")
        return Revolution(
            curve_from_entity(ref(inst, p[1])), Frame.from_entity(ref(inst, p[2]))
        )
    raise UnsupportedEntityError(kind(inst))
