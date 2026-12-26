"""Vectorised (rational) B-spline evaluation (The NURBS Book, A2.1/A2.2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .errors import RenderError
from .geometry import FloatArray, IntArray


def expand_knots(multiplicities: Sequence[int], knots: Sequence[float]) -> FloatArray:
    """Expand STEP's (multiplicities, distinct knots) pair into a knot vector.

    Raises:
        RenderError: If the two lists differ in length.
    """
    if len(multiplicities) != len(knots):
        raise RenderError("knot multiplicities and knots differ in length")
    return np.repeat(np.asarray(knots, dtype=np.float64), np.asarray(multiplicities))


def file_knots(
    degree: int,
    n_ctrl: int,
    multiplicities: Sequence[int],
    knots: Sequence[float],
) -> FloatArray:
    """The knot vector of a B-spline entity's own knots, checked first.

    The multiplicities come from the file, so they are checked before the
    vector is built: one multiplicity of 2e9 would otherwise allocate 16 GB.
    ISO 10303-42 (b_spline_curve_with_knots, constraints_param_b_spline) asks
    for a degree of at least 1, more control points than the degree,
    multiplicities of at least 1 adding up to `n_ctrl + degree + 1`, and
    distinct, increasing (here also finite) knots.

    Raises:
        RenderError: If any of that does not hold.
    """
    if degree < 1 or n_ctrl <= degree:
        raise RenderError(f"{n_ctrl} control points do not fit degree {degree}")
    if len(multiplicities) != len(knots):
        raise RenderError("knot multiplicities and knots differ in length")
    if any(m < 1 for m in multiplicities):
        raise RenderError("a knot multiplicity is below 1")
    if sum(multiplicities) != n_ctrl + degree + 1:
        raise RenderError(
            f"knot multiplicities add up to {sum(multiplicities)}, "
            f"not {n_ctrl + degree + 1} ({n_ctrl} control points, degree {degree})"
        )
    values = np.asarray(knots, dtype=np.float64)
    if not np.isfinite(values).all() or (np.diff(values) <= 0.0).any():
        raise RenderError("the knots are not finite and increasing")
    return expand_knots(multiplicities, knots)


def default_knots(form: str, degree: int, n_ctrl: int) -> FloatArray:
    """The knot vector of a B-spline whose entity carries none (ISO 10303-42).

    Args:
        form: `"UNIFORM"`, `"QUASI_UNIFORM"` or `"BEZIER"` (piecewise).
        degree: The degree.
        n_ctrl: The number of control points.

    Returns:
        The expanded knot vector.

    Raises:
        RenderError: If the control points do not fit the form.
    """
    if degree < 1 or n_ctrl <= degree or (form == "BEZIER" and (n_ctrl - 1) % degree):
        raise RenderError(f"{n_ctrl} control points do not fit degree {degree}")
    if form == "UNIFORM":
        return np.arange(-degree, n_ctrl + 1, dtype=np.float64)
    inner = degree if form == "BEZIER" else 1
    spans = (n_ctrl - 1) // degree if form == "BEZIER" else n_ctrl - degree
    mults = [degree + 1, *[inner] * (spans - 1), degree + 1]
    return expand_knots(mults, [float(k) for k in range(spans + 1)])


@dataclass(frozen=True, slots=True)
class Basis:
    """A B-spline basis: degree plus full knot vector.

    Attributes:
        degree: Polynomial degree `p`.
        knots: Full (expanded) knot vector of length `n_ctrl + p + 1`.
    """

    degree: int
    knots: FloatArray

    @property
    def n_ctrl(self) -> int:
        """Number of control points this basis spans."""
        return len(self.knots) - self.degree - 1

    @property
    def domain(self) -> tuple[float, float]:
        """The valid parameter interval `[U[p], U[n]]`."""
        return float(self.knots[self.degree]), float(self.knots[self.n_ctrl])

    def breakpoints(self) -> FloatArray:
        """Distinct knot values inside (and bounding) the domain."""
        lo, hi = self.domain
        k = np.unique(self.knots)
        return k[(k >= lo) & (k <= hi)]

    def evaluate(self, t: FloatArray) -> tuple[IntArray, FloatArray]:
        """Evaluate the non-zero basis functions at each parameter.

        Args:
            t: Parameters, shape (m,). Values are clamped into the domain.

        Returns:
            `(span, N)` where `span` (m,) is the knot span index and `N`
            (m, p + 1) holds `N[span - p + j]` for j = 0..p.
        """
        span, table = self._functions(t, 0)
        return span, table[-1]

    def derivatives(self, t: FloatArray) -> tuple[IntArray, FloatArray, FloatArray]:
        """`evaluate`'s `(span, N)` and the functions' first derivatives `N'`."""
        span, (n, d) = self.all_derivatives(t, 1)
        return span, n, d

    def all_derivatives(
        self, t: FloatArray, order: int
    ) -> tuple[IntArray, list[FloatArray]]:
        """`(span, [N, N', ..., N^(order)])`, each like `evaluate`'s `N`."""
        span, table = self._functions(t, order)
        return span, [
            self._derived(span, table, self.degree, k) for k in range(order + 1)
        ]

    def _derived(
        self, span: IntArray, table: list[FloatArray], degree: int, order: int
    ) -> FloatArray:
        """The `order`-th derivatives of the degree-`degree` functions.

        Each function of degree `k - 1` is in two of degree `k`:
        `N'(i, k) = k N(i, k-1) / (u[i+k] - u[i])
        - k N(i+1, k-1) / (u[i+k+1] - u[i+1])` (The NURBS Book, eq. 2.9).
        """
        if order > degree:
            return np.zeros((len(span), degree + 1))
        if order == 0:
            return table[degree - (self.degree - len(table) + 1)]
        lower = self._derived(span, table, degree - 1, order - 1)
        r = np.arange(degree)
        width = (
            self.knots[span[:, None] + r + 1]
            - self.knots[span[:, None] + 1 - degree + r]
        )
        share = np.divide(
            degree * lower, width, out=np.zeros_like(lower), where=width != 0.0
        )
        d = np.zeros((len(span), degree + 1))
        d[:, :degree] -= share
        d[:, 1:] += share
        return d

    def _functions(self, t: FloatArray, keep: int) -> tuple[IntArray, list[FloatArray]]:
        """`(span, [functions of degree p - keep, ..., p])`, each (m, degree + 1).

        The NURBS Book's A2.2, with its inner loop done on whole columns.
        """
        p, u = self.degree, self.knots
        lo, hi = self.domain
        t = np.clip(np.asarray(t, dtype=np.float64), lo, hi)
        span = np.searchsorted(u, t, side="right") - 1
        span = np.clip(span, p, self.n_ctrl - 1).astype(np.int64)
        m = t.shape[0]
        steps = np.arange(1, p + 1)
        # left[:, j] = t - u[span + 1 - j], right[:, j] = u[span + j] - t
        left = np.zeros((m, p + 1))
        right = np.zeros((m, p + 1))
        left[:, 1:] = t[:, None] - u[span[:, None] + 1 - steps]
        right[:, 1:] = u[span[:, None] + steps] - t[:, None]
        n = np.ones((m, 1))
        table: list[FloatArray] = [n] if keep >= p else []
        for j in range(1, p + 1):
            r_part, l_part = right[:, 1 : j + 1], left[:, j:0:-1]
            denom = r_part + l_part
            temp = np.divide(n, denom, out=np.zeros_like(n), where=denom != 0.0)
            n = np.zeros((m, j + 1))
            n[:, :j] = r_part * temp
            n[:, 1:] += l_part * temp
            if j >= p - keep:
                table.append(n)
        return span, table


def homogeneous(points: FloatArray, weights: FloatArray | None) -> FloatArray:
    """Turn control points (..., 3) and optional weights (...) into (..., 4)."""
    w = np.ones(points.shape[:-1]) if weights is None else weights
    return np.concatenate([points * w[..., None], w[..., None]], axis=-1)


def _project(h: FloatArray) -> FloatArray:
    w = h[:, 3:4]
    return h[:, :3] / np.where(w == 0.0, 1.0, w)


def curve_points(basis: Basis, ctrl: FloatArray, t: FloatArray) -> FloatArray:
    """Evaluate a curve with homogeneous control points `ctrl` (n, 4).

    Returns:
        Points (m, 3).
    """
    span, n = basis.evaluate(t)
    idx = span[:, None] - basis.degree + np.arange(basis.degree + 1)
    return _project(np.einsum("mk,mkd->md", n, ctrl[idx]))


def curve_tangents(
    basis: Basis, ctrl: FloatArray, t: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """`curve_points`' points and the exact first derivatives there.

    Returns:
        `(C, C')`, each (m, 3).
    """
    span, (n, d) = basis.all_derivatives(t, 1)
    idx = span[:, None] - basis.degree + np.arange(basis.degree + 1)
    net = ctrl[idx]
    h = np.einsum("mk,mkd->md", n, net)
    hd = np.einsum("mk,mkd->md", d, net)
    p = _project(h)
    w = np.where(h[:, 3:4] == 0.0, 1.0, h[:, 3:4])
    return p, (hd[:, :3] - p * hd[:, 3:4]) / w


def surface_points(
    bu: Basis, bv: Basis, ctrl: FloatArray, u: FloatArray, v: FloatArray
) -> FloatArray:
    """Evaluate a surface with homogeneous control net `ctrl` (nu, nv, 4).

    Returns:
        Points (m, 3) for the parameter pairs `(u[i], v[i])`.
    """
    su, nu = bu.evaluate(u)
    sv, nv = bv.evaluate(v)
    iu = su[:, None] - bu.degree + np.arange(bu.degree + 1)
    iv = sv[:, None] - bv.degree + np.arange(bv.degree + 1)
    net = ctrl[iu[:, :, None], iv[:, None, :]]
    return _project(np.einsum("mi,mj,mijd->md", nu, nv, net))


def surface_tangents(
    bu: Basis, bv: Basis, ctrl: FloatArray, u: FloatArray, v: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """`surface_points`' points and the exact partial derivatives there.

    Returns:
        `(S, S_u, S_v)`, each (m, 3).
    """
    su, nu, du = bu.derivatives(u)
    sv, nv, dv = bv.derivatives(v)
    iu = su[:, None] - bu.degree + np.arange(bu.degree + 1)
    iv = sv[:, None] - bv.degree + np.arange(bv.degree + 1)
    net = ctrl[iu[:, :, None], iv[:, None, :]]
    rows = np.einsum("mi,mijd->mjd", nu, net)
    h = np.einsum("mj,mjd->md", nv, rows)
    hu = np.einsum("mj,mjd->md", nv, np.einsum("mi,mijd->mjd", du, net))
    hv = np.einsum("mj,mjd->md", dv, rows)
    p = _project(h)
    w = np.where(h[:, 3:4] == 0.0, 1.0, h[:, 3:4])
    return p, (hu[:, :3] - p * hu[:, 3:4]) / w, (hv[:, :3] - p * hv[:, 3:4]) / w


def surface_second(
    bu: Basis, bv: Basis, ctrl: FloatArray, u: FloatArray, v: FloatArray
) -> tuple[FloatArray, ...]:
    """Points and exact first and second partial derivatives.

    Returns:
        `(S, S_u, S_v, S_uu, S_uv, S_vv)`, each (m, 3) (rational surfaces by
        the quotient rule, The NURBS Book, eq. 4.20).
    """
    su, (nu, du, ddu) = bu.all_derivatives(u, 2)
    sv, (nv, dv, ddv) = bv.all_derivatives(v, 2)
    iu = su[:, None] - bu.degree + np.arange(bu.degree + 1)
    iv = sv[:, None] - bv.degree + np.arange(bv.degree + 1)
    net = ctrl[iu[:, :, None], iv[:, None, :]]
    r0, r1, r2 = (np.einsum("mi,mijd->mjd", b, net) for b in (nu, du, ddu))

    def along(rows: FloatArray, b: FloatArray) -> FloatArray:
        out: FloatArray = np.einsum("mj,mjd->md", b, rows)
        return out

    a, au, av = along(r0, nv), along(r1, nv), along(r0, dv)
    auu, auv, avv = along(r2, nv), along(r1, dv), along(r0, ddv)
    w = np.where(a[:, 3:4] == 0.0, 1.0, a[:, 3:4])
    s = a[:, :3] / w
    wu, wv = au[:, 3:4], av[:, 3:4]
    s_u = (au[:, :3] - wu * s) / w
    s_v = (av[:, :3] - wv * s) / w
    s_uu = (auu[:, :3] - 2 * wu * s_u - auu[:, 3:4] * s) / w
    s_uv = (auv[:, :3] - wu * s_v - wv * s_u - auv[:, 3:4] * s) / w
    s_vv = (avv[:, :3] - 2 * wv * s_v - avv[:, 3:4] * s) / w
    return s, s_u, s_v, s_uu, s_uv, s_vv
