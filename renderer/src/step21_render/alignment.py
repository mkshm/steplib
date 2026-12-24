"""Alignments: a coordinate system built by level, rotate and translate.

An alignment is a rotation `R` (3x3, orthonormal, determinant +1) and an
origin `T` in STEP coordinates (the model coordinates the scene is drawn
in). Column-vector notation throughout: a point `p` and a normal `n` in
STEP coordinates are, in the alignment,

    p' = R (p - T),    n' = R n,

so row i of `R` is the alignment's axis i in STEP coordinates; conversely
`p = Rᵀ p' + T`, the columns of `Rᵀ` being those axes. The STEP model and
its origin are never changed: an alignment only sits beside them.

`solve` builds one the way a CMM does:

1. **Level**: a chosen axis (±X/±Y/±Z) is turned onto a direction
   (`turn_onto`).
2. **Rotate**: a second axis, perpendicular to the first, is turned about
   the levelling direction onto a direction projected onto the plane
   perpendicular to it, or by an angle from the same-named STEP axis
   projected onto that plane (`angle_reference`). Either way the rotation
   is fixed by the two directions alone, not by how levelling turned.
3. **Translate**: each alignment axis gets the origin's coordinate along it
   from the centres picked for it (their mean), a typed value, or the STEP
   origin.

Rotations are Rodrigues' formula, `R = I + sin(θ) K + (1 - cos(θ)) K²`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast, get_args

import numpy as np

from .errors import RenderError
from .geometry import FloatArray

type AxisName = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

#: The axes an alignment step can use, in menu order.
AXES: tuple[AxisName, ...] = get_args(AxisName.__value__)

#: An axis's origin: centres picked for it (their mean along the axis), a
#: typed coordinate (alignment units), or None (the STEP origin).
type OriginSource = Sequence[FloatArray] | float | None

#: Shorter than this (relative) is no direction.
_TINY = 1e-9


class AlignmentError(RenderError):
    """An alignment cannot be built from its inputs."""


def axis_vector(name: AxisName) -> FloatArray:
    """The unit vector of a signed axis."""
    v = np.zeros(3)
    v["XYZ".index(name[1])] = 1.0 if name[0] == "+" else -1.0
    return v


def perpendicular_axes(name: AxisName) -> tuple[AxisName, ...]:
    """The four signed axes perpendicular to `name`."""
    return tuple(a for a in AXES if a[1] != name[1])


def _unit(v: FloatArray, what: str) -> FloatArray:
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise AlignmentError(f"the {what} is not finite")
    length = float(np.linalg.norm(v))
    if length < _TINY:
        raise AlignmentError(f"the {what} has zero length")
    return v / length


def _cross_matrix(k: FloatArray) -> FloatArray:
    return np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])


def rodrigues(axis: FloatArray, angle: float) -> FloatArray:
    """The rotation by `angle` (radians) about `axis` (Rodrigues' formula).

    Raises:
        AlignmentError: If the axis has zero length or is not finite.
    """
    k = _cross_matrix(_unit(axis, "rotation axis"))
    rotation: FloatArray = (
        np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    )
    return rotation


def turn_onto(a: FloatArray, b: FloatArray) -> FloatArray:
    """A rotation taking the direction `a` onto `b`, exact to rounding.

    Directions less than 90° apart get the smallest rotation. Farther
    apart, the axis `cross(a, b)` of the smallest one is ill-conditioned (it
    swings freely as `b` nears `-a`, and its rounding error grows as
    1 / |cross(a, b)|), so the turn is a half turn about an axis perpendicular
    to `a`, then the smallest turn from `-a` onto `b`, both well
    conditioned. Which rotation is returned does not matter to `solve`.
    """
    ua, ub = _unit(a, "direction"), _unit(b, "direction")
    if float(ua @ ub) < 0.0:
        least = np.eye(3)[int(np.argmin(np.abs(ua)))]
        flip = rodrigues(np.cross(ua, least), math.pi)
        result: FloatArray = _smallest_turn(-ua, ub) @ flip
        return result
    return _smallest_turn(ua, ub)


def _smallest_turn(ua: FloatArray, ub: FloatArray) -> FloatArray:
    """The smallest rotation from unit `ua` onto unit `ub` (`ua · ub ≥ 0`)."""
    axis = np.cross(ua, ub)
    sine = float(np.linalg.norm(axis))
    if sine == 0.0:
        return np.eye(3)
    # However small the turn, its axis's rounding error (≈ ε / sine) times
    # its angle (≈ sine) stays at rounding: no cut-off is needed.
    k = _cross_matrix(axis / sine)
    turn: FloatArray = np.eye(3) + sine * k + (1.0 - float(ua @ ub)) * (k @ k)
    return turn


def angle_reference(
    rotate_axis: AxisName, level: FloatArray
) -> tuple[FloatArray, AxisName, float]:
    """Where a typed rotate angle of 0° puts the rotate axis.

    The same-named STEP axis (sign included) projected onto the plane
    perpendicular to the levelling direction. If that axis is along the
    levelling direction (no projection) the next STEP axis, X → Y → Z → X,
    with the same sign, is used. Any rule has such a direction (no smooth
    choice of perpendicular exists all over the sphere); this one puts it
    where the user can see it.

    Args:
        rotate_axis: The axis the angle turns.
        level: The levelling direction (STEP coordinates).

    Returns:
        The unit reference direction, the STEP axis it comes from, and the
        length of the same-named axis's projection (1: perpendicular to
        the levelling direction; near 0: 0° turns sharply as it moves).
    """
    d_level = _unit(level, "level direction")
    own = axis_vector(rotate_axis)
    projected = own - (own @ d_level) * d_level
    strength = float(np.linalg.norm(projected))
    used = rotate_axis
    if strength < _TINY:
        used = cast(AxisName, rotate_axis[0] + "YZX"["XYZ".index(rotate_axis[1])])
        other = axis_vector(used)
        projected = other - (other @ d_level) * d_level
    reference: FloatArray = projected / float(np.linalg.norm(projected))
    return reference, used, strength


def axis_angle(rotation: FloatArray) -> tuple[FloatArray, float]:
    """The unit axis and angle (radians, in [0, π]) of a rotation.

    The identity gives the Z axis and angle 0.
    """
    r = np.asarray(rotation, dtype=np.float64)
    cosine = (float(np.trace(r)) - 1.0) / 2.0
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    # atan2 keeps the angle accurate near 0 and π, where acos does not.
    angle = math.atan2(float(np.linalg.norm(w)) / 2.0, cosine)
    if angle < _TINY:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if math.pi - angle < 1e-6:
        # Near a half turn sin(θ) vanishes and `w` is noise: take the axis
        # from the symmetric part (≈ k kᵀ there), its sign from `w`.
        s = (r + r.T) / 2.0 - cosine * np.eye(3)
        k = s[int(np.argmax(np.diag(s)))]
        k = k / float(np.linalg.norm(k))
        return (-k if float(k @ w) < 0.0 else k), angle
    return w / float(np.linalg.norm(w)), angle


@dataclass(frozen=True, slots=True)
class Solved:
    """An alignment's transform (see the module).

    Attributes:
        rotation: `R` (3x3): row i is the alignment's axis i in STEP
            coordinates.
        origin: `T`: the alignment's origin in STEP coordinates.
    """

    rotation: FloatArray
    origin: FloatArray

    def to_alignment(self, points: FloatArray) -> FloatArray:
        """Points (n, 3) in STEP coordinates, in the alignment: `R (p - T)`."""
        result: FloatArray = (np.asarray(points) - self.origin) @ self.rotation.T
        return result

    def turn(self, normals: FloatArray) -> FloatArray:
        """Directions (n, 3) in STEP coordinates, in the alignment: `R n`."""
        result: FloatArray = np.asarray(normals) @ self.rotation.T
        return result

    def from_alignment(self, points: FloatArray) -> FloatArray:
        """Points (n, 3) in the alignment, in STEP coordinates: `Rᵀ p' + T`."""
        result: FloatArray = np.asarray(points) @ self.rotation + self.origin
        return result


def _orthonormal(m: FloatArray) -> FloatArray:
    u, _, vt = np.linalg.svd(m)
    result: FloatArray = u @ vt
    return result


def _coordinate(i: int, axis: FloatArray, source: OriginSource) -> float:
    if source is None:
        return 0.0
    if isinstance(source, (int, float)):
        if not math.isfinite(source):
            raise AlignmentError(f"the origin along axis {i + 1} is not finite")
        return float(source)
    if not len(source):
        raise AlignmentError(f"no centre picked for axis {i + 1}")
    centres = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(centres).all():
        raise AlignmentError(f"a centre for axis {i + 1} is not finite")
    return float((centres @ axis).mean())


def solve(
    level_axis: AxisName,
    level: FloatArray,
    rotate_axis: AxisName,
    rotate: FloatArray | float,
    origin: tuple[OriginSource, OriginSource, OriginSource],
) -> Solved:
    """Build an alignment (see the module).

    Args:
        level_axis: The axis turned onto `level`.
        level: The levelling direction (STEP coordinates).
        rotate_axis: The axis turned about the levelling direction; must be
            perpendicular to `level_axis`.
        rotate: The direction it is turned towards (STEP coordinates,
            projected onto the plane perpendicular to `level`), or an angle
            in radians about `level` from `angle_reference`.
        origin: Per alignment axis, where the origin lies along it.

    Returns:
        `R` and `T`.

    Raises:
        AlignmentError: On degenerate input: a zero or non-finite
            direction, a rotate axis not perpendicular to the level axis, a
            rotate direction parallel to the levelling direction, an axis
            with no centre picked.
    """
    if rotate_axis[1] == level_axis[1]:
        raise AlignmentError("the rotate axis must be perpendicular to the level axis")
    d_level = _unit(level, "level direction")
    frame = turn_onto(axis_vector(level_axis), d_level)
    if isinstance(rotate, (int, float)):
        if not math.isfinite(rotate):
            raise AlignmentError("the rotation angle is not finite")
        reference, _, _ = angle_reference(rotate_axis, d_level)
        target = rodrigues(d_level, float(rotate)) @ reference
    else:
        d_rotate = _unit(rotate, "rotate direction")
        target = d_rotate - (d_rotate @ d_level) * d_level
        if float(np.linalg.norm(target)) < _TINY:
            raise AlignmentError(
                "the rotate direction is parallel to the levelling direction"
            )
    current = frame @ axis_vector(rotate_axis)
    angle = math.atan2(
        float(np.cross(current, target) @ d_level), float(current @ target)
    )
    frame = rodrigues(d_level, angle) @ frame
    rotation = _orthonormal(frame.T)
    coordinates = np.array([_coordinate(i, rotation[i], origin[i]) for i in range(3)])
    return Solved(rotation, rotation.T @ coordinates)
