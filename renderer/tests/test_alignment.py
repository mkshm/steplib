"""Alignment math: Rodrigues' formula and level / rotate / translate."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from step21_render.alignment import (
    AXES,
    AlignmentError,
    Solved,
    angle_reference,
    axis_angle,
    axis_vector,
    perpendicular_axes,
    rodrigues,
    solve,
    turn_onto,
)
from step21_render.geometry import FloatArray

coordinate = st.floats(-1.0, 1.0, allow_nan=False)
vector = st.tuples(coordinate, coordinate, coordinate).filter(
    lambda v: math.hypot(*v) > 1e-3
)


def unit(v: object) -> FloatArray:
    a = np.asarray(v, dtype=float)
    result: FloatArray = a / np.linalg.norm(a)
    return result


def test_axes() -> None:
    assert AXES == ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
    assert np.allclose(axis_vector("-Y"), [0, -1, 0])
    assert perpendicular_axes("+Z") == ("+X", "-X", "+Y", "-Y")
    assert perpendicular_axes("-X") == ("+Y", "-Y", "+Z", "-Z")


def test_rodrigues_quarter_turns() -> None:
    assert np.allclose(
        rodrigues(np.array([0, 0, 1.0]), math.pi / 2) @ [1, 0, 0], [0, 1, 0]
    )
    assert np.allclose(
        rodrigues(np.array([1.0, 0, 0]), math.pi) @ [0, 1, 0], [0, -1, 0]
    )
    assert np.allclose(rodrigues(np.array([0, 2.0, 0]), 0.0), np.eye(3))


@given(vector, vector)
def test_turn_onto(a: tuple[float, ...], b: tuple[float, ...]) -> None:
    ua, ub = unit(a), unit(b)
    r = turn_onto(ua, ub)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
    assert np.allclose(r @ ua, ub, atol=1e-9)


def test_turn_onto_parallel_and_antiparallel() -> None:
    a = unit([1, 2, 3])
    assert np.allclose(turn_onto(a, a), np.eye(3))
    for v in (a, np.array([0, 0, 1.0]), np.array([1.0, 0, 0])):
        r = turn_onto(v, -v)
        assert np.allclose(r @ v, -v)
        assert np.linalg.det(r) == pytest.approx(1.0)


@given(vector, st.floats(1e-6, math.pi - 1e-6))
def test_axis_angle_inverts_rodrigues(axis: tuple[float, ...], angle: float) -> None:
    r = rodrigues(unit(axis), angle)
    found, turned = axis_angle(r)
    assert np.allclose(rodrigues(found, turned), r, atol=1e-9)
    assert 0.0 <= turned <= math.pi


def test_axis_angle_of_identity_and_half_turn() -> None:
    _, angle = axis_angle(np.eye(3))
    assert angle == 0.0
    r = rodrigues(unit([1, 1, 0]), math.pi)
    axis, angle = axis_angle(r)
    assert angle == pytest.approx(math.pi)
    assert np.allclose(rodrigues(axis, angle), r, atol=1e-9)


def test_level_rotate_translate() -> None:
    n = unit([0, 1, 1])
    s = solve(
        "+Z",
        n,
        "+X",
        np.array([1.0, 0, 0]),
        ([np.array([2.0, 0, 0]), np.array([4.0, 0, 0])], 5.0, None),
    )
    r, t = s.rotation, s.origin
    assert np.allclose(r[2], n)
    assert np.allclose(r[0], [1, 0, 0])
    assert np.allclose(r[1], np.cross(r[2], r[0]))
    assert np.allclose(r @ t, [3.0, 5.0, 0.0])
    p = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 9.0]])
    assert np.allclose(s.to_alignment(s.from_alignment(p)), p)
    assert np.allclose(s.to_alignment(t[None]), 0.0)
    assert np.allclose(s.turn(n[None]), [[0, 0, 1]])


def test_rotate_by_angle() -> None:
    s = solve("+Z", np.array([0, 0, 1.0]), "+X", math.pi / 2, (None, None, None))
    assert np.allclose(s.rotation[0], [0, 1, 0])
    assert np.allclose(s.origin, 0.0)


def test_rotate_direction_is_projected() -> None:
    s = solve(
        "+Z", np.array([0, 0, 1.0]), "+X", np.array([1.0, 0, 5]), (None, None, None)
    )
    assert np.allclose(s.rotation[0], [1, 0, 0])


def test_negative_axes() -> None:
    s = solve(
        "-Y", np.array([0, 0, 1.0]), "+X", np.array([1.0, 0, 0]), (None, None, None)
    )
    assert np.allclose(s.rotation[1], [0, 0, -1])
    assert np.allclose(s.rotation[0], [1, 0, 0])
    assert np.linalg.det(s.rotation) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("+Z", [0, 0, 1], "+X", [0, 0, 3], (None,) * 3), "parallel to the levelling"),
        (("+Z", [0, 0, 1], "+Z", [1, 0, 0], (None,) * 3), "perpendicular"),
        (("+Z", [0, 0, 1], "-Z", [1, 0, 0], (None,) * 3), "perpendicular"),
        (("+Z", [0, 0, 0], "+X", [1, 0, 0], (None,) * 3), "zero length"),
        (("+Z", [0, 0, 1], "+X", [1, 0, 0], ([], None, None)), "no centre"),
        (("+Z", [0, 0, 1], "+X", [0, 0, 0], (None,) * 3), "zero length"),
    ],
)
def test_degenerate_inputs_are_refused(args: tuple[object, ...], message: str) -> None:
    level_axis, level, rotate_axis, rotate, origin = args
    with pytest.raises(AlignmentError, match=message):
        solve(
            level_axis,  # type: ignore[arg-type]
            np.asarray(level, dtype=float),
            rotate_axis,  # type: ignore[arg-type]
            np.asarray(rotate, dtype=float),
            origin,  # type: ignore[arg-type]
        )


def test_non_finite_inputs_are_refused() -> None:
    with pytest.raises(AlignmentError, match="finite"):
        solve("+Z", np.array([0, math.nan, 1]), "+X", 0.0, (None, None, None))
    with pytest.raises(AlignmentError, match="finite"):
        solve("+Z", np.array([0, 0, 1.0]), "+X", math.inf, (None, None, None))


def test_solved_is_a_rotation() -> None:
    s = Solved(rodrigues(unit([1, 2, 3]), 0.7), np.array([1.0, 2, 3]))
    n = np.array([[0.0, 0, 1]])
    assert np.allclose(np.linalg.norm(s.turn(n), axis=1), 1.0)


def test_axis_angle_just_short_of_a_half_turn() -> None:
    for axis in ([1, 2, 3], [-1, 0.5, 0.2], [0, 0, -1]):
        r = rodrigues(unit(axis), math.pi - 5e-7)
        found, turned = axis_angle(r)
        assert np.allclose(rodrigues(found, turned), r, atol=1e-12)


@pytest.mark.parametrize("eps", [1e-3, 1e-6, 1e-8, 1e-10, 1e-12])
def test_turn_onto_is_exact_near_a_half_turn(eps: float) -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        a = unit(rng.normal(size=3))
        b = unit(-a + eps * unit(np.cross(a, rng.normal(size=3))))
        r = turn_onto(a, b)
        assert float(np.linalg.norm(r @ a - b)) < 1e-14
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-14)


@given(vector, st.floats(-7.0, 7.0))
def test_angle_is_measured_from_the_projected_step_axis(
    level: tuple[float, ...], angle: float
) -> None:
    d = unit(level)
    step_x = np.array([1.0, 0, 0])
    projected = step_x - (step_x @ d) * d
    assume(float(np.linalg.norm(projected)) > 1e-6)
    s = solve("+Z", d, "+X", angle, (None, None, None))
    expected = rodrigues(d, angle) @ unit(projected)
    assert np.allclose(s.rotation[0], expected, atol=1e-9)
    assert np.allclose(s.rotation[2], d, atol=1e-12)


def test_angle_zero_does_not_jump_near_an_opposite_level() -> None:
    for d in ([1e-3, 0, -1], [0, 1e-3, -1], [-1e-3, -1e-3, -1]):
        s = solve("+Z", unit(d), "+X", 0.0, (None, None, None))
        assert float(s.rotation[0] @ [1, 0, 0]) > 0.99
    s = solve("+Z", unit([0, 0, -1]), "-Y", 0.0, (None, None, None))
    assert np.allclose(s.rotation[1], [0, 1, 0])  # -Y' along STEP -Y


def test_angle_reference_falls_back_when_level_is_along_the_axis() -> None:
    ref, used, strength = angle_reference("+X", np.array([1.0, 0, 0]))
    assert used == "+Y" and strength == pytest.approx(0.0)
    assert np.allclose(ref, [0, 1, 0])
    s = solve("+Z", np.array([1.0, 0, 0]), "+X", 0.0, (None, None, None))
    assert np.allclose(s.rotation, [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    ref, used, strength = angle_reference("-Z", unit([0, 1, 1]))
    assert used == "-Z" and strength == pytest.approx(math.sqrt(0.5))
    assert np.allclose(ref, unit([0, 1, -1]))
