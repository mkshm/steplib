"""Hostile STEP files: what they could make the renderer do, pinned as refused.

Each test is a finding of the security review: a few bytes of a file that
asked for gigabytes, indices that reached the GPU outside the vertex buffer,
output files that silently replaced others, and one bad value (an infinite
coordinate, a list of the wrong length) that failed the whole file instead of
the face, item or placement it is in (`errors.BAD_DATA`).
"""

from __future__ import annotations

import math
import re
import resource
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import step21
from step21 import TypedParameter

from step21_render import (
    RenderError,
    Scene,
    Tolerance,
    TriangleMesh,
    build_scene,
    points,
    validity,
)
from step21_render.brep import BrepTessellator
from step21_render.bspline import file_knots
from step21_render.curves import curve_from_entity
from step21_render.errors import GLUnavailableError
from step21_render.geometry import number
from step21_render.png import write_png
from step21_render.points import PointCloud, PointJob, free_path
from step21_render.render import GpuScene, create_offscreen_context
from step21_render.solids import SolidReader, model_size
from step21_render.surfaces import surface_from_entity
from step21_render.tessellate import tessellate_face as meshed
from step21_render.validity import Validator

from render_support import Brep, add_box
from support import step_text

_POINTS = "".join(
    f"#{10 + i}=CARTESIAN_POINT('',({x}.,{y}.,0.));"
    for i, (x, y) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)])
)


def _curve(degree: int, mults: str) -> str:
    return (
        f"#1=B_SPLINE_CURVE_WITH_KNOTS('',{degree},(#10,#11,#12,#13),"
        f".UNSPECIFIED.,.F.,.F.,({mults}),(0.,1.),.UNSPECIFIED.);{_POINTS}"
    )


def _surface(u_mults: str) -> str:
    return (
        "#1=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#10,#11),(#12,#13)),"
        f".UNSPECIFIED.,.F.,.F.,.F.,({u_mults}),(2,2),(0.,1.),(0.,1.),"
        f".UNSPECIFIED.);{_POINTS}"
    )


# --------------------------------------------------------------------------
# B-spline knots: checked before the knot vector is built
# --------------------------------------------------------------------------
def test_conforming_knots_are_read() -> None:
    curve = curve_from_entity(step21.loads(step_text(_curve(3, "4,4")))[1])
    assert curve.domain() == (0.0, 1.0)
    surface = surface_from_entity(step21.loads(step_text(_surface("2,2")))[1])
    assert surface.domain() == (0.0, 1.0, 0.0, 1.0)


@pytest.mark.parametrize(
    ("degree", "mults", "message"),
    [
        (3, "2000000000,4", "add up to 2000000004, not 8"),
        (3, "200000000,4", "add up to 200000004, not 8"),
        (3, "0,8", "below 1"),
        (3, "-4,12", "below 1"),
        (3, "1,1", "add up to 2, not 8"),
        (3, "4,4,0", "differ in length"),
        (0, "2,3", "do not fit degree 0"),
        (-5, "4,4", "do not fit degree -5"),
        (1000000, "4,4", "do not fit degree 1000000"),
    ],
)
def test_bad_curve_knots_are_refused_without_allocating(
    degree: int, mults: str, message: str
) -> None:
    """2e9 once asked for a 16 GB knot vector from a 400-byte entity."""
    model = step21.loads(step_text(_curve(degree, mults)))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(RenderError, match=message):
        curve_from_entity(model[1])
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    assert grown < 100_000  # kilobytes: nothing the size of the multiplicities


def test_bad_surface_knots_are_refused() -> None:
    model = step21.loads(step_text(_surface("2000000000,2")))
    with pytest.raises(RenderError, match="add up to 2000000002, not 4"):
        surface_from_entity(model[1])


@pytest.mark.parametrize("knots", [[0.0, 0.0], [1.0, 0.0], [0.0, float("inf")]])
def test_knots_must_be_finite_and_increasing(knots: list[float]) -> None:
    with pytest.raises(RenderError, match="finite and increasing"):
        file_knots(1, 2, [2, 2], knots)
    assert len(file_knots(1, 2, [2, 2], [0.0, 1.0])) == 4


# --------------------------------------------------------------------------
# Triangle indices: checked where they are read, and before the GPU
# --------------------------------------------------------------------------
def _triangulated(triangles: str, pnindex: str = "()") -> step21.StepModel:
    b = Brep()
    coords = b.add("COORDINATES_LIST('',3,((0.,0.,0.),(1.,0.,0.),(0.,1.,0.)))")
    # As many normals as positions, so no smoothing indexes them first.
    normals = "((0.,0.,1.),(0.,0.,1.),(0.,0.,1.))"
    face = b.add(f"TRIANGULATED_FACE('',#{coords},3,{normals},$,{pnindex},{triangles})")
    b.rep([b.add(f"TESSELLATED_SHELL('s',(#{face}),$)")])
    return step21.loads(b.text())


def test_triangle_indices_in_range_are_drawn() -> None:
    (body,) = build_scene(_triangulated("((1,2,3))")).bodies
    assert body.mesh.triangles.tolist() == [[0, 1, 2]]
    (body,) = build_scene(_triangulated("((1,2,3))", "(3,2,1)")).bodies
    assert body.mesh.positions[0].tolist() == [0.0, 1.0, 0.0]


@pytest.mark.parametrize(
    ("triangles", "pnindex"),
    [
        ("((1,2,0))", "()"),  # 0 became -1: the last vertex, or 4294967295
        ("((1,2,-1))", "()"),
        ("((1,2,4))", "()"),
        ("((1,2,1099511627776))", "()"),
        ("((1,2,3))", "(1,2,0)"),
        ("((1,2,3))", "(1,2,9)"),
        ("((1,2,'a'))", "()"),
    ],
)
def test_triangle_indices_out_of_range_are_unsupported(
    triangles: str, pnindex: str
) -> None:
    scene = build_scene(_triangulated(triangles, pnindex))
    assert scene.bodies == []
    assert scene.stats.unsupported == {"TESSELLATED_SHELL": 1}


def test_the_gpu_never_gets_an_index_outside_the_vertices() -> None:
    try:
        ctx = create_offscreen_context()
    except GLUnavailableError as exc:
        pytest.skip(str(exc))
    corners = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    bad = TriangleMesh(
        corners, np.tile([0.0, 0, 1], (3, 1)), np.ones((3, 3)), np.array([[0, 1, -1]])
    )
    scene: Any = types.SimpleNamespace(
        bounds=lambda: (corners.min(axis=0), corners.max(axis=0)), mesh=lambda: bad
    )
    try:
        with pytest.raises(RenderError, match="a vertex the mesh lacks"):
            GpuScene(ctx, scene)
    finally:
        ctx.release()


# --------------------------------------------------------------------------
# Output files: never one that exists
# --------------------------------------------------------------------------
def test_point_files_are_reserved_when_named(tmp_path: Path) -> None:
    first = free_path(tmp_path, "part")
    assert first.exists() and first.stat().st_size == 0
    assert free_path(tmp_path, "part").name == "part-points-2.xyz"  # not written yet
    kept = tmp_path / "part-points-3.xyz"
    kept.write_text("someone's points\n")
    assert free_path(tmp_path, "part").name == "part-points-4.xyz"
    assert kept.read_text() == "someone's points\n"


def test_a_failed_job_gives_its_name_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object, **__: object) -> PointCloud:
        raise ValueError("no faces")

    monkeypatch.setattr(points, "sample_groups", fail)
    job = PointJob(free_path(tmp_path, "part"), [])
    job.start(build_scene(_triangulated("((1,2,3))")))
    job.wait(30)
    assert job.status == "failed" and "no faces" in job.error
    assert not job.path.exists()


def test_screenshots_never_replace_a_file(tmp_path: Path) -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    path = tmp_path / "part-1.png"
    path.write_bytes(b"an earlier screenshot")
    with pytest.raises(FileExistsError):
        write_png(path, image, exclusive=True)
    assert path.read_bytes() == b"an earlier screenshot"
    write_png(path, image)  # -o replaces what it is told to
    assert path.read_bytes().startswith(b"\x89PNG")


# --------------------------------------------------------------------------
# Bad values cost only the face, item or placement they are in
# --------------------------------------------------------------------------
def _box_scene(edit: Callable[[str], str] = lambda text: text) -> Scene:
    b = Brep()
    b.rep([add_box(b, (0, 0, 0), (2, 1, 1))])
    return build_scene(step21.loads(edit(b.text())), tolerance=Tolerance(sag=0.01))


@pytest.mark.parametrize(
    "value",
    [
        math.inf,
        -math.inf,
        math.nan,
        10**400,
        TypedParameter("LENGTH_MEASURE", [math.inf]),
    ],
)
def test_numbers_must_be_finite(value: object) -> None:
    """`1.E999` reads as infinity; an INTEGER may be beyond any float."""
    with pytest.raises(RenderError, match="finite number"):
        number(value)
    assert number(TypedParameter("LENGTH_MEASURE", [2])) == 2.0


def test_an_infinite_coordinate_costs_only_its_face() -> None:
    """It used to end the whole file with a NaN `ValueError`."""
    whole = _box_scene()
    assert whole.stats.failed_faces == 0
    # The first plane's origin: one face's surface, no vertex or edge.
    first = re.compile(
        r"(#\d+=CARTESIAN_POINT\('',)\(([^)]*)\)(\);#\d+=DIRECTION\('',\(0\.,0\.,-1\.\)\))"
    )
    broken = _box_scene(lambda text: first.sub(r"\1(1.E999,0.,0.)\3", text, count=1))
    assert broken.stats.failed_faces == 1
    (body,) = broken.bodies
    assert 0 < body.mesh.triangle_count < whole.bodies[0].mesh.triangle_count


@pytest.mark.parametrize("error", [OverflowError, ValueError, IndexError, TypeError])
def test_a_face_failing_on_its_values_costs_only_itself(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def once(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise error("a value out of range")
        return meshed(*args, **kwargs)

    monkeypatch.setattr("step21_render.brep.tessellate_face", once)
    scene = _box_scene()
    assert scene.stats.failed_faces == 1 and len(scene.bodies) == 1


def test_a_face_failing_after_the_join_costs_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    onto = BrepTessellator._onto_surface

    def once(self: BrepTessellator, *args: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise ZeroDivisionError("a degenerate face")
        onto(self, *args)

    monkeypatch.setattr(BrepTessellator, "_onto_surface", once)
    scene = _box_scene()
    assert scene.stats.failed_faces == 1
    (body,) = scene.bodies
    assert np.isfinite(body.mesh.positions).all()


def test_a_body_failing_on_its_values_costs_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object) -> None:
        raise ValueError("operands that cannot be combined")

    monkeypatch.setattr(SolidReader, "read", fail)
    b = Brep()
    block = b.add(f"BLOCK('',#{b.axis((5, 0, 0))},1.,1.,1.)")
    b.rep([add_box(b), b.add(f"CSG_SOLID('',#{block})")])
    scene = build_scene(step21.loads(b.text()), tolerance=Tolerance(sag=0.01))
    assert len(scene.bodies) == 1 and scene.stats.unsupported["CSG_SOLID"] == 1


def test_bad_points_do_not_size_the_model() -> None:
    """`model_size` read every point: one bad point failed the file."""
    b = Brep()
    block = b.add(f"BLOCK('',#{b.axis((0, 0, 0))},1.,1.,1.)")
    b.add("CARTESIAN_POINT('',('x',1.))")
    b.add("CARTESIAN_POINT('',(1.E308,0.,0.))")
    b.add("CARTESIAN_POINT('',(-1.E308,0.,0.))")  # their spread overflows
    b.rep([b.add(f"CSG_SOLID('',#{block})")], "CSG_SHAPE_REPRESENTATION")
    model = step21.loads(b.text())
    assert model_size(model) == 2.0
    assert len(build_scene(model).bodies) == 1


def test_a_placement_out_of_range_is_left_out() -> None:
    """Two placements 1e308 along z: the copy's coordinates overflow."""
    b = Brep()
    rep = b.rep([add_box(b)], keyword="SHAPE_REPRESENTATION")
    for _ in range(2):
        rmap = b.add(f"REPRESENTATION_MAP(#{b.axis((0, 0, 0))},#{rep})")
        rep = b.rep(
            [b.add(f"MAPPED_ITEM('',#{rmap},#{b.axis((0, 0, 1e308))})")],
            keyword="SHAPE_REPRESENTATION",
        )
    scene = build_scene(step21.loads(b.text()), tolerance=Tolerance(sag=0.01))
    assert scene.stats.unsupported["placements out of range"] == 1
    assert all(np.isfinite(body.mesh.positions).all() for body in scene.bodies)


def test_a_validation_error_ends_the_run_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only `StepError`s were caught: anything else left the page waiting."""

    def fail(*_: object, **__: object) -> None:
        raise AttributeError("a bug on malformed data")

    monkeypatch.setattr(validity, "load_schema", lambda _: None)
    monkeypatch.setattr("step21_render.validity.step21.validate", fail)
    schema = tmp_path / "mim_lf.exp"
    schema.write_text("")
    validator = Validator(step21.loads(step_text("#1=A(1);")), schema_path=schema)
    assert validator.start()
    validator.wait(30)
    run = validator.run
    assert run is not None and run.status == "failed"
    assert run.error == "AttributeError: a bug on malformed data"
