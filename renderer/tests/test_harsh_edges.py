"""The edge offset is kept from harsh edges only (`points.HarshEdges`)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest
import step21

from step21_render.features import FeatureReader
from step21_render.point_groups import PointGroup
from step21_render.points import SMOOTH_ANGLE, HarshEdges, sample_groups
from step21_render.scene import Scene, build_scene
from step21_render.surfaces import Cylinder, Plane

from render_support import Brep, add_box, add_split_cylinder

type Second = Literal["fillet", "chamfer", "kink", "none"]


def add_slab_with(b: Brep, second: Second, kink: float = 0.0) -> int:
    """An open shell: the floor `z = 0, 0 <= x <= 10, 0 <= y <= 5` (normal -z)
    and, beyond its edge `x = 10`, a second face meeting it there.

    `fillet`: a quarter cylinder of radius 2 tangent to the floor (axis
    along y through (10, ., 2)), up to (12, ., 2); `chamfer`: a plane at 45
    degrees up to (12, ., 2); `kink`: a plane rising `kink` degrees from the
    floor; `none`: the floor alone.
    """
    p = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (10.0, 5.0, 0.0), (10.0, 0.0, 0.0)]
    v = [b.vertex(q) for q in p]
    sides = [b.line_edge(v[k], v[(k + 1) % 4], p[k], p[(k + 1) % 4]) for k in range(4)]
    floor = b.face(b.plane((0, 0, 0), (0, 0, -1)), [b.loop([(e, True) for e in sides])])
    faces = [floor]
    if second != "none":
        shared = sides[2]  # (10, 5, 0) -> (10, 0, 0)
        if second == "kink":
            a = math.radians(kink)
            q = [(10 + 2 * math.cos(a), y, 2 * math.sin(a)) for y in (5.0, 0.0)]
        else:
            q = [(12.0, 5.0, 2.0), (12.0, 0.0, 2.0)]
        top = [b.vertex(x) for x in q]
        across = b.line_edge(top[0], top[1], q[0], q[1])
        if second == "fillet":
            arcs = [
                b.edge(
                    top[k], v[2 if k == 0 else 3], b.circle((10, y, 2), 2, (0, 1, 0))
                )
                for k, y in ((0, 5.0), (1, 0.0))
            ]
            surface = b.add(
                f"CYLINDRICAL_SURFACE('',#{b.axis((10, 0, 2), (0, 1, 0))},2.)"
            )
        else:
            arcs = [
                b.line_edge(top[0], v[2], q[0], p[2]),
                b.line_edge(top[1], v[3], q[1], p[3]),
            ]
            d = np.subtract(q[1], p[3])
            normal = np.cross((0.0, 1.0, 0.0), d)
            normal = normal / np.linalg.norm(normal)
            surface = b.plane(p[3], (normal[0], normal[1], normal[2]))
        loop = b.loop(
            [(shared, False), (arcs[0], False), (across, True), (arcs[1], True)]
        )
        faces.append(b.face(surface, [loop]))
    shell = b.add("OPEN_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
    return b.add(f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))")


def slab(second: Second, kink: float = 0.0) -> Scene:
    b = Brep()
    b.rep([add_slab_with(b, second, kink)], "MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    return build_scene(step21.loads(b.text()))


def floor_face(scene: Scene) -> int:
    reader = FeatureReader(scene)
    for f in reader.face_ids(0):
        g = reader.geometry(0, f)
        if isinstance(g.surface, Plane) and np.allclose(abs(g.surface.frame.z[2]), 1):
            return f
    raise AssertionError("no floor")


def floor_points(scene: Scene, offset: float) -> np.ndarray:
    group = PointGroup("Floor", 0.5, offset, [[(0, floor_face(scene))]])
    cloud = sample_groups(scene, [group], orient=False)
    assert len(cloud.points) > 0
    return cloud.points


@pytest.mark.parametrize("second", ["chamfer", "none"])
def test_harsh_edges_keep_the_offset(second: Second) -> None:
    pts = floor_points(slab(second), 1.0)
    x, y = pts[:, 0], pts[:, 1]
    clearance = np.minimum.reduce([x, 10 - x, y, 5 - y])
    assert float(clearance.min()) >= 1.0 - 1e-9


def test_a_tangent_edge_keeps_no_offset() -> None:
    pts = floor_points(slab("fillet"), 1.0)
    x, y = pts[:, 0], pts[:, 1]
    # The three open edges keep the offset ...
    assert float(np.minimum.reduce([x, y, 5 - y]).min()) >= 1.0 - 1e-9
    # ... the tangent one does not: the rows run on to x = 10.
    assert float(x.max()) > 9.5
    assert len(pts) > len(floor_points(slab("chamfer"), 1.0))


@pytest.mark.parametrize(
    ("kink", "harsh"),
    [(0.5 * SMOOTH_ANGLE, False), (2 * SMOOTH_ANGLE, True), (90.0, True)],
)
def test_the_smooth_angle(kink: float, harsh: bool) -> None:
    scene = slab("kink", kink)
    pts = floor_points(scene, 1.0)
    assert (float(pts[:, 0].max()) <= 9.0 + 1e-9) == harsh


def test_box_and_split_cylinder_edges() -> None:
    b = Brep()
    b.rep([add_box(b, (20, 0, 0), (30, 10, 10)), add_split_cylinder(b, 10, 20)])
    scene = build_scene(step21.loads(b.text()))
    reader = FeatureReader(scene)
    judge = HarshEdges(reader)
    # Every box edge: perpendicular faces.
    box_edges = {
        p.edge_id
        for f in reader.face_ids(0)
        for lp in reader.geometry(0, f).loops
        for p in lp.pieces
    }
    assert box_edges and all(judge.harsh(0, e) for e in box_edges)
    # The split cylinder: the two lines between its halves are smooth, the
    # rims (side against the end planes) harsh.
    smooth: set[int] = set()
    harsh: set[int] = set()
    for f in reader.face_ids(1):
        g = reader.geometry(1, f)
        if not isinstance(g.surface, Cylinder):
            continue
        for lp in g.loops:
            for p in lp.pieces:
                straight = np.ptp(p.points[:, 2]) > 0
                (smooth if straight else harsh).add(p.edge_id)
    assert len(smooth) == 2 and len(harsh) == 4
    assert not any(judge.harsh(1, e) for e in smooth)
    assert all(judge.of(1)(e) for e in harsh)
    assert judge.harsh(1, -1)  # an edge the body does not have


def test_half_a_split_cylinder_runs_to_its_split_lines() -> None:
    b = Brep()
    b.rep([add_split_cylinder(b, 10, 20)])
    scene = build_scene(step21.loads(b.text()))
    reader = FeatureReader(scene)
    half = next(
        f
        for f in reader.face_ids(0)
        if isinstance(reader.geometry(0, f).surface, Cylinder)
    )
    cloud = sample_groups(scene, [PointGroup("Half", 1.0, 2.0, [[(0, half)]])])
    pts = cloud.points
    assert len(pts) > 0
    z = pts[:, 2]
    assert float(z.min()) >= 2.0 - 1e-9 and float(z.max()) <= 18.0 + 1e-9
    # Within the offset of the split lines (y = 0), points remain.
    assert float(np.abs(pts[:, 1]).min()) < 2.0
