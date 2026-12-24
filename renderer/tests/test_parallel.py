"""Meshing faces in worker processes gives the very meshes of one process."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import step21

from step21_render import launcher, parallel
from step21_render.brep import BrepStats, BrepTessellator
from step21_render.geometry import Tolerance
from step21_render.parallel import (
    WORKER_FLAG,
    WORKERS_ENV,
    FacePool,
    claim_order,
    neighbourly,
    read_result,
    runs,
    worker_command,
    worker_count,
    write_result,
)
from step21_render.scene import Scene, build_scene
from step21_render.tessellate import FaceMesh

from render_support import Brep, add_box, add_cylinder
from support import DATA_DIR

CTC01 = DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp"


def scene_of(model: step21.StepModel) -> Scene:
    return build_scene(model, quality="draft", pmi=False)


def same_scene(a: Scene, b: Scene) -> bool:
    if len(a.bodies) != len(b.bodies):
        return False
    for x, y in zip(a.bodies, b.bodies, strict=True):
        for p, q in (
            (x.mesh.positions, y.mesh.positions),
            (x.mesh.normals, y.mesh.normals),
            (x.mesh.triangles, y.mesh.triangles),
            (x.edges, y.edges),
        ):
            if not np.array_equal(p, q):
                return False
        if (x.face_ranges, x.edge_ranges, x.solid_check) != (
            y.face_ranges,
            y.edge_ranges,
            y.solid_check,
        ):
            return False
    s, t = a.stats, b.stats
    return (
        s.faces,
        s.fallback_faces,
        s.failed_faces,
        s.max_residual,
        s.unprojected,
        s.unsupported,
    ) == (
        t.faces,
        t.fallback_faces,
        t.failed_faces,
        t.max_residual,
        t.unprojected,
        t.unsupported,
    )


@pytest.fixture
def in_process(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Run the workers' code in this process (so coverage sees it)."""
    started: list[int] = []

    def run(self: FacePool, folder: Path, jobs: list[int], tess: object) -> None:
        for job in jobs:
            started.append(job)
            assert parallel.main([str(folder), str(job)]) == 0

    monkeypatch.setattr(FacePool, "_run", run)
    return started


def test_worker_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(WORKERS_ENV)
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    assert worker_count(parallel.MIN_FACES - 1) == 0
    assert worker_count(parallel.MIN_FACES) == parallel.MIN_FACES // 300
    assert worker_count(100_000) == parallel.MAX_WORKERS
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert worker_count(100_000) == 2
    monkeypatch.setattr("os.cpu_count", lambda: None)
    assert worker_count(100_000) == 1
    monkeypatch.setenv(WORKERS_ENV, "3")
    assert worker_count(10) == 3 and worker_count(2) == 2
    monkeypatch.setenv(WORKERS_ENV, "0")
    assert worker_count(100_000) == 0
    monkeypatch.setenv(WORKERS_ENV, "many")
    assert worker_count(100_000) == 0


def test_worker_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    command = worker_command(tmp_path, 2)
    # -P: the current folder is not put on the worker's import path.
    assert command[1:4] == ["-P", "-m", "step21_render._worker"]
    assert command[-2:] == [str(tmp_path), "2"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert worker_command(tmp_path, 2)[1:] == [WORKER_FLAG, str(tmp_path), "2"]


def test_runs_and_claims() -> None:
    assert runs(list(range(40))) == [
        list(range(16)),
        list(range(16, 32)),
        list(range(32, 40)),
    ]
    for workers in (1, 3, 7):
        for k in range(workers):
            order = claim_order(10, k, workers)
            assert sorted(order) == list(range(10))  # every run, once
    assert claim_order(10, 1, 2)[0] == 5  # starts at its own place
    # A chain of faces 0-2-4-1-3 (by shared edges) and a lone face 5.
    edges = [{1}, {3, 4}, {1, 2}, {4}, {2, 3}, {9}]
    assert neighbourly(edges) == [0, 2, 4, 1, 3, 5]


def test_labels_round_trip(tmp_path: Path) -> None:
    mesh = FaceMesh(
        np.arange(9.0).reshape(3, 3),
        np.ones((3, 3)),
        np.array([[0, 1, 2]]),
        0.25,
        False,
        [("v", 7), (12, 1.5), None],
        [(0, 1, ((3, 9), 0.0, 1.0)), (1, 2, ("seam u", 2.0, 3.0)), (2, 0, None)],
    )
    tess = BrepTessellator(Tolerance(0.1))
    stats = BrepStats(faces=1, unsupported=Counter({"X": 2}))
    out = io.BytesIO()
    write_result(out, [4], [mesh], tess, {5, 6}, stats)
    path = tmp_path / "r.zip"
    path.write_bytes(out.getvalue())
    result = read_result(path, 5)
    assert result.faces == [4] and result.used == {5, 6}
    back = result.meshes[0]
    assert back.nodes == mesh.nodes and back.border == mesh.border
    assert np.array_equal(back.positions, mesh.positions)
    assert result.stats == stats
    with pytest.raises(ValueError, match="other faces"):
        read_result(path, 4)  # face 4 of 4 faces is not there
    with pytest.raises(TypeError, match="label"):
        write_result(
            io.BytesIO(),
            [0],
            [FaceMesh(*mesh_parts(), nodes=[object()])],
            tess,
            set(),
            stats,
        )


def mesh_parts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros((3, 3)), np.zeros((3, 3)), np.array([[0, 1, 2]])


def test_a_bad_result_is_refused(tmp_path: Path) -> None:
    tess = BrepTessellator(Tolerance(0.1))
    out = io.BytesIO()
    write_result(out, [0], [FaceMesh(*mesh_parts())], tess, set(), BrepStats())
    good = zipfile.ZipFile(io.BytesIO(out.getvalue()))

    def altered(name: str, data: bytes) -> Path:
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.zip"
        with zipfile.ZipFile(path, "w") as z:
            for info in good.infolist():
                z.writestr(
                    info.filename, data if info.filename == name else good.read(info)
                )
        return path

    def array(a: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.lib.format.write_array(buf, a, allow_pickle=False)
        return buf.getvalue()

    bad_triangle = altered("triangles.npy", array(np.array([[0, 1, 5]])))
    with pytest.raises(ValueError, match="no vertex"):
        read_result(bad_triangle, 1)
    wrong_kind = altered("positions.npy", array(np.zeros((3, 3), dtype=np.int64)))
    with pytest.raises(ValueError, match="positions"):
        read_result(wrong_kind, 1)
    counts = altered("counts.npy", array(np.array([[4, 1]])))
    with pytest.raises(ValueError, match="add up"):
        read_result(counts, 1)
    about = json.loads(good.read("about.json"))
    about["nodes"] = [[{"a": 1}]]
    with pytest.raises(ValueError, match="label"):
        read_result(altered("about.json", json.dumps(about).encode()), 1)


def test_workers_give_the_meshes_of_one_process(
    monkeypatch: pytest.MonkeyPatch, in_process: list[int]
) -> None:
    model = step21.load(CTC01)
    alone = scene_of(model)
    monkeypatch.setenv(WORKERS_ENV, "3")
    ticks: list[float | None] = []
    shared = build_scene(
        model, quality="draft", pmi=False, progress=lambda f, _s: ticks.append(f)
    )
    assert in_process == [0, 1, 2]
    assert same_scene(alone, shared)
    assert alone.stats.faces > 100


def test_real_worker_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    # A cylinder's faces, meshed by two other processes.
    b = Brep()
    solids = [add_cylinder(b, 1.0, 2.0), add_box(b, (3, 0, 0), (4, 1, 1))]
    b.rep(solids)
    model = step21.loads(b.text())
    alone = scene_of(model)
    monkeypatch.setenv(WORKERS_ENV, "2")
    pool = FacePool(model)
    tess = BrepTessellator(Tolerance.for_size(10.0, "draft"))
    tess.parallel = pool
    item = model.instances[solids[0]]
    faces, _ = tess.tessellate(item)
    assert pool.meshed == len(faces) and pool.failures == 0
    assert same_scene(alone, build_scene(model, quality="draft", pmi=False))


def test_workers_ignore_modules_in_the_current_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A planted `step21_render` where the viewer starts is never imported."""
    planted = tmp_path / "step21_render"
    planted.mkdir()
    (planted / "__init__.py").write_text("raise SystemExit('planted code ran')\n")
    monkeypatch.chdir(tmp_path)
    b = Brep()
    solids = [add_cylinder(b, 1.0, 2.0)]
    b.rep(solids)
    model = step21.loads(b.text())
    monkeypatch.setenv(WORKERS_ENV, "2")
    pool = FacePool(model)
    tess = BrepTessellator(Tolerance.for_size(10.0, "draft"))
    tess.parallel = pool
    faces, _ = tess.tessellate(model.instances[solids[0]])
    assert pool.meshed == len(faces) and pool.failures == 0


def test_failed_workers_leave_the_faces_to_the_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = step21.load(CTC01)
    alone = scene_of(model)
    monkeypatch.setenv(WORKERS_ENV, "2")
    pools: list[FacePool] = []
    made = FacePool.__init__

    def init(self: FacePool, m: step21.StepModel) -> None:
        made(self, m)
        pools.append(self)

    def broken(self: FacePool, folder: Path, jobs: list[int], tess: object) -> None:
        (folder / "result-0.zip").write_bytes(b"not a zip")  # job 1: nothing

    monkeypatch.setattr(FacePool, "__init__", init)
    monkeypatch.setattr(FacePool, "_run", broken)
    assert same_scene(alone, scene_of(model))
    assert pools[0].failures == 2 and pools[0].meshed == 0


def test_an_unwritable_model_leaves_the_faces_to_the_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = step21.load(CTC01)
    alone = scene_of(model)
    monkeypatch.setenv(WORKERS_ENV, "2")

    def fail(_model: object) -> str:
        raise ValueError("cannot write")

    monkeypatch.setattr(step21, "dumps", fail)
    assert same_scene(alone, scene_of(model))


def test_edges_sampled_for_another_item_keep_it_here(
    monkeypatch: pytest.MonkeyPatch, in_process: list[int]
) -> None:
    b = Brep()
    solid = add_box(b)
    b.rep([solid])
    model = step21.loads(b.text())
    monkeypatch.setenv(WORKERS_ENV, "2")
    tess = BrepTessellator(Tolerance(0.01))
    item = model.instances[solid]
    listed = list(tess.faces_of(item))
    edge = next(iter(tess.bound_edges([listed[0][0]])))
    tess.edge_points(model.instances[edge])
    assert FacePool(model)(tess, item, listed, set()) == [None] * len(listed)
    assert in_process == []


def test_unread_edge_curves_are_counted_once() -> None:
    tess = BrepTessellator(Tolerance(0.01))
    b = Brep()
    solid = add_box(b)
    b.rep([solid])
    model = step21.loads(b.text())
    listed = list(tess.faces_of(model.instances[solid]))
    edge = model.instances[next(iter(tess.bound_edges([listed[0][0]])))]
    pts = np.zeros((2, 3))
    tess.adopt_edge(edge, pts, None, "SOME_CURVE")
    tess.adopt_edge(edge, pts, None, "SOME_CURVE")  # already there: nothing
    assert tess.stats.unsupported == Counter({"SOME_CURVE": 1})
    assert tess.is_sampled(edge.id)
    assert list(tess.sampled_edges()) == [(edge.id, pts, None, "SOME_CURVE")]


def test_the_packaged_program_runs_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[list[str]] = []

    def fake(argv: list[str]) -> int:
        called.append(list(argv))
        return 0

    monkeypatch.setattr(launcher, "worker", fake)
    shown: list[str] = []
    status = launcher.launch(
        [WORKER_FLAG, "folder", "1"], show=lambda text, error: shown.append(text)
    )
    assert status == 0 and called == [["folder", "1"]] and shown == []
    assert parallel.main(["only one"]) == 2


def test_the_worker_module_runs_main() -> None:
    from step21_render import _worker

    assert _worker.main is parallel.main
