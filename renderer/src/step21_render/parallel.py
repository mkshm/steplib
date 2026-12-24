"""Meshing the faces of a large B-rep item in worker processes.

Python runs one thread of Python code at a time, and tessellation is mostly
Python code, so the faces of an item with many of them are shared out among
copies of this program instead (`FacePool`). Nothing is pickled and no socket
is opened: a worker is started with a plain argument list (no shell), reads
the model the parent wrote to a private temporary folder (`subprocess`
only ever starts this program itself), and writes its
meshes there as `.npy` arrays and JSON, which the parent reads back with
pickled objects refused and checks. Each worker appends a byte to a progress
file per face, which is how the parent reports progress.

A worker samples the edges of its faces itself; edge sampling is
deterministic, so faces meshed by different workers still meet exactly, and
the parent adopts each edge's samples once (`BrepTessellator.adopt_edge`) and
joins the faces as usual. The meshes are bit for bit those of meshing in one
process. Whatever goes wrong with a worker (it fails, its results do not
check out), its faces are meshed by the parent instead.

The number of workers is automatic: none for an item of fewer than
`MIN_FACES` faces (starting one costs about as much as reading the file),
else one per `FACES_PER_WORKER` faces, at most one per processor and
`MAX_WORKERS`. The environment variable `STEP21_RENDER_WORKERS` sets it
instead (0 turns workers off).
"""

from __future__ import annotations

import io
import json
import os
import subprocess  # nosec B404
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import IO, Any
from zipfile import BadZipFile

import numpy as np
import step21
from step21 import EntityInstance, StepError, StepModel

from .brep import BrepStats, BrepTessellator
from .geometry import FloatArray, Tolerance
from .tessellate import FaceMesh

#: Environment variable giving the number of workers (instead of automatic).
WORKERS_ENV = "STEP21_RENDER_WORKERS"
#: The argument that makes the packaged program a worker (`launcher`).
WORKER_FLAG = "--tessellate-worker"
#: Items with fewer faces are meshed in the process itself.
MIN_FACES = 1000
#: Faces per worker (fewer workers for an item with fewer faces).
FACES_PER_WORKER = 300
#: The most workers (each holds the whole model in memory).
MAX_WORKERS = 6
#: Faces are taken in runs this long: neighbours share edges, which a
#: worker samples once for all its faces, and short runs keep the load even.
RUN = 16
#: Seconds between looks at the workers' progress.
_POLL = 0.05

_MODEL = "model.p21"


def worker_count(faces: int) -> int:
    """How many workers mesh an item of `faces` faces (0: none)."""
    chosen = os.environ.get(WORKERS_ENV, "").strip()
    if chosen:
        try:
            return max(0, min(int(chosen), faces))
        except ValueError:
            return 0
    if faces < MIN_FACES:
        return 0
    return max(0, min(os.cpu_count() or 1, MAX_WORKERS, faces // FACES_PER_WORKER))


def worker_command(folder: Path, index: int) -> list[str]:
    """The command that starts worker `index` on the jobs in `folder`."""
    if getattr(sys, "frozen", False):  # the packaged program (`launcher`)
        return [sys.executable, WORKER_FLAG, str(folder), str(index)]
    # -P (safe path): the current folder is not put on the import path, so a
    # module planted where the viewer was started is never imported.
    worker = "step21_render._worker"
    return [sys.executable, "-P", "-m", worker, str(folder), str(index)]


def runs(order: Sequence[int]) -> list[list[int]]:
    """Face indices in runs of `RUN`, in the given order."""
    return [list(order[a : a + RUN]) for a in range(0, len(order), RUN)]


def neighbourly(edges: Sequence[set[int]]) -> list[int]:
    """Face indices ordered so that neighbours (sharing an edge) come together.

    Breadth first from each face not yet reached, so a stretch of the order
    is a patch of the surface: a worker meshing it samples the edges inside
    once, and only the patch's rim again elsewhere.

    Args:
        edges: The edge ids of each face.
    """
    faces_of: dict[int, list[int]] = {}
    for face, ids in enumerate(edges):
        for e in ids:
            faces_of.setdefault(e, []).append(face)
    order: list[int] = []
    reached = [False] * len(edges)
    for seed in range(len(edges)):
        if reached[seed]:
            continue
        reached[seed] = True
        frontier = [seed]
        while frontier:
            order.extend(frontier)
            following = []
            for face in frontier:
                for e in sorted(edges[face]):
                    for other in faces_of[e]:
                        if not reached[other]:
                            reached[other] = True
                            following.append(other)
            frontier = following
    return order


def claim_order(total: int, worker: int, workers: int) -> list[int]:
    """The runs a worker tries to take, in order.

    Each starts at its own place in the list and goes on round it, so
    workers take neighbouring runs (which share edges) until they meet.
    """
    start = worker * total // max(workers, 1)
    return [*range(start, total), *range(start)]


class FacePool:
    """Meshes the faces of large items in worker processes.

    Set as `BrepTessellator.parallel`. Each item's work goes through a
    temporary folder of its own, removed when the item is done.

    Args:
        model: The model the tessellator reads (short names expanded and
            references resolved): the workers read a copy.
    """

    def __init__(self, model: StepModel) -> None:
        self.model = model
        self._text: str | None = None
        #: Workers that failed (their faces were meshed here instead).
        self.failures = 0
        #: Faces meshed by workers.
        self.meshed = 0

    def __call__(
        self,
        tess: BrepTessellator,
        item: EntityInstance,
        listed: list[tuple[EntityInstance, bool]],
        used: set[int],
    ) -> list[FaceMesh | None]:
        """Mesh an item's faces in workers, where that is worth it.

        Returns:
            A mesh (not yet flipped) for each face a worker meshed, None for
            the others (all of them for a small item).
        """
        out: list[FaceMesh | None] = [None] * len(listed)
        workers = worker_count(len(listed))
        faces = [face for face, _ in listed]
        if workers < 1 or any(tess.is_sampled(e) for e in tess.bound_edges(faces)):
            # An edge sampled for another item was sampled knowing that
            # item's surfaces too: a worker would sample it differently.
            return out
        with tempfile.TemporaryDirectory(prefix="step21-render-") as name:
            try:
                if self._text is None:
                    self._text = step21.dumps(self.model)
                (Path(name) / _MODEL).write_text(self._text, encoding="utf-8")
            except (OSError, ValueError, TypeError, StepError):
                self.failures += workers
                return out
            self._share(Path(name), tess, item, listed, workers, used, out)
        return out

    def _share(
        self,
        folder: Path,
        tess: BrepTessellator,
        item: EntityInstance,
        listed: list[tuple[EntityInstance, bool]],
        workers: int,
        used: set[int],
        out: list[FaceMesh | None],
    ) -> None:
        """Run `workers` workers on the faces and put what they meshed in `out`.

        The runs of faces are a queue in the folder: a file per run, which a
        worker takes by renaming it (atomic, so each run is taken once).
        """
        queue = runs(neighbourly([tess.bound_edges([f]) for f, _ in listed]))
        about = {
            "item": item.id,
            "tolerance": asdict(tess.tol),
            "angle_unit": tess.angle_unit,
            "runs": queue,
            "ids": [face.id for face, _ in listed],
            "workers": workers,
        }
        (folder / "job.json").write_text(json.dumps(about), encoding="utf-8")
        for r in range(len(queue)):
            (folder / f"run-{r}").touch()
        jobs = list(range(workers))
        self._run(folder, jobs, tess)
        model = item._model
        for job in jobs:
            try:
                result = read_result(folder / f"result-{job}.zip", len(listed))
                if model is None:  # pragma: no cover - instances of a model
                    raise ValueError("the item is not in a model")
                for edge_id, pts, ts, unsupported in result.edges:
                    tess.adopt_edge(model.instances[edge_id], pts, ts, unsupported)
            except (OSError, ValueError, KeyError, TypeError, StepError, BadZipFile):
                self.failures += 1
                continue
            for index, mesh in zip(result.faces, result.meshes, strict=True):
                if out[index] is None:
                    out[index] = mesh
                    self.meshed += 1
            used.update(result.used)
            _add_stats(tess.stats, result.stats)

    def _run(self, folder: Path, jobs: list[int], tess: BrepTessellator) -> None:
        """Start the workers, report their progress, wait for them all."""
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # Windows: no console
        logs: list[IO[bytes]] = []
        procs: list[subprocess.Popen[bytes]] = []
        try:
            for job in jobs:
                log = open(folder / f"errors-{job}.txt", "wb")  # noqa: SIM115 - closed below
                logs.append(log)
                # Our own program, with a fixed argument list and no shell.
                command = worker_command(folder, job)
                options: dict[str, Any] = {"stdin": subprocess.DEVNULL, "cwd": folder}
                options |= {"stdout": subprocess.DEVNULL, "stderr": log}
                proc = subprocess.Popen(command, creationflags=flags, **options)  # noqa: S603  # nosec B603
                procs.append(proc)
            reported = 0
            while True:
                running = any(p.poll() is None for p in procs)
                done = sum(_size(folder / f"progress-{job}") for job in jobs)
                if tess.on_face is not None:
                    for _ in range(reported, done):
                        tess.on_face()
                reported = max(reported, done)
                if not running:
                    break
                time.sleep(_POLL)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                p.wait()
            for opened in logs:
                opened.close()


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _add_stats(into: BrepStats, extra: BrepStats) -> None:
    into.faces += extra.faces
    into.fallback_faces += extra.fallback_faces
    into.failed_faces += extra.failed_faces
    into.max_residual = max(into.max_residual, extra.max_residual)
    into.unsupported.update(extra.unsupported)
    into.unprojected += extra.unprojected


# --------------------------------------------------------------------------
# Results: arrays and JSON in a zip, never pickled
# --------------------------------------------------------------------------
type Plain = bool | int | float | str | list[Plain] | None


def _plain(value: object) -> Plain:
    """A vertex or side label as JSON (tuples become lists)."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    raise TypeError(f"cannot write a label of type {type(value).__name__}")


def _label(value: Any) -> Any:
    """A label read back (lists become tuples again)."""
    if isinstance(value, list):
        return tuple(_label(v) for v in value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise ValueError(f"not a label: {value!r}")


class Result:
    """What a worker sent back.

    Attributes:
        faces: The indices of the faces it meshed.
        meshes: Their meshes.
        edges: `BrepTessellator.sampled_edges` of the worker.
        used: The edges its faces use.
        stats: What meshing its faces counted (the edges' unread curves
            are with `edges`, counted once whoever sampled them).
    """

    def __init__(
        self,
        faces: list[int],
        meshes: list[FaceMesh],
        edges: list[tuple[int, FloatArray, FloatArray | None, str | None]],
        used: set[int],
        stats: BrepStats,
    ) -> None:
        self.faces, self.meshes = faces, meshes
        self.edges, self.used, self.stats = edges, used, stats


def write_result(
    out: IO[bytes],
    faces: Sequence[int],
    meshes: Sequence[FaceMesh],
    tess: BrepTessellator,
    used: set[int],
    stats: BrepStats,
) -> None:
    """Write a worker's meshes and edges (see `read_result`)."""
    edges = list(tess.sampled_edges())
    about = {
        "faces": list(faces),
        "residual": [m.residual for m in meshes],
        "fallback": [m.fallback for m in meshes],
        "nodes": [[_plain(n) for n in m.nodes] for m in meshes],
        "border": [[[i, j, _plain(side)] for i, j, side in m.border] for m in meshes],
        "used": sorted(used),
        "stats": {
            "faces": stats.faces,
            "fallback_faces": stats.fallback_faces,
            "failed_faces": stats.failed_faces,
            "max_residual": stats.max_residual,
            "unprojected": stats.unprojected,
            "unsupported": dict(stats.unsupported),
        },
        "edges": [i for i, *_ in edges],
        "unsupported_edges": [kind for *_, kind in edges],
    }
    empty3 = np.empty((0, 3))
    arrays = {
        "positions": np.concatenate([m.positions for m in meshes] or [empty3]),
        "normals": np.concatenate([m.normals for m in meshes] or [empty3]),
        "triangles": np.concatenate(
            [np.asarray(m.triangles).reshape(-1, 3) for m in meshes]
            or [np.empty((0, 3), dtype=np.int64)]
        ),
        "counts": np.array(
            [
                (len(m.positions), len(np.asarray(m.triangles).reshape(-1, 3)))
                for m in meshes
            ],
            dtype=np.int64,
        ).reshape(-1, 2),
        "edge_points": np.concatenate([p for _, p, _, _ in edges] or [empty3]),
        "edge_counts": np.array([len(p) for _, p, _, _ in edges], dtype=np.int64),
        "edge_ts": np.concatenate(
            [t for _, _, t, _ in edges if t is not None] or [np.empty(0)]
        ),
        "ts_counts": np.array(
            [-1 if t is None else len(t) for _, _, t, _ in edges], dtype=np.int64
        ),
    }
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("about.json", json.dumps(about))
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                plain = array.astype("f8" if array.dtype.kind == "f" else "i8")
                np.lib.format.write_array(member, plain, allow_pickle=False)


def _array(archive: zipfile.ZipFile, name: str, kind: str, *shape: int) -> Any:
    array = np.lib.format.read_array(
        io.BytesIO(archive.read(f"{name}.npy")), allow_pickle=False
    )
    if array.dtype != np.dtype(kind) or array.shape[1:] != shape or not array.ndim:
        raise ValueError(f"{name}: {array.dtype} {array.shape}")
    return array


def _split(array: Any, counts: Any) -> list[Any]:
    if (counts < 0).any() or int(counts.sum()) != len(array):
        raise ValueError("counts do not add up")
    return np.split(array, np.cumsum(counts)[:-1]) if len(counts) else []


def read_result(path: Path, count: int) -> Result:
    """Read and check what a worker wrote, for an item of `count` faces.

    Raises:
        OSError: If it cannot be read.
        ValueError: If anything in it does not check out.
        KeyError: If something is missing.
        TypeError: If a value has the wrong type.
    """
    with zipfile.ZipFile(path) as archive:
        about = json.loads(archive.read("about.json"))
        positions = _array(archive, "positions", "f8", 3)
        normals = _array(archive, "normals", "f8", 3)
        triangles = _array(archive, "triangles", "i8", 3)
        counts = _array(archive, "counts", "i8", 2)
        edge_points = _array(archive, "edge_points", "f8", 3)
        edge_counts = _array(archive, "edge_counts", "i8")
        edge_ts = _array(archive, "edge_ts", "f8")
        ts_counts = _array(archive, "ts_counts", "i8")
    faces = [int(i) for i in about["faces"]]
    if len(counts) != len(faces) or len(positions) != len(normals):
        raise ValueError("the meshes do not match the faces")
    if any(not 0 <= i < count for i in faces) or len(set(faces)) != len(faces):
        raise ValueError("the result is for other faces")
    meshes = []
    for k, (pos, nor, tri) in enumerate(
        zip(
            _split(positions, counts[:, 0]),
            _split(normals, counts[:, 0]),
            _split(triangles, counts[:, 1]),
            strict=True,
        )
    ):
        if len(tri) and (tri.min() < 0 or tri.max() >= len(pos)):
            raise ValueError("a triangle refers to no vertex")
        meshes.append(
            FaceMesh(
                pos,
                nor,
                tri,
                float(about["residual"][k]),
                bool(about["fallback"][k]),
                [_label(x) for x in about["nodes"][k]],
                [(int(i), int(j), _label(side)) for i, j, side in about["border"][k]],
            )
        )
    ids = [int(i) for i in about["edges"]]
    kinds = about["unsupported_edges"]
    if (
        len(ids) != len(edge_counts)
        or len(ids) != len(ts_counts)
        or len(kinds) != len(ids)
    ):
        raise ValueError("edge lists differ in length")
    points = _split(edge_points, edge_counts)
    with_ts = ts_counts >= 0
    ts_list = iter(_split(edge_ts, ts_counts[with_ts]))
    edges = []
    for k, i in enumerate(ids):
        ts = next(ts_list) if with_ts[k] else None
        if ts is not None and len(ts) != len(points[k]):
            raise ValueError("an edge's parameters do not match its samples")
        kind = kinds[k]
        if kind is not None and not isinstance(kind, str):
            raise TypeError("an unread curve kind is not text")
        edges.append((i, points[k], ts, kind))
    s = about["stats"]
    stats = BrepStats(
        faces=int(s["faces"]),
        fallback_faces=int(s["fallback_faces"]),
        failed_faces=int(s["failed_faces"]),
        max_residual=float(s["max_residual"]),
        unsupported=Counter({str(k): int(v) for k, v in s["unsupported"].items()}),
        unprojected=int(s["unprojected"]),
    )
    return Result(faces, meshes, edges, {int(i) for i in about["used"]}, stats)


# --------------------------------------------------------------------------
# The worker
# --------------------------------------------------------------------------
def work(folder: Path, job: int) -> None:
    """Mesh the faces of job `job` in `folder` (what a worker does).

    Raises:
        OSError: If the folder cannot be read or written.
        StepError: If the model cannot be read.
        ValueError: If the job does not fit the model.
    """
    about = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    model = step21.load(folder / _MODEL)
    item = model.instances[int(about["item"])]
    tess = BrepTessellator(Tolerance(**about["tolerance"]), float(about["angle_unit"]))
    listed = list(tess.faces_of(item))
    tess.note_edges([face for face, _ in listed])
    # Count only what meshing the faces adds (the parent counted the rest);
    # unread edge curves go with the edges, counted once by the parent.
    tess.stats = BrepStats()
    if [face.id for face, _ in listed] != about["ids"]:
        raise ValueError("the item's faces are not the ones listed")
    queue = about["runs"]
    used: set[int] = set()
    faces: list[int] = []
    meshes = []
    with open(folder / f"progress-{job}", "ab", buffering=0) as progress:
        for r in claim_order(len(queue), job, int(about["workers"])):
            try:
                os.rename(folder / f"run-{r}", folder / f"taken-{r}")
            except OSError:  # another worker took it
                continue
            for index in queue[r]:
                face, _ = listed[int(index)]
                faces.append(int(index))
                meshes.append(tess.face(face, used))
                progress.write(b".")
    stats = tess.stats
    for _, _, _, kind in tess.sampled_edges():
        if kind is not None:
            stats.unsupported[kind] -= 1
    stats.unsupported = +stats.unsupported  # drop the zeros
    partial = folder / f"result-{job}.part"
    with open(partial, "wb") as out:
        write_result(out, faces, meshes, tess, used, stats)
    os.replace(partial, folder / f"result-{job}.zip")


def main(argv: Sequence[str]) -> int:
    """A worker's entry point: `main([folder, job])`; returns the exit status."""
    if len(argv) != 2:
        print("usage: <folder> <job>", file=sys.stderr)
        return 2
    work(Path(argv[0]), int(argv[1]))
    return 0
