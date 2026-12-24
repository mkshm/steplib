r"""Finished meshes kept on disk, so that a file opened again loads quickly.

Off unless `Settings.cache_meshes` is set. A `MeshCache` is for one STEP file's
contents; `scene.build_scene` asks it for the meshes before tessellating and
gives it the new ones afterwards. The STEP file itself is still read each
time (the model page, PMI and the exact geometry need it) and never written.

An entry is named by a SHA-256 of everything its meshes depend on: the file's
bytes, the options they were built with, and the versions of this package and
of step21. A changed file or setting therefore never finds an old mesh; it
makes a new entry, and the entries used longest ago are removed once the
folder holds more than `LIMIT` bytes.

An entry is an uncompressed zip of plain arrays (numpy's `.npy` format, with
pickled objects refused both ways) and a JSON description. Its checksums, array
shapes and indices are checked when it is read: anything wrong counts as "not
there", and the file is tessellated as usual.

The folder (`cache_dir`) is `%LOCALAPPDATA%\step21-render\meshes` on Windows,
`~/Library/Caches/step21-render/meshes` on macOS and
`$XDG_CACHE_HOME/step21-render/meshes` (default `~/.cache`) elsewhere, or the
one the environment variable `STEP21_RENDER_CACHE` names.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np
import step21

from .geometry import FloatArray, IntArray
from .mesh import TriangleMesh
from .watertight import MeshCheck

#: Environment variable naming the folder (instead of the default).
CACHE_ENV = "STEP21_RENDER_CACHE"
#: The most bytes kept; the entries used longest ago go first.
LIMIT = 2 * 1024**3
#: Part of every entry's name: raise it when the contents' meaning changes.
FORMAT = 2
_SUFFIX = ".meshes"

type Ranges = dict[int, tuple[int, int]]


class BuiltItem(NamedTuple):
    """A tessellated representation item, in its own coordinates.

    Attributes:
        mesh: The triangles.
        edges: Line segments (k, 2, 3).
        face_ranges: See `scene.Body`.
        edge_ranges: See `scene.Body`.
        solid_check: See `scene.Body`.
    """

    mesh: TriangleMesh
    edges: FloatArray
    face_ranges: Ranges
    edge_ranges: Ranges
    solid_check: MeshCheck | None


@dataclass(slots=True)
class BuiltItems:
    """Everything tessellating a file's items gave.

    Attributes:
        items: The items, by instance id.
        failed: Ids of the items that could not be read (not tried again).
        counts: The `scene.SceneStats` fields tessellation filled.
        unsupported: The entity kinds it approximated or skipped.
    """

    items: dict[int, BuiltItem] = field(default_factory=dict)
    failed: set[int] = field(default_factory=set)
    counts: dict[str, float] = field(default_factory=dict)
    unsupported: Counter[str] = field(default_factory=Counter)


def cache_dir() -> Path:
    """The folder that holds the entries (it may not exist yet)."""
    named = os.environ.get(CACHE_ENV)
    if named:
        return Path(named)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "step21-render" / "meshes"


def _entries(folder: Path) -> list[tuple[float, int, Path]]:
    """`(last used, bytes, path)` of every entry, oldest first."""
    found = []
    try:
        for path in folder.glob(f"*{_SUFFIX}"):
            stat = path.stat()
            found.append((stat.st_mtime, stat.st_size, path))
    except OSError:  # gone meanwhile, or not readable: nothing to list
        pass
    return sorted(found)


def usage(folder: Path | None = None) -> tuple[int, int]:
    """How many entries there are, and their total size in bytes."""
    entries = _entries(folder or cache_dir())
    return len(entries), sum(size for _, size, _ in entries)


def clear(folder: Path | None = None) -> int:
    """Remove every entry (and nothing else in the folder).

    Returns:
        How many were removed.
    """
    removed = 0
    for _, _, path in _entries(folder or cache_dir()):
        try:
            path.unlink()
        except OSError:
            continue  # in use by another viewer
        removed += 1
    return removed


class MeshCache:
    """The meshes of one STEP file's contents, on disk.

    Args:
        contents: The file's bytes.
        folder: Where entries are kept (default `cache_dir()`).
        limit: The most bytes to keep there.
    """

    def __init__(
        self, contents: bytes, folder: Path | None = None, limit: int = LIMIT
    ) -> None:
        self.digest = hashlib.sha256(contents).hexdigest()
        self.folder = cache_dir() if folder is None else folder
        self.limit = limit

    def path(self, options: dict[str, Any]) -> Path:
        """The entry for meshes built with these (JSON-ready) options."""
        from . import __version__

        key = {
            "format": FORMAT,
            "versions": [__version__, step21.__version__],
            "file": self.digest,
            "options": options,
        }
        text = json.dumps(key, sort_keys=True)
        return self.folder / (hashlib.sha256(text.encode()).hexdigest() + _SUFFIX)

    def load(self, options: dict[str, Any]) -> BuiltItems | None:
        """The meshes kept for these options; None if there are none (usable)."""
        path = self.path(options)
        try:
            built = _read(path)
        except (
            OSError,
            EOFError,
            ValueError,  # also JSON and array headers
            KeyError,
            TypeError,
            AttributeError,
            zipfile.BadZipFile,
            NotImplementedError,  # a zip feature this module never writes
        ):
            return None
        with contextlib.suppress(OSError):
            os.utime(path)  # used now: removed last
        return built

    def store(self, options: dict[str, Any], built: BuiltItems) -> None:
        """Keep the meshes, then remove old entries over the limit.

        Raises:
            OSError: If the entry cannot be written (nothing is left of it).
        """
        path = self.path(options)
        self.folder.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".new-", suffix=".tmp", dir=self.folder)
        try:
            with os.fdopen(fd, "wb") as out:
                _write(out, built)
            os.replace(temp, path)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        entries = _entries(self.folder)
        total = sum(size for _, size, _ in entries)
        for _, size, old in entries:
            if total <= self.limit:
                break
            try:
                old.unlink()
            except OSError:
                continue
            total -= size


def _table(ranges: Ranges) -> IntArray:
    rows = [(i, first, count) for i, (first, count) in ranges.items()]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def _write(out: IO[bytes], built: BuiltItems) -> None:
    items = {
        str(i): None if b.solid_check is None else asdict(b.solid_check)
        for i, b in built.items.items()
    }
    about = {
        "items": items,
        "failed": sorted(built.failed),
        "counts": built.counts,
        "unsupported": built.unsupported,
    }
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("about.json", json.dumps(about))
        for i, b in built.items.items():
            for name, array in (
                ("positions", b.mesh.positions),
                ("normals", b.mesh.normals),
                ("colors", b.mesh.colors),
                ("triangles", b.mesh.triangles),
                ("edges", b.edges),
                ("faces", _table(b.face_ranges)),
                ("lines", _table(b.edge_ranges)),
            ):
                with archive.open(f"{i}/{name}.npy", "w", force_zip64=True) as member:
                    plain = array.astype("f8" if array.dtype.kind == "f" else "i8")
                    np.lib.format.write_array(member, plain, allow_pickle=False)


def _array(archive: zipfile.ZipFile, name: str, kind: str, *shape: int) -> Any:
    """An array of the archive: of this dtype kind and (n, *shape), or ValueError.

    The whole member is read, which checks its checksum.
    """
    data = io.BytesIO(archive.read(name))
    array = np.lib.format.read_array(data, allow_pickle=False)
    if array.dtype != np.dtype(kind) or array.shape[1:] != shape or not array.ndim:
        raise ValueError(f"{name}: {array.dtype} {array.shape}")
    return array


def _ranges(table: IntArray, length: int) -> Ranges:
    if len(table) and (
        table[:, 1:].min() < 0 or (table[:, 1] + table[:, 2]).max() > length
    ):
        raise ValueError("a range outside its array")
    return {i: (first, count) for i, first, count in table.tolist()}


def _read(path: Path) -> BuiltItems:
    with zipfile.ZipFile(path) as archive:
        about = json.loads(archive.read("about.json"))
        built = BuiltItems(
            failed={int(i) for i in about["failed"]},
            counts={str(k): v for k, v in about["counts"].items()},
            unsupported=Counter(about["unsupported"]),
        )
        for i, check in about["items"].items():
            positions = _array(archive, f"{i}/positions.npy", "f8", 3)
            triangles = _array(archive, f"{i}/triangles.npy", "i8", 3)
            n = len(positions)
            if len(triangles) and not 0 <= triangles.min() <= triangles.max() < n:
                raise ValueError("a triangle without its vertices")
            normals = _array(archive, f"{i}/normals.npy", "f8", 3)
            colors = _array(archive, f"{i}/colors.npy", "f8", 3)
            if not len(normals) == len(colors) == n:
                raise ValueError("vertices without a normal or a colour")
            edges = _array(archive, f"{i}/edges.npy", "f8", 2, 3)
            faces = _array(archive, f"{i}/faces.npy", "i8", 3)
            lines = _array(archive, f"{i}/lines.npy", "i8", 3)
            built.items[int(i)] = BuiltItem(
                TriangleMesh(positions, normals, colors, triangles),
                edges,
                _ranges(faces, len(triangles)),
                _ranges(lines, len(edges)),
                None if check is None else MeshCheck(**check),
            )
    return built
