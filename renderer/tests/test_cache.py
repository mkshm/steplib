"""Meshes kept on disk: the same scene back, and never a wrong one."""

from __future__ import annotations

import io
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from step21_render import cache
from step21_render.__main__ import main
from step21_render.cache import CACHE_ENV, BuiltItems, MeshCache, cache_dir
from step21_render.scene import Scene, load_scene
from step21_render.settings import Settings

from support import DATA_DIR

KEEP = Settings(cache_meshes=True)
BREP = "nist_ctc_01_asme1_ap242-e1.stp"
TESSELLATED = "nist_ftc_08_asme1_ap242-e1-tg.stp"


def entries() -> list[Path]:
    return sorted(cache_dir().glob("*")) if cache_dir().exists() else []


def same(a: Scene, b: Scene) -> None:
    """Everything but the time, and what the cache did, is equal."""
    assert len(a.bodies) == len(b.bodies) > 0
    for x, y in zip(a.bodies, b.bodies, strict=True):
        for name in ("positions", "normals", "colors", "triangles"):
            assert np.array_equal(getattr(x.mesh, name), getattr(y.mesh, name))
        assert np.array_equal(x.edges, y.edges)
        assert x.face_ranges == y.face_ranges and x.edge_ranges == y.edge_ranges
        assert (x.step_id, x.name, x.kind, x.closed) == (
            y.step_id,
            y.name,
            y.kind,
            y.closed,
        )
        assert x.solid_check == y.solid_check and np.array_equal(x.matrix, y.matrix)
    for name in type(a.stats).__slots__:
        if name not in ("seconds", "cache"):
            assert getattr(a.stats, name) == getattr(b.stats, name), name
    assert len(a.annotations) == len(b.annotations) and len(a.views) == len(b.views)


def test_nothing_is_kept_by_default() -> None:
    scene = load_scene(DATA_DIR / BREP, settings=Settings())
    assert scene.stats.cache == "" and not cache_dir().exists()


@pytest.mark.parametrize("name", [BREP, TESSELLATED])
def test_a_reopened_file_gives_the_same_scene(name: str) -> None:
    path = DATA_DIR / name
    before = path.read_bytes(), path.stat().st_mtime_ns
    plain = load_scene(path, settings=Settings())
    first = load_scene(path, settings=KEEP)
    assert first.stats.cache == "kept" and len(entries()) == 1
    stages: list[str] = []
    again = load_scene(path, settings=KEEP, progress=lambda _f, s: stages.append(s))
    assert again.stats.cache == "used" and len(entries()) == 1
    assert "using the kept meshes" in stages
    assert not any(s.startswith("tessellating") for s in stages)
    same(plain, first)
    same(first, again)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_items_that_failed_are_counted_once(tmp_path: Path) -> None:
    text = (DATA_DIR / BREP).read_text()
    head, data = text.split("DATA;", 1)
    broken = tmp_path / "broken.stp"
    data = re.sub(
        r"MANIFOLD_SOLID_BREP\s*\(\s*('[^']*')\s*,\s*#\d+\s*\)",
        r"EXTRUDED_AREA_SOLID(\1,$,$,$,1.)",
        data,
    )
    broken.write_text(head + "DATA;" + data)
    first = load_scene(broken, settings=KEEP)
    again = load_scene(broken, settings=KEEP)
    assert (first.stats.cache, again.stats.cache) == ("kept", "used")
    assert first.bodies == again.bodies == []
    assert first.stats.unsupported == again.stats.unsupported
    assert sum(first.stats.unsupported.values()) > 0


def test_another_file_or_option_is_another_entry(tmp_path: Path) -> None:
    contents = (DATA_DIR / BREP).read_bytes()
    copy = tmp_path / "copy.stp"
    copy.write_bytes(contents)
    load_scene(DATA_DIR / BREP, settings=KEEP)
    assert load_scene(copy, settings=KEEP).stats.cache == "used"  # the same contents
    copy.write_bytes(contents + b"\n")
    assert load_scene(copy, settings=KEEP).stats.cache == "kept"
    draft = KEEP.with_quality("draft")
    assert load_scene(copy, settings=draft).stats.cache == "kept"
    red = load_scene(copy, settings=draft, default_color=(1.0, 0.0, 0.0))
    assert red.stats.cache == "kept"
    assert load_scene(copy, settings=draft, show_hidden=True).stats.cache == "kept"
    assert len(entries()) == 5


def test_another_version_does_not_use_it(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MeshCache(b"x")
    here = store.path({})
    monkeypatch.setattr("step21_render.__version__", "0.0.0")
    assert store.path({}) != here


def test_a_damaged_entry_is_not_used() -> None:
    path = DATA_DIR / BREP
    plain = load_scene(path, settings=KEEP)
    (entry,) = entries()
    good = entry.read_bytes()
    flipped = bytearray(good)
    flipped[len(good) // 2] ^= 0xFF  # inside an array: only its checksum tells
    for bad in (b"", b"not a zip", good[: len(good) // 2], bytes(flipped)):
        entry.write_bytes(bad)
        scene = load_scene(path, settings=KEEP)
        assert scene.stats.cache == "kept"  # tessellated, and replaced
        same(plain, scene)
    assert load_scene(path, settings=KEEP).stats.cache == "used"


@pytest.mark.parametrize(
    ("member", "array"),
    [
        ("triangles", np.full((1, 3), 10**9)),  # would read past the vertices
        ("triangles", np.full((1, 3), -1)),
        ("triangles", np.zeros((1, 4), dtype=np.int64)),
        ("normals", np.zeros((1, 3))),
        ("positions", np.zeros((1, 3), dtype=np.float32)),
        ("faces", np.array([[1, 0, 10**9]])),
        ("lines", np.array([[1, -1, 1]])),
        ("edges", np.array([[{"an": "object"}]], dtype=object)),  # a pickle
    ],
)
def test_arrays_that_do_not_fit_are_refused(
    member: str, array: np.ndarray, tmp_path: Path
) -> None:
    contents = (DATA_DIR / BREP).read_bytes()
    load_scene(DATA_DIR / BREP, settings=KEEP)
    (entry,) = entries()
    forged = tmp_path / "forged"
    with zipfile.ZipFile(entry) as old, zipfile.ZipFile(forged, "w") as new:
        for name in old.namelist():
            data = old.read(name)
            if name.endswith(f"/{member}.npy"):
                out = io.BytesIO()
                np.save(out, array, allow_pickle=array.dtype == object)
                data = out.getvalue()
            new.writestr(name, data)
    store = MeshCache(contents)
    store.path({}).write_bytes(entry.read_bytes())
    assert store.load({}) is not None
    store.path({}).write_bytes(forged.read_bytes())
    assert store.load({}) is None


def test_the_entries_used_longest_ago_go_first(tmp_path: Path) -> None:
    folder = tmp_path / "kept"
    store = MeshCache(b"x", folder, limit=10**9)
    for n in range(3):
        store.store({"n": n}, BuiltItems())
        os.utime(store.path({"n": n}), (1000 + n, 1000 + n))
    (folder / "other.txt").write_text("not ours")
    count, size = cache.usage(folder)
    assert count == 3 and size > 0
    assert store.load({"n": 0}) == BuiltItems()  # used: now the newest
    store.limit = size  # room for three
    store.store({"n": 3}, BuiltItems())
    left = [n for n in range(4) if store.path({"n": n}).exists()]
    assert left == [0, 2, 3]
    assert cache.clear(folder) == 3
    assert [p.name for p in folder.iterdir()] == ["other.txt"]
    assert cache.usage(folder) == (0, 0) == cache.usage(tmp_path / "missing")


def test_a_folder_that_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(CACHE_ENV, str(blocker / "meshes"))
    scene = load_scene(DATA_DIR / BREP, settings=KEEP)
    assert scene.bodies and scene.stats.cache.startswith("not kept: ")


def test_a_failed_write_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        MeshCache(b"x", tmp_path).store({}, BuiltItems())
    assert list(tmp_path.iterdir()) == []


def test_the_command_line_follows_the_setting(
    _private_settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = str(DATA_DIR / BREP)
    assert main([file, "--stats"]) == 0
    assert "mesh cache" not in capsys.readouterr().out
    _private_settings.write_text('{"cache_meshes": true}')
    for expected in ("kept", "used"):
        assert main([file, "--stats"]) == 0
        assert f"mesh cache:  {expected}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("win32", {"LOCALAPPDATA": "/local"}, "/local/step21-render/meshes"),
        ("win32", {}, "~/AppData/Local/step21-render/meshes"),
        ("darwin", {}, "~/Library/Caches/step21-render/meshes"),
        ("linux", {"XDG_CACHE_HOME": "/xdg"}, "/xdg/step21-render/meshes"),
        ("linux", {}, "~/.cache/step21-render/meshes"),
    ],
)
def test_folder_per_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, env: dict[str, str], expected: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    for name in (CACHE_ENV, "LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert cache_dir() == Path(expected).expanduser()
