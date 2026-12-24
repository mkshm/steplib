"""Settings, the per-user settings file, and how they reach the tessellation."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

from step21_render.geometry import Tolerance
from step21_render.settings import (
    CONFIG_ENV,
    Settings,
    config_dir,
    config_path,
    load_settings,
    save_settings,
)


def test_defaults_match_the_normal_quality() -> None:
    s = Settings()
    assert s.quality() == "normal"
    assert s.tolerance(10.0) == Tolerance.for_size(10.0, "normal")
    fine = Settings.preset("fine")
    assert fine.tolerance(2.0) == Tolerance.for_size(2.0, "fine")
    assert s.with_quality("draft") == Settings.preset("draft")
    assert Settings(sag=0.123).quality() is None
    assert s.tolerance(0.0).sag > 0
    with pytest.raises(ValueError, match="unknown quality"):
        Settings.preset("ultra")


def test_from_dict_validates() -> None:
    s, problems = Settings.from_dict(
        {"sag": 2e-3, "angle": 500, "max_segments": 2.5, "weld": True, "x": 1}
    )
    assert s == Settings(sag=2e-3, angle=90.0)
    assert len(problems) == 3
    assert "angle" in problems[0] and "max_segments" in problems[1]
    s, problems = Settings.from_dict({"weld": math.nan, "max_segments": 4})
    assert s == Settings(max_segments=8) and len(problems) == 2
    assert Settings.from_dict([1, 2]) == (
        Settings(),
        ["the settings are not a JSON object"],
    )
    assert Settings.from_dict({}) == (Settings(), [])


def test_keeping_meshes_is_off_until_asked_for(_private_settings: Path) -> None:
    load_settings()
    assert json.loads(_private_settings.read_text())["cache_meshes"] is False
    assert Settings.from_dict({"cache_meshes": True}) == (
        Settings(cache_meshes=True),
        [],
    )
    for bad in ("yes", 1, None):
        s, problems = Settings.from_dict({"cache_meshes": bad})
        assert not s.cache_meshes and "cache_meshes" in problems[0]
    assert Settings(cache_meshes=True).same_meshes(Settings())
    assert not Settings(sag=0.01).same_meshes(Settings())


def test_the_file_is_created_read_and_saved(_private_settings: Path) -> None:
    path = _private_settings
    assert config_path() == path and not path.exists()
    assert load_settings() == (Settings(), [])
    assert json.loads(path.read_text()) == Settings().to_dict()  # created
    chosen = Settings(sag=5e-4, angle=10.0, max_segments=1024, weld=1e-6)
    assert save_settings(chosen) == path
    assert load_settings() == (chosen, [])
    assert [p.name for p in path.parent.iterdir()] == ["config.json"]  # no temp
    path.write_text('{"angle": "steep"}')
    s, problems = load_settings()
    assert s == Settings() and "angle" in problems[0] and str(path) in problems[0]
    path.write_text("{not json")
    s, problems = load_settings()
    assert s == Settings() and "cannot read" in problems[0]
    assert path.read_text() == "{not json"  # left for the user to fix


def test_unwritable_file(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    s, problems = load_settings(blocker / "config.json")  # a file as a folder
    assert s == Settings() and "cannot create" in problems[0]
    with pytest.raises(OSError):
        save_settings(Settings(), blocker / "config.json")


def test_failed_write_leaves_no_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        save_settings(Settings(), tmp_path / "config.json")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("platform", "env", "expected"),
    [
        ("win32", {"APPDATA": "/roaming"}, "/roaming/step21-render"),
        ("win32", {}, "~/AppData/Roaming/step21-render"),
        ("darwin", {}, "~/Library/Application Support/step21-render"),
        ("linux", {"XDG_CONFIG_HOME": "/xdg"}, "/xdg/step21-render"),
        ("linux", {}, "~/.config/step21-render"),
    ],
)
def test_config_folder_per_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    env: dict[str, str],
    expected: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    for name in ("APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert config_dir() == Path(expected).expanduser()
    monkeypatch.delenv(CONFIG_ENV)
    assert config_path() == Path(expected).expanduser() / "config.json"
