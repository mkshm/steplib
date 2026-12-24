"""The packaged app's entry point: no console, so messages are shown in boxes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from step21_render import __version__, launcher
from step21_render.short_names import default_file


class Shown(list[tuple[str, bool]]):
    def __call__(self, text: str, *, error: bool) -> None:
        self.append((text, error))


def test_without_a_file_it_says_what_to_do() -> None:
    shown = Shown()
    assert launcher.launch([], show=shown) == 0
    assert len(shown) == 1 and ".stp" in shown[0][0] and not shown[0][1]


def test_errors_are_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.stp"
    bad.write_text("not a STEP file")
    for path, words in ((bad, "cannot read"), (tmp_path / "no.stp", "cannot read")):
        shown = Shown()
        assert launcher.launch([str(path)], show=shown) == 2
        assert len(shown) == 1 and words in shown[0][0] and shown[0][1]
    shown = Shown()
    assert launcher.launch(["--nonsense"], show=shown) == 2
    assert "usage" in shown[0][0] and shown[0][1]


def test_crashes_are_shown() -> None:
    def crash(_: Sequence[str]) -> int:
        raise ZeroDivisionError("oops")

    shown = Shown()
    assert launcher.launch(["x"], run=crash, show=shown) == 1
    assert "ZeroDivisionError: oops" in shown[0][0] and shown[0][1]
    shown = Shown()
    assert launcher.launch(["x"], run=lambda _: 3, show=shown) == 3
    assert "3" in shown[0][0]


def test_version_is_shown_and_success_is_silent() -> None:
    shown = Shown()
    assert launcher.launch(["--version"], show=shown) == 0
    assert __version__ in shown[0][0] and not shown[0][1]
    shown = Shown()
    assert launcher.launch(["x"], run=lambda _: 0, show=shown) == 0
    assert shown == []


def test_a_file_from_explorer_is_opened_from_the_pictures_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Pictures").mkdir()
    part = tmp_path / "a part.stp"
    part.write_text("")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    seen: list[tuple[str, Path]] = []

    def run(args: Sequence[str]) -> int:
        seen.append((args[0], Path.cwd()))
        return 0

    assert launcher.launch(["a part.stp"], run=run) == 0
    assert seen == [(str(part.resolve()), (tmp_path / "Pictures").resolve())]


def test_short_names_of_the_packaged_app_are_the_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert default_file() == tmp_path / "step21-render" / "short-names.txt"
