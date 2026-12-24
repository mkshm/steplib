"""The `step21-render` command line."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from step21_render import GLUnavailableError, decode_png
from step21_render.__main__ import build_parser, main, output_refusal
from step21_render.settings import Settings, save_settings

from render_support import Brep, add_box
from support import DATA_DIR

CTC01 = str(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp")


def gl_available() -> bool:
    from step21_render.render import create_offscreen_context

    try:
        create_offscreen_context().release()
    except GLUnavailableError:
        return False
    return True


needs_gl = pytest.mark.skipif(not gl_available(), reason="no OpenGL 3.3 context")


def test_stats(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([CTC01, "--stats", "--quality", "draft"]) == 0
    out = capsys.readouterr().out
    assert "nist_ctc_01_asme1_ap242-e1.stp" in out
    assert "bodies:      1 (solid)" in out
    assert "(0 fallback, 0 failed)" in out
    assert "unit:        1 mm" in out
    assert "topology:    117 faces, 318 edges, 206 vertices" in out
    assert "surfaces:    cylinder 57, plane 56, cone 4" in out


def test_stats_reports_unsupported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b = Brep()
    b.rep([add_box(b)])
    text = b.text().replace("=LINE(", "=OFFSET_CURVE_3D(", 1)
    path = tmp_path / "odd.stp"
    path.write_text(text)
    assert main([str(path), "--stats"]) == 0
    assert "unsupported: OFFSET_CURVE_3D x1" in capsys.readouterr().out


def test_unreadable_files_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path / "missing.stp")]) == 2
    other = tmp_path / "notes.txt"
    other.write_text("not a STEP file")
    assert main([str(other)]) == 2  # told before any window opens
    assert "not an ISO 10303-21 (STEP) file" in capsys.readouterr().err
    bad = tmp_path / "bad.stp"
    bad.write_text("ISO-10303-21; this is not a STEP file")
    assert main([str(bad), "--stats"]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_nothing_to_render_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "empty.stp"
    path.write_text(Brep().text())
    assert main([str(path), "--stats"]) == 1
    assert main([str(path), "-o", str(tmp_path / "x.png")]) == 1
    assert "no renderable shape geometry" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--size", "640"],
        ["--size", "0x10"],
        ["--background", "white"],
        ["--view", "side"],
    ],
)
def test_bad_arguments(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["x.stp", *args])
    assert exc.value.code == 2


def test_colour_and_size_parsing() -> None:
    ns = build_parser().parse_args(
        ["x.stp", "--size", " 320 x 200 ", "--background", "#FF8000"]
    )
    assert ns.size == (320, 200)
    assert ns.background == (1.0, 128 / 255, 0.0)
    assert not ns.no_gui and build_parser().parse_args(["x.stp", "--no-gui"]).no_gui


@pytest.mark.parametrize("name", ["part.stp", "PART.STEP", "a.p21", "b.stpz", "c.stpx"])
def test_output_never_has_a_step_extension(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main([CTC01, "-o", str(tmp_path / name), "--stats"])
    assert exc.value.code == 2
    assert "STEP file extension" in capsys.readouterr().err
    assert not (tmp_path / name).exists()


def test_output_never_replaces_the_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "part.png"  # a STEP file under an unexpected name
    text = Path(CTC01).read_text()
    source.write_text(text)
    link = tmp_path / "link.png"
    link.symlink_to(source)
    hard = tmp_path / "hard.png"
    hard.hardlink_to(source)
    for output in (source, link, hard):
        with pytest.raises(SystemExit) as exc:
            main([str(source), "-o", str(output)])
        assert exc.value.code == 2
        assert "is the STEP file being rendered" in capsys.readouterr().err
    assert source.read_text() == text


@pytest.mark.parametrize("head", ["ISO-10303-21;", "\ufeff  \nISO-10303-21;"])
def test_output_never_replaces_another_step_file(
    tmp_path: Path, head: str, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other.png"
    other.write_text(head + "\nHEADER;", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main([CTC01, "-o", str(other)])
    assert exc.value.code == 2
    assert f"{other} is a STEP file" in capsys.readouterr().err
    assert other.read_text(encoding="utf-8").startswith(head)


def test_output_refusal_allows_png_paths(tmp_path: Path) -> None:
    assert output_refusal(str(tmp_path / "new.png"), CTC01) is None
    old = tmp_path / "old.png"
    old.write_bytes(b"\x89PNG\r\n")
    assert output_refusal(str(old), CTC01) is None
    assert output_refusal(str(old), str(tmp_path / "missing.stp")) is None


@needs_gl
def test_render_png(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "part.png"
    args = [CTC01, "-o", str(out), "--size", "240x180", "--quality", "draft"]
    assert main(args) == 0
    image = decode_png(out.read_bytes())
    assert image.shape == (180, 240, 3)
    assert 0.05 < float((image != 255).any(axis=2).mean()) < 0.95
    assert "wrote" in capsys.readouterr().out


@needs_gl
def test_render_options(tmp_path: Path) -> None:
    out = tmp_path / "part.png"
    args = [
        CTC01, "-o", str(out), "--size", "160x120", "--quality", "draft", "--ortho",
        "--azimuth", "30", "--elevation", "120", "--no-edges", "--origin",
        "--background", "#000000",
        "--color", "#00ff00", "--show-hidden",
    ]  # fmt: skip
    assert main(args) == 0
    image = decode_png(out.read_bytes())
    assert tuple(image[0, 0]) == (0, 0, 0)


def test_gl_failure_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from step21_render import render

    def unavailable(self: object, ctx: object = None) -> None:
        raise GLUnavailableError("cannot create an OpenGL 3.3 context: test")

    monkeypatch.setattr(render.OffscreenRenderer, "__init__", unavailable)
    assert main([CTC01, "-o", str(tmp_path / "x.png"), "--quality", "draft"]) == 1
    assert "OpenGL" in capsys.readouterr().err


def test_stats_report_pmi_and_saved_views(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([CTC01, "--stats", "--quality", "draft"]) == 0
    out = capsys.readouterr().out
    assert (
        "pmi:         23 annotation(s), 0 hidden by default, 23 linked to geometry"
        in out
    )
    assert "views:       MBD_0" in out
    assert main([CTC01, "--stats", "--quality", "draft", "--no-pmi"]) == 0
    out = capsys.readouterr().out
    assert "pmi:         0 annotation(s)" in out and "views:       (none)" in out


def test_unknown_saved_view_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    # (The viewer reads the file in a thread: it says so in its status bar.)
    assert main([CTC01, "--saved-view", "MBD_Z", "--quality", "draft", "--stats"]) == 1
    assert "no saved view 'MBD_Z' (the file has: MBD_0)" in capsys.readouterr().err


@needs_gl
def test_render_saved_view_and_without_pmi(tmp_path: Path) -> None:
    base = [CTC01, "--size", "200x150", "--quality", "draft"]
    images = {}
    for label, extra in (
        ("plain", ["--no-pmi"]),
        ("pmi", []),
        ("view", ["--saved-view", "mbd_0"]),
    ):
        out = tmp_path / f"{label}.png"
        assert main([*base, "-o", str(out), *extra]) == 0
        images[label] = decode_png(out.read_bytes())
    dark = {k: int((v.max(axis=2) < 60).sum()) for k, v in images.items()}
    assert dark["pmi"] > dark["plain"]  # the annotations add dark strokes
    assert not np.array_equal(images["view"], images["pmi"])  # another camera


def _triangles(out: str) -> int:
    line = next(x for x in out.splitlines() if x.startswith("triangles:"))
    return int(line.split()[1])


def test_settings_file_is_read_and_created(
    _private_settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _private_settings
    assert main([CTC01, "--stats"]) == 0  # creates the file with the defaults
    assert json.loads(path.read_text()) == Settings().to_dict()
    normal = capsys.readouterr().out
    assert "sewn:        0 boolean operand(s) sewn by position" in normal
    assert main([CTC01, "--stats", "--quality", "draft"]) == 0
    draft = _triangles(capsys.readouterr().out)
    assert draft < _triangles(normal)
    save_settings(Settings.preset("draft"), path)
    assert main([CTC01, "--stats"]) == 0  # the file's accuracy
    assert _triangles(capsys.readouterr().out) == draft
    assert main([CTC01, "--stats", "--quality", "normal"]) == 0  # overridden
    assert _triangles(capsys.readouterr().out) == _triangles(normal)
    assert json.loads(path.read_text()) == Settings.preset("draft").to_dict()
    path.write_text('{"angle": -3}')
    assert main([CTC01, "--stats"]) == 0
    assert "angle: -3 is out of range; 0.5 used" in capsys.readouterr().err
