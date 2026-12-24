"""The `step21` command line (src/step21/__main__.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

import step21
from step21.__main__ import main

from support import DATA_DIR, step_text

CORPUS_FILE = str(DATA_DIR / "nist_ctc_01_asme1_ap242-e1.stp")

DEMO_SCHEMA = """
SCHEMA demo;
ENTITY point; name : STRING; END_ENTITY;
ENTITY widget; name : STRING; anchor : point; END_ENTITY;
END_SCHEMA;
"""


@pytest.fixture
def small_file(tmp_path: Path) -> Path:
    path = tmp_path / "small.stp"
    path.write_text(
        step_text(
            "#1=POINT('p');#2=WIDGET('w',#1);#3=WIDGET('x',#1);"
            "#4=(POINT('c')WIDGET('c',#1));",
            schema="DEMO",
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "demo.exp"
    path.write_text(DEMO_SCHEMA, encoding="utf-8")
    return path


def test_info(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info", CORPUS_FILE]) == 0
    out = capsys.readouterr().out
    assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING" in out
    assert "file_name     : 'nist_ctc_01_asme1_ap242-e1.stp'" in out
    assert "instances     : 4350" in out


def test_types(small_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["types", str(small_file), "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert "WIDGET" in out  # the most common keyword (3 records)
    assert "POINT" not in out  # cut off by --limit 1
    assert "2 distinct keywords" in out


def test_show_with_resolve(
    small_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["show", str(small_file), "2", "-r"]) == 0
    out = capsys.readouterr().out
    assert "#2=WIDGET('w',#1)" in out
    assert "-> #1 POINT" in out


def test_grep_with_limit(small_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grep", str(small_file), "widget", "-n", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["#2=WIDGET('w',#1)", "#3=WIDGET('x',#1)"]


def test_validate_integrity_only(
    small_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", str(small_file)]) == 0
    assert "VALID" in capsys.readouterr().out


def test_validate_with_schema_reports_and_limits(
    tmp_path: Path, schema_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.stp"
    bad.write_text(
        step_text(
            "#1=WIDGET('a');#2=WIDGET('b');#3=GADGET();#4=WIDGET('w',5);",
            schema="DEMO",
        ),
        encoding="utf-8",
    )
    argv = ["validate", str(bad), "-s", str(schema_file), "-w", "-n", "1"]
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "schema demo: 2 entities, 0 types" in out
    assert out.count("(arity)") == 1  # --limit 1 stops after the first issue
    assert "..." in out
    assert "INVALID" in out


def test_validate_hides_warnings_by_default(
    tmp_path: Path, schema_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "warn.stp"
    f.write_text(step_text("#1=GADGET();", schema="DEMO"), encoding="utf-8")
    assert main(["validate", str(f), "-s", str(schema_file)]) == 0
    out = capsys.readouterr().out
    assert "unknown-entity" not in out
    assert "1 warning(s)" in out


def test_fmt_to_stdout(small_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["fmt", str(small_file)]) == 0
    out = capsys.readouterr().out
    assert step21.loads(out)[4].keywords == ["POINT", "WIDGET"]


def test_fmt_to_file(
    small_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "out.stp"
    assert main(["fmt", str(small_file), "-o", str(dest)]) == 0
    assert "wrote" in capsys.readouterr().err
    assert len(step21.load(dest)) == 4


def test_missing_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["info", str(tmp_path / "nope.stp")]) == 2
    assert capsys.readouterr().err.startswith("step21: ")


def test_syntax_error_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "broken.stp"
    f.write_text("ISO-10303-21;HEADER;", encoding="utf-8")
    assert main(["info", str(f)]) == 2
    assert "unterminated HEADER" in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert step21.__version__ in capsys.readouterr().out


def test_schema_command_reports_counts_and_issues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good.exp"
    good.write_text(
        "SCHEMA s; ENTITY a; x : REAL; END_ENTITY; END_SCHEMA;", encoding="utf-8"
    )
    assert main(["schema", str(good)]) == 0
    out = capsys.readouterr().out
    assert "schema s" in out and "entities            : 1" in out
    assert "0 error(s), 0 warning(s)" in out

    bad = tmp_path / "bad.exp"
    bad.write_text(
        "SCHEMA s; ENTITY a; x : nope; y : gone; END_ENTITY; "
        "ENTITY fixed; END_ENTITY; END_SCHEMA;",
        encoding="utf-8",
    )
    assert main(["schema", str(bad), "-n", "1"]) == 1
    out = capsys.readouterr().out
    assert "unknown type 'nope'" in out and "..." in out
    assert "2 error(s), 1 warning(s)" in out


def test_express_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "short.exp"
    src.write_text(
        "SCHEMA app; USE FROM lib (a); END_SCHEMA;"
        "SCHEMA lib; ENTITY a; x : REAL; END_ENTITY; ENTITY b; END_ENTITY;"
        " END_SCHEMA;",
        encoding="utf-8",
    )
    assert main(["express", str(src)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SCHEMA app;\n  USE FROM lib (a);\n")
    target = tmp_path / "lf.exp"
    assert main(["express", str(src), "--long-form", "-o", str(target)]) == 0
    assert "wrote" in capsys.readouterr().err
    text = target.read_text(encoding="utf-8")
    assert text.startswith("SCHEMA app_lf;") and "ENTITY b" not in text
    assert main(["express", str(src), "-l", "--everything", "--name", "x"]) == 0
    assert "SCHEMA x;" in (out := capsys.readouterr().out) and "ENTITY b" in out
    assert main(["express", str(src), "-l", "-r", "nope"]) == 2
    assert "'nope' not found" in capsys.readouterr().err
    broken = tmp_path / "broken.exp"
    broken.write_text("SCHEMA s; ENTITY e; a : ; END_ENTITY; END_SCHEMA;", "utf-8")
    assert main(["express", str(broken)]) == 0
    captured = capsys.readouterr()
    assert "ENTITY e;" in captured.out and "syntax" in captured.err
    assert main(["express", str(tmp_path / "missing.exp")]) == 2


def test_schema_command_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["schema", str(tmp_path / "missing.exp")]) == 2
    assert "step21:" in capsys.readouterr().err
