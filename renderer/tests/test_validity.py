"""Validity against ISO 10303-21 (clause 8, integrity) and AP242."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import step21

from step21_render.gui import Rect, Ui, UiInput
from step21_render.gui.panel import InfoPanel, ValidityPage, ViewState, default_pages
from step21_render.scene import Scene, SceneStats
from step21_render.validity import (
    AP242_SCHEMA,
    Validator,
    default_schema_file,
    header_issues,
    is_ap242,
    load_schema,
    part21_issues,
    schema_names,
)

from support import DATA_DIR

SCHEMA = f"""SCHEMA {AP242_SCHEMA.lower()};
ENTITY point; x : REAL; END_ENTITY;
END_SCHEMA;
"""


def _codes(text: str) -> list[str]:
    return [i.code for i in header_issues(step21.loads(text))]


def _file(header: str, data: str = "", before: str = "") -> str:
    return (
        f"ISO-10303-21;HEADER;{header}ENDSEC;{before}"
        f"DATA;{data}ENDSEC;END-ISO-10303-21;"
    )


DESC = "FILE_DESCRIPTION(('d'),'4;1');"
NAME = "FILE_NAME('n','2024-03-07T11:37:35+05:30',('a'),('o'),'p','s','z');"
SCHEMA_REC = f"FILE_SCHEMA(('{AP242_SCHEMA} {{ 1 0 10303 442 4 1 4 }}'));"


def model_of(data: str, *, schema: str = AP242_SCHEMA) -> step21.StepModel:
    """`data` in a file whose header conforms."""
    return step21.loads(_file(DESC + NAME + f"FILE_SCHEMA(('{schema}'));", data))


def test_a_good_header_has_no_findings() -> None:
    assert _codes(_file(DESC + NAME + SCHEMA_REC)) == []
    model = model_of("#1=POINT(1.);", schema=AP242_SCHEMA + " { 1 2 }")
    assert is_ap242(model) and schema_names(model) == [AP242_SCHEMA]
    assert part21_issues(model) == []


def test_records_missing_duplicated_and_out_of_order() -> None:
    assert _codes(_file(NAME + SCHEMA_REC)) == ["header-missing"]
    assert _codes(_file(DESC + DESC + NAME + SCHEMA_REC)) == [
        "header-duplicate",
        "header-order",
    ]
    assert _codes(_file(NAME + DESC + SCHEMA_REC)) == ["header-order"]
    assert _codes(_file(DESC + NAME + "X(1);" + SCHEMA_REC)) == ["header-order"]
    assert _codes(_file(DESC + NAME + SCHEMA_REC + "X(1);")) == []


def test_attribute_counts_and_types() -> None:
    assert _codes(_file("FILE_DESCRIPTION(('d'));" + NAME + SCHEMA_REC)) == [
        "header-attributes"
    ]
    bad = "FILE_NAME(1,'2024-01-01T00:00:00',(),('o'),'p','s',$);"
    issues = header_issues(step21.loads(_file(DESC + bad + SCHEMA_REC)))
    assert [i.message for i in issues] == [
        "FILE_NAME.name is not a string",
        "FILE_NAME.author is not a list of strings",
        "FILE_NAME.authorization is $, but it is not optional",
    ]
    long = "'" + "x" * 257 + "'"
    assert _codes(_file(f"FILE_DESCRIPTION(({long}),'4;1');" + NAME + SCHEMA_REC)) == [
        "header-type"
    ]


@pytest.mark.parametrize(
    ("stamp", "ok"),
    [
        ("2024-03-07T11:37:35", True),
        ("2024-03-07T11:37:35Z", True),
        ("2024-03-07T11:37:35.5-05:00", True),
        ("2024-03-07T11:37:35+0530", True),
        ("2024-03-07 11:37:35", False),
        ("07/03/2024", False),
    ],
)
def test_time_stamp(stamp: str, ok: bool) -> None:
    name = f"FILE_NAME('n','{stamp}',('a'),('o'),'p','s','z');"
    assert _codes(_file(DESC + name + SCHEMA_REC)) == ([] if ok else ["time-stamp"])


def test_schema_names() -> None:
    twice = "FILE_SCHEMA(('Ap242','AP242 { 1 }'));"
    issues = header_issues(step21.loads(_file(DESC + NAME + twice)))
    assert [i.message for i in issues] == [
        "schema name 'Ap242' has small letters",
        "schema AP242 is named 2 times",
    ]


def test_implementation_levels() -> None:
    def level(value: str, data: str = "#1=P(1);", before: str = "") -> list[str]:
        desc = f"FILE_DESCRIPTION(('d'),'{value}');"
        issues = header_issues(
            step21.loads(_file(desc + NAME + SCHEMA_REC, data, before))
        )
        return [i.message for i in issues]

    for good in ("4;1", "4;2", "4;3", "3;1", "2;1"):
        assert level(good) == []
    assert level("5;1") == [
        "implementation level '5;1' is none of '4;1', '4;2', '4;3', '3;1', '2;1'"
    ]
    anchor = "ANCHOR;<a>=#1;ENDSEC;"
    assert level("4;1", before=anchor) == []
    assert level("3;1", before=anchor) == [
        "implementation level '3;1' does not allow an anchor section"
    ]
    assert level("3;1", "#1=P((1,#C));") == [
        "implementation level '3;1' does not allow references to EXPRESS constants"
    ]
    assert level("2;1", "#1=P(Q(@C));") == [
        "implementation level '2;1' does not allow references to EXPRESS constants"
    ]
    two = _file(
        "FILE_DESCRIPTION(('d'),'2;1');" + NAME + SCHEMA_REC + "FILE_POPULATION('x');",
        "#1=P(1);ENDSEC;DATA;#2=P(2);",
    )
    assert [i.message for i in header_issues(step21.loads(two))] == [
        "implementation level '2;1' does not allow 2 data sections",
        "implementation level '2;1' does not allow FILE_POPULATION",
    ]
    params = _file(
        "FILE_DESCRIPTION(('d'),'2;1');" + NAME + SCHEMA_REC,
    ).replace("DATA;", "DATA('s',(" + f"'{AP242_SCHEMA}'));")
    assert [i.message for i in header_issues(step21.loads(params))] == [
        "implementation level '2;1' does not allow DATA with parameters"
    ]


def test_integrity_is_part_of_part21() -> None:
    model = model_of("#1=POINT(#9);")
    assert [i.code for i in part21_issues(model)] == ["dangling-ref"]


def test_corpus_part21_findings() -> None:
    """Only STC-10 breaks clause 8: `$` for the authorization."""
    found = {}
    for path in sorted(DATA_DIR.glob("*.stp")):
        issues = part21_issues(step21.load(path))
        if issues:
            found[path.name] = [i.message for i in issues]
    assert found == {
        "nist_stc_10_asme1_ap242-e2.stp": [
            "FILE_NAME.authorization is $, but it is not optional"
        ]
    }


def _schema(tmp_path: Path) -> Path:
    path = tmp_path / "mim_lf.exp"
    path.write_text(SCHEMA, encoding="utf-8")
    return path


def test_validator_runs_in_the_background(tmp_path: Path) -> None:
    calls: list[int] = []
    model = model_of("#1=POINT(1.);#2=POINT('x');", schema=AP242_SCHEMA)
    v = Validator(model, _schema(tmp_path), lambda: calls.append(1))
    assert v.part21 == [] and v.part21 is v.part21
    assert v.start()
    v.wait(30)
    assert v.run is not None and v.run.status == "done" and calls == [1]
    assert v.run.result is not None
    assert [(i.code, i.instance_id) for i in v.run.result.issues] == [("type", 2)]
    assert v.start(rules=True)
    v.wait(30)
    assert v.run.rules and v.run.result is not None
    assert v.run.result.where_stats is not None
    assert load_schema(_schema(tmp_path)) is load_schema(tmp_path / "mim_lf.exp")


def test_validator_failures(tmp_path: Path) -> None:
    model = model_of("#1=POINT(1.);")
    missing = Validator(model, tmp_path / "none.exp")
    assert not missing.schema_available and not missing.start()
    missing.wait()
    bad = tmp_path / "bad.exp"
    bad.write_text("SCHEMA x; ENTITY END_SCHEMA;", encoding="utf-8")
    broken = Validator(model, bad)
    assert broken.start()
    broken.wait(30)
    assert broken.run is not None
    assert broken.run.status in ("failed", "done")
    assert default_schema_file().name == "mim_lf.exp"


def _scene(model: step21.StepModel) -> Scene:
    return Scene("part.stp", [], SceneStats(), model=model)


SIZE = Rect(0, 0, InfoPanel.width(2), 3000)


def _frame(panel: InfoPanel, click: str | None = None) -> Ui:
    ui = Ui(UiInput(), 2)
    panel.build(ui, SIZE, ViewState())
    if click is not None:
        r = ui.widgets[click]
        ui = Ui(UiInput(mouse=(r.x + r.w / 2, r.y + r.h / 2), clicked=True), 2)
        panel.build(ui, SIZE, ViewState())
    return ui


def _page(panel: InfoPanel) -> ValidityPage:
    page = panel.show(ValidityPage)
    assert page is not None
    return page


def test_validity_page(tmp_path: Path) -> None:
    model = model_of("#1=POINT(1.);#2=POINT('x');#3=POINT(#9);", schema=AP242_SCHEMA)
    v = Validator(model, _schema(tmp_path))
    panel = InfoPanel(_scene(model), default_pages(_scene(model), validator=v))
    assert "Validity (Part 21, AP242)" in panel.menus()[0].items
    page = _page(panel)
    _frame(panel)  # starts the structure check
    v.wait(30)
    assert v.run is not None and v.run.status == "done"
    ui = _frame(panel)
    assert page.codes() == [None, "type"]
    _frame(panel, click="code")
    assert page.code == 1
    ui = _frame(panel)
    assert {"Check structure", "Add rules (slow)"} <= set(ui.widgets)
    _frame(panel, click="Add rules (slow)")
    v.wait(30)
    assert v.run.rules
    _frame(panel)
    _frame(panel, click="Check structure")
    v.wait(30)
    assert not v.run.rules
    assert len(ui.vertices()) > 1000


def test_validity_page_without_ap242_or_schema(tmp_path: Path) -> None:
    model = model_of("#1=POINT(1.);", schema="CONFIG_CONTROL_DESIGN")
    v = Validator(model, _schema(tmp_path))
    panel = InfoPanel(_scene(model), default_pages(_scene(model), validator=v))
    _page(panel)
    ui = _frame(panel)
    assert v.run is None  # not started for another schema
    _frame(panel, click="Check against AP242 anyway")
    v.wait(30)
    assert v.run is not None
    v.run.status, v.run.error = "failed", "OSError: gone"
    _frame(panel)
    v.run.status = "running"
    _frame(panel)
    v.run.status = "done"

    gone = Validator(model, tmp_path / "none.exp")
    panel = InfoPanel(_scene(model), default_pages(_scene(model), validator=gone))
    _page(panel)
    ui = _frame(panel)
    assert "Check against AP242 anyway" not in ui.widgets
    # A scene with a model gets a page by default; one without, none.
    assert any(isinstance(p, ValidityPage) for p in default_pages(_scene(model)))
    many = "".join(f"#{i}=POINT(#{i + 1000});" for i in range(1, 220))
    crowded = model_of(many)
    v2 = Validator(crowded, tmp_path / "none.exp")
    panel = InfoPanel(_scene(crowded), default_pages(_scene(crowded), validator=v2))
    _page(panel)
    ui = _frame(panel)
    assert len(v2.part21) == 219


def test_identical_duplicates_open_and_are_reported(tmp_path: Path) -> None:
    """A file repeating a record opens; the Validity page names the id."""
    from step21_render.__main__ import main
    from step21_render.scene import load_scene
    from step21_render.validity import duplicate_issues

    from render_support import Brep, add_box

    b = Brep()
    b.rep([add_box(b, hi=(2, 1, 1))])
    text = b.text()
    found = re.search(r"#(\d+)=CARTESIAN_POINT\([^;]*\);", text)
    assert found is not None
    point, id_ = found.group(0), int(found.group(1))
    path = tmp_path / "twice.stp"
    path.write_text(text.replace(point, point * 3, 1))
    scene = load_scene(path)
    assert scene.model is not None and scene.model.duplicates == [id_, id_]
    assert len(scene.bodies) == 1 and scene.bodies[0].closed
    (issue,) = duplicate_issues(scene.model)
    assert (issue.severity, issue.code, issue.instance_id) == (
        "error",
        "duplicate-id",
        id_,
    )
    assert "defined 3 times" in issue.message
    assert issue in part21_issues(scene.model)
    assert main([str(path), "--stats"]) == 0
    # A repeat that differs: which one a reference means cannot be told.
    differ = tmp_path / "differ.stp"
    moved = point[: point.rindex(")")].rsplit(",", 1)[0] + ",7.));"  # z = 7
    differ.write_text(text.replace(point, point + moved, 1))
    with pytest.raises(step21.StepError, match="differently"):
        load_scene(differ)
    assert main([str(differ), "--stats"]) == 2
