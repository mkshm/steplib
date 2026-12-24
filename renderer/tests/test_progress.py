"""Background tasks and the status bar that shows them."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from step21_render.features import FeatureReader
from step21_render.gui import DARK, Rect, Ui, UiInput, build_status, status_height
from step21_render.gui.panel import PointsPage, default_pages
from step21_render.point_groups import PointGroup
from step21_render.points import PointJob
from step21_render.progress import Job, Progress, TaskState
from step21_render.scene import TESSELLATION_SHARE, Scene, SceneStats, load_scene
from step21_render.validity import AP242_SCHEMA, Validator
from test_points import scene_of
from test_validity import _schema

from render_support import add_box
from support import DATA_DIR, model_of


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------
def test_a_task_from_start_to_end() -> None:
    clock, calls = Clock(), []
    progress = Progress(lambda: calls.append(1), clock=clock, interval=1.0)
    assert not progress.busy and progress.snapshot() == ([], None)
    task = progress.start("Loading a.stp", "reading")
    assert progress.busy and len(calls) == 1
    (state,) = progress.snapshot()[0]
    assert (state.name, state.stage, state.fraction) == (
        "Loading a.stp",
        "reading",
        None,
    )
    assert state.running and state.started == 100.0
    task.update(0.25, "tessellating")  # a new stage: told at once
    task.update(0.5)  # a fraction alone, within the interval: not told
    assert len(calls) == 2
    assert progress.snapshot()[0][0].fraction == 0.5  # but recorded
    clock.now += 1.0
    task.update(2.0)  # clamped, and told: the interval has passed
    assert len(calls) == 3 and task.state.fraction == 1.0
    task.update(None)  # unknown again: told
    assert len(calls) == 4 and task.state.stage == "tessellating"
    clock.now += 2.5
    task.finish()
    running, last = progress.snapshot()
    assert running == [] and last is not None and len(calls) == 5
    assert (last.fraction, last.error, last.running) == (1.0, "", False)
    assert last.seconds(1e9) == 3.5  # ended: the clock no longer counts
    task.update(0.1, "late")  # after the end: ignored
    task.finish("late")
    assert progress.snapshot()[1] == last and len(calls) == 5


def test_tasks_run_side_by_side_and_fail() -> None:
    clock = Clock()
    progress = Progress(clock=clock)  # nobody to tell
    with progress.start("first") as first:
        second = progress.start("second")
        first.update(0.5, "half")
        assert [s.name for s in progress.snapshot()[0]] == ["first", "second"]
        assert progress.snapshot()[0][1].seconds(clock.now + 2) == 2.0
    assert progress.snapshot()[1] == first.state and not first.state.error
    with pytest.raises(ValueError, match="bad"), second:
        second.update(0.3)
        raise ValueError("bad")
    last = progress.snapshot()[1]
    assert last is not None and last.error == "ValueError: bad"
    assert last.fraction == 0.3  # a failure keeps how far it got
    assert not progress.busy


def test_tasks_report_from_many_threads() -> None:
    progress = Progress()
    tasks = [progress.start(f"t{i}") for i in range(8)]

    def work(i: int) -> None:
        for k in range(200):
            tasks[i].update(k / 200)
        tasks[i].finish()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not progress.busy and progress.snapshot()[1] is not None


def test_a_job_in_the_background() -> None:
    progress = Progress()
    started = threading.Event()
    go = threading.Event()

    def work(report: object) -> int:
        assert callable(report)
        report(0.5, "halfway")
        started.set()
        go.wait(10)
        return 42

    job = Job("Counting", work, progress).start()
    assert started.wait(10) and not job.done
    (state,) = progress.snapshot()[0]
    assert (state.name, state.stage, state.fraction) == ("Counting", "halfway", 0.5)
    go.set()
    assert job.wait(10) and job.done and job.result == 42 and job.error == ""
    last = progress.snapshot()[1]
    assert last is not None and last.name == "Counting" and not last.error


def test_a_job_that_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    progress = Progress()

    def broken(_report: object) -> int:
        raise OSError("no such file")

    job = Job("Loading", broken, progress).start()
    assert job.wait(10) and job.result is None
    assert job.error == "OSError: no such file"
    last = progress.snapshot()[1]
    assert last is not None and last.error == job.error
    # An error the job does not catch still ends it (the thread reports it).
    monkeypatch.setattr(threading, "excepthook", lambda _args: None)
    other = Job("Other", broken, progress, catch=(ValueError,)).start()
    assert other.wait(10) and other.error == "stopped by an unexpected error"
    # Without a Progress the work reports nowhere.
    quiet = Job("Quiet", lambda report: report(0.5, "x"), None).start()
    assert quiet.wait(10) and quiet.error == ""


# --------------------------------------------------------------------------
# What reports
# --------------------------------------------------------------------------
def test_loading_reports_its_progress() -> None:
    seen: list[tuple[float | None, str]] = []
    scene = load_scene(
        DATA_DIR / "nist_ftc_06_asme1_ap242-e2.stp",
        progress=lambda f, s: seen.append((f, s)),
    )
    assert scene.bodies
    assert seen[:2] == [(None, "reading"), (None, "preparing")]
    fractions = [f for f, _ in seen if f is not None]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    stages = [s for _, s in seen]
    faces = scene.stats.faces
    assert f"tessellating 0/{faces}" in stages
    assert f"tessellating {faces}/{faces}" in stages
    assert {"joining faces", "checking watertightness", "PMI", "summary"} <= set(stages)
    assert (TESSELLATION_SHARE, "PMI") in seen


def test_the_validator_and_points_report(tmp_path: Path) -> None:
    progress = Progress()
    model = model_of("#1=POINT(1.);", schema=AP242_SCHEMA)
    v = Validator(model, _schema(tmp_path), progress=progress)
    assert v.start(rules=True)
    v.wait(30)
    last = progress.snapshot()[1]
    assert last is not None and last.name == "AP242 validation with rules"
    assert (last.stage, last.error) == ("validating", "")
    bad = tmp_path / "bad.exp"
    bad.write_text("SCHEMA x; ENTITY END_SCHEMA;", encoding="utf-8")
    broken = Validator(model, bad, progress=progress)
    assert broken.start()
    broken.wait(30)
    assert broken.run is not None
    last = progress.snapshot()[1]
    assert last is not None and last.error == broken.run.error

    scene = scene_of(lambda b: add_box(b, hi=(2, 2, 2)))
    faces = FeatureReader(scene).face_ids(0)
    groups = [PointGroup("Box", 1.0, 0.0, [[(0, f)] for f in faces])]
    job = PointJob(tmp_path / "box.xyz", groups)
    job.start(scene, None, progress)
    job.wait(30)
    last = progress.snapshot()[1]
    assert last is not None and last.name == "Surface points"
    assert (last.stage, last.fraction, last.error) == ("writing box.xyz", 1.0, "")
    # The pages hand their jobs the same Progress.
    pages = default_pages(scene, folder=tmp_path, progress=progress)
    points = next(p for p in pages if isinstance(p, PointsPage))
    assert points.progress is progress
    assert points.groups is not None
    points.groups.groups = groups
    points.save().wait(30)
    last = progress.snapshot()[1]
    assert last is not None and last.name == "Surface points"


# --------------------------------------------------------------------------
# The status bar
# --------------------------------------------------------------------------
def _bar(running: list[TaskState], last: TaskState | None, now: float = 10.0) -> Ui:
    ui = Ui(UiInput(), 2)
    build_status(ui, Rect(0, 500, 900, status_height(2)), running, last, now)
    return ui


def test_the_status_bar_when_idle() -> None:
    ui = _bar([], None)
    assert ui.widgets["status"] == Rect(0, 500, 900, status_height(2))
    assert "status:last" in ui.widgets and "status:bar:0" not in ui.widgets
    done = TaskState("Loading a.stp", "summary", 1.0, 2.0, 5.5)
    failed = TaskState("Loading b.stp", "reading", None, 2.0, 3.0, "OSError: gone")
    for last, color in ((None, DARK.dim), (done, DARK.dim), (failed, DARK.error)):
        vertices = _bar([], last).vertices()
        assert len(vertices) and tuple(vertices[-1][4:]) == pytest.approx(color)


def test_the_status_bar_shows_each_task() -> None:
    known = TaskState("Loading a.stp", "tessellating 3/4", 0.75, 4.0)
    unknown = TaskState("AP242 validation", "validating", None, 9.25)
    ui = _bar([known, unknown], None)
    assert ui.widgets["status:task:0"].w == ui.widgets["status:task:1"].w == 450
    bar, fill = ui.widgets["status:bar:0"], ui.widgets["status:fill:0"]
    assert fill.x == bar.x and fill.w == pytest.approx(0.75 * bar.w)
    # Not knowing how far it is, a quarter of the bar sweeps across it.
    bar, fill = ui.widgets["status:bar:1"], ui.widgets["status:fill:1"]
    assert fill.w == pytest.approx(bar.w / 4)
    assert bar.x < fill.x < bar.x + bar.w - fill.w  # 0.75 s into its sweep
    later = _bar([known, unknown], None, now=9.25 + 1.5).widgets["status:fill:1"]
    assert later.x == pytest.approx(bar.x)  # a sweep takes 1.5 s
    # More tasks than columns: the last column counts the rest.
    many = [TaskState(f"task {i}", "", 0.5, 0.0) for i in range(5)]
    ui = _bar(many, None)
    assert "status:task:2" in ui.widgets and "status:task:3" not in ui.widgets


def test_the_viewer_starts_with_an_empty_scene() -> None:
    """While the file loads, the panel shows an empty scene."""
    empty = Scene(name="a.stp", bodies=[], stats=SceneStats())
    pages = default_pages(empty)
    assert not any(type(p).__name__ == "ValidityPage" for p in pages)


def test_the_loaded_scene_keeps_the_page_open() -> None:
    """When the file has loaded, the panel shows the same page as before."""
    from step21_render.gui.panel import SettingsPage
    from step21_render.render import create_offscreen_context
    from step21_render.settings import Settings
    from step21_render.viewer import _Live

    try:
        ctx = create_offscreen_context()
    except Exception as exc:  # no OpenGL here: nothing to check
        pytest.skip(f"no OpenGL context: {exc}")
    progress = Progress()
    empty = Scene(name="a.stp", bodies=[], stats=SceneStats())
    live = _Live(ctx, empty, Settings(), None, [], None, progress=progress)
    assert live.panel.show(SettingsPage) is not None
    loaded = load_scene(DATA_DIR / "nist_ftc_06_asme1_ap242-e2.stp")
    assert loaded.model is not None
    live.validator = Validator(loaded.model, progress=progress)
    live.replace(loaded, Settings(), ["kept"])
    page = live.panel.pages[live.panel.page]
    assert isinstance(page, SettingsPage) and page.messages == ["kept"]
    assert any(type(p).__name__ == "ValidityPage" for p in live.panel.pages)
    live.gpu.release()
    ctx.release()
