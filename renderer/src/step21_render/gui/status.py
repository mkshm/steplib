"""The status bar along the bottom of the viewer's window.

It shows the background tasks of a `progress.Progress`: each running task in
a column of its own, its name and stage and a progress bar (a block that
sweeps across it when the task cannot say how far it is), oldest first.
With nothing running it shows how the last task ended (a failure in the
error colour) or `idle`. It takes no input.

`build_status` records the rectangles it drew in `ui.widgets`: `status`
(the whole bar), `status:task:i` and `status:bar:i` / `status:fill:i` per
running task, `status:last` for the line shown when idle.
"""

from __future__ import annotations

from ..progress import TaskState
from .core import Rect, Ui
from .menu import bar_height

#: At most this many tasks get a column; the rest are counted in the last.
COLUMNS = 3
#: Seconds for a sweeping block to cross its bar.
SWEEP = 1.5


def status_height(scale: int) -> int:
    """The status bar's height in pixels (that of the menu bar)."""
    return bar_height(scale)


def _describe(task: TaskState, now: float) -> str:
    stage = f": {task.stage}" if task.stage else ""
    return f"{task.name}{stage} ({task.seconds(now):.0f} s)"


def build_status(
    ui: Ui,
    rect: Rect,
    running: list[TaskState],
    last: TaskState | None,
    now: float,
) -> None:
    """Draw the status bar into `rect` for one frame.

    Args:
        ui: The `Ui` to draw with.
        rect: The bar.
        running: The running tasks, oldest first (`Progress.snapshot`).
        last: The task that ended last, if any.
        now: The time (`Progress.clock`), for elapsed seconds and sweeps.
    """
    theme, pad = ui.theme, ui.pad
    ui.rect(rect, theme.background)
    ui.widgets["status"] = rect
    if not running:
        if last is None:
            text, color = "idle", theme.dim
        elif last.error:
            text, color = f"{last.name} failed: {last.error}", theme.error
        else:
            text, color = f"{last.name}: done in {last.seconds(now):.1f} s", theme.dim
        line = Rect(rect.x + pad, rect.y, rect.w - 2 * pad, rect.h)
        ui.widgets["status:last"] = line
        ui.text(line.x, ui.text_y(line), ui.fit(text, line.w), color)
        return
    shown = running[:COLUMNS]
    hidden = len(running) - len(shown)
    width = rect.w / len(shown)
    for i, task in enumerate(shown):
        column = Rect(rect.x + i * width, rect.y, width, rect.h)
        ui.widgets[f"status:task:{i}"] = column
        bar_w = min(column.w * 0.4, 60 * ui.char_w)
        bar = Rect(
            column.x + column.w - pad - bar_w,
            column.y + 2 * ui.scale,
            bar_w,
            column.h - 4 * ui.scale,
        )
        ui.widgets[f"status:bar:{i}"] = bar
        ui.rect(bar, theme.widget)
        if task.fraction is not None:
            fill = Rect(bar.x, bar.y, bar.w * task.fraction, bar.h)
        else:
            block = bar.w / 4
            phase = (task.seconds(now) / SWEEP) % 1.0
            fill = Rect(bar.x + phase * (bar.w - block), bar.y, block, bar.h)
        ui.widgets[f"status:fill:{i}"] = fill
        ui.rect(fill, theme.accent)
        text = _describe(task, now)
        if hidden and i == len(shown) - 1:
            text = f"{text} (+{hidden} more)"
        room = bar.x - column.x - 2 * pad
        ui.text(column.x + pad, ui.text_y(column), ui.fit(text, room))
