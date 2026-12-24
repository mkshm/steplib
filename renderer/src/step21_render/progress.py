"""Progress of work done in background threads, for the viewer's status bar.

Workers report through a `Task` (`Progress.start`), from any thread; the GUI
reads `Progress.snapshot()` on its own thread when it draws. Every change
that the bar would show calls `notify` (the viewer wakes its event loop with
it), but no more often than `Progress.interval` for a mere fraction: a
worker may report thousands of steps a second.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

#: Seconds between two notifications for fraction changes alone.
INTERVAL = 0.05


@dataclass(frozen=True, slots=True)
class TaskState:
    """What the status bar shows of one task.

    Attributes:
        name: What the task does (`"Loading part.stp"`).
        stage: Where it is (`"tessellating 120/480 faces"`), or `""`.
        fraction: Done so far (0..1), or None when not known.
        started: When it started (`time.monotonic`).
        ended: When it ended, or None while running.
        error: Why it failed, or `""`.
    """

    name: str
    stage: str = ""
    fraction: float | None = None
    started: float = 0.0
    ended: float | None = None
    error: str = ""

    @property
    def running(self) -> bool:
        """Whether the task has not ended."""
        return self.ended is None

    def seconds(self, now: float) -> float:
        """How long it ran, or has been running at `now`."""
        return (self.ended if self.ended is not None else now) - self.started


class Task:
    """One piece of work, reported from the thread doing it.

    Use as a context manager: an exception leaving the block ends the task
    as failed (and is not swallowed).
    """

    def __init__(self, owner: Progress, key: int, state: TaskState) -> None:
        self._owner, self._key, self._state = owner, key, state
        self._told = 0.0

    @property
    def state(self) -> TaskState:
        """The task as last reported."""
        return self._state

    def update(self, fraction: float | None = None, stage: str | None = None) -> None:
        """Report progress: a fraction (clamped to 0..1) and/or a new stage."""
        if self._state.ended is not None:
            return
        if fraction is not None:
            fraction = min(max(fraction, 0.0), 1.0)
        new_stage = self._state.stage if stage is None else stage
        state = TaskState(
            self._state.name,
            new_stage,
            fraction,
            self._state.started,
        )
        now = self._owner.clock()
        urgent = new_stage != self._state.stage or (fraction is None) != (
            self._state.fraction is None
        )
        self._state = state
        self._owner._put(self._key, state)
        if urgent or now - self._told >= self._owner.interval:
            self._told = now
            self._owner._tell()

    def finish(self, error: str = "") -> None:
        """End the task (failed if `error` is given); later calls do nothing."""
        if self._state.ended is not None:
            return
        self._state = TaskState(
            self._state.name,
            self._state.stage,
            1.0 if not error else self._state.fraction,
            self._state.started,
            self._owner.clock(),
            error,
        )
        self._owner._end(self._key, self._state)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: object, _tb: object
    ) -> None:
        if kind is None:
            self.finish()
        else:
            self.finish(f"{kind.__name__}: {exc}")


class Progress:
    """The tasks in progress, and the last one that ended.

    Args:
        notify: Called (from whichever thread reports) when the bar changes.
        clock: The time source (`time.monotonic`; tests pass their own).
        interval: Seconds between notifications for fractions alone.
    """

    def __init__(
        self,
        notify: Callable[[], None] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        interval: float = INTERVAL,
    ) -> None:
        self.notify, self.clock, self.interval = notify, clock, interval
        self._lock = threading.Lock()
        self._running: dict[int, TaskState] = {}
        self._last: TaskState | None = None
        self._next = 0

    def start(self, name: str, stage: str = "") -> Task:
        """Begin a task; report on the returned `Task`."""
        with self._lock:
            key = self._next
            self._next += 1
            state = TaskState(name, stage, None, self.clock())
            self._running[key] = state
        self._tell()
        return Task(self, key, state)

    def snapshot(self) -> tuple[list[TaskState], TaskState | None]:
        """The running tasks (oldest first) and the last task that ended."""
        with self._lock:
            return list(self._running.values()), self._last

    @property
    def busy(self) -> bool:
        """Whether any task is running."""
        with self._lock:
            return bool(self._running)

    def _put(self, key: int, state: TaskState) -> None:
        with self._lock:
            if key in self._running:
                self._running[key] = state

    def _end(self, key: int, state: TaskState) -> None:
        with self._lock:
            self._running.pop(key, None)
            self._last = state
        self._tell()

    def _tell(self) -> None:
        if self.notify is not None:
            self.notify()


class Job[T]:
    """Work done in a daemon thread that reports to a task of a `Progress`.

    The GL thread polls `done` and takes `result` (or reads `error`): the
    worker never touches anything else. Errors of the kinds given are caught
    and reported (the task fails); others propagate in the worker, which
    ends the task as failed too.

    Args:
        name: The task's name.
        work: Does the work, reporting `(fraction, stage)` to its argument.
        progress: Where the task appears (none: the work reports nowhere).
        catch: The exceptions that mean the work failed.
    """

    def __init__(
        self,
        name: str,
        work: Callable[[Callable[[float | None, str], None]], T],
        progress: Progress | None = None,
        catch: tuple[type[BaseException], ...] = (Exception,),
    ) -> None:
        self.name, self.work, self.progress, self.catch = name, work, progress, catch
        self.result: T | None = None
        self.error = ""
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        """Whether the work has ended (successfully or not)."""
        return self._done.is_set()

    def start(self) -> Self:
        """Run the work in a daemon thread."""
        task = None if self.progress is None else self.progress.start(self.name)

        def report(fraction: float | None, stage: str) -> None:
            if task is not None:
                task.update(fraction, stage)

        def run() -> None:
            ok = False
            try:
                self.result = self.work(report)
                ok = True
            except self.catch as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                if not ok and not self.error:  # escaped `catch`: still ends it
                    self.error = "stopped by an unexpected error"
                if task is not None:
                    task.finish("" if ok else self.error)
                self._done.set()

        self._thread = threading.Thread(target=run, name=self.name, daemon=True)
        self._thread.start()
        return self

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the work to end (for tests and scripts); whether it did."""
        return self._done.wait(timeout)
