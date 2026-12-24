"""The entry point of the packaged Windows app, which has no console.

It runs the command line, but what that would print when something goes wrong
is shown in a message box instead.
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path

from .__main__ import main
from .parallel import WORKER_FLAG
from .parallel import main as worker

TITLE = "STEP viewer"
_USAGE = "Open a STEP file (.stp or .step) with this program to view it."


def message_box(text: str, *, error: bool) -> None:  # pragma: no cover - needs a person
    """Show a message and wait for it to be dismissed."""
    if sys.platform == "win32":
        icon = 0x10 if error else 0x40  # MB_ICONERROR, MB_ICONINFORMATION
        ctypes.windll.user32.MessageBoxW(None, text, TITLE, icon)


def launch(
    argv: Sequence[str] | None = None,
    *,
    run: Callable[[Sequence[str]], int] = main,
    show: Callable[..., None] = message_box,
) -> int:
    """Run the command line without a console.

    Args:
        argv: Arguments (default `sys.argv[1:]`).
        run: The command line.
        show: Shows a message (`show(text, error=bool)`).

    Returns:
        The exit status.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == [WORKER_FLAG]:  # meshing faces for the viewer: no messages
        return worker(args[1:])
    if not args:
        show(_USAGE, error=False)
        return 0
    if len(args) == 1 and Path(args[0]).is_file():
        # Opened from Explorer: screenshots go to the working directory, which
        # could be anywhere.
        args = [str(Path(args[0]).resolve())]
        with contextlib.suppress(OSError):
            os.chdir(Path.home())
            os.chdir("Pictures")
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = run(args)
        except SystemExit as exc:  # --help, --version or bad arguments
            status = exc.code if isinstance(exc.code, int) else 1
            if status == 0:
                show(out.getvalue(), error=False)
        except Exception:  # nobody would see the traceback otherwise
            status = 1
            traceback.print_exc()
    if status:
        show(err.getvalue().strip() or f"Failed with status {status}.", error=True)
    return status


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(launch())
