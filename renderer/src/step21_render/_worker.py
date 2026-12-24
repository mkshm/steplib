"""`python -m step21_render._worker <folder> <job>`: a tessellation worker.

Kept apart from `parallel` so that running it does not import the module it
runs a second time.
"""

from __future__ import annotations

import sys

from .parallel import main as main

if __name__ == "__main__":  # pragma: no cover - runs in a worker process
    sys.exit(main(sys.argv[1:]))
