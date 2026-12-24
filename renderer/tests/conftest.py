"""Keep the tests away from the user's own settings, kept meshes and display.

Faces are meshed in the test process itself (no worker processes) unless a
test asks for workers (`test_parallel`).

OpenGL tests run headless: EGL needs no display (Mesa's llvmpipe works without
a GPU), and Mesa's shader cache stays off so nothing is written under `~/.cache`.
Set at import, before `test_cli` probes for a context while being collected.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from step21_render.cache import CACHE_ENV
from step21_render.parallel import WORKERS_ENV
from step21_render.render import GL_BACKEND_ENV
from step21_render.settings import CONFIG_ENV

os.environ[GL_BACKEND_ENV] = "egl"
os.environ["MESA_SHADER_CACHE_DISABLE"] = "true"


@pytest.fixture(autouse=True)
def _private_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    path = tmp_path / "settings" / "config.json"
    monkeypatch.setenv(CONFIG_ENV, str(path))
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "meshes"))
    monkeypatch.setenv(WORKERS_ENV, "0")
    yield path
