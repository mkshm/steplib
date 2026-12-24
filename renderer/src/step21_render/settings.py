r"""User-adjustable tessellation settings, and the per-user file that keeps them.

`Settings` holds the tessellation accuracy (relative to the model's size, so
one file suits every model) and the watertight tolerance: the widest gap,
relative to a solid's size, that `solids.to_manifold` sews by position when a
solid's faces do not share their edges. The same tolerance welds vertices in
`watertight.check_scene`'s report. `cache_meshes`, off by default, keeps
finished meshes on disk (see `cache`).

The values live in a JSON file in the user's configuration folder
(`config_path`): `%APPDATA%\step21-render\config.json` on Windows,
`~/Library/Application Support/step21-render/config.json` on macOS and
`$XDG_CONFIG_HOME/step21-render/config.json` (default `~/.config`) elsewhere.
The environment variable `STEP21_RENDER_CONFIG` names another file.
`load_settings` creates the file with the defaults when it is missing; values
it cannot use (wrong type, out of range) fall back to the defaults.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from .geometry import Tolerance

#: Environment variable naming the config file (instead of the default).
CONFIG_ENV = "STEP21_RENDER_CONFIG"

#: The `quality` presets as (relative sag, angle in degrees); see `Tolerance`.
PRESETS: dict[str, tuple[float, float]] = {
    "draft": (4e-3, 25.0),
    "normal": (1e-3, 15.0),
    "fine": (1.5e-4, 7.5),
}

#: Allowed range of each setting.
LIMITS: dict[str, tuple[float, float]] = {
    "sag": (1e-6, 0.1),
    "angle": (0.5, 90.0),
    "max_segments": (8, 65536),
    "weld": (0.0, 1e-2),
}


@dataclass(frozen=True, slots=True)
class Settings:
    """Tessellation and watertightness settings.

    Attributes:
        sag: Largest chordal deviation, as a fraction of the model's
            bounding-box diagonal.
        angle: Largest angle a single segment may turn through, in degrees.
        max_segments: Most segments for one curve span.
        weld: Watertight tolerance: the widest gap, as a fraction of a
            solid's size, sewn by position (0: only faces that share their
            edges are joined).
        cache_meshes: Keep finished meshes on disk, so that the same file
            opens faster the next time (see `cache`).
    """

    sag: float = PRESETS["normal"][0]
    angle: float = PRESETS["normal"][1]
    max_segments: int = 512
    weld: float = 1e-5
    cache_meshes: bool = False

    @classmethod
    def preset(cls, quality: str) -> Settings:
        """The defaults with a `quality` preset's accuracy.

        Raises:
            ValueError: For an unknown quality name.
        """
        if quality not in PRESETS:
            raise ValueError(f"unknown quality {quality!r}; use {sorted(PRESETS)}")
        sag, angle = PRESETS[quality]
        return cls(sag=sag, angle=angle)

    def with_quality(self, quality: str) -> Settings:
        """These settings with a `quality` preset's sag and angle."""
        p = Settings.preset(quality)
        return replace(self, sag=p.sag, angle=p.angle)

    def quality(self) -> str | None:
        """The preset whose sag and angle these are, if any."""
        for name, (sag, angle) in PRESETS.items():
            if math.isclose(self.sag, sag) and math.isclose(self.angle, angle):
                return name
        return None

    def tolerance(self, diagonal: float) -> Tolerance:
        """The tessellation tolerance for a model of this diagonal."""
        return Tolerance(
            sag=max(diagonal, 1e-9) * self.sag,
            angle=math.radians(self.angle),
            max_segments=self.max_segments,
        )

    def same_meshes(self, other: Settings) -> bool:
        """Whether both give the same meshes (they differ in `cache_meshes` at most)."""
        return replace(self, cache_meshes=other.cache_meshes) == other

    def to_dict(self) -> dict[str, Any]:
        """The settings as JSON-ready values."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> tuple[Settings, list[str]]:
        """Settings from JSON values, and what could not be used.

        Missing keys keep their default; unknown keys are ignored; values of
        the wrong type are replaced by the default and values out of range
        are clamped, each with a message.
        """
        problems: list[str] = []
        if not isinstance(data, dict):
            return cls(), ["the settings are not a JSON object"]
        values: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            if f.name == "cache_meshes":
                if isinstance(value, bool):
                    values[f.name] = value
                else:
                    problems.append(
                        f"{f.name}: {value!r} is not true or false; default used"
                    )
                continue
            integer = f.name == "max_segments"
            ok = isinstance(value, int if integer else int | float)
            if not ok or isinstance(value, bool) or not math.isfinite(value):
                problems.append(f"{f.name}: {value!r} is not a number; default used")
                continue
            low, high = LIMITS[f.name]
            clamped = min(max(value, low), high)
            if clamped != value:
                problems.append(
                    f"{f.name}: {value!r} is out of range; {clamped!r} used"
                )
            values[f.name] = int(clamped) if integer else float(clamped)
        return cls(**values), problems


def config_dir() -> Path:
    """The per-user configuration folder for this program."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "step21-render"


def config_path() -> Path:
    """The settings file (`STEP21_RENDER_CONFIG` if set)."""
    named = os.environ.get(CONFIG_ENV)
    return Path(named) if named else config_dir() / "config.json"


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Write the settings file (atomically: never left half written).

    Returns:
        The file written.

    Raises:
        OSError: If it cannot be written.
    """
    path = config_path() if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(settings.to_dict(), indent=2) + "\n"
    fd, temp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    return path


def load_settings(path: Path | None = None) -> tuple[Settings, list[str]]:
    """Read the settings file, creating it with the defaults if it is missing.

    A file that cannot be read or parsed is left alone (the user may want to
    fix it) and the defaults are used.

    Returns:
        The settings and messages about what could not be used.
    """
    path = config_path() if path is None else path
    if not path.exists():
        try:
            save_settings(Settings(), path)
        except OSError as exc:
            return Settings(), [f"cannot create {path}: {exc}"]
        return Settings(), []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return Settings(), [f"cannot read {path}: {exc}; defaults used"]
    settings, problems = Settings.from_dict(data)
    return settings, [f"{path}: {p}" for p in problems]
