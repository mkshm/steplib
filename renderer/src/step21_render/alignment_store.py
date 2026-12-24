"""An alignment's inputs, resolving them against a scene, and their file.

An `Alignment` keeps what the user chose for each step (`DirectionInput`
for level and rotate, an `OriginInput` per axis for translate) and its last
solution. `resolve` turns picked faces into directions and centres
(`features.FeatureReader`) and calls `alignment.solve`, naming the step
whose input is wrong.

Alignments are stored beside the program's settings, never in the STEP
file: one JSON file per STEP file, `<config folder>/alignments/<SHA-256 of
the file's bytes>.json`, so a changed file never reuses faces it may no
longer have. Everything read is checked (types, finite numbers, a
rotation for each stored solution); a file that fails is reported and
ignored, and left as it is until the user saves.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import numpy as np

from .alignment import (
    AXES,
    AlignmentError,
    AxisName,
    OriginSource,
    Solved,
    perpendicular_axes,
    solve,
)
from .features import DirectionMode, FacePick, FeatureReader, centre, direction
from .geometry import FloatArray
from .settings import config_path

type DirectionSource = Literal["pick", "type", "angle"]
type OriginKind = Literal["pick", "type", "step"]

#: Stored file format.
FORMAT = 1
#: Longest alignment name.
MAX_NAME = 64
#: Most alignments in a file, and picks per axis.
MAX_ALIGNMENTS = 1000
MAX_PICKS = 1000
#: A stored solution differing more than this from the resolved one is
#: marked for review.
REVIEW_TOLERANCE = 1e-9
#: Axis labels in messages.
AXIS_LABELS = ("X'", "Y'", "Z'")


@dataclass(slots=True)
class DirectionInput:
    """Where a level or rotate direction comes from.

    Attributes:
        source: A picked face, a typed vector, or (rotate only) an angle.
        pick: The face picked.
        mode: Its surface vector or its axis.
        reverse: Use the opposite direction.
        typed: The typed vector (STEP coordinates).
        angle: The typed angle in degrees about the levelling direction.
    """

    source: DirectionSource = "type"
    pick: FacePick | None = None
    mode: DirectionMode = "vector"
    reverse: bool = False
    typed: tuple[float, float, float] = (0.0, 0.0, 1.0)
    angle: float = 0.0


@dataclass(slots=True)
class OriginInput:
    """Where the origin lies along one alignment axis.

    Attributes:
        source: The mean of picked faces' centres, a typed coordinate, or
            the STEP origin.
        picks: The faces picked.
        typed: The typed coordinate (alignment units).
    """

    source: OriginKind = "step"
    picks: list[FacePick] = field(default_factory=list)
    typed: float = 0.0


def _origins() -> list[OriginInput]:
    return [OriginInput(), OriginInput(), OriginInput()]


@dataclass(slots=True)
class Alignment:
    """A named alignment: its inputs and last solution.

    Attributes:
        name: Unique (case-insensitive) within a file.
        level_axis: The axis levelled.
        level: The levelling direction.
        rotate_axis: The axis rotated about the levelling direction.
        rotate: Its direction or angle.
        origin: One per alignment axis.
        solved: The last solution (None until solved).
        review: The inputs no longer give the stored solution (a face is
            gone, or the result differs): the stored numbers are kept.
    """

    name: str
    level_axis: AxisName = "+Z"
    level: DirectionInput = field(default_factory=DirectionInput)
    rotate_axis: AxisName = "+X"
    rotate: DirectionInput = field(
        default_factory=lambda: DirectionInput(typed=(1.0, 0.0, 0.0))
    )
    origin: list[OriginInput] = field(default_factory=_origins)
    solved: Solved | None = None
    review: bool = False


def _direction(
    step: str, d: DirectionInput, reader: FeatureReader | None, angle_ok: bool
) -> FloatArray | float:
    try:
        if d.source == "angle":
            if not angle_ok:
                raise AlignmentError("an angle needs a levelling direction")
            return math.radians(d.angle)
        if d.source == "pick":
            if d.pick is None:
                raise AlignmentError("no face picked")
            if reader is None:
                raise AlignmentError("no model to read the face from")
            return direction(reader.read(d.pick), d.mode, d.reverse)
        v = np.asarray(d.typed, dtype=np.float64)
        return -v if d.reverse else v
    except AlignmentError as exc:
        raise AlignmentError(f"{step}: {exc}") from exc


def _origin(i: int, o: OriginInput, reader: FeatureReader | None) -> OriginSource:
    if o.source == "step":
        return None
    if o.source == "type":
        return o.typed
    try:
        if o.picks and reader is None:
            raise AlignmentError("no model to read the faces from")
        return [centre(reader.read(p)) for p in o.picks] if reader else []
    except AlignmentError as exc:
        raise AlignmentError(f"Translate {AXIS_LABELS[i]}: {exc}") from exc


def resolve(alignment: Alignment, reader: FeatureReader | None) -> Solved:
    """Solve an alignment's inputs (picks read with `reader`).

    Raises:
        AlignmentError: Its message starts with the step at fault:
            `"Level: "`, `"Rotate: "` or `"Translate X': "` (Y', Z').
    """
    a = alignment
    level = _direction("Level", a.level, reader, angle_ok=False)
    rotate = _direction("Rotate", a.rotate, reader, angle_ok=True)
    nothing: tuple[OriginSource, OriginSource, OriginSource] = (None, None, None)
    level_v = cast(FloatArray, level)
    try:
        solve(a.level_axis, level_v, perpendicular_axes(a.level_axis)[0], 0.0, nothing)
    except AlignmentError as exc:
        raise AlignmentError(f"Level: {exc}") from exc
    try:
        solve(a.level_axis, level_v, a.rotate_axis, rotate, nothing)
    except AlignmentError as exc:
        raise AlignmentError(f"Rotate: {exc}") from exc
    origins = [_origin(i, o, reader) for i, o in enumerate(a.origin)]
    for i, source in enumerate(origins):
        only: list[OriginSource] = [None, None, None]
        only[i] = source
        try:
            solve(
                a.level_axis,
                level_v,
                a.rotate_axis,
                rotate,
                (only[0], only[1], only[2]),
            )
        except AlignmentError as exc:
            message = str(exc).replace(f" for axis {i + 1}", "")
            raise AlignmentError(f"Translate {AXIS_LABELS[i]}: {message}") from exc
    return solve(
        a.level_axis,
        level_v,
        a.rotate_axis,
        rotate,
        (origins[0], origins[1], origins[2]),
    )


def check_name(name: str, taken: Iterable[str], what: str = "alignment") -> str:
    """A valid name (of an alignment, or `what`): stripped, short, unique.

    Raises:
        AlignmentError: If it is blank, longer than `MAX_NAME` characters
            or already taken (case-insensitive).
    """
    stripped = name.strip()
    if not stripped:
        raise AlignmentError("the name is blank")
    if len(stripped) > MAX_NAME:
        raise AlignmentError(f"the name is longer than {MAX_NAME} characters")
    if stripped.casefold() in {t.strip().casefold() for t in taken}:
        article = "an" if what[:1] in "aeiou" else "a"
        raise AlignmentError(f"{article} {what} called {stripped!r} exists")
    return stripped


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------
def store_path(step_file: Path) -> Path:
    """Where a STEP file's alignments are stored."""
    digest = hashlib.sha256(step_file.read_bytes()).hexdigest()
    return config_path().parent / "alignments" / f"{digest}.json"


def _pick_json(p: FacePick | None) -> object:
    return (
        None if p is None else {"body": p.body, "face": p.face, "point": list(p.point)}
    )


def _direction_json(d: DirectionInput) -> dict[str, object]:
    return {
        "source": d.source,
        "pick": _pick_json(d.pick),
        "mode": d.mode,
        "reverse": d.reverse,
        "typed": list(d.typed),
        "angle": d.angle,
    }


def _alignment_json(a: Alignment) -> dict[str, object]:
    return {
        "name": a.name,
        "level_axis": a.level_axis,
        "level": _direction_json(a.level),
        "rotate_axis": a.rotate_axis,
        "rotate": _direction_json(a.rotate),
        "origin": [
            {
                "source": o.source,
                "picks": [_pick_json(p) for p in o.picks],
                "typed": o.typed,
            }
            for o in a.origin
        ],
        "solved": None
        if a.solved is None
        else {
            "rotation": a.solved.rotation.tolist(),
            "origin": a.solved.origin.tolist(),
        },
    }


def save_alignments(step_file: Path, alignments: list[Alignment]) -> Path:
    """Write a STEP file's alignments (atomically); the STEP file is only read.

    Returns:
        The file written.

    Raises:
        OSError: If it cannot be written.
    """
    path = store_path(step_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "format": FORMAT,
        "file": step_file.name,
        "alignments": [_alignment_json(a) for a in alignments],
    }
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


class _Bad(ValueError):
    """The file is not a valid alignments file."""


def _object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _Bad(f"{what} is not an object")
    return cast(dict[str, object], value)


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Bad(f"{what} is not a number")
    if not math.isfinite(value):
        raise _Bad(f"{what} is not finite")
    return float(value)


def _vector(value: object, what: str, n: int = 3) -> list[float]:
    if not isinstance(value, list) or len(value) != n:
        raise _Bad(f"{what} is not {n} numbers")
    return [_number(v, what) for v in value]


def _choice[T: str](value: object, options: tuple[T, ...], what: str) -> T:
    if not isinstance(value, str) or value not in options:
        raise _Bad(f"{what} is not one of {', '.join(options)}")
    return value


def _integer(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _Bad(f"{what} is not an integer")
    return value


def _pick(value: object) -> FacePick | None:
    if value is None:
        return None
    o = _object(value, "a pick")
    x, y, z = _vector(o.get("point"), "a pick's point")
    return FacePick(
        _integer(o.get("body"), "a pick's body"),
        _integer(o.get("face"), "a pick's face"),
        (x, y, z),
    )


def _read_direction(value: object, what: str) -> DirectionInput:
    o = _object(value, what)
    x, y, z = _vector(o.get("typed"), f"{what}'s vector")
    reverse = o.get("reverse")
    if not isinstance(reverse, bool):
        raise _Bad(f"{what}'s reverse is not true or false")
    return DirectionInput(
        _choice(o.get("source"), ("pick", "type", "angle"), f"{what}'s source"),
        _pick(o.get("pick")),
        _choice(o.get("mode"), ("vector", "axis"), f"{what}'s mode"),
        reverse,
        (x, y, z),
        _number(o.get("angle"), f"{what}'s angle"),
    )


def _read_origin(value: object) -> OriginInput:
    o = _object(value, "an origin")
    picks = o.get("picks")
    if not isinstance(picks, list) or len(picks) > MAX_PICKS:
        raise _Bad("an origin's picks are not a list")
    found = [_pick(p) for p in picks]
    if any(p is None for p in found):
        raise _Bad("an origin's pick is empty")
    return OriginInput(
        _choice(o.get("source"), ("pick", "type", "step"), "an origin's source"),
        [p for p in found if p is not None],
        _number(o.get("typed"), "an origin's value"),
    )


def _read_solved(value: object) -> Solved | None:
    if value is None:
        return None
    o = _object(value, "a solution")
    rows = o.get("rotation")
    if not isinstance(rows, list) or len(rows) != 3:
        raise _Bad("a rotation is not 3 rows")
    rotation = np.array([_vector(r, "a rotation") for r in rows])
    if (
        float(np.abs(rotation.T @ rotation - np.eye(3)).max()) > 1e-6
        or np.linalg.det(rotation) < 0
    ):
        raise _Bad("a stored rotation is not a rotation")
    return Solved(rotation, np.array(_vector(o.get("origin"), "an origin")))


def _read_alignment(value: object) -> Alignment:
    o = _object(value, "an alignment")
    name = o.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME:
        raise _Bad("an alignment's name is missing or too long")
    origins = o.get("origin")
    if not isinstance(origins, list) or len(origins) != 3:
        raise _Bad("an alignment has not 3 origins")
    return Alignment(
        name,
        _choice(o.get("level_axis"), AXES, "a level axis"),
        _read_direction(o.get("level"), "a level"),
        _choice(o.get("rotate_axis"), AXES, "a rotate axis"),
        _read_direction(o.get("rotate"), "a rotate"),
        [_read_origin(v) for v in origins],
        _read_solved(o.get("solved")),
    )


def differs(a: Solved, b: Solved) -> bool:
    """Whether two solutions differ by more than `REVIEW_TOLERANCE`."""
    return bool(
        np.abs(a.rotation - b.rotation).max() > REVIEW_TOLERANCE
        or np.abs(a.origin - b.origin).max() > REVIEW_TOLERANCE
    )


def load_alignments(
    step_file: Path, reader: FeatureReader | None
) -> tuple[list[Alignment], list[str]]:
    """A STEP file's stored alignments, and messages about them.

    With `reader`, each is resolved again: one that fails, or no longer
    gives its stored solution, is marked `review` (its stored numbers
    kept). A file that cannot be read or fails a check gives no alignments
    and one message; it is not changed.
    """
    try:
        path = store_path(step_file)
        if not path.exists():
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
        root = _object(data, "the file")
        if root.get("format") != FORMAT:
            raise _Bad(f"format {root.get('format')!r} is not {FORMAT}")
        items = root.get("alignments")
        if not isinstance(items, list) or len(items) > MAX_ALIGNMENTS:
            raise _Bad("the alignments are not a list (or too many)")
        alignments = [_read_alignment(v) for v in items]
        seen: set[str] = set()
        for a in alignments:
            key = a.name.strip().casefold()
            if key in seen:
                raise _Bad(f"two alignments are called {a.name!r}")
            seen.add(key)
    except (OSError, ValueError, RecursionError) as exc:
        return [], [f"Alignments file ignored: {exc}"]
    messages: list[str] = []
    if reader is not None:
        for a in alignments:
            try:
                solved = resolve(a, reader)
            except AlignmentError as exc:
                a.review = True
                messages.append(f"{a.name}: needs review ({exc})")
                continue
            if a.solved is None:
                a.solved = solved
            elif differs(a.solved, solved):
                a.review = True
                messages.append(f"{a.name}: needs review (the result differs)")
    return alignments, messages
