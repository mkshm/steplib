"""Point groups: the faces the surface point exporter puts points on.

A `PointGroup` is a named set of faces with its own point spacing, edge
offset and least number of points per face (`min_points`). Its faces
come in *features*, in the order the user picked them: a feature is one
face, or every face of one placed body lying on the same cylinder or the
same cone (a STEP file often splits a cylinder into two half faces), which
the exporter samples together in full rings.

Faces are named by `FaceRef` = `(body index, face instance id)`, as the
alignments name them. A face belongs to at most one group. The groups of a
STEP file are stored as JSON in the settings folder, keyed by the file's
content (`store_path`), written atomically and checked field by field when
read; a bad file is reported and left alone. The STEP file is only read.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np

from .alignment import AlignmentError
from .alignment_store import MAX_NAME, check_name
from .alignment_store import store_path as _alignment_store
from .features import FeatureReader
from .geometry import FloatArray
from .surfaces import Cone, Cylinder, Surface

#: A face: `(index in Scene.bodies, face instance id)`.
type FaceRef = tuple[int, int]

#: Version of the stored file.
FORMAT = 1
#: Most groups in a file, and faces in a group.
MAX_GROUPS = 1000
MAX_FACES = 100_000
#: Above this many estimated points the page warns (it does not refuse).
WARN_POINTS = 1_000_000
#: The least spacing, and least edge offset other than 0: this fraction of
#: the model's diagonal (finer gives points beyond counting, and the edge
#: search splits edges into pieces half the offset long), and never below
#: `MIN_LENGTH` model units.
MIN_FRACTION = 1e-6
MIN_LENGTH = 1e-9
#: The most `PointGroup.min_points` may ask for.
MAX_MIN_POINTS = 10_000

__all__ = [
    "FORMAT",
    "MAX_FACES",
    "MAX_GROUPS",
    "MAX_MIN_POINTS",
    "MAX_NAME",
    "SAME_SURFACE",
    "WARN_POINTS",
    "FaceRef",
    "PointGroup",
    "check_group",
    "feature_of",
    "load_groups",
    "owner",
    "same_surface",
    "save_groups",
    "store_path",
]


@dataclass(slots=True)
class PointGroup:
    """A named group of faces and how points are put on them.

    Attributes:
        name: Unique (case-insensitive), not blank, at most `MAX_NAME`
            characters.
        spacing: Distance between neighbouring points (model units, > 0).
        offset: Least distance of a point from the feature's harsh edges
            (`points.HarshEdges`; model units, >= 0).
        features: Its features in export order, each its faces in order.
        min_points: Least number of points on each face (0 to
            `MAX_MIN_POINTS`, whole): a face the spacing and offset leave
            with fewer is sampled finer (`points.sample_groups`).
    """

    name: str
    spacing: float
    offset: float = 0.0
    features: list[list[FaceRef]] = field(default_factory=list)
    min_points: int = 0

    def faces(self) -> list[FaceRef]:
        """Every face of the group, in export order."""
        return [ref for feature in self.features for ref in feature]


def check_group(
    group: PointGroup,
    others: Iterable[str],
    diagonal: float | None = None,
    *,
    floors: bool = True,
) -> dict[str, str]:
    """What is wrong with a group, keyed "Name", "Spacing", "Offset" or "Minimum".

    Args:
        group: The group.
        others: The names of the other groups.
        diagonal: The model's size: the spacing, and an offset other than
            0, must be at least `MIN_FRACTION` of it.
        floors: Apply the least lengths (`MIN_FRACTION`, `MIN_LENGTH`);
            without, only finite and positive (reading a file).

    Returns:
        A message per bad field; empty if the group is valid.
    """
    errors: dict[str, str] = {}
    try:
        check_name(group.name, others, what="group")
    except AlignmentError as exc:
        errors["Name"] = str(exc)
    least = 0.0
    if floors:
        least = max(MIN_LENGTH, MIN_FRACTION * (diagonal or 0.0))
    spacing, offset = group.spacing, group.offset
    if not (math.isfinite(spacing) and spacing > 0.0):
        errors["Spacing"] = "the spacing must be a finite number above 0"
    elif spacing < least:
        errors["Spacing"] = f"the spacing must be at least {least:.3g}"
    if not (math.isfinite(offset) and offset >= 0.0):
        errors["Offset"] = "the edge offset must be a finite number, 0 or more"
    elif 0.0 < offset < least:
        errors["Offset"] = f"the edge offset must be 0 or at least {least:.3g}"
    least_points = group.min_points
    if (
        isinstance(least_points, bool)
        or not isinstance(least_points, int)
        or not 0 <= least_points <= MAX_MIN_POINTS
    ):
        errors["Minimum"] = (
            f"the minimum points must be a whole number from 0 to {MAX_MIN_POINTS:,}"
        )
    return errors


def owner(groups: Sequence[PointGroup], ref: FaceRef) -> int | None:
    """The index of the group holding a face, if any."""
    return next((i for i, g in enumerate(groups) if ref in g.faces()), None)


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------
def store_path(step_file: Path) -> Path:
    """Where a STEP file's point groups are stored (by its content)."""
    alignments = _alignment_store(step_file)  # <config>/alignments/<sha256>.json
    return alignments.parent.parent / "point-groups" / alignments.name


def save_groups(step_file: Path, groups: Sequence[PointGroup]) -> Path:
    """Write a STEP file's point groups (atomically); the STEP file is only read.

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
        "groups": [
            {
                "name": g.name,
                "spacing": g.spacing,
                "offset": g.offset,
                "min_points": g.min_points,
                "features": [[[b, f] for b, f in feature] for feature in g.features],
            }
            for g in groups
        ],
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
    """The file is not a valid point groups file."""


def _object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _Bad(f"{what} is not an object")
    return cast(dict[str, object], value)


def _list(value: object, what: str, most: int) -> list[object]:
    if not isinstance(value, list):
        raise _Bad(f"{what} is not a list")
    if len(value) > most:
        raise _Bad(f"{what} has more than {most} entries")
    return cast(list[object], value)


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Bad(f"{what} is not a number")
    if not math.isfinite(value):
        raise _Bad(f"{what} is not finite")
    return float(value)


def _count(value: object, what: str) -> int:
    """A whole number (older files have none: the caller defaults it to 0)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise _Bad(f"{what} is not a whole number")
    return value


def _ref(value: object, what: str) -> FaceRef:
    items = _list(value, what, 2)
    if len(items) != 2 or not all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in items
    ):
        raise _Bad(f"{what} is not a (body, face) pair")
    return cast(int, items[0]), cast(int, items[1])


def _group(value: object, n: int) -> PointGroup:
    what = f"group {n + 1}"
    g = _object(value, what)
    name = g.get("name")
    if not isinstance(name, str):
        raise _Bad(f"{what}'s name is not text")
    features: list[list[FaceRef]] = []
    count = 0
    for k, feature in enumerate(
        _list(g.get("features"), f"{what}'s features", MAX_FACES)
    ):
        refs = _list(feature, f"{what}'s feature {k + 1}", MAX_FACES)
        if not refs:
            raise _Bad(f"{what}'s feature {k + 1} has no faces")
        count += len(refs)
        if count > MAX_FACES:
            raise _Bad(f"{what} has more than {MAX_FACES} faces")
        features.append([_ref(r, f"a face of {what}") for r in refs])
    return PointGroup(
        name,
        _number(g.get("spacing"), f"{what}'s spacing"),
        _number(g.get("offset"), f"{what}'s offset"),
        features,
        _count(g.get("min_points", 0), f"{what}'s minimum points"),
    )


def _parse(text: str) -> list[PointGroup]:
    data = _object(json.loads(text), "the file")
    if data.get("format") != FORMAT:
        raise _Bad(f"unknown format {data.get('format')!r}")
    groups: list[PointGroup] = []
    seen: set[FaceRef] = set()
    for n, value in enumerate(_list(data.get("groups"), "groups", MAX_GROUPS)):
        group = _group(value, n)
        errors = check_group(group, [g.name for g in groups], floors=False)
        if errors:
            raise _Bad(f"group {n + 1}: {next(iter(errors.values()))}")
        for ref in group.faces():
            if ref in seen:
                raise _Bad(f"face #{ref[1]} is in two groups")
            seen.add(ref)
        groups.append(group)
    return groups


def load_groups(step_file: Path) -> tuple[list[PointGroup], list[str]]:
    """A STEP file's stored point groups, and messages about the file.

    Returns:
        The groups (none if the file is missing or bad) and, for a bad
        file, one message; the file is left as it is.
    """
    try:
        path = store_path(step_file)
        if not path.exists():
            return [], []
        return _parse(path.read_text(encoding="utf-8")), []
    except (OSError, ValueError, RecursionError) as exc:
        return [], [f"Point groups file ignored: {exc}"]


# --------------------------------------------------------------------------
# Features: the faces of one cylinder or cone
# --------------------------------------------------------------------------
#: Faces lie on the same surface when lengths agree within this fraction of
#: the model's diagonal and directions within this many radians. Looser
#: than rounding: the halves of a cylinder are often two surface entities
#: whose placements were written separately.
SAME_SURFACE = 1e-7


def _parallel(a: FloatArray, b: FloatArray, angle: float) -> bool:
    return float(np.linalg.norm(np.cross(a, b))) <= angle


def _off_line(point: FloatArray, origin: FloatArray, axis: FloatArray) -> float:
    d = point - origin
    return float(np.linalg.norm(d - (d @ axis) * axis))


def same_surface(a: Surface, b: Surface, tolerance: float) -> bool:
    """Whether two surfaces are the same cylinder or the same cone.

    Cylinders: the same axis line (either direction) and radius. Cones: the
    same apex, axis line and semi-angle, opening the same way. Anything
    else is never the same (planes, spheres... are single-face features).

    Args:
        a: One surface.
        b: The other.
        tolerance: Largest difference of lengths (model units); directions
            and angles must agree within `SAME_SURFACE` radians.
    """
    if isinstance(a, Cylinder) and isinstance(b, Cylinder):
        fa, fb = a.frame, b.frame
        return (
            abs(a.radius - b.radius) <= tolerance
            and _parallel(fa.z, fb.z, SAME_SURFACE)
            and _off_line(fb.origin, fa.origin, fa.z) <= tolerance
        )
    if isinstance(a, Cone) and isinstance(b, Cone):
        fa, fb = a.frame, b.frame
        if a.tan <= 0.0 or b.tan <= 0.0 or float(fa.z @ fb.z) <= 0.0:
            return False
        apex_a = fa.origin - (a.radius / a.tan) * fa.z
        apex_b = fb.origin - (b.radius / b.tan) * fb.z
        return (
            abs(math.atan(a.tan) - math.atan(b.tan)) <= SAME_SURFACE
            and _parallel(fa.z, fb.z, SAME_SURFACE)
            and float(np.linalg.norm(apex_a - apex_b)) <= tolerance
        )
    return False


def _edges(reader: FeatureReader, ref: FaceRef) -> set[int]:
    return {p.edge_id for lp in reader.geometry(*ref).loops for p in lp.pieces}


def feature_of(reader: FeatureReader, ref: FaceRef) -> list[FaceRef]:
    """The feature a picked face belongs to, the picked face first.

    A face on a cylinder or a cone brings the other faces of the same body
    lying on the same surface (`same_surface`, lengths within
    `SAME_SURFACE` of the model's diagonal) and joined to it through shared
    edges, directly or through each other (the halves of a split
    cylinder), in the body's face order. Two bands of one diameter apart
    (journals either side of a collar) are separate features. Any other
    face, or one that cannot be read, is a feature on its own.
    """
    body, face = ref
    try:
        surface = reader.geometry(body, face).surface
        if not isinstance(surface, (Cylinder, Cone)):
            return [ref]
        ids = reader.face_ids(body)
    except AlignmentError:
        return [ref]
    lo, hi = reader.scene.bounds()
    tolerance = SAME_SURFACE * (float(np.linalg.norm(hi - lo)) or 1.0)
    alike: dict[int, set[int]] = {}
    for other in ids:
        if other == face:
            continue
        try:
            candidate = reader.geometry(body, other).surface
            if same_surface(surface, candidate, tolerance):
                alike[other] = _edges(reader, (body, other))
        except AlignmentError:
            continue
    joined, edges = {face}, _edges(reader, ref)
    grown = True
    while grown:
        grown = False
        for other, mine in alike.items():
            if other not in joined and mine & edges:
                joined.add(other)
                edges |= mine
                grown = True
    return [ref] + [(body, f) for f in ids if f in joined and f != face]
