"""STEP accessors, placements (frames), rigid transforms and tolerances."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from step21 import OMITTED, EntityInstance, EntityRef, Enumeration, TypedParameter

from .errors import RenderError, UnsupportedEntityError

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]

_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
# Entity access
# --------------------------------------------------------------------------
def kind(inst: EntityInstance) -> str:
    """Return a display name for an instance's type (`A+B` for complex ones)."""
    return "+".join(inst.keywords)


_ITEM = ("REPRESENTATION_ITEM",)

#: Supertypes whose attributes precede an entity's own, in the order of the
#: internal mapping (ISO 10303-21 12.2.5.2). A complex instance carries them in
#: records of their own (12.2.5.3, the external mapping).
INHERITED: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        (
            "CARTESIAN_POINT", "DIRECTION", "VECTOR", "LINE", "POLYLINE",
            "TRIMMED_CURVE", "COMPOSITE_CURVE", "SURFACE_CURVE", "VERTEX_POINT",
            "POLY_LOOP", "VERTEX_LOOP", "FACE", "FACE_BOUND", "CONNECTED_FACE_SET",
            "MANIFOLD_SOLID_BREP", "SHELL_BASED_SURFACE_MODEL",
            "FACE_BASED_SURFACE_MODEL", "MAPPED_ITEM", "STYLED_ITEM",
            "TESSELLATED_SOLID", "TESSELLATED_SHELL", "COORDINATES_LIST",
            "CSG_SOLID", "BOOLEAN_RESULT", "SOLID_REPLICA", "SWEPT_DISK_SOLID",
            "HALF_SPACE_SOLID", "BLOCK", "RIGHT_ANGULAR_WEDGE",
            "RECTANGULAR_PYRAMID", "RIGHT_CIRCULAR_CYLINDER",
            "RIGHT_CIRCULAR_CONE", "ECCENTRIC_CONE", "SPHERE", "ELLIPSOID",
            "TORUS", "CURVE_BOUNDED_SURFACE", "PCURVE",
        ),
        _ITEM,
    ),
    **dict.fromkeys(
        ("AXIS1_PLACEMENT", "AXIS2_PLACEMENT_2D", "AXIS2_PLACEMENT_3D"),
        (*_ITEM, "PLACEMENT"),
    ),
    **dict.fromkeys(
        ("CIRCLE", "ELLIPSE", "PARABOLA", "HYPERBOLA"), (*_ITEM, "CONIC")
    ),
    **dict.fromkeys(
        ("SEAM_CURVE", "INTERSECTION_CURVE", "BOUNDED_SURFACE_CURVE"),
        (*_ITEM, "SURFACE_CURVE"),
    ),
    **dict.fromkeys(
        (
            "PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "SPHERICAL_SURFACE",
            "TOROIDAL_SURFACE",
        ),
        (*_ITEM, "ELEMENTARY_SURFACE"),
    ),
    "DEGENERATE_TOROIDAL_SURFACE": (*_ITEM, "ELEMENTARY_SURFACE", "TOROIDAL_SURFACE"),
    **dict.fromkeys(
        ("SURFACE_OF_LINEAR_EXTRUSION", "SURFACE_OF_REVOLUTION"),
        (*_ITEM, "SWEPT_SURFACE"),
    ),
    **dict.fromkeys(("EDGE_CURVE", "ORIENTED_EDGE"), (*_ITEM, "EDGE")),
    "EDGE_LOOP": (*_ITEM, "PATH"),
    "FACE_OUTER_BOUND": (*_ITEM, "FACE_BOUND"),
    **dict.fromkeys(("FACE_SURFACE", "ORIENTED_FACE"), (*_ITEM, "FACE")),
    "ADVANCED_FACE": (*_ITEM, "FACE", "FACE_SURFACE"),
    **dict.fromkeys(
        (
            "CLOSED_SHELL", "OPEN_SHELL", "ORIENTED_CLOSED_SHELL",
            "ORIENTED_OPEN_SHELL",
        ),
        (*_ITEM, "CONNECTED_FACE_SET"),
    ),
    **dict.fromkeys(
        ("FACETED_BREP", "BREP_WITH_VOIDS"), (*_ITEM, "MANIFOLD_SOLID_BREP")
    ),
    "OVER_RIDING_STYLED_ITEM": (*_ITEM, "STYLED_ITEM"),
    **dict.fromkeys(
        ("TRIANGULATED_FACE", "COMPLEX_TRIANGULATED_FACE"),
        (*_ITEM, "TESSELLATED_FACE"),
    ),
    **dict.fromkeys(
        ("TRIANGULATED_SURFACE_SET", "COMPLEX_TRIANGULATED_SURFACE_SET"),
        (*_ITEM, "TESSELLATED_SURFACE_SET"),
    ),
    "BOXED_HALF_SPACE": (*_ITEM, "HALF_SPACE_SOLID"),
    **dict.fromkeys(
        ("TETRAHEDRON", "CONVEX_HEXAHEDRON"), (*_ITEM, "FACETED_PRIMITIVE")
    ),
    **dict.fromkeys(
        ("EXTRUDED_AREA_SOLID", "REVOLVED_AREA_SOLID"), (*_ITEM, "SWEPT_AREA_SOLID")
    ),
    **dict.fromkeys(
        ("EXTRUDED_FACE_SOLID", "REVOLVED_FACE_SOLID"), (*_ITEM, "SWEPT_FACE_SOLID")
    ),
    **dict.fromkeys(
        ("COMPOSITE_CURVE_ON_SURFACE", "BOUNDARY_CURVE", "OUTER_BOUNDARY_CURVE"),
        (*_ITEM, "COMPOSITE_CURVE"),
    ),
    "PLANAR_BOX": (*_ITEM, "PLANAR_EXTENT"),
    "COLOUR_RGB": ("COLOUR_SPECIFICATION",),
}  # fmt: skip


def params(inst: EntityInstance, keyword: str) -> list[Any]:
    """Return the attributes of `inst` as a `keyword`.

    For the entities in `INHERITED` a complex instance reads like a simple one:
    the inherited attributes, collected from their own records, come first. For
    others only the attributes declared by the `keyword` record are present.

    Args:
        inst: The instance.
        keyword: The record keyword, e.g. `"B_SPLINE_CURVE"`.

    Returns:
        The record's parameter list.

    Raises:
        UnsupportedEntityError: If `inst` has no such record.
    """
    rec = inst.record_of(keyword)
    if rec is None:
        raise UnsupportedEntityError(kind(inst), f"#{inst.id} has no {keyword} record")
    if not inst.is_complex or keyword not in INHERITED:
        return list(rec.parameters)
    out: list[Any] = []
    for name in INHERITED[keyword]:
        part = inst.record_of(name)
        if part is None:
            if name == "REPRESENTATION_ITEM":  # only the (unused) name is missing
                out.append("")
                continue
            raise UnsupportedEntityError(kind(inst), f"#{inst.id} has no {name} record")
        out += part.parameters
    return out + list(rec.parameters)


def item_name(inst: EntityInstance) -> str:
    """The `name` attribute of a representation item (empty if it has none)."""
    rec = inst.record_of("REPRESENTATION_ITEM") if inst.is_complex else inst.records[0]
    value = rec.parameters[0] if rec is not None and rec.parameters else ""
    return value if isinstance(value, str) else ""


def ref(owner: EntityInstance, value: Any) -> EntityInstance:
    """Dereference a single `#id` parameter of `owner`.

    Args:
        owner: The instance the value was read from (it knows its model).
        value: The parameter value, expected to be an `EntityRef`.

    Returns:
        The referenced instance.

    Raises:
        RenderError: If `value` is not a reference.
    """
    if not isinstance(value, EntityRef):
        raise RenderError(f"#{owner.id}: expected an entity reference, got {value!r}")
    target = owner.deref(value)
    if not isinstance(target, EntityInstance):  # pragma: no cover - deref contract
        raise RenderError(f"#{owner.id}: {value!r} did not resolve")
    return target


def refs(owner: EntityInstance, value: Any) -> list[EntityInstance]:
    """Dereference a list of `#id` parameters (non-references are skipped)."""
    if not isinstance(value, list):
        return []
    return [ref(owner, v) for v in value if isinstance(v, EntityRef)]


def is_true(value: Any) -> bool:
    """Return whether a STEP BOOLEAN/LOGICAL parameter is `.T.`."""
    return isinstance(value, Enumeration) and value.name.upper() in ("T", "TRUE")


def number(value: Any) -> float:
    """Read a REAL parameter, unwrapping typed parameters like `LENGTH_MEASURE(5.)`.

    Raises:
        RenderError: If the value is not numeric, or not finite (`1.E999`
            reads as infinity, and an INTEGER may be too large for a float).
    """
    if isinstance(value, TypedParameter) and value.parameters:
        return number(value.parameters[0])
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            result = float(value)
        except OverflowError:
            result = math.inf
        if not math.isfinite(result):
            raise RenderError(f"expected a finite number, got {value!r}")
        return result
    raise RenderError(f"expected a number, got {value!r}")


def point(inst: EntityInstance) -> FloatArray:
    """Read a CARTESIAN_POINT as a 3-vector (2-D points get z = 0)."""
    coords = [number(c) for c in params(inst, "CARTESIAN_POINT")[1]]
    return np.array(([*coords, 0.0, 0.0, 0.0])[:3], dtype=np.float64)


def direction(inst: EntityInstance) -> FloatArray:
    """Read a DIRECTION as a normalised 3-vector.

    Raises:
        RenderError: If the direction has zero length.
    """
    ratios = [number(c) for c in params(inst, "DIRECTION")[1]]
    vec = np.array(([*ratios, 0.0, 0.0, 0.0])[:3], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise RenderError(f"#{inst.id}: zero-length DIRECTION")
    return vec / norm


def vector(inst: EntityInstance) -> FloatArray:
    """Read a VECTOR (or a bare DIRECTION) as direction * magnitude."""
    if inst.has_type("DIRECTION"):
        return direction(inst)
    p = params(inst, "VECTOR")
    return direction(ref(inst, p[1])) * number(p[2])


# --------------------------------------------------------------------------
# Frames and transforms
# --------------------------------------------------------------------------
def _perpendicular(z: FloatArray, hint: FloatArray | None) -> FloatArray:
    """Project `hint` (or a default axis) onto the plane normal to `z`."""
    candidates = [hint] if hint is not None else []
    candidates += [_X, _Y, _Z]  # ISO 10303-42 first_proj_axis
    for cand in candidates:
        x = cand - float(np.dot(cand, z)) * z
        norm = float(np.linalg.norm(x))
        if norm > 1e-9:
            return x / norm
    raise RenderError("cannot build a frame: degenerate axis")  # pragma: no cover


@dataclass(frozen=True, slots=True)
class Frame:
    """A right-handed orthonormal placement (AXIS2_PLACEMENT_3D and friends).

    Attributes:
        origin: Location of the frame.
        x: First axis (ref_direction, orthogonalised).
        y: Second axis, `z x x`.
        z: Third axis (the placement's `axis`).
    """

    origin: FloatArray
    x: FloatArray
    y: FloatArray
    z: FloatArray

    @classmethod
    def identity(cls) -> Frame:
        """The global frame."""
        return cls(np.zeros(3), _X.copy(), _Y.copy(), _Z.copy())

    @classmethod
    def from_axes(
        cls, origin: FloatArray, z: FloatArray, x_hint: FloatArray | None = None
    ) -> Frame:
        """Build a frame from an origin, a z axis and an optional x hint."""
        z = z / float(np.linalg.norm(z))
        x = _perpendicular(z, x_hint)
        return cls(np.asarray(origin, dtype=np.float64), x, np.cross(z, x), z)

    @classmethod
    def from_entity(cls, inst: EntityInstance) -> Frame:
        """Read AXIS2_PLACEMENT_3D/_2D or AXIS1_PLACEMENT.

        Raises:
            UnsupportedEntityError: For any other placement type.
        """
        if inst.has_type("AXIS2_PLACEMENT_3D"):
            p = params(inst, "AXIS2_PLACEMENT_3D")
            z = direction(ref(inst, p[2])) if isinstance(p[2], EntityRef) else _Z
            x = direction(ref(inst, p[3])) if isinstance(p[3], EntityRef) else None
            return cls.from_axes(point(ref(inst, p[1])), z, x)
        if inst.has_type("AXIS2_PLACEMENT_2D"):
            p = params(inst, "AXIS2_PLACEMENT_2D")
            x = direction(ref(inst, p[2])) if isinstance(p[2], EntityRef) else None
            return cls.from_axes(point(ref(inst, p[1])), _Z, x)
        if inst.has_type("AXIS1_PLACEMENT"):
            p = params(inst, "AXIS1_PLACEMENT")
            z = direction(ref(inst, p[2])) if isinstance(p[2], EntityRef) else _Z
            return cls.from_axes(point(ref(inst, p[1])), z)
        raise UnsupportedEntityError(kind(inst))

    def to_local(self, pts: FloatArray) -> FloatArray:
        """Express world points (n, 3) in this frame's coordinates."""
        d = pts - self.origin
        return np.stack([d @ self.x, d @ self.y, d @ self.z], axis=-1)

    def matrix(self) -> FloatArray:
        """The 4x4 matrix mapping frame coordinates to world coordinates."""
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = self.x, self.y, self.z, self.origin
        return m


def transform_points(matrix: FloatArray, pts: FloatArray) -> FloatArray:
    """Apply a 4x4 affine matrix to points (n, 3)."""
    return pts @ matrix[:3, :3].T + matrix[:3, 3]


def transform_vectors(matrix: FloatArray, vecs: FloatArray) -> FloatArray:
    """Apply the linear part of a rigid 4x4 matrix to directions (n, 3)."""
    return vecs @ matrix[:3, :3].T


def rigid_inverse(matrix: FloatArray) -> FloatArray:
    """Invert a rigid (rotation + translation) 4x4 matrix."""
    inv = np.eye(4)
    rot = matrix[:3, :3].T
    inv[:3, :3] = rot
    inv[:3, 3] = -rot @ matrix[:3, 3]
    return inv


def cartesian_operator(inst: EntityInstance) -> FloatArray:
    """Matrix of a CARTESIAN_TRANSFORMATION_OPERATOR_3D (ISO 10303-42 base_axis).

    Raises:
        UnsupportedEntityError: If it lacks attributes.
    """
    own = params(inst, "CARTESIAN_TRANSFORMATION_OPERATOR_3D")
    if inst.is_complex:
        own = params(inst, "CARTESIAN_TRANSFORMATION_OPERATOR") + own
    if len(own) < 5:
        raise UnsupportedEntityError(kind(inst))
    axis1, axis2, origin, scale, axis3 = own[-5:]
    x_hint, y_hint, z_hint = (
        direction(ref(inst, a)) if isinstance(a, EntityRef) else None
        for a in (axis1, axis2, axis3)
    )
    frame = Frame.from_axes(
        point(ref(inst, origin)),
        np.array([0.0, 0.0, 1.0]) if z_hint is None else z_hint,
        x_hint,
    )
    matrix = frame.matrix()
    # y is axis2 (default Y) projected: it only decides the handedness.
    if float(frame.y @ (np.array([0.0, 1.0, 0.0]) if y_hint is None else y_hint)) < 0:
        matrix[:3, 1] *= -1.0
    matrix[:3, :3] *= 1.0 if scale is OMITTED else number(scale)
    return matrix


# --------------------------------------------------------------------------
# Tolerances
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Tolerance:
    """Tessellation accuracy.

    Attributes:
        sag: Maximum chordal deviation (model units).
        angle: Maximum angle (radians) a single segment may turn through.
        max_segments: Upper bound on segments for one curve span.
    """

    sag: float
    angle: float = math.radians(12.0)
    max_segments: int = 512

    @classmethod
    def for_size(cls, diagonal: float, quality: str = "normal") -> Tolerance:
        """Pick a tolerance relative to the model's bounding-box diagonal.

        Args:
            diagonal: Length of the model's bounding-box diagonal.
            quality: `"draft"`, `"normal"` or `"fine"`.

        Returns:
            The tolerance.

        Raises:
            ValueError: For an unknown quality name.
        """
        presets = {"draft": (4e-3, 25.0), "normal": (1e-3, 15.0), "fine": (1.5e-4, 7.5)}
        if quality not in presets:
            raise ValueError(f"unknown quality {quality!r}; use {sorted(presets)}")
        rel, deg = presets[quality]
        return cls(sag=max(diagonal, 1e-9) * rel, angle=math.radians(deg))

    def angle_step(self, radius: float) -> float:
        """Largest angular step on a circle of `radius` within this tolerance."""
        step = self.angle
        if radius > self.sag:
            step = min(step, 2.0 * math.acos(1.0 - self.sag / radius))
        return max(step, 1e-3)

    def segments(self, radius: float, sweep: float) -> int:
        """Number of segments to approximate an arc of `sweep` radians."""
        n = math.ceil(abs(sweep) / self.angle_step(radius) - 1e-9)
        return min(max(n, 1), self.max_segments)
