"""Directions and centres of a picked face, from its exact surface.

An alignment step takes a direction (a face's surface vector at the picked
point, or its axis) or a centre from a face the user clicked. They come
from the face's exact surface in the file, never from the drawn mesh: the
face is re-read from `Body.item` (as `points.py` does), its surface
evaluated in the item's coordinates and placed with `Body.matrix`.

Per surface (vector = unit normal at the picked point unless stated):

* plane: its normal; centre = area centroid of the face;
* cylinder, cone: axis = the frame's axis; centre = the axis's point
  midway along the face;
* sphere: centre;
* torus: axis = the frame's axis; centre;
* surface of revolution: axis = its axis; centre = midway along the face;
* extrusion: axis = its direction;
* others (B-spline, ...): the vector only.

Vectors point out of the material, as the face's orientation says. Axes
are the file's own frame axes. The face's bounds are sampled at a millionth
of the model's size, as the point exporter samples them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from step21 import EntityInstance, StepError

from .alignment import AlignmentError
from .brep import BREP_ROOTS, BrepTessellator
from .errors import RenderError
from .geometry import FloatArray, Tolerance
from .scene import Scene
from .surfaces import (
    Cone,
    Cylinder,
    Extrusion,
    Plane,
    Revolution,
    Sphere,
    Surface,
    Torus,
)
from .tessellate import FaceLoop, face_rings

type DirectionMode = Literal["vector", "axis"]


@dataclass(frozen=True, slots=True)
class FacePick:
    """A face clicked in the view.

    Attributes:
        body: Index of the body in `Scene.bodies`.
        face: The face's instance id.
        point: Where it was clicked (STEP coordinates, on the drawn mesh).
    """

    body: int
    face: int
    point: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class FaceGeometry:
    """A face's exact geometry, in its item's own coordinates.

    Attributes:
        face: The face instance.
        surface: Its surface.
        same_sense: The face normal is the surface normal.
        flipped: The face is used reversed (an ORIENTED_FACE, a shell).
        loops: Its bounds, sampled as the face uses them.
    """

    face: EntityInstance
    surface: Surface
    same_sense: bool
    flipped: bool
    loops: list[FaceLoop]


@dataclass(frozen=True, slots=True)
class Feature:
    """What a face offers an alignment, in STEP coordinates.

    Attributes:
        kind: `"plane"`, `"cylinder"`, `"cone"`, `"sphere"`, `"torus"`,
            `"revolution"`, `"extrusion"` or `"surface"` (any other).
        vector: Unit normal at the picked point, out of the material.
        axis: Unit axis, if the surface has one.
        centre: Its centre (see the module), if it has one.
    """

    kind: str
    vector: FloatArray
    axis: FloatArray | None
    centre: FloatArray | None


def direction(feature: Feature, mode: DirectionMode, reverse: bool) -> FloatArray:
    """A feature's vector or axis, reversed if asked.

    Raises:
        AlignmentError: For `"axis"` when the surface has none.
    """
    if mode == "axis":
        if feature.axis is None:
            raise AlignmentError(f"{feature.kind} has no axis")
        chosen = feature.axis
    else:
        chosen = feature.vector
    result: FloatArray = -chosen if reverse else chosen
    return result


def centre(feature: Feature) -> FloatArray:
    """A feature's centre.

    Raises:
        AlignmentError: When the surface has none.
    """
    if feature.centre is None:
        raise AlignmentError(f"{feature.kind} has no centre")
    return feature.centre


def face_at(scene: Scene, triangle: int) -> tuple[int, int] | None:
    """`(body index, face id)` of a triangle of `scene.mesh()`, if any."""
    if triangle < 0:
        return None
    offset = 0
    for index, body in enumerate(scene.bodies):
        count = len(body.mesh.triangles) if len(body.mesh.positions) else 0
        if triangle < offset + count:
            local = triangle - offset
            for face, (first, n) in body.face_ranges.items():
                if first <= local < first + n:
                    return index, face
            return None
        offset += count
    return None


_KINDS: tuple[tuple[type[Surface], str], ...] = (
    (Plane, "plane"),
    (Cylinder, "cylinder"),
    (Cone, "cone"),
    (Sphere, "sphere"),
    (Torus, "torus"),
    (Revolution, "revolution"),
    (Extrusion, "extrusion"),
)


def _kind(surface: Surface) -> str:
    return next((name for cls, name in _KINDS if isinstance(surface, cls)), "surface")


def _plane_centroid(rings: list[FloatArray]) -> FloatArray | None:
    """Area centroid (u, v) of an outer ring less its holes (shoelace)."""
    total, moment = 0.0, np.zeros(2)
    for i, ring in enumerate(rings):
        x, y = ring[:, 0], ring[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        area = float(cross.sum()) / 2.0
        if area == 0.0:
            continue
        c = np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (
            6.0 * area
        )
        sign = 1.0 if i == 0 else -1.0
        total += sign * abs(area)
        moment += sign * abs(area) * c
    if total <= 0.0:
        return None
    result: FloatArray = moment / total
    return result


def _midway(
    surface: Surface, rings: list[FloatArray], origin: FloatArray, axis: FloatArray
) -> FloatArray | None:
    """The point of an axis midway along the face's extent on it."""
    if not rings:
        return None
    uv = np.concatenate(rings)
    along = (surface.evaluate(uv[:, 0], uv[:, 1]) - origin) @ axis
    result: FloatArray = origin + axis * (float(along.min()) + float(along.max())) / 2.0
    return result


class FeatureReader:
    """Reads the features of a scene's faces (cached per face).

    Args:
        scene: A scene built by `build_scene` (its bodies keep their items).
    """

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        lo, hi = scene.bounds()
        size = float(np.linalg.norm(hi - lo)) or 1.0
        self._sag = size * 1e-6
        self._tessellators: dict[float, BrepTessellator] = {}
        self._faces: dict[int, dict[int, tuple[EntityInstance, bool]]] = {}
        self._geometry: dict[tuple[int, int], FaceGeometry] = {}

    def _tessellator(self, angle_unit: float) -> BrepTessellator:
        if angle_unit not in self._tessellators:
            accuracy = Tolerance(self._sag, math.radians(2.0), 4096)
            self._tessellators[angle_unit] = BrepTessellator(accuracy, angle_unit)
        return self._tessellators[angle_unit]

    def _item_faces(
        self, index: int
    ) -> tuple[dict[int, tuple[EntityInstance, bool]], BrepTessellator]:
        """A body's faces by id (with `flipped`), and its tessellator."""
        bodies = self.scene.bodies
        if not 0 <= index < len(bodies):
            raise AlignmentError("face has no exact surface (no such body)")
        body = bodies[index]
        item = body.item
        if item is None or not any(item.has_type(k) for k in BREP_ROOTS):
            raise AlignmentError("face has no exact surface (not a B-rep)")
        tess = self._tessellator(body.angle_unit)
        if item.id not in self._faces:
            try:
                self._faces[item.id] = {
                    f.id: (f, flip) for f, flip in tess.faces_of(item)
                }
            except StepError as exc:
                raise AlignmentError(f"face has no exact surface ({exc})") from exc
        return self._faces[item.id], tess

    def _face(self, pick: FacePick) -> tuple[EntityInstance, bool, BrepTessellator]:
        faces, tess = self._item_faces(pick.body)
        found = faces.get(pick.face)
        if found is None:
            raise AlignmentError(f"face has no exact surface (no face #{pick.face})")
        return found[0], found[1], tess

    def face_ids(self, body: int) -> list[int]:
        """The ids of a body's B-rep faces, in the item's order.

        Raises:
            AlignmentError: If the body is not a readable B-rep.
        """
        return list(self._item_faces(body)[0])

    def geometry(self, body: int, face: int) -> FaceGeometry:
        """A face's surface and bounds, in its item's coordinates (cached).

        Raises:
            AlignmentError: If the face has no readable exact surface.
        """
        key = (body, face)
        if key not in self._geometry:
            found, flipped, tess = self._face(FacePick(body, face, (0.0, 0.0, 0.0)))
            try:
                surface, same_sense = tess._face_surface(found)
                loops = tess.face_loops(found, set())
            except (StepError, RenderError, ValueError, IndexError) as exc:
                raise AlignmentError(f"face has no exact surface ({exc})") from exc
            if surface is None:
                # A plain FACE (a faceted B-rep's POLY_LOOP face) is planar:
                # its plane is its loop's, as the point exporter takes it.
                if not loops or found.has_type("ADVANCED_FACE"):
                    raise AlignmentError("face has no exact surface")
                from .points import plane_of  # points imports this module

                try:
                    surface, same_sense = plane_of(loops), True
                except (RenderError, ValueError) as exc:
                    raise AlignmentError(f"face has no plane ({exc})") from exc
            self._geometry[key] = FaceGeometry(
                found, surface, same_sense, flipped, loops
            )
        return self._geometry[key]

    def read(self, pick: FacePick) -> Feature:
        """The feature of a picked face, in STEP coordinates.

        Raises:
            AlignmentError: If the face has no exact surface (not a B-rep
                face, unknown face, unreadable surface) or no normal at the
                picked point (a pole or apex).
        """
        face, flipped, tess = self._face(pick)
        try:
            surface, same_sense = tess._face_surface(face)
            loops = tess.face_loops(face, set())
            if surface is None:
                raise AlignmentError("face has no exact surface")
            rings = face_rings(surface, loops, same_sense) if loops else []
        except (StepError, RenderError, ValueError, IndexError) as exc:
            if isinstance(exc, AlignmentError):
                raise
            raise AlignmentError(f"face has no exact surface ({exc})") from exc
        matrix = self.scene.bodies[pick.body].matrix
        rotation, shift = matrix[:3, :3], matrix[:3, 3]
        try:
            point = np.asarray(pick.point, dtype=float) - shift
            local = np.linalg.solve(rotation, point)
            uv = surface.invert(local[None])
            normal = surface.normals(uv[:, 0], uv[:, 1])[0]
            inverse = np.linalg.inv(rotation)
        except (np.linalg.LinAlgError, RenderError, ValueError, IndexError) as exc:
            raise AlignmentError(f"the face cannot be read there ({exc})") from exc
        if not float(np.linalg.norm(normal)) > 0.5:
            raise AlignmentError("the surface has no normal at the picked point")
        sense = (1.0 if same_sense else -1.0) * (-1.0 if flipped else 1.0)
        axis, middle = self._axis_and_centre(surface, rings)
        turned = inverse.T @ (sense * normal)
        placed_axis = None
        if axis is not None:
            a = rotation @ axis
            placed_axis = a / float(np.linalg.norm(a))
        return Feature(
            _kind(surface),
            turned / float(np.linalg.norm(turned)),
            placed_axis,
            None if middle is None else rotation @ middle + shift,
        )

    @staticmethod
    def _axis_and_centre(
        surface: Surface, rings: list[FloatArray]
    ) -> tuple[FloatArray | None, FloatArray | None]:
        if isinstance(surface, Plane):
            uv = _plane_centroid(rings)
            if uv is None:
                return None, None
            return None, surface.evaluate(uv[:1], uv[1:])[0]
        if isinstance(surface, (Cylinder, Cone)):
            f = surface.frame
            return f.z, _midway(surface, rings, f.origin, f.z)
        if isinstance(surface, Sphere):
            return None, surface.frame.origin
        if isinstance(surface, Torus):
            return surface.frame.z, surface.frame.origin
        if isinstance(surface, Revolution):
            a = surface.axis
            return a.z, _midway(surface, rings, a.origin, a.z)
        if isinstance(surface, Extrusion):
            return surface._unit, None
        return None, None
