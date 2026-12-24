"""An orbit camera: view/projection matrices, named views, fitting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .geometry import FloatArray

type ViewName = Literal["iso", "front", "back", "left", "right", "top", "bottom"]

#: Named views as (azimuth, elevation) in degrees; Z is up, azimuth is
#: measured from +X towards +Y and gives the direction the eye sits in.
VIEWS: dict[str, tuple[float, float]] = {
    "iso": (-45.0, 35.264),
    "front": (-90.0, 0.0),
    "back": (90.0, 0.0),
    "right": (0.0, 0.0),
    "left": (180.0, 0.0),
    "top": (-90.0, 90.0),
    "bottom": (-90.0, -90.0),
}


def look_at(eye: FloatArray, target: FloatArray, up: FloatArray) -> FloatArray:
    """A right-handed view matrix (camera looks down its -Z)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:  # looking along `up`
        s = np.cross(
            f,
            np.array([0.0, 1.0, 0.0]) if abs(f[1]) < 0.9 else np.array([1.0, 0.0, 0.0]),
        )
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_y: float, aspect: float, near: float, far: float) -> FloatArray:
    """OpenGL perspective projection (`fov_y` in degrees)."""
    f = 1.0 / math.tan(math.radians(fov_y) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(
    half_height: float, aspect: float, near: float, far: float
) -> FloatArray:
    """OpenGL orthographic projection of a `2 * half_height` tall view."""
    m = np.eye(4)
    m[0, 0] = 1.0 / (half_height * aspect)
    m[1, 1] = 1.0 / half_height
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


@dataclass(slots=True)
class OrbitCamera:
    """A camera orbiting a target point (Z up).

    Attributes:
        target: The point looked at.
        distance: Eye-to-target distance.
        azimuth: Degrees about +Z, measured from +X.
        elevation: Degrees above the XY plane, in [-180, 180): past +/-90
            the eye has gone over a pole and the view is upside down.
        fov: Vertical field of view in degrees (perspective).
        orthographic: Use an orthographic projection.
        radius: Radius of the scene's bounding sphere (sets clip planes).
        roll: Degrees the up vector is turned about the viewing axis
            (counter-clockwise on screen); 0 keeps +Z up. Saved views set it.
    """

    target: FloatArray = field(default_factory=lambda: np.zeros(3))
    distance: float = 10.0
    azimuth: float = VIEWS["iso"][0]
    elevation: float = VIEWS["iso"][1]
    fov: float = 30.0
    orthographic: bool = False
    radius: float = 1.0
    roll: float = 0.0

    def direction(self) -> FloatArray:
        """Unit vector from the target towards the eye."""
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        return np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )

    def eye(self) -> FloatArray:
        """The eye position."""
        return self.target + self.distance * self.direction()

    def _level_up(self) -> FloatArray:
        """The up vector without roll: the direction the eye moves as `elevation` grows.

        Within +/-90 degrees it is Z as seen from the eye; at a pole it is
        tilted (never along the view), and past one it points down, so
        orbiting over the top carries on without a jump.
        """
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        return np.array(
            [-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)]
        )

    def upside_down(self) -> bool:
        """Whether the eye has gone over a pole (Z points down on screen)."""
        return math.cos(math.radians(self.elevation)) < 0.0

    def up(self) -> FloatArray:
        """The up vector: Z (or the pole tilt), turned by `roll` about the view."""
        level = self._level_up()
        if not self.roll:
            return level
        e = self.direction()
        r = math.radians(self.roll)
        return level * math.cos(r) + np.cross(e, level) * math.sin(r)

    def view(self) -> FloatArray:
        """The view matrix."""
        return look_at(self.eye(), self.target, self.up())

    def projection(self, aspect: float) -> FloatArray:
        """The projection matrix for a viewport of the given aspect ratio."""
        far = self.distance + 2.0 * self.radius
        if self.orthographic:
            # The distance only sets the zoom; the clip volume may extend
            # behind the eye, so zooming in never cuts the model.
            half = self.distance * math.tan(math.radians(self.fov) / 2)
            return orthographic(half, aspect, self.distance - 2.0 * self.radius, far)
        near = max(self.distance - 2.0 * self.radius, self.distance * 1e-3, 1e-6)
        return perspective(self.fov, aspect, near, far)

    def set_view(self, name: str) -> None:
        """Switch to a named view (see `VIEWS`).

        Raises:
            ValueError: For an unknown view name.
        """
        if name not in VIEWS:
            raise ValueError(f"unknown view {name!r}; choose from {', '.join(VIEWS)}")
        self.azimuth, self.elevation = VIEWS[name]
        self.roll = 0.0

    def set_pose(
        self,
        forward: FloatArray,
        up: FloatArray,
        target: FloatArray,
        half_height: float,
        *,
        orthographic: bool,
    ) -> None:
        """Look along `forward` at `target` with `up` up, showing `2 * half_height`.

        Args:
            forward: The viewing direction (need not be unit length).
            up: A direction that should point up on screen; its component
                along `forward` is ignored.
            target: The point at the centre of the view.
            half_height: Half the height of the visible window at the target.
            orthographic: Use an orthographic projection.

        Raises:
            ValueError: If `forward` is zero or `up` is parallel to it.
        """
        f = np.asarray(forward, dtype=np.float64)
        norm = float(np.linalg.norm(f))
        if norm == 0.0:
            raise ValueError("the viewing direction is zero")
        e = -f / norm  # from the target towards the eye
        u = np.asarray(up, dtype=np.float64)
        u = u - (u @ e) * e
        if float(np.linalg.norm(u)) < 1e-12:
            raise ValueError("the up direction is parallel to the viewing direction")
        u = u / np.linalg.norm(u)
        self.azimuth = math.degrees(math.atan2(e[1], e[0])) % 360.0
        self.elevation = math.degrees(math.asin(max(-1.0, min(1.0, float(e[2])))))
        level = self._level_up()
        self.roll = math.degrees(
            math.atan2(float(e @ np.cross(level, u)), float(level @ u))
        )
        self.target = np.asarray(target, dtype=np.float64)
        self.orthographic = orthographic
        self.distance = max(half_height, 1e-12) / math.tan(math.radians(self.fov) / 2)

    def fit(
        self, lo: FloatArray, hi: FloatArray, aspect: float = 1.0, margin: float = 1.06
    ) -> None:
        """Aim at a bounding box and back off until its corners fill the view.

        Keeps the current direction; the box centre becomes the target.
        """
        self.target = (lo + hi) / 2
        self.radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        rot = look_at(self.direction(), np.zeros(3), self.up())[:3, :3]
        local = (corners - self.target) @ rot.T  # x right, y up, z towards the eye
        tan_y = math.tan(math.radians(self.fov) / 2)
        tan_x = tan_y * aspect
        if self.orthographic:
            half = max(
                float(np.abs(local[:, 1]).max()),
                float(np.abs(local[:, 0]).max()) / aspect,
            )
            self.distance = max(half * margin / tan_y, self.radius * 1e-3)
            return
        need = (
            np.maximum(
                np.abs(local[:, 0]) * margin / tan_x,
                np.abs(local[:, 1]) * margin / tan_y,
            )
            + local[:, 2]
        )
        self.distance = max(float(need.max()), self.radius * 1e-3)

    def enclose(self, lo: FloatArray, hi: FloatArray) -> None:
        """Set `radius` so the clip planes keep a box wherever the target is."""
        centre = (lo + hi) / 2
        self.radius = max(
            float(np.linalg.norm(hi - lo)) / 2
            + float(np.linalg.norm(self.target - centre)),
            1e-9,
        )

    def orbit(
        self,
        d_azimuth: float,
        d_elevation: float,
        pivot: FloatArray | None = None,
    ) -> None:
        """Rotate the eye (degrees), about `pivot` or else about the target.

        There is no limit: the elevation runs on over the poles (see
        `upside_down`). About a pivot, the camera turns as a rigid body, so
        the pivot stays where it is on screen and the target moves.
        """
        before = self.view()[:3, :3]
        self.azimuth = (self.azimuth + d_azimuth) % 360.0
        self.elevation = (self.elevation + d_elevation + 180.0) % 360.0 - 180.0
        if pivot is None:
            return
        turn = self.view()[:3, :3].T @ before  # old camera axes -> new ones
        p = np.asarray(pivot, dtype=np.float64)
        self.target = p + turn @ (self.target - p)

    def pan(self, dx: float, dy: float) -> None:
        """Move the target in the view plane by fractions of the view height."""
        view = self.view()
        right, up = view[0, :3], view[1, :3]
        height = 2 * self.distance * math.tan(math.radians(self.fov) / 2)
        self.target = self.target - (dx * right + dy * up) * height

    def zoom(self, factor: float) -> None:
        """Scale the eye distance (factor < 1 moves closer)."""
        self.distance = max(self.distance * factor, self.radius * 1e-3)
