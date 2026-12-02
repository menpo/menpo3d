"""An orbit camera. The whole state is a handful of numbers, so a pose can be saved, sent to a browser and replayed
offline: that is what keeps the live view, the notebook widget and ``save_figure`` pixel-identical."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

#: a 3-vector: a point or a direction
Vec3: TypeAlias = Sequence[float] | NDArray[Any]
#: the camera's pose as ``get_pose`` returns it
Pose: TypeAlias = dict[str, Any]


def perspective(
    fov: float, aspect: float, near: float, far: float
) -> NDArray[np.float64]:
    f = 1 / np.tan(np.radians(fov) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1], m[2, 2], m[2, 3], m[3, 2] = (
        f / aspect,
        f,
        (far + near) / (near - far),
        2 * far * near / (near - far),
        -1,
    )
    return m


def look_at(
    eye: NDArray[np.float64],
    target: NDArray[np.float64],
    up: Vec3 = (0, 1, 0),
) -> NDArray[np.float64]:
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = x, y, z
    m[:3, 3] = -m[:3, :3] @ eye
    return m


class OrbitCamera:
    """Looks at ``target`` from ``distance``; y is up, azimuth 0 looks down -z from +z (a face looks back at you)."""

    POSE_KEYS = ("azimuth", "elevation", "distance", "target", "fov")

    def __init__(
        self,
        azimuth: float = 0.0,
        elevation: float = 0.0,
        distance: float = 2.6,
        target: Vec3 = (0, 0, 0),
        fov: float = 35.0,
    ) -> None:
        self.azimuth, self.elevation, self.distance, self.fov = (
            azimuth,
            elevation,
            distance,
            fov,
        )
        self.target = np.asarray(target, float)
        self.radius = 1.0  # size of what is being looked at: sets the clipping planes

    def copy(self) -> OrbitCamera:
        c = OrbitCamera(
            self.azimuth, self.elevation, self.distance, self.target.copy(), self.fov
        )
        c.radius = self.radius
        return c

    def get_pose(self) -> Pose:
        return dict(
            azimuth=float(self.azimuth),
            elevation=float(self.elevation),
            distance=float(self.distance),
            target=[float(x) for x in self.target],
            fov=float(self.fov),
            radius=float(self.radius),
        )

    def set_pose(
        self,
        azimuth: float,
        elevation: float,
        distance: float,
        target: Vec3,
        fov: float = 35.0,
        radius: float | None = None,
    ) -> None:
        self.azimuth, self.elevation, self.distance = azimuth, elevation, distance
        self.target, self.fov = np.asarray(target, float), fov
        if (
            radius is not None
        ):  # the size of what the pose frames: it sets the clipping planes
            self.radius = radius

    def fit(self, lo: Vec3, hi: Vec3) -> None:
        """Frame the box ``lo..hi`` (what Mayavi's reset view does): same direction, new target and distance."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.target = (lo + hi) / 2
        self.radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
        self.distance = self.radius / np.sin(np.radians(self.fov) / 2)

    def orbit(self, dx: float, dy: float) -> None:
        self.azimuth -= dx * 0.01
        self.elevation = float(np.clip(self.elevation + dy * 0.01, -1.5, 1.5))

    def zoom(self, dy: float) -> None:
        self.distance = float(
            np.clip(
                self.distance * (1 + 0.001 * dy), self.radius * 0.05, self.radius * 60
            )
        )

    def pan(self, dx: float, dy: float, height: float) -> None:
        """Move the target in the view plane by a screen offset in pixels."""
        scale = 2 * self.distance * np.tan(np.radians(self.fov) / 2) / max(height, 1)
        view = self.view_matrix()
        right, up = view[0, :3], view[1, :3]
        self.target = self.target - right * dx * scale + up * dy * scale

    def eye(self) -> NDArray[np.float64]:
        e, a = self.elevation, self.azimuth
        return self.target + self.distance * np.array(
            [np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]
        )

    def view_matrix(self) -> NDArray[np.float64]:
        return look_at(self.eye(), self.target)

    def projection_matrix(self, aspect: float) -> NDArray[np.float64]:
        near = max(
            self.distance - 2 * self.radius, self.radius * 1e-3, self.distance * 1e-3
        )
        return perspective(self.fov, aspect, near, self.distance + 2 * self.radius)
