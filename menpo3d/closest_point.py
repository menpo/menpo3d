r"""Deprecated: the closest point on a mesh is menpo's since menpo 0.13, in ``menpo.shape.mesh.closest_point``."""

from __future__ import annotations

import warnings

from menpo.base import MenpoDeprecationWarning
from menpo.shape.mesh.closest_point import (
    ClosestPointLocator,
    closest_points_on_triangles,
)

__all__ = ["ClosestPointLocator", "closest_points_on_triangles"]

warnings.warn(
    "menpo3d.closest_point is deprecated: ClosestPointLocator and closest_points_on_triangles are in "
    "menpo.shape.mesh.closest_point",
    MenpoDeprecationWarning,
    stacklevel=2,
)
