r"""Deprecated: the closest point and barycentric coordinates of meshes are menpo's since menpo 0.13.

The methods that this module added to menpo's meshes are methods of :map:`TriMesh`, :map:`ColouredTriMesh` and
:map:`TexturedTriMesh`, and the functions are in ``menpo.shape.mesh.barycentric``. The functions here call them.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from menpo.base import MenpoDeprecationWarning
from menpo.shape.mesh.barycentric import (
    barycentric_coordinates,
    barycentric_coordinates_for_indices,
    barycentric_points_from_contained_points,
)

if TYPE_CHECKING:
    from menpo.shape import ColouredTriMesh, PointCloud, TexturedTriMesh, TriMesh
    from numpy.typing import NDArray

__all__ = [
    "barycentric_coordinate_interpolation",
    "barycentric_coordinates",
    "barycentric_coordinates_for_indices",
    "barycentric_coordinates_of_pointcloud",
    "barycentric_points_from_contained_points",
    "project_barycentric_coordinates",
    "sample_texture_with_barycentric_coordinates_colour",
    "sample_texture_with_barycentric_coordinates_texture",
    "snap_pointcloud_to_surface",
]

warnings.warn(
    "menpo3d.barycentric is deprecated: the closest point and barycentric methods are methods of menpo's "
    "meshes (mesh.snap_pointcloud_to_surface(...) and so on), and the functions are in "
    "menpo.shape.mesh.barycentric",
    MenpoDeprecationWarning,
    stacklevel=2,
)


def snap_pointcloud_to_surface(
    self: TriMesh, pointcloud: PointCloud
) -> tuple[PointCloud, NDArray[Any]]:
    r"""Deprecated: use ``mesh.snap_pointcloud_to_surface(pointcloud)``."""
    return self.snap_pointcloud_to_surface(pointcloud)


def barycentric_coordinates_of_pointcloud(
    self: TriMesh, pointcloud: PointCloud
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""Deprecated: use ``mesh.barycentric_coordinates_of_pointcloud(pointcloud)``."""
    return self.barycentric_coordinates_of_pointcloud(pointcloud)


def barycentric_coordinate_interpolation(
    self: TriMesh,
    per_vertex_interpolant: NDArray[Any],
    bcoords: NDArray[Any],
    tri_indices: NDArray[Any],
) -> NDArray[Any]:
    r"""Deprecated: use ``mesh.barycentric_coordinate_interpolation(per_vertex_interpolant, bcoords, tri_indices)``."""
    return self.barycentric_coordinate_interpolation(
        per_vertex_interpolant, bcoords, tri_indices
    )


def project_barycentric_coordinates(
    self: TriMesh, bcoords: NDArray[Any], tri_indices: NDArray[Any]
) -> PointCloud:
    r"""Deprecated: use ``mesh.project_barycentric_coordinates(bcoords, tri_indices)``."""
    return self.project_barycentric_coordinates(bcoords, tri_indices)


def sample_texture_with_barycentric_coordinates_colour(
    self: ColouredTriMesh, bcoords: NDArray[Any], tri_indices: NDArray[Any]
) -> NDArray[Any]:
    r"""Deprecated: use ``mesh.sample_texture_with_barycentric_coordinates(bcoords, tri_indices)``."""
    return self.sample_texture_with_barycentric_coordinates(bcoords, tri_indices)


def sample_texture_with_barycentric_coordinates_texture(
    self: TexturedTriMesh,
    bcoords: NDArray[Any],
    tri_indices: NDArray[Any],
    order: int = 1,
) -> NDArray[Any]:
    r"""Deprecated: use ``mesh.sample_texture_with_barycentric_coordinates(bcoords, tri_indices, order)``."""
    return self.sample_texture_with_barycentric_coordinates(
        bcoords, tri_indices, order=order
    )
