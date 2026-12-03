from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.shape.mesh.base import TriMesh
    from menpo.shape.mesh.coloured import ColouredTriMesh
    from numpy.typing import NDArray

import numpy as np
from menpo.transform.piecewiseaffine.base import barycentric_vectors
from menpo.image import MaskedImage
from menpo3d.barycentric import barycentric_coordinate_interpolation


def pixels_to_check(
    start: NDArray[Any], end: NDArray[Any], n_pixels: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""
    Every pixel site (x, y) in the bounding box of every triangle, and the
    index of the triangle each belongs to.

    Parameters
    ----------
    start, end : ``(n_tris, 2)`` `ndarray` of `int`
        The (x, y) corners of the bounding boxes: ``start`` is included,
        ``end`` is not.
    n_pixels : `int`
        The total number of sites, ``prod(end - start, axis=1).sum()``.

    Returns
    -------
    pixel_locations : ``(n_pixels, 2)`` `ndarray` of `int`
    tri_indices : ``(n_pixels,)`` `ndarray` of `int`
    """
    size = end - start
    counts = size[:, 0] * size[:, 1]
    tri_indices = np.repeat(np.arange(len(start)), counts)
    # the position of every site inside its own box: 0 .. count - 1
    first = np.cumsum(counts) - counts
    local = np.arange(n_pixels) - np.repeat(first, counts)
    height = np.repeat(size[:, 1], counts)
    # x varies slowest and y fastest within a box
    x = np.repeat(start[:, 0], counts) + local // height
    y = np.repeat(start[:, 1], counts) + local % height
    return np.stack([x, y], axis=1), tri_indices


def pixel_locations_and_tri_indices(
    mesh: ColouredTriMesh | TriMesh,
) -> tuple[NDArray[Any], NDArray[Any]]:
    vertex_trilist = mesh.points[mesh.trilist]
    start = np.floor(vertex_trilist.min(axis=1)[:, :2])
    end = np.ceil(vertex_trilist.max(axis=1)[:, :2])
    start = start.astype(int)
    end = end.astype(int)
    n_sites = np.prod((end - start), axis=1).sum()
    return pixels_to_check(start, end, n_sites)


def alpha_beta(
    i: NDArray[Any], ij: NDArray[Any], ik: NDArray[Any], points: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any]]:
    ip = points - i
    dot_jj = np.einsum("dt, dt -> t", ij, ij)
    dot_kk = np.einsum("dt, dt -> t", ik, ik)
    dot_jk = np.einsum("dt, dt -> t", ij, ik)
    dot_pj = np.einsum("dt, dt -> t", ip, ij)
    dot_pk = np.einsum("dt, dt -> t", ip, ik)

    d = 1.0 / (dot_jj * dot_kk - dot_jk * dot_jk)
    alpha = (dot_kk * dot_pj - dot_jk * dot_pk) * d
    beta = (dot_jj * dot_pk - dot_jk * dot_pj) * d
    return alpha, beta


def xy_bcoords(
    mesh: ColouredTriMesh | TriMesh,
    tri_indices: NDArray[Any],
    pixel_locations: NDArray[Any],
) -> NDArray[Any]:
    i, ij, ik = barycentric_vectors(mesh.points[:, :2], mesh.trilist)
    i = i[:, tri_indices]
    ij = ij[:, tri_indices]
    ik = ik[:, tri_indices]
    a, b = alpha_beta(i, ij, ik, pixel_locations.T)
    c = 1 - a - b
    bcoords = np.array([c, a, b]).T
    return bcoords


def tri_containment(bcoords: NDArray[Any]) -> NDArray[Any]:
    alpha, beta, _ = bcoords.T
    return np.logical_and(np.logical_and(alpha >= 0, beta >= 0), alpha + beta <= 1)


def z_values_for_bcoords(
    mesh: ColouredTriMesh | TriMesh, bcoords: NDArray[Any], tri_indices: NDArray[Any]
) -> NDArray[Any]:
    return barycentric_coordinate_interpolation(
        mesh, mesh.points[:, -1][..., None], bcoords, tri_indices
    )[:, 0]


def pixel_sample_uniform(xy: NDArray[Any], n_samples: int) -> NDArray[Any]:
    chosen_mask = np.random.permutation(np.arange(xy.shape[0]))[:n_samples]
    return xy[chosen_mask]


def unique_locations(xy: NDArray[Any], width: int, height: int) -> NDArray[Any]:
    mask = np.zeros([width, height], dtype=bool)
    mask[xy[:, 0], xy[:, 1]] = True
    return np.vstack(np.nonzero(mask)).T


def location_to_index(xy: NDArray[Any], width: int) -> NDArray[Any]:
    return xy[:, 0] * width + xy[:, 1]


def rasterize_barycentric_coordinates(
    mesh: ColouredTriMesh | TriMesh, image_shape: Sequence[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    height, width = int(image_shape[0]), int(image_shape[1])
    # 1. Find all pixel-sites that may need to be rendered to
    #    + the triangle that may partake in rendering
    yx, tri_indices = pixel_locations_and_tri_indices(mesh)

    # 2. Limit to only pixel sites in the image
    out_of_bounds = np.logical_or(
        np.any(yx < 0, axis=1), np.any((np.array([height, width]) - yx) <= 0, axis=1)
    )
    in_image = ~out_of_bounds
    yx = yx[in_image]
    tri_indices = tri_indices[in_image]

    # # Optionally limit to subset of pixels
    # if n_random_samples is not None:
    #     # 2. Find the unique pixel sites
    #     xy_u = unique_locations(yx, width, height)
    #
    #     xy_u = pixel_sample_uniform(xy_u, n_random_samples)
    #     to_keep = np.in1d(location_to_index(yx, width),
    #                       location_to_index(xy_u, width))
    #     yx = yx[to_keep]
    #     tri_indices = tri_indices[to_keep]

    bcoords = xy_bcoords(mesh, tri_indices, yx)

    # check the mask based on triangle containment
    in_tri_mask = tri_containment(bcoords)

    # use this mask on the pixels
    yx = yx[in_tri_mask]
    bcoords = bcoords[in_tri_mask]
    tri_indices = tri_indices[in_tri_mask]

    # Find the z values for all pixels and calculate the mask
    z_values = z_values_for_bcoords(mesh, bcoords, tri_indices)

    # argsort z from smallest to biggest - use this to sort all data
    sort = np.argsort(z_values)
    yx = yx[sort]
    bcoords = bcoords[sort]
    tri_indices = tri_indices[sort]

    # make a unique id per-pixel location
    pixel_index = yx[:, 0] * width + yx[:, 1]
    # find the first instance of each pixel site by depth
    _, z_buffer_mask = np.unique(pixel_index, return_index=True)

    # mask the locations one last time
    yx = yx[z_buffer_mask]
    bcoords = bcoords[z_buffer_mask]
    tri_indices = tri_indices[z_buffer_mask]
    return yx, bcoords, tri_indices


def rasterize_barycentric_coordinate_images(
    mesh: ColouredTriMesh | TriMesh, image_shape: Sequence[int]
) -> tuple[MaskedImage, MaskedImage]:
    h, w = image_shape
    yx, bcoords, tri_indices = rasterize_barycentric_coordinates(mesh, image_shape)

    tri_indices_img = np.zeros((1, h, w), dtype=int)
    bcoords_img = np.zeros((3, h, w))
    mask_pixels = np.zeros((h, w), dtype=bool)
    mask_pixels[yx[:, 0], yx[:, 1]] = True
    tri_indices_img[:, yx[:, 0], yx[:, 1]] = tri_indices
    bcoords_img[:, yx[:, 0], yx[:, 1]] = bcoords.T

    # each image gets its own copy of the mask (copy=False keeps what it is given)
    return (
        MaskedImage(bcoords_img, mask=mask_pixels.copy(), copy=False),
        MaskedImage(tri_indices_img, mask=mask_pixels.copy(), copy=False),
    )
