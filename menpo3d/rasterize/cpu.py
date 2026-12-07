from __future__ import annotations

from typing import Any, Final, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.shape.mesh.base import TriMesh
    from menpo.shape.mesh.coloured import ColouredTriMesh
    from numpy.typing import NDArray

import numpy as np
from menpo.transform.piecewiseaffine.base import barycentric_vectors
from menpo.image import MaskedImage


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
    image_shape: Sequence[int] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    r"""
    Every pixel site in the bounding box of every triangle, and the index of
    the triangle each belongs to.

    Parameters
    ----------
    mesh : `menpo.shape.TriMesh`
        The mesh, its first two coordinates in pixels (row, column).
    image_shape : ``(height, width)`` or ``None``, optional
        If given, the boxes are clipped to the image first, so that a mesh
        much larger than the image (or far outside it) gives no more sites
        than the image has per triangle; triangles with a vertex that is not
        finite give none.

    Returns
    -------
    pixel_locations : ``(n_pixels, 2)`` `ndarray` of `int`
    tri_indices : ``(n_pixels,)`` `ndarray` of `int`
    """
    start, end = _bounding_boxes(mesh, image_shape)
    n_sites = int(np.prod((end - start), axis=1).sum())
    return pixels_to_check(start, end, n_sites)


def _bounding_boxes(
    mesh: ColouredTriMesh | TriMesh, image_shape: Sequence[int] | None = None
) -> tuple[NDArray[Any], NDArray[Any]]:
    # the pixel boxes of the triangles, start included and end not, clipped to the image (in floating point, so
    # coordinates far outside it cannot overflow the integers) if its shape is given. A pixel centre on the box's
    # far edge (a vertex at a whole-number coordinate) is in it: the end is the floor plus one, not the ceiling
    vertex_trilist = mesh.points[mesh.trilist][..., :2]
    start = np.ceil(vertex_trilist.min(axis=1))
    end = np.floor(vertex_trilist.max(axis=1)) + 1
    if image_shape is not None:
        shape = np.array([int(image_shape[0]), int(image_shape[1])])
        start = np.clip(start, 0, shape)
        end = np.clip(end, 0, shape)
        end = np.maximum(end, start)
        not_finite = ~np.isfinite(vertex_trilist).all(axis=(1, 2))
        start[not_finite] = 0
        end[not_finite] = 0
    return start.astype(int), end.astype(int)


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


#: how far outside a triangle (in barycentric coordinates) a pixel centre may be and still count as in it: a centre
#: exactly on an edge shared by two triangles can fall just outside both to rounding, leaving a hole
CONTAINMENT_TOLERANCE: Final[float] = 1e-9


def tri_containment(bcoords: NDArray[Any]) -> NDArray[Any]:
    alpha, beta, _ = bcoords.T
    t = CONTAINMENT_TOLERANCE
    return np.logical_and(
        np.logical_and(alpha >= -t, beta >= -t), alpha + beta <= 1 + t
    )


def z_values_for_bcoords(
    mesh: ColouredTriMesh | TriMesh, bcoords: NDArray[Any], tri_indices: NDArray[Any]
) -> NDArray[Any]:
    return mesh.barycentric_coordinate_interpolation(
        mesh.points[:, -1][..., None], bcoords, tri_indices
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


#: the most pixel sites :func:`rasterize_barycentric_coordinates` examines at once
MAX_SITES_PER_CHUNK: Final[int] = 1 << 22


def rasterize_barycentric_coordinates(
    mesh: ColouredTriMesh | TriMesh,
    image_shape: Sequence[Any],
    max_sites_per_chunk: int = MAX_SITES_PER_CHUNK,
    perspective_correct: bool = False,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    The nearest triangle and its barycentric coordinates at every pixel a mesh covers.

    The mesh's first two coordinates are the pixel (row, column) and the third
    the depth: at each pixel the triangle with the smallest depth is kept.
    Each triangle's pixel box is clipped to the image, and the triangles are
    examined in chunks of at most ``max_sites_per_chunk`` pixel sites (or one
    triangle, if it alone has more) against a depth buffer the size of the
    image, so the memory used is bounded whatever the mesh's size and
    position. Triangles with a vertex that is not finite are left out.

    Parameters
    ----------
    mesh : `menpo.shape.TriMesh`
        The mesh in image coordinates.
    image_shape : ``(height, width)``
        The image's shape.
    max_sites_per_chunk : `int`, optional
        The most pixel sites examined at once.
    perspective_correct : `bool`, optional
        Whether the depth is a perspective camera's (the distance along its
        axis, all positive, as :map:`PerspectiveCamera` gives it): then the
        reciprocal of the depth, not the depth, is linear across a triangle in
        the image, so the depth test interpolates it, and the barycentric
        coordinates returned are those of the point on the 3D triangle seen at
        the pixel (each weighted by the reciprocal of its vertex's depth). By
        default the image coordinates are an affine (orthographic) view, and
        the barycentric coordinates are those of the pixel in the projected
        triangle.

    Returns
    -------
    yx : ``(n_pixels, 2)`` `ndarray` of `int`
        The pixels covered, in row-major order.
    bcoords : ``(n_pixels, 3)`` `ndarray`
        The barycentric coordinates of each pixel in its triangle.
    tri_indices : ``(n_pixels,)`` `ndarray` of `int`
        The triangle at each pixel.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    start, end = _bounding_boxes(mesh, (height, width))
    counts = np.prod(end - start, axis=1)
    depth = np.full(height * width, np.inf)
    nearest = np.full(height * width, -1)
    nearest_bcoords = np.zeros((height * width, 3))
    # chunks of consecutive triangles of at most max_sites_per_chunk sites (a larger triangle on its own)
    with_sites = np.flatnonzero(counts)
    cumulative = np.cumsum(counts[with_sites])
    i = 0
    while i < len(with_sites):
        base = cumulative[i - 1] if i > 0 else 0
        j = max(
            int(np.searchsorted(cumulative, base + max_sites_per_chunk, side="right")),
            i + 1,
        )
        tris = with_sites[i:j]
        yx, local = pixels_to_check(start[tris], end[tris], int(counts[tris].sum()))
        tri_indices = tris[local]
        bcoords = xy_bcoords(mesh, tri_indices, yx)
        inside = tri_containment(bcoords)
        yx, bcoords, tri_indices = yx[inside], bcoords[inside], tri_indices[inside]
        if perspective_correct:
            inverse_depth = 1 / mesh.points[mesh.trilist[tri_indices], -1]
            weighted = bcoords * inverse_depth
            # the depth is the reciprocal of the interpolated reciprocal; the point on the 3D triangle has the
            # depth-weighted coordinates
            interpolated = weighted.sum(axis=1)
            z = 1 / interpolated
            bcoords = weighted / interpolated[:, None]
        else:
            z = z_values_for_bcoords(mesh, bcoords, tri_indices)
        pixel = yx[:, 0] * width + yx[:, 1]
        # the nearest of this chunk at each pixel, then against the buffer
        order = np.lexsort((z, pixel))
        first = (
            order[np.r_[True, pixel[order][1:] != pixel[order][:-1]]]
            if len(order)
            else order
        )
        nearer = z[first] < depth[pixel[first]]
        first = first[nearer]
        depth[pixel[first]] = z[first]
        nearest[pixel[first]] = tri_indices[first]
        nearest_bcoords[pixel[first]] = bcoords[first]
        i = j
    covered = np.flatnonzero(nearest >= 0)
    yx = np.stack([covered // width, covered % width], axis=1)
    return yx, nearest_bcoords[covered], nearest[covered]


def rasterize_barycentric_coordinate_images(
    mesh: ColouredTriMesh | TriMesh,
    image_shape: Sequence[int],
    perspective_correct: bool = False,
) -> tuple[MaskedImage, MaskedImage]:
    r"""
    :func:`rasterize_barycentric_coordinates` as images: the barycentric
    coordinates and the triangle index at each pixel, masked where the mesh is
    seen.
    """
    h, w = image_shape
    yx, bcoords, tri_indices = rasterize_barycentric_coordinates(
        mesh, image_shape, perspective_correct=perspective_correct
    )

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
