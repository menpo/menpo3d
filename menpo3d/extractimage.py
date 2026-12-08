from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from menpo.image import Image, MaskedImage
    from menpo.shape import ColouredTriMesh, TexturedTriMesh
    from menpo.transform import Transform
    from numpy.typing import NDArray

import numpy as np
from menpo3d.rasterize import model_to_clip_transform
from menpo.shape import PointCloud, TriMesh


def render_hi_res_shape_image(
    mesh: ColouredTriMesh | TexturedTriMesh | TriMesh,
    render_width: int = 3000,
    cull_backfaces: bool = True,
) -> tuple[Transform, MaskedImage]:
    r"""A shape image of a mesh, looking along its z axis, and the transform into it.

    The mesh's (x, y) range fills the image (``render_width`` pixels wide, its
    height in proportion); OpenGL draws the larger z nearer.
    """
    from .rasterize import GLRasterizer

    h, w = mesh.range()[:2]
    height = max(int(round(render_width * w / h)), 1)

    r = GLRasterizer(
        projection_matrix=model_to_clip_transform(mesh).h_matrix,
        width=render_width,
        height=height,
        cull_backfaces=cull_backfaces,
    )
    # the rasterizer picks its shader from the colours or the texture: any will do for a shape image
    from menpo.shape import ColouredTriMesh, TexturedTriMesh

    drawn = (
        mesh
        if isinstance(mesh, (ColouredTriMesh, TexturedTriMesh))
        else ColouredTriMesh(
            mesh.points, mesh.trilist, colours=np.ones((mesh.n_points, 3))
        )
    )
    return r.model_to_image_transform, r.rasterize_mesh_with_shape_image(drawn)[1]


def per_vertex_occlusion(
    mesh: ColouredTriMesh | TexturedTriMesh | TriMesh,
    err_proportion: float = 1e-2,
    err_norm: str = "z",
    render_width: int = 3000,
) -> NDArray[Any]:
    r"""Which vertices are visible looking along +z (from -z), from a rendering.

    As :func:`per_vertex_occlusion_accurate`, the smaller z nearer, whatever
    the triangles' winding: a vertex is visible if the surface rendered at its
    projection is within ``err_proportion`` of the mesh's z range (``err_norm``
    ``"z"``) or diagonal (otherwise) of it.

    Parameters
    ----------
    mesh : `menpo.shape.TriMesh`
        The mesh.
    err_proportion : `float`, optional
        The tolerance, as a proportion of the mesh's size.
    err_norm : ``{"z", "diagonal"}``, optional
        Whether that size is the mesh's z range or its diagonal.
    render_width : `int`, optional
        The width of the rendering, in pixels.

    Returns
    -------
    visible : ``(n_points,)`` `ndarray` of `bool`
    """
    # OpenGL draws the larger z nearer: render the mesh with its z negated to look from -z, with no culling, so
    # the triangles' winding does not matter
    flipped = TriMesh(mesh.points * np.array([1, 1, -1]), trilist=mesh.trilist)
    model_to_image_transform, shape_image = render_hi_res_shape_image(
        flipped, render_width=render_width, cull_backfaces=False
    )
    err_scale = (
        float(np.ptp(mesh.points[:, 2]))
        if err_norm == "z"
        else float(np.sqrt((mesh.range() ** 2).sum()))
    )
    threshold = err_scale * err_proportion

    # at each vertex's projection, the surface at the nearest of the four surrounding pixels the mesh covers
    # (interpolating, as before, mixed the background in at the mesh's edges and hid its boundary): a distance
    # against a distance (the squared distance against it made the result depend on the mesh's scale)
    yx = model_to_image_transform.apply(PointCloud(flipped.points)).points
    covered = shape_image.mask.pixels[0]
    surface = shape_image.pixels
    h, w = covered.shape
    err = np.full(len(yx), np.inf)
    seen = np.zeros(len(yx), dtype=bool)
    for rows in (np.floor(yx[:, 0]), np.ceil(yx[:, 0])):
        for cols in (np.floor(yx[:, 1]), np.ceil(yx[:, 1])):
            r = np.clip(rows.astype(int), 0, h - 1)
            c = np.clip(cols.astype(int), 0, w - 1)
            ok = covered[r, c]
            seen |= ok
            d = np.linalg.norm(surface[:, r, c].T - flipped.points, axis=1)
            err = np.where(ok, np.minimum(err, d), err)
    # nothing drawn around a vertex: nothing is in front of it
    return (err < threshold) | ~seen


def per_vertex_occlusion_accurate(
    mesh: TriMesh, chunk_size: int = 20000
) -> NDArray[Any]:
    r"""Exact per-vertex visibility looking down the z axis (from -z towards +z).

    A vertex is visible if the first surface hit by a ray cast along +z from below
    the mesh is that vertex (to within a tolerance of a thousandth of the mean edge
    length). Uses NumPy and SciPy only.
    """
    from scipy.spatial import cKDTree

    tol = mesh.mean_edge_length() / 1000
    points, trilist = mesh.points, mesh.trilist
    a, b, c = (points[trilist[:, i], :] for i in range(3))
    # work in the xy plane: where a vertex's (x, y) falls inside a triangle, what is its z?
    xy_a, v0, v1 = a[:, :2], (b - a)[:, :2], (c - a)[:, :2]
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    nondegenerate = np.abs(det) > 0
    centroids = (a + b + c)[:, :2] / 3
    radius = np.maximum.reduce(
        [np.linalg.norm(p - centroids, axis=1) for p in (xy_a, b[:, :2], c[:, :2])]
    )
    tree = cKDTree(centroids)
    eps = 1e-9

    first_z = np.full(mesh.n_points, np.inf)
    for start in range(0, mesh.n_points, chunk_size):
        q = points[start : start + chunk_size]
        ball = tree.query_ball_point(q[:, :2], radius.max() * 1.0000001)
        lens = np.fromiter((len(x) for x in ball), int, len(q))
        qi = np.repeat(np.arange(len(q)), lens)
        t = np.concatenate([np.asarray(x, dtype=int) for x in ball])
        keep = nondegenerate[t] & (
            np.linalg.norm(centroids[t] - q[qi, :2], axis=1) <= radius[t] + 1e-12
        )
        qi, t = qi[keep], t[keep]
        d = q[qi, :2] - xy_a[t]
        u = (d[:, 0] * v1[t, 1] - d[:, 1] * v1[t, 0]) / det[t]
        v = (v0[t, 0] * d[:, 1] - v0[t, 1] * d[:, 0]) / det[t]
        inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
        qi, t, u, v = qi[inside], t[inside], u[inside], v[inside]
        z = a[t, 2] + u * (b[t, 2] - a[t, 2]) + v * (c[t, 2] - a[t, 2])
        chunk_first = np.full(len(q), np.inf)
        np.minimum.at(chunk_first, qi, z)
        first_z[start : start + chunk_size] = chunk_first

    return points[:, 2] - first_z < tol


def extract_per_vertex_colour(mesh: PointCloud, image: Image) -> NDArray[Any]:
    return image.sample(PointCloud(mesh.points[:, :2])).T


def extract_per_vertex_colour_with_occlusion(
    mesh: ColouredTriMesh | TexturedTriMesh, image: Image, render_width: int = 3000
) -> tuple[NDArray[Any], NDArray[Any]]:
    colours = extract_per_vertex_colour(mesh, image)
    mask = per_vertex_occlusion(mesh, render_width=render_width)
    return colours, mask


def extract_per_vertex_features(
    mesh: PointCloud,
    image: Image,
    feature_f: Callable[[Image], Image],
    diagonal_range: float | None = None,
) -> NDArray[Any]:
    image = image.copy()
    image.landmarks["mesh_2d"] = mesh.with_dims([0, 1])
    if diagonal_range is not None:
        image = image.rescale_landmarks_to_diagonal_range(
            diagonal_range, group="mesh_2d"
        )
    feature_image = feature_f(image)
    return extract_per_vertex_colour(feature_image.landmarks["mesh_2d"], feature_image)
