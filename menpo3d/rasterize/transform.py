from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from menpo.transform import Homogeneous, NonUniformScale, Scale, Translation

if TYPE_CHECKING:
    from menpo.shape.pointcloud import PointCloud


def gl_lookat_transform(
    invert_y_axis: bool = True, invert_z_axis: bool = True
) -> Homogeneous:
    """
    Equivalent to rotating y by 180, then rotating z by 180 if both invert_y_axis
    and invert_z_axis and True, then it simulates calling gluLookAt to
    look at the origin

        gluLookAt(0,0,0,0,0,1,0,-1,0)

    Parameters
    ----------
    invert_y_axis : bool
        If True, invert the Y-axis
    invert_z_axis : bool
        If True, invert the Z-axis

    Returns
    -------
    :map`Homogeneous`
        The matrix for applying the transformation
    """
    axes_flip_matrix = np.eye(4)
    axes_flip_matrix[1, 1] = -1 if invert_y_axis else 1
    axes_flip_matrix[2, 2] = -1 if invert_z_axis else 1
    return Homogeneous(axes_flip_matrix)


def flip_xy_yx() -> Homogeneous:
    r"""
    Return a :map`Homogeneous` that flips the x and y axes.

    Returns
    -------
    :map`Homogeneous`
        The matrix for applying the transformation
    """
    return Homogeneous(
        np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    )


def dims_3to2() -> Homogeneous:
    r"""
    Return a :map`Homogeneous` that strips off the 3D axis of a 3D shape
    leaving just the first two axes.

    Returns
     ------
    :map`Homogeneous`
        The matrix for applying the transformation
    """
    return Homogeneous(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))


def dims_2to3(x: float = 0) -> Homogeneous:
    r"""
    Return a :map`Homogeneous` that adds on a 3rd axis to a 2D shape.

    Parameters
    ----------
    x : `float`, optional
        The value that will be assigned to the new third dimension

    Returns
     ------
    :map`Homogeneous`
        The matrix for applying the transformation
    """
    return Homogeneous(np.array([[1, 0, 0], [0, 1, 0], [0, 0, x], [0, 0, 1]]))


def model_to_clip_transform(
    points: PointCloud, xy_scale: float = 0.9, z_scale: float = 0.3
) -> Homogeneous:
    r"""
    Produces an Affine Transform which centres and scales 3D points to fit
    into the OpenGL clipping space ([-1, 1], [-1, 1], [1, 1-]). This can be
    used to construct an appropriate projection matrix for use in an
    orthographic Rasterizer. Note that the z-axis is flipped as is default in
    OpenGL - as a result this transform converts the right handed coordinate
    input into a left hand one.

    Parameters
    ----------
    points: :map:`PointCloud`
        The points that should be adjusted.
    xy_scale: `float` 0-1, optional
        Amount by which the boundary is relaxed so the points are not
        right against the edge. A value of 1 means the extremities of the
        point cloud will be mapped onto [-1, 1] [-1, 1] exactly (no boarder)
        A value of 0.5 means the points will be mapped into the range
        [-0.5, 0.5].

        Default: 0.9 (map to [-0.9, 0.9])

    z_scale: float 0-1, optional
        Scale factor by which the z-dimension is squeezed. A value of 1
        means the z-range of the points will be mapped to exactly fit in
        [1, -1]. A scale of 0.1 means the z-range is compressed to fit in the
        range [0.1, -0.1].

    Returns
    -------
    :map:`Affine`
        The affine transform that creates this mapping
    """
    # 1. Centre the points on the origin
    center = Translation(points.centre_of_bounds()).pseudoinverse()
    # 2. Scale the points to exactly fit the boundaries
    scale = Scale(points.range() / 2.0)
    # 3. Apply the relaxations requested - note the flip in the z axis!!
    # This is because OpenGL by default evaluates depth as bigger number ==
    # further away. Thus not only do we need to get to clip space [-1, 1] in
    # all dims) but we must invert the z axis so depth buffering is correctly
    # applied.
    b_scale = NonUniformScale([xy_scale, xy_scale, -z_scale])
    return center.compose_before(scale.pseudoinverse()).compose_before(b_scale)


def clip_to_image_transform(width: int, height: int) -> Homogeneous:
    r"""
    Affine transform that converts 3D clip space coordinates into 2D image
    space coordinates. Note that the z axis of the clip space coordinates is
    ignored.

    The image coordinates are menpo's, (row, column) with pixel ``i`` centred
    at ``i``: OpenGL's pixel ``i`` covers ``[i, i + 1]`` of the window and is
    sampled at its centre, so a point at clip ``x`` is at column
    ``(x + 1) / 2 * width - 0.5``.

    Parameters
    ----------
    width: int
        The width of the image
    height: int
        The height of the image

    Returns
    -------
    :map`Homogeneous`
        A homogeneous transform that moves clip space coordinates into image
        space.
    """
    # 1. Remove the z axis from the clip space
    rem_z = dims_3to2()
    # 2. invert the y direction (up becomes down)
    invert_y = Scale(np.array([1, -1]))
    # 3. [-1, 1] [-1, 1] -> [0, 2] [0, 2]
    t = Translation([1, 1])
    # 4. [0, 2] [0, 2] -> [0, w] [0, h]: OpenGL's window coordinates, pixel i covering [i, i + 1]
    im_scale = Scale(np.array([width / 2, height / 2]))
    # 5. to menpo's pixel coordinates, pixel i centred at i
    centres = Translation([-0.5, -0.5])
    # 6. [0, w] [0, h] -> [0, h] [0, w]
    xy_yx = Homogeneous(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64))
    # reduce the full transform chain to a single affine matrix
    transforms = [rem_z, invert_y, t, im_scale, centres, xy_yx]
    # reduce the chain by composing in order
    chain = transforms[0]
    for transform in transforms[1:]:
        chain = chain.compose_before(transform)
    return chain


def opengl_clip_matrix(
    intrinsic_matrix: Homogeneous,
    image_width: int,
    image_height: int,
    near_plane: float,
    far_plane: float,
    invert_y_axis: bool = True,
    invert_z_axis: bool = True,
) -> Homogeneous:
    """
    Build the transformation matrix that can project points into the OpenGL
    "clip space". Note that we take the convention following OpenGL and thus
    the given intrinsic matrix should be defined as follows:

            [fx,  0, cx, 0]
            [ 0, fy, cy, 0]
            [ 0,  0,  1, 0]
            [ 0,  0,  0, 1]

    Which is different than the convention normally followed in menpo where the axes
    always match the matrices e.g. this is likely "flipped" w.r.t the x and y axis
    in comparison to normal menpo conventions.

    Parameters
    ----------
    intrinsic_matrix : :map`Homogeneous`
        The intrinsic camera matrix
    image_width : int
        Image width
    image_height : int
        Image height
    near_plane : float
        Near plane (e.g. any vertices closer than this to the camera are culled from
        the view frustrum)
    far_plane :
        Far plane (e.g. any vertices further than this from the camera are culled from
        the view frustrum)
    invert_y_axis : bool
        If True, invert the Y-axis to account for the fact that OpenGL normally
        has the Y-axis flipped to a standard computer vision camera
    invert_z_axis : bool
        If True, invert the Z-axis to account for the fact that OpenGL normally
        has the Z-axis flipped to a standard computer vision camera

    Returns
    -------
    :map`Homogeneous`
        A homogeneous transform that can be used as a projection matrix in the
        rasterizer for transforming the vertices into OpenGL "clip space".
    """
    plane_prod = far_plane * near_plane
    far_sub_near = far_plane - near_plane

    fx = intrinsic_matrix.h_matrix[0, 0]
    fy = intrinsic_matrix.h_matrix[1, 1]
    cx = intrinsic_matrix.h_matrix[0, 2]
    cy = intrinsic_matrix.h_matrix[1, 2]

    # The intrinsic matrix maps a point in the camera's frame (x right, y down, z forward, as OpenCV and
    # menpo3d's solve_pnp) to pixel (column, row) = (fx x / z + cx, fy y / z + cy), pixel i centred at i.
    # gl_lookat_transform below turns that frame into OpenGL's eye space (y up, looking down -z), so in terms
    # of OpenGL's eye coordinates the window position of pixel i's centre, i + 0.5, must come out of the
    # perspective divide by w = -z:
    #   x_ndc = (2 / W) (fx x / w + cx + 0.5) - 1
    #   y_ndc = 1 - (2 / H) (fy (-y) / w + cy + 0.5)      (rows go down the image, OpenGL's y goes up)
    clip_fx = 2 * fx / image_width
    clip_fy = 2 * fy / image_height
    clip_cx = (image_width - 2 * cx - 1) / image_width
    clip_cy = (2 * cy + 1 - image_height) / image_height
    clip_matrix = Homogeneous(
        np.array(
            [
                [clip_fx, 0, clip_cx, 0],
                [0, clip_fy, clip_cy, 0],
                [
                    0,
                    0,
                    (-far_plane - near_plane) / far_sub_near,
                    (-2.0 * plane_prod) / far_sub_near,
                ],
                [0, 0, -1, 0],
            ]
        )
    )

    lookat = gl_lookat_transform(
        invert_y_axis=invert_y_axis, invert_z_axis=invert_z_axis
    )

    return lookat.compose_before(clip_matrix)


def opengl_clip_matrix_from_mesh(
    intrinsic_matrix: Homogeneous,
    image_width: int,
    image_height: int,
    mesh: PointCloud,
    invert_y_axis: bool = True,
    invert_z_axis: bool = True,
) -> Homogeneous:
    r"""
    See documentation for ``opengl_clip_matrix`` for more information. This uses
    the mesh to define the near and far planes.

    Parameters
    ----------
    intrinsic_matrix : :map`Homogeneous`
        The intrinsic camera matrix
    image_width : int
        Image width
    image_height : int
        Image height
    mesh : :map`Pointcloud`
        Mesh to use for computing the near and far planes. Must be in "eye space" to
        ensure the planes are computed correctly. See
        `estimate_near_and_far_planes` for more information about "eye space".
    invert_y_axis : bool
        If True, invert the Y-axis to account for the fact that OpenGL normally
        has the Y-axis flipped to a standard computer vision camera
    invert_z_axis : bool
        If True, invert the Z-axis to account for the fact that OpenGL normally
        has the Z-axis flipped to a standard computer vision camera

    Returns
    -------
    :map`Homogeneous`
        A homogeneous transform that can be used as a projection matrix in the
        rasterizer for transforming the vertices into OpenGL "clip space".
    """
    near_plane, far_plane = estimate_near_and_far_planes(mesh)
    return opengl_clip_matrix(
        intrinsic_matrix,
        image_width=image_width,
        image_height=image_height,
        near_plane=near_plane,
        far_plane=far_plane,
        invert_y_axis=invert_y_axis,
        invert_z_axis=invert_z_axis,
    )


def estimate_near_and_far_planes(mesh: PointCloud) -> tuple[float, float]:
    """
    Identify how far and near the mesh is in "eye space". We want to ensure that the
    near and far planes are set such that all of the mesh is displayed.

    We define the set of transformations as follows:

        1) The mesh initially exists in "object space"
        2) The Model transform converts from "object space" to "world space"
        3) The View transform converts from "world space" to "eye space"
        4) The Projection transform converts from "eye space" to "clip space"

    See http://www.songho.ca/opengl/gl_transform.html for more information.

    Parameters
    ----------
    mesh : :map:`PointCloud` or subclass
        The mesh in eye space.

    Returns
    -------
    near_plane : float
        The near plane
    far_plane : float
        The far plane
    """
    near_bounds, far_bounds = mesh.bounds()
    z_near, z_far = float(near_bounds[-1]), float(far_bounds[-1])
    # We assume that the mesh is already in eye space which means that it just has to be converted into clip
    # space: leave a margin of a hundredth of the depth range (or of the depth, for a flat mesh) either side.
    # The near plane must be in front of the camera.
    margin = max(z_far - z_near, abs(z_far)) * 1e-2 or 1.0
    near = z_near - margin
    if near <= 0:
        near = max(z_near, z_far) * 1e-3 if max(z_near, z_far) > 0 else 1e-3
    return near, z_far + margin
