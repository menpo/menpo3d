from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.shape.pointcloud import PointCloud
    from menpo.transform.base import ComposableTransform
    from numpy.typing import NDArray
    from typing_extensions import Self

import numpy as np
from menpo.base import Vectorizable
from menpo.transform import Homogeneous, Rotation, Transform, Translation


def image_centre(image_shape: Sequence[Any]) -> NDArray[Any]:
    r"""The centre of an image, (row, column), with pixel ``i`` centred at ``i``.

    As menpo's images (and OpenCV's) have it: ``((height - 1) / 2, (width - 1) / 2)``.
    """
    return (np.asarray(image_shape[:2], dtype=float) - 1) / 2


class OrthographicProjection(Transform, Vectorizable):
    r"""A scaled orthographic projection into an image.

    A point ``(x, y, z)`` in the camera's frame (x right, y down) goes to
    ``(row, column, depth) = (f y + c_row, f x + c_col, z)``.

    Parameters
    ----------
    focal_length : `float`
        The scale, in pixels.
    image_shape : ``(height, width)``
        The image's shape.
    principal_point : ``(row, column)`` or ``None``, optional
        Where the camera's axis meets the image; ``None`` is the image's
        centre, ``((height - 1) / 2, (width - 1) / 2)`` (pixel ``i`` centred at
        ``i``, as menpo's and OpenCV's images have it).
    """

    def __init__(
        self,
        focal_length: float,
        image_shape: Sequence[Any],
        principal_point: Sequence[float] | NDArray[Any] | None = None,
    ) -> None:
        self.focal_length = focal_length
        self.height = image_shape[0]
        self.width = image_shape[1]
        self.principal_point = (
            image_centre(image_shape)
            if principal_point is None
            else np.asarray(principal_point, dtype=float)
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        # pickled before the principal point was kept: they projected through (height / 2, width / 2)
        if "principal_point" not in state:
            state = dict(state)
            state["principal_point"] = (
                np.array([state["height"], state["width"]], dtype=float) / 2
            )
        self.__dict__.update(state)

    @property
    def n_dims(self) -> int:
        return 3

    @property
    def n_parameters(self) -> int:
        return 1

    def as_vector(self, **kwargs: Any) -> NDArray[Any]:
        return np.array([self.focal_length])

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        self.focal_length = vector[0]

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        f = self.focal_length
        c_y, c_x = self.principal_point

        output = np.empty_like(x)
        output[:, 0] = (f * x[:, 1]) + c_y
        output[:, 1] = (f * x[:, 0]) + c_x
        output[:, 2] = x[:, 2]

        return output


class PerspectiveProjection(OrthographicProjection):
    r"""A pinhole projection into an image.

    A point ``(x, y, z)`` in the camera's frame (x right, y down, z forward)
    goes to ``(row, column, depth) = (f y / z + c_row, f x / z + c_col, z)``.
    The parameters are :class:`OrthographicProjection`'s.
    """

    def _apply(self, x: NDArray[Any], **kwargs: Any) -> NDArray[Any]:
        f = self.focal_length
        c_y, c_x = self.principal_point

        output = np.empty_like(x)
        output[:, 0] = (f * x[:, 1]) / x[:, 2] + c_y
        output[:, 1] = (f * x[:, 0]) / x[:, 2] + c_x
        output[:, 2] = x[:, 2]

        return output


class OrthographicCamera(Vectorizable):
    def __init__(
        self,
        rotation: Rotation,
        translation: Translation,
        projection: OrthographicProjection,
    ) -> None:
        self.rotation_transform = rotation
        self.translation_transform = translation
        self.projection_transform = projection

    @property
    def focal_length(self) -> float:
        return self.projection_transform.focal_length

    @classmethod
    def init_from_image_shape_and_vector(
        cls, image_shape: Sequence[Any], vector: NDArray[Any]
    ) -> Self:
        r = Rotation.init_identity(n_dims=3)
        t = Translation.init_identity(n_dims=3)
        p = OrthographicProjection(focal_length=1, image_shape=image_shape)
        return cls(r, t, p).from_vector(vector)

    @classmethod
    def init_from_2d_projected_shape(
        cls,
        points_3d: PointCloud,
        points_image: PointCloud,
        image_shape: Sequence[Any],
        focal_length: float | None = None,
        distortion_coeffs: NDArray[Any] | None = None,
    ) -> OrthographicCamera:
        raise NotImplementedError(
            "Orthographic camera pose estimation not implemented."
        )

    def apply(self, instance: Any, **kwargs: Any) -> Any:
        return self.camera_transform.apply(instance)

    @property
    def n_parameters(self) -> int:
        return (
            self.projection_transform.n_parameters
            + self.rotation_transform.n_parameters
            + self.translation_transform.n_parameters
        )

    def as_vector(self, **kwargs: Any) -> NDArray[Any]:
        # focal_length, q_w, q_x, q_y, q_z, t_x, t_y, t_z
        params = np.zeros(self.n_parameters)

        # focal length
        params[:1] = self.projection_transform.as_vector()

        # 4 parameters: q_w, q_x, q_y, q_z
        params[1:5] = self.rotation_transform.as_vector()

        # 3 parameters: t_x, t_y, t_z
        params[5:] = self.translation_transform.as_vector()
        return params

    def _from_vector_inplace(self, vector: NDArray[Any]) -> None:
        self.projection_transform._from_vector_inplace(vector[:1])
        self.rotation_transform._from_vector_inplace(vector[1:5])
        self.translation_transform._from_vector_inplace(vector[5:])

    @property
    def view_transform(self) -> ComposableTransform:
        return self.rotation_transform.compose_before(self.translation_transform)

    @property
    def camera_transform(self) -> ComposableTransform:
        return self.view_transform.compose_before(self.projection_transform)


class PerspectiveCamera(OrthographicCamera):
    @classmethod
    def init_from_image_shape_and_vector(
        cls, image_shape: Sequence[Any], vector: NDArray[Any]
    ) -> Self:
        r = Rotation.init_identity(n_dims=3)
        t = Translation.init_identity(n_dims=3)
        p = PerspectiveProjection(focal_length=1, image_shape=image_shape)
        return cls(r, t, p).from_vector(vector)

    @classmethod
    def init_from_2d_projected_shape(
        cls,
        points_3d: PointCloud,
        points_image: PointCloud,
        image_shape: Sequence[Any],
        focal_length: float | None = None,
        distortion_coeffs: NDArray[Any] | None = None,
    ) -> PerspectiveCamera:
        from menpo3d.correspond import solve_pnp  # Avoid circular import

        if focal_length is None:
            # same default as pinhole_intrinsic_matrix
            focal_length = max(image_shape[0], image_shape[1])
        model_view_t, _ = solve_pnp(
            points_image,
            points_3d,
            pinhole_intrinsic_matrix(
                image_shape[0], image_shape[1], focal_length=focal_length
            ),
            distortion_coefficients=distortion_coeffs,
        )
        rotation = Rotation(model_view_t.h_matrix[:3, :3])
        translation = Translation(model_view_t.h_matrix[:3, -1])
        return PerspectiveCamera(
            rotation, translation, PerspectiveProjection(focal_length, image_shape)
        )


def pinhole_intrinsic_matrix(
    image_height: int, image_width: int, focal_length: float | None = None
) -> Homogeneous:
    r"""
    Create a basic "pinhole" type camera intrinsic matrix. Focal length is in pixels
    and principal point is in the image center, ``((width - 1) / 2, (height - 1) / 2)``
    (pixel ``i`` centred at ``i``, as OpenCV and menpo have it). Note this follows OpenCV image
    conventions and thus the "first" axis is the x-axis rather than the typical
    menpo convention of the "first" axis being the y-axis.

        [fx,  0, cx, 0]
        [ 0, fy, cy, 0]
        [ 0,  0,  1, 0]
        [ 0,  0,  0, 1]

    Parameters
    ----------
    image_height : int
        Image height
    image_width : int
        Image width
    focal_length : float, optional
        If given, the focal length (fx=fy) in pixels. If not given, the max
        of the width and height is used.

    Returns
    -------
    :map`Homogeneous`
        3D camera intrinsics matrix as a Homogeneous matrix
    """
    if focal_length is None:
        focal_length = max(image_height, image_width)
    c_y, c_x = image_centre((image_height, image_width))
    return Homogeneous(
        np.array(
            [
                [focal_length, 0, c_x, 0],
                [0, focal_length, c_y, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
    )
