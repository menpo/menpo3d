from __future__ import annotations

from typing import Any, cast, TYPE_CHECKING

import numpy as np

from menpo.shape import PointCloud
from menpo.transform.base import Transformable

if TYPE_CHECKING:
    from menpo._typing import TransformFunc
    from menpo.model.pca import PCAModel
    from numpy.typing import NDArray


class ShapeModel(Transformable):
    r"""
    Wrapper around a :map:`PCAModel` that makes it transformable and
    maskable in both dimensions and points.
    """

    def __init__(self, model: PCAModel) -> None:
        self.model = model

    @property
    def n_dims(self) -> int:
        # the model is a model of pointclouds
        return cast("PointCloud", self.model.template_instance).n_dims

    @property
    def n_components(self) -> int:
        return self.model.n_components

    @property
    def _c(self) -> NDArray[Any]:
        return self.model._components.reshape([self.n_components, -1, self.n_dims])

    def _mean(self) -> PointCloud:
        # the model is a model of pointclouds
        return cast("PointCloud", self.model.mean())

    def mask_points(self, mask: NDArray[Any] | list[int]) -> ShapeModel:
        new_model = self.model.copy()
        new_model._components = self._c[:, mask].reshape([self.n_components, -1])
        mean = self._mean().points[mask]
        new_model._mean = mean.ravel()
        new_model.template_instance = PointCloud(mean)
        return ShapeModel(new_model)

    def mask_dims(self, mask: NDArray[Any] | list[int]) -> ShapeModel:
        new_model = self.model.copy()
        new_model._components = self._c[..., mask].reshape([self.n_components, -1])
        mean = self._mean().points[:, mask]
        new_model._mean = mean.ravel()
        new_model.template_instance = PointCloud(mean)
        return ShapeModel(new_model)

    def _transform(self, transform: TransformFunc) -> ShapeModel:
        new_model = self.model.copy()
        new_model._components = np.concatenate(
            [transform(c)[None] for c in self._c]
        ).reshape([self.n_components, -1])
        new_model._mean = transform(self._mean().points).ravel()
        return ShapeModel(new_model)

    def project(
        self, instance: PointCloud, n_components: float | None = None
    ) -> NDArray[Any]:
        # a trimmed model shares the memory of this one and leaves it as it is
        model = (
            self.model
            if n_components is None
            else self.model.trim_components(n_components)
        )
        return np.linalg.lstsq(
            model.components.T, instance.as_vector() - model.mean_vector
        )[0]
