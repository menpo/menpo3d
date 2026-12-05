from __future__ import annotations

from typing import Any, Generic, TypeVar, TYPE_CHECKING

import numpy as np

from menpo.model import PCAModel
from menpo.shape import PointCloud
from menpo.transform.base import Transformable

if TYPE_CHECKING:
    from menpo._typing import TransformFunc
    from numpy.typing import NDArray

ShapeT = TypeVar("ShapeT", bound=PointCloud)


class ShapeModel(Transformable, Generic[ShapeT]):
    r"""
    Wrapper around a :map:`PCAModel` of shapes (any kind of :map:`PointCloud`)
    that makes it transformable and maskable in both dimensions and points.
    Masked, it is a model of point clouds (a masked mesh has no triangles).
    """

    def __init__(self, model: PCAModel[ShapeT]) -> None:
        self.model = model

    @property
    def n_dims(self) -> int:
        return self.model.template_instance.n_dims

    @property
    def n_components(self) -> int:
        return self.model.n_components

    @property
    def _c(self) -> NDArray[Any]:
        return self.model._components.reshape([self.n_components, -1, self.n_dims])

    def _mean(self) -> ShapeT:
        return self.model.mean()

    def _masked(
        self, components: NDArray[Any], mean: NDArray[Any]
    ) -> ShapeModel[PointCloud]:
        model = PCAModel[PointCloud].init_from_components(
            components.reshape([self.n_components, -1]),
            self.model.eigenvalues,
            PointCloud(mean),
            self.model.n_samples,
            self.model.centred,
        )
        return ShapeModel(model)

    def mask_points(self, mask: NDArray[Any] | list[int]) -> ShapeModel[PointCloud]:
        return self._masked(self._c[:, mask], self._mean().points[mask])

    def mask_dims(self, mask: NDArray[Any] | list[int]) -> ShapeModel[PointCloud]:
        return self._masked(self._c[..., mask], self._mean().points[:, mask])

    def _transform(self, transform: TransformFunc) -> ShapeModel[ShapeT]:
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
