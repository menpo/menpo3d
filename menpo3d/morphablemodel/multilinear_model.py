from __future__ import annotations

from typing import Any, Generic, TypeVar, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from menpo.model.pca import PCAModel
    from numpy.typing import NDArray

import numpy as np
from collections.abc import Iterable

from menpo.shape import PointCloud

#: The class of the instances of the models (a ``TriMesh`` for the shape model of a morphable model)
S = TypeVar("S", bound=PointCloud)


# TODO: Should inherit from PCAModel (?)
class MultilinearModel(Generic[S]):
    """Usage for a morphable model:

    shape_model = MultilinearModel(identity_model, expression_model)
    mm = TexturedMorphableModel(shape_model, texture_model, landmarks, tcoords, no_op, None)
    """

    def __init__(self, *models: PCAModel[S]) -> None:
        self.models = models

    @property
    def n_components(self) -> int:
        r"""
        The number of components of all the models together.

        :type: `int`
        """
        return int(np.sum([mdl.n_components for mdl in self.models]))

    def trim_components(
        self, n_components: float | Sequence[float]
    ) -> MultilinearModel[S]:
        r"""
        Returns a new multilinear model whose models are trimmed (see
        `menpo.model.PCAVectorModel.trim_components`: they share the memory of these
        models, and leave them as they are).

        Parameters
        ----------
        n_components : `int` or `float` or a sequence of those
            A number of components for each model, or one number for the first
            model only. The models it does not give a number for keep all their
            components.

        Returns
        -------
        model : :map:`MultilinearModel`
            The trimmed model.
        """
        numbers: list[float | None] = (
            list(n_components) if isinstance(n_components, Iterable) else [n_components]
        )
        numbers += [None] * (len(self.models) - len(numbers))
        return MultilinearModel(
            *[
                mdl.trim_components(mdl.n_components if n is None else n)
                for mdl, n in zip(self.models, numbers)
            ]
        )

    def noise_variance(self) -> float:
        return self.models[0].noise_variance()

    def mean(self) -> S:
        v = np.sum([mdl.mean_vector for mdl in self.models], 0)

        return self.template_instance.from_vector(v)

    def instance(
        self, weights: NDArray[Any] | list[float], normalized_weights: bool = False
    ) -> S:
        n_active = np.cumsum([0] + [mdl.n_components for mdl in self.models])
        slices = (slice(*s) for s in zip(n_active, n_active[1:]))

        v = np.sum(
            [
                mdl.instance_vector(weights[start_end], normalized_weights)
                for mdl, start_end in zip(self.models, slices)
            ],
            0,
        )

        return self.template_instance.from_vector(v)

    @property
    def components(self) -> NDArray[Any]:
        return np.concatenate([mdl.components for mdl in self.models], 0)

    @property
    def template_instance(self) -> S:
        # TODO: Assert all models are of the same template instance.
        return self.models[0].template_instance

    @property
    def eigenvalues(self) -> NDArray[Any]:
        return np.concatenate([mdl.eigenvalues for mdl in self.models], 0)

    def project(self, instance: S) -> NDArray[Any]:
        r"""
        The weights of all the models whose :meth:`instance` is nearest
        ``instance``.

        A least-squares fit of the sum of the models' means and weighted
        components to it: all the models' weights at once, so they need not be
        orthogonal to one another.

        Parameters
        ----------
        instance : ``S``
            The instance to project.

        Returns
        -------
        weights : ``(n_components,)`` `ndarray`
            The weights of each model's components in turn, not normalised (as
            :meth:`instance` takes them with ``normalized_weights=False``).
        """
        residual = instance.as_vector() - np.sum(
            [mdl.mean_vector for mdl in self.models], 0
        )
        components = self.components
        # the normal equations are n_components square: least squares on them, for models whose components overlap
        weights = np.linalg.lstsq(
            components @ components.T, components @ residual, rcond=None
        )[0]
        return np.asarray(weights)
