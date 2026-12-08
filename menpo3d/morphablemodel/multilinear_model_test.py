from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from menpo.model.pca import PCAModel
    from menpo3d.morphablemodel.multilinear_model import MultilinearModel

import numpy as np
import pytest
from menpo.base import MenpoDeprecationWarning
from menpo.model import PCAModel
from menpo.shape import PointCloud

from menpo3d.morphablemodel.multilinear_model import MultilinearModel


def a_model(seed):
    rng = np.random.RandomState(seed)
    return PCAModel([PointCloud(rng.rand(10, 3)) for _ in range(6)])


def n_comps(model: MultilinearModel) -> list[Any]:
    return [m.n_components for m in model.models]


def test_trimmed_per_model_and_one_number_for_the_first() -> None:
    model = MultilinearModel(a_model(0), a_model(1))
    assert n_comps(model) == [5, 5] and model.n_components == 10
    assert n_comps(model.trim_components([2, 3])) == [2, 3]
    assert model.trim_components([2, 3]).n_components == 5
    assert n_comps(model.trim_components(3)) == [3, 5]  # the first model only
    assert n_comps(model) == [5, 5]  # left as it was


def test_trimmed_gives_new_models_that_share_the_memory() -> None:
    model = MultilinearModel(a_model(0), a_model(1))
    small = model.trim_components(3)
    for old, new in zip(model.models, small.models):
        assert new is not old
        assert np.shares_memory(new.components, old.components)


def test_an_instance_of_a_trimmed_model_uses_its_numbers_of_components() -> None:
    model = MultilinearModel(a_model(0), a_model(1)).trim_components([2, 3])
    instance = model.instance(np.zeros(5))
    assert isinstance(instance, PointCloud) and instance.n_points == 10


def test_project_recovers_the_weights_of_every_model() -> None:
    # instance() adds every model's mean and weighted components: project() recovers all the weights, whatever the
    # models' means (the second model's is not zero) and although their components are not orthogonal to each other
    model = MultilinearModel(a_model(0), a_model(1))
    weights = np.random.RandomState(2).randn(model.n_components)
    np.testing.assert_allclose(
        model.project(model.instance(weights)), weights, atol=1e-10
    )
    # the mean is all zeros
    np.testing.assert_allclose(model.project(model.mean()), 0, atol=1e-10)
