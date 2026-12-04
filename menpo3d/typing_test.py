"""What the type checker is told about the models: mypy and ty check this file (unlike the other tests), so a change
that loosens a type to `Any` or narrows it wrongly fails the type check. The `assert_type` calls do nothing when the
tests run."""

from __future__ import annotations

from typing import Any, assert_type

import numpy as np
from menpo.model import PCAModel, PCAVectorModel
from menpo.shape import ColouredTriMesh, PointCloud, TriMesh
from numpy.typing import NDArray

from menpo3d.correspond.nicp import active_non_rigid_icp, non_rigid_icp
from menpo3d.morphablemodel import ColouredMorphableModel
from menpo3d.morphablemodel.fitter import LucasKanadeMMFitter, trimmed_copy


def _coloured_grid(rng: np.random.RandomState, n: int = 5) -> ColouredTriMesh:
    # a flat grid with its centre at the origin and a bounding box diagonal of 1, a little bumpy
    grid = TriMesh.init_2d_grid((n, n))
    xy = grid.points - grid.points.mean(axis=0)
    xy = xy / np.sqrt((np.ptp(xy, axis=0) ** 2).sum())
    points = np.column_stack([xy, 0.01 * rng.rand(len(xy))])
    return ColouredTriMesh(points, trilist=grid.trilist, colours=rng.rand(len(xy), 3))


def _no_op(x: Any) -> Any:
    return x


def test_a_model_of_coloured_meshes_is_one_of_any_kind_of_mesh() -> None:
    # PCAModel is invariant in its instances: a model of ColouredTriMesh is not a PCAModel[TriMesh], so what takes a
    # model of meshes takes one of any kind of TriMesh, and gives back that kind
    rng = np.random.RandomState(0)
    meshes = [_coloured_grid(rng) for _ in range(6)]
    model = PCAModel(meshes)
    assert_type(model, PCAModel[ColouredTriMesh])

    target = _coloured_grid(rng)
    fitted = active_non_rigid_icp(model, target, eps=1e-2)
    assert_type(fitted, ColouredTriMesh)
    assert isinstance(fitted, ColouredTriMesh)
    deformed = non_rigid_icp(meshes[0], target, eps=1e-2)
    assert_type(deformed, ColouredTriMesh)
    assert isinstance(deformed, ColouredTriMesh)

    colours: NDArray[Any] = np.array([m.colours.ravel() for m in meshes])
    mm = ColouredMorphableModel(
        model, PCAVectorModel(colours), PointCloud(meshes[0].points[:3]), _no_op, None
    )
    assert_type(mm, ColouredMorphableModel[ColouredTriMesh])
    # it builds coloured meshes, whatever kind of mesh its shape model holds
    assert_type(mm.instance(), ColouredTriMesh)
    assert isinstance(mm.instance(), ColouredTriMesh)

    def fitted_by_the_fitter() -> (
        None
    ):  # only for the type checkers: a coloured model is a model of either kind
        LucasKanadeMMFitter(mm)
        trimmed: ColouredMorphableModel[ColouredTriMesh] = trimmed_copy(mm, n_shape=2)

    # a model of point clouds has no triangles to deform
    shapes = PCAModel([PointCloud(m.points) for m in meshes])

    def rejected() -> None:  # only for the type checkers: it would fail when run
        active_non_rigid_icp(shapes, target)  # type: ignore[type-var]  # ty: ignore[invalid-argument-type]
