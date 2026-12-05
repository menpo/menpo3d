"""menpo3d.barycentric and menpo3d.closest_point moved into menpo (the methods of its meshes, and
menpo.shape.mesh.barycentric and menpo.shape.mesh.closest_point): the modules are still here, warn, and give
what menpo gives."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest
from menpo.base import MenpoDeprecationWarning
from menpo.shape import ColouredTriMesh, TexturedTriMesh
from menpo.shape.mesh import closest_point
from numpy.testing import assert_allclose

import menpo3d
import menpo3d.io as m3io


def _import_fresh(name: str):
    sys.modules.pop(name, None)
    with pytest.warns(MenpoDeprecationWarning, match=name):
        return importlib.import_module(name)


def test_importing_menpo3d_does_not_warn() -> None:
    # in a new interpreter: taking menpo3d out of this one would give the other tests new classes
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-W",
            "error::menpo.base.MenpoDeprecationWarning",
            "-c",
            "import menpo3d",
        ],
        check=True,
    )


def test_closest_point_is_menpos() -> None:
    module = _import_fresh("menpo3d.closest_point")
    assert module.ClosestPointLocator is closest_point.ClosestPointLocator
    assert (
        module.closest_points_on_triangles is closest_point.closest_points_on_triangles
    )


def test_the_barycentric_functions_call_the_methods_of_the_mesh() -> None:
    module = _import_fresh("menpo3d.barycentric")
    mesh = m3io.import_builtin_asset.bunny_obj()
    lms = mesh.landmarks[None]
    snapped, tri_indices = module.snap_pointcloud_to_surface(mesh, lms)
    assert_allclose(snapped.points, mesh.snap_pointcloud_to_surface(lms)[0].points)
    bcoords, tri_indices = module.barycentric_coordinates_of_pointcloud(mesh, lms)
    assert_allclose(
        module.project_barycentric_coordinates(mesh, bcoords, tri_indices).points,
        snapped.points,
        atol=1e-12,
    )
    assert_allclose(
        module.barycentric_coordinate_interpolation(
            mesh, mesh.points, bcoords, tri_indices
        ),
        snapped.points,
        atol=1e-12,
    )
    colours = np.random.RandomState(0).rand(mesh.n_points, 3)
    coloured = ColouredTriMesh(mesh.points, trilist=mesh.trilist, colours=colours)
    assert_allclose(
        module.sample_texture_with_barycentric_coordinates_colour(
            coloured, bcoords, tri_indices
        ),
        coloured.sample_texture_with_barycentric_coordinates(bcoords, tri_indices),
    )
    james = m3io.import_builtin_asset.james_obj()
    assert isinstance(james, TexturedTriMesh)
    j_bcoords, j_tri_indices = james.barycentric_coordinates_of_pointcloud(
        james.landmarks[None]
    )
    assert_allclose(
        module.sample_texture_with_barycentric_coordinates_texture(
            james, j_bcoords, j_tri_indices
        ),
        james.sample_texture_with_barycentric_coordinates(j_bcoords, j_tri_indices),
    )


def test_menpo3d_barycentric_is_still_an_attribute_of_menpo3d() -> None:
    # importing the submodule makes it an attribute of the package: forget both
    sys.modules.pop("menpo3d.barycentric", None)
    vars(menpo3d).pop("barycentric", None)
    with pytest.warns(MenpoDeprecationWarning, match="menpo3d.barycentric"):
        module = menpo3d.barycentric
    assert module.barycentric_coordinates is not None
    with pytest.raises(AttributeError):
        menpo3d.nope  # noqa: B018


def test_the_bunny_snaps_onto_itself_and_back() -> None:
    mesh = m3io.import_builtin_asset.bunny_obj()
    lms = mesh.landmarks[None]
    bc = mesh.barycentric_coordinates_of_pointcloud(lms)
    recon_lms = mesh.project_barycentric_coordinates(*bc)
    direct_recon_lms = mesh.snap_pointcloud_to_surface(lms)[0]
    assert_allclose(recon_lms.points, direct_recon_lms.points)
