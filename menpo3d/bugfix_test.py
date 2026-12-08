import json

import numpy as np
import pytest
from menpo.shape import PointCloud, TriMesh
from numpy.testing import assert_allclose

from menpo3d.camera import PerspectiveCamera
from menpo3d.io.input.landmark_mesh import pts_mesh_importer
from menpo3d.io.input.mesh.base import mjson_importer


def test_the_pts3_importer_is_an_importer(tmp_path):
    # it used to be the docstring of pts_importer
    assert callable(pts_mesh_importer)
    path = tmp_path / "a.pts"
    path.write_text("version: 1\nn_points: 2\n{\n1.0 2.0 3.0\n4.0 5.0 6.0\n}\n")
    assert "PTS" in pts_mesh_importer(path)


def test_mjson_importer_without_a_texture_resolver(tmp_path):
    # texture_resolver=True was the default (a TypeError); tcoords were wrapped in a tuple
    path = tmp_path / "mesh.mjson"
    path.write_text(
        json.dumps(
            {
                "points": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "trilist": [[0, 1, 2]],
            }
        )
    )
    mesh = mjson_importer(path)
    assert isinstance(mesh, TriMesh)
    assert_allclose(mesh.points, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])


def test_pose_estimation_defaults_the_focal_length():
    # the focal length used to be None in the camera that it returned
    rs = np.random.RandomState(0)
    points_3d = PointCloud(rs.rand(10, 3) + [0, 0, 5])
    image_shape = (120, 160)
    points_image = PointCloud(
        points_3d.points[:, [1, 0]] / points_3d.points[:, [2]] * 160 + [60, 80]
    )
    camera = PerspectiveCamera.init_from_2d_projected_shape(
        points_3d, points_image, image_shape
    )
    assert camera.focal_length == 160
