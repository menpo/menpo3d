from __future__ import annotations

import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose

from menpo.shape import PointCloud
from menpo.transform import Rotation, Translation
from menpo3d.camera import (
    PerspectiveCamera,
    PerspectiveProjection,
    image_centre,
    pinhole_intrinsic_matrix,
)

pytest.importorskip("cv2")


def test_perspective_projection_of_points() -> None:
    projection = PerspectiveProjection(focal_length=500, image_shape=(480, 640))
    points = PointCloud(np.array([[0, 0, 2.0], [0.1, 0.2, 2.0]]))
    # (y, x) order; the camera's axis meets the image at its centre, pixel i centred at i
    assert_allclose(
        projection.apply(points).points,
        [[239.5, 319.5, 2], [239.5 + 50, 319.5 + 25, 2]],
    )


def test_the_image_centre_is_between_the_middle_pixels() -> None:
    assert_allclose(image_centre((480, 640)), [239.5, 319.5])
    assert_allclose(image_centre((3, 5)), [1, 2])  # the middle pixel of an odd image


def test_pinhole_intrinsic_matrix_has_the_principal_point_in_the_middle() -> None:
    intrinsics = pinhole_intrinsic_matrix(480, 640).h_matrix
    assert_allclose(intrinsics[:2, 2], [319.5, 239.5])
    assert_allclose(intrinsics[0, 0], intrinsics[1, 1])


def test_a_projection_can_have_its_own_principal_point() -> None:
    projection = PerspectiveProjection(500, (480, 640), principal_point=(200.0, 300.0))
    assert_allclose(
        projection.apply(PointCloud(np.array([[0, 0, 2.0]]))).points[0, :2], [200, 300]
    )


def test_a_projection_pickled_before_the_principal_point_projects_as_it_did() -> None:
    projection = PerspectiveProjection(500, (480, 640))
    state = dict(projection.__dict__)
    del state["principal_point"]
    old = PerspectiveProjection.__new__(PerspectiveProjection)
    old.__setstate__(state)
    assert_allclose(
        old.apply(PointCloud(np.array([[0, 0, 2.0]]))).points[0, :2], [240, 320]
    )
    assert_allclose(
        pickle.loads(pickle.dumps(projection)).principal_point, [239.5, 319.5]
    )


def test_a_projection_does_not_make_cameras() -> None:
    # PerspectiveProjection.init_from_2d_projected_shape made an orthographic camera (347 px off): the camera's
    # own method is the one
    assert not hasattr(PerspectiveProjection, "init_from_2d_projected_shape")


def a_camera_and_points() -> tuple[PerspectiveCamera, PointCloud]:
    rng = np.random.RandomState(0)
    points = PointCloud(rng.randn(20, 3))
    q = np.array([0.95, 0.1, -0.2, 0.05])
    camera = PerspectiveCamera(
        Rotation.init_3d_from_quaternion(q / np.linalg.norm(q)),
        Translation(np.array([0.3, -0.2, 12.0])),
        PerspectiveProjection(800.0, (480, 640)),
    )
    return camera, points


def test_pnp_finds_the_camera_that_projected_the_points() -> None:
    # through pinhole_intrinsic_matrix: its principal point is the camera's
    from menpo3d.correspond import solve_pnp

    camera, points = a_camera_and_points()
    image_points = PointCloud(camera.apply(points).points[:, :2])
    model_view, _ = solve_pnp(
        image_points, points, pinhole_intrinsic_matrix(480, 640, 800.0)
    )
    assert_allclose(
        model_view.h_matrix[:3, :3],
        camera.rotation_transform.h_matrix[:3, :3],
        atol=1e-6,
    )
    assert_allclose(
        model_view.h_matrix[:3, 3],
        camera.translation_transform.translation_component,
        atol=1e-5,
    )
    found = PerspectiveCamera.init_from_2d_projected_shape(
        points, image_points, (480, 640), focal_length=800.0
    )
    assert_allclose(found.apply(points).points[:, :2], image_points.points, atol=1e-5)


def test_pnp_from_the_true_pose_stays_there() -> None:
    # the initial translation went to OpenCV flat, (3,), where it expects (3, 1): a garbage pose from the true one
    from menpo3d.correspond import solve_pnp

    camera, points = a_camera_and_points()
    image_points = PointCloud(camera.apply(points).points[:, :2])
    true_pose = camera.rotation_transform.compose_before(camera.translation_transform)
    model_view, _ = solve_pnp(
        image_points,
        points,
        pinhole_intrinsic_matrix(480, 640, 800.0),
        initial_transform=true_pose,
    )
    assert_allclose(model_view.h_matrix, true_pose.h_matrix, atol=1e-6)


def test_pnp_refuses_too_few_or_collinear_points() -> None:
    from menpo3d.correspond import solve_pnp

    K = pinhole_intrinsic_matrix(480, 640)
    rng = np.random.RandomState(1)
    with pytest.raises(ValueError):
        solve_pnp(PointCloud(rng.rand(3, 2)), PointCloud(rng.rand(3, 3)), K)
    line = np.outer(np.arange(6.0), [1.0, 2.0, 3.0]) + [0, 0, 10]
    with pytest.raises(ValueError):
        solve_pnp(PointCloud(rng.rand(6, 2)), PointCloud(line), K)
    with pytest.raises(ValueError):
        solve_pnp(PointCloud(rng.rand(5, 2)), PointCloud(rng.rand(6, 3)), K)
