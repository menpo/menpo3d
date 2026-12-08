from __future__ import annotations

import contextlib
import os
import tempfile
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest
from menpo.shape import ColouredTriMesh
from numpy.testing import assert_allclose

import menpo3d.io as mio

test_obj = mio.import_builtin_asset("james.obj")
test_lg = mio.import_landmark_file(mio.data_path_to("bunny.ljson"))


@contextlib.contextmanager
def _temporary_path(extension):
    # Create a temporary file and remove it
    fake_path = tempfile.NamedTemporaryFile(delete=False, suffix=extension)
    fake_path.close()
    fake_path = fake_path.name
    os.unlink(fake_path)
    yield fake_path
    if os.path.exists(fake_path):
        os.unlink(fake_path)


@patch("menpo3d.io.output.base.Path.exists")
@patch("{}.open".format(__name__), create=True)
def test_export_mesh_obj(mock_open, exists):
    exists.return_value = False
    fake_path = "/fake/fake.obj"
    with open(fake_path) as f:
        type(f).name = PropertyMock(return_value=fake_path)
        mio.export_mesh(test_obj, f, extension="obj")


def test_export_mesh_ply_ascii():
    with _temporary_path(".ply") as f:
        mio.export_mesh(test_obj, f)
        assert os.path.exists(f)


def test_export_mesh_ply_binary():
    with _temporary_path(".ply") as f:
        mio.export_mesh(test_obj, f, binary=True)
        assert os.path.exists(f)


@patch("PIL.Image.EXTENSION")
@patch("menpo.image.base.PILImage")
@patch("menpo3d.io.output.base.Path.exists")
@patch("menpo.io.output.base.Path.open")
def test_export_mesh_obj_textured(mock_open, exists, PILImage, PIL):
    PIL.return_value.Image.EXTENSION = {".jpg": None}
    exists.return_value = False
    mock_open.return_value = MagicMock()
    fake_path = "/fake/fake.obj"
    mio.export_textured_mesh(test_obj, fake_path, extension="obj")
    assert PILImage.fromarray.called


@patch("PIL.Image.EXTENSION")
@patch("menpo.image.base.PILImage")
@patch("menpo3d.io.output.base.Path.exists")
@patch("menpo.io.output.base.Path.open")
def test_export_mesh_ply_textured(mock_open, exists, PILImage, PIL):
    PIL.return_value.Image.EXTENSION = {".jpg": None}
    exists.return_value = False
    mock_open.return_value = MagicMock()
    with _temporary_path(".ply") as f:
        mio.export_textured_mesh(test_obj, f)
        assert PILImage.fromarray.called


def test_export_landmark_ljson():
    with _temporary_path(".ljson") as f:
        mio.export_landmark_file(test_lg, f)
        exported = mio.import_landmark_file(f)
    assert_allclose(exported["LJSON"].points, test_lg["LJSON"].points)


def _coloured(n_channels: int) -> ColouredTriMesh:
    rs = np.random.RandomState(n_channels)
    points = rs.rand(6, 3)
    trilist = np.array([[0, 1, 2], [2, 3, 4], [3, 4, 5]])
    return ColouredTriMesh(points, trilist, colours=rs.rand(6, n_channels))


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("n_channels", [3, 4])
def test_ply_keeps_a_meshs_colours(tmp_path, binary, n_channels) -> None:
    mesh = _coloured(n_channels)
    path = tmp_path / "coloured.ply"
    mio.export_mesh(mesh, path, binary=binary)
    back = mio.import_mesh(path)
    assert isinstance(back, ColouredTriMesh)
    assert_allclose(back.points, mesh.points, atol=1e-6)
    np.testing.assert_array_equal(back.trilist, mesh.trilist)
    # 8-bit channels: to within half a step (the importer keeps red, green and blue)
    assert_allclose(back.colours, mesh.colours[:, :3], atol=0.5 / 255 + 1e-9)
    header = path.read_bytes().split(b"end_header")[0]
    assert (b"property uchar alpha" in header) == (n_channels == 4)


def test_ply_writes_grey_colours_as_rgb(tmp_path) -> None:
    mesh = _coloured(1)
    path = tmp_path / "grey.ply"
    mio.export_mesh(mesh, path)
    back = mio.import_mesh(path)
    assert_allclose(
        back.colours[:, :3], np.repeat(mesh.colours, 3, axis=1), atol=0.5 / 255 + 1e-9
    )


def test_obj_says_it_leaves_the_colours_out(tmp_path) -> None:
    with pytest.warns(UserWarning, match="colours are not exported"):
        mio.export_mesh(_coloured(3), tmp_path / "coloured.obj")
