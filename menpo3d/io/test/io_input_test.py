from __future__ import annotations

from typing import Any

import pytest

import menpo
import menpo3d.io as mio
import numpy as np
from menpo.image import Image
from menpo.shape import ColouredTriMesh, PointCloud, TexturedTriMesh, TriMesh
from numpy.testing import assert_allclose

# ground truth bunny landmarks
from pytest import raises

bunny_leye = np.array(
    [[-0.0907334573249135, 0.13944519477304135, 0.016432549244098166]]
)
bunny_reye = np.array([[-0.06188841143305087, 0.1404748336910087, 0.03628544974441027]])
bunny_nose = np.array(
    [[-0.0824712814601403, 0.12724167358964233, 0.051332619501298894]]
)
bunny_mouth = np.array(
    [
        [-0.08719271323528464, 0.11440556680892036, 0.044485263772198975],
        [-0.0733831000935048, 0.11610087742529278, 0.051836298703986136],
    ]
)


def test_import_asset_bunny():
    mesh = mio.import_builtin_asset("bunny.obj")
    assert isinstance(mesh, TriMesh)
    assert isinstance(mesh.points, np.ndarray)
    assert mesh.points.shape[1] == 3
    assert isinstance(mesh.trilist, np.ndarray)
    assert mesh.trilist.shape[1] == 3


def test_import_asset_james():
    mesh = mio.import_builtin_asset("james.obj")
    assert isinstance(mesh, TexturedTriMesh)
    assert isinstance(mesh.points, np.ndarray)
    assert mesh.points.shape[1] == 3
    assert isinstance(mesh.trilist, np.ndarray)
    assert mesh.trilist.shape[1] == 3
    assert isinstance(mesh.texture, Image)
    assert isinstance(mesh.tcoords, PointCloud)
    assert mesh.tcoords.points.shape[1] == 2


def test_import_asset_template():
    mesh = mio.import_builtin_asset("template.ply")
    assert isinstance(mesh, ColouredTriMesh)
    assert isinstance(mesh.points, np.ndarray)
    assert mesh.points.shape[1] == 3
    assert isinstance(mesh.trilist, np.ndarray)
    assert mesh.trilist.shape[1] == 3
    assert isinstance(mesh.colours, np.ndarray)
    assert mesh.colours.shape[1] == 3
    assert mesh.colours.max() == 1.0


def test_import_incorrect_built_in():
    with raises(ValueError):
        mio.import_builtin_asset("adskljasdlkajd.obj")


def test_json_landmarks_bunny():
    mesh = mio.import_builtin_asset("bunny.obj")
    assert "LJSON" in mesh.landmarks.group_labels
    lms = mesh.landmarks["LJSON"]
    labels = {"reye", "mouth", "nose", "leye"}
    assert len(labels - set(lms.labels)) == 0
    assert_allclose(lms.with_labels("leye").points, bunny_leye, atol=1e-7)
    assert_allclose(lms.with_labels("reye").points, bunny_reye, atol=1e-7)
    assert_allclose(lms.with_labels("nose").points, bunny_nose, atol=1e-7)
    assert_allclose(lms.with_labels("mouth").points, bunny_mouth, atol=1e-7)


def test_custom_landmark_logic_bunny():
    def f(path):
        lmark_dict = {
            "no_nose": path.with_name("bunny_no_nose.ljson"),
            "full_set": path.with_name("bunny.ljson"),
        }
        return menpo.io.input.resolve_from_paths(lmark_dict)

    mesh = mio.import_mesh(mio.data_path_to("bunny.obj"), landmark_resolver=f)
    assert "no_nose" in mesh.landmarks.group_labels
    lms = mesh.landmarks["no_nose"]
    labels = {"reye", "mouth", "leye"}
    assert len(set(lms.labels) - labels) == 0
    assert_allclose(lms.with_labels("leye").points, bunny_leye, atol=1e-7)
    assert_allclose(lms.with_labels("reye").points, bunny_reye, atol=1e-7)
    assert_allclose(lms.with_labels("mouth").points, bunny_mouth, atol=1e-7)

    assert "full_set" in mesh.landmarks.group_labels
    lms = mesh.landmarks["full_set"]
    labels = {"reye", "mouth", "nose", "leye"}
    assert len(set(lms.labels) - labels) == 0
    assert_allclose(lms.with_labels("leye").points, bunny_leye, atol=1e-7)
    assert_allclose(lms.with_labels("reye").points, bunny_reye, atol=1e-7)
    assert_allclose(lms.with_labels("nose").points, bunny_nose, atol=1e-7)
    assert_allclose(lms.with_labels("mouth").points, bunny_mouth, atol=1e-7)


def test_custom_landmark_logic_None_bunny():
    def f(mesh):
        return None

    mesh = mio.import_mesh(mio.data_path_to("bunny.obj"), landmark_resolver=f)
    assert mesh.landmarks.n_groups == 0


def test_json_landmarks_bunny_direct():
    lms = mio.import_landmark_file(mio.data_path_to("bunny.ljson"))["LJSON"]
    labels = {"reye", "mouth", "nose", "leye"}
    assert len(labels - set(lms.labels)) == 0
    assert_allclose(lms.with_labels("leye").points, bunny_leye, atol=1e-7)
    assert_allclose(lms.with_labels("reye").points, bunny_reye, atol=1e-7)
    assert_allclose(lms.with_labels("nose").points, bunny_nose, atol=1e-7)
    assert_allclose(lms.with_labels("mouth").points, bunny_mouth, atol=1e-7)


def test_ls_builtin_assets():
    assert set(mio.ls_builtin_assets()) == {
        "bunny.ljson",
        "bunny.obj",
        "bunny_no_nose.ljson",
        "james.jpg",
        "james.ljson",
        "james.obj.mtl",
        "james.obj",
        "template.ljson",
        "template.ply",
    }


def test_mesh_paths():
    ls = mio.mesh_paths(mio.data_dir_path())
    assert len(list(ls)) == 3


def test_import_landmark_files_wrong_path_raises_value_error():
    with raises(ValueError):
        list(mio.import_landmark_files("asldfjalkgjlaknglkajlekjaltknlaekstjlakj"))


def test_import_meshes_wrong_path_raises_value_error():
    with raises(ValueError):
        list(mio.import_meshes("asldfjalkgjlaknglkajlekjaltknlaekstjlakj"))


# ---- landmarks next to a mesh, PTS3, PLY float colours, WRL colours
from menpo.shape import ColouredTriMesh as _ColouredTriMesh

_LM3 = "# comment\n2 landmarks:\nNose tip\n1.0 2.0 3.0\nChin middle\n4.0 5.0 6.0\n"
_PTS3 = "version: 1\nn_points: 2\n{\n10.0 20.0 30.0\n40.0 50.0 60.0\n}\n"
_BND = "".join("{} {} {} {}\n".format(i, i + 0.1, i + 0.2, i + 0.3) for i in range(83))


@pytest.mark.parametrize(
    "suffix, text, group",
    [(".lm3", _LM3, "LM3"), (".pts3", _PTS3, "PTS"), (".bnd", _BND, "BND")],
)
def test_a_meshs_landmark_file_is_attached(tmp_path, suffix, text, group) -> None:
    # import_mesh read the landmark files it found with menpo's image landmark importers (it raised); import_meshes
    # did not look for them
    import menpo3d.io as m3io

    (tmp_path / "face.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (tmp_path / ("face" + suffix)).write_text(text)
    single = m3io.import_mesh(tmp_path / "face.obj")
    many = list(m3io.import_meshes(str(tmp_path / "*.obj")))[0]
    for mesh in (single, many):
        assert any(key.upper().startswith(group) for key in mesh.landmarks.keys()), (
            list(mesh.landmarks.keys())
        )


def test_pts3_landmarks_are_3d_as_written(tmp_path) -> None:
    import menpo3d.io as m3io

    (tmp_path / "l.pts3").write_text(_PTS3)
    landmarks = m3io.import_landmark_file(tmp_path / "l.pts3")["PTS"]
    np.testing.assert_allclose(landmarks.points, [[10, 20, 30], [40, 50, 60]])


def _ply(tmp_path, colour_type, colours) -> Any:
    import menpo3d.io as m3io

    rows = "\n".join(
        "{} {} 0 {}".format(x, y, " ".join(str(c) for c in col))
        for (x, y), col in zip([(0, 0), (1, 0), (0, 1)], colours)
    )
    text = (
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
        f"property {colour_type} red\nproperty {colour_type} green\nproperty {colour_type} blue\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        + rows
        + "\n3 0 1 2\n"
    )
    (tmp_path / "c.ply").write_text(text)
    return m3io.import_mesh(tmp_path / "c.ply", texture_resolver=None)


def test_ply_colours_are_in_zero_one_whatever_their_type(tmp_path) -> None:
    # float colours were cast to uint8 and then divided by 255: nearly black
    floats = _ply(tmp_path, "float", [[0.5, 0.25, 1.0]] * 3)
    np.testing.assert_allclose(floats.colours, [[0.5, 0.25, 1.0]] * 3)
    uchars = _ply(tmp_path, "uchar", [[255, 0, 51]] * 3)
    np.testing.assert_allclose(uchars.colours, [[1.0, 0.0, 0.2]] * 3)


_WRL_COLOURS = """#VRML V2.0 utf8
Shape { geometry IndexedFaceSet {
  coord Coordinate { point [ 0 0 0, 1 0 0, 0 1 0 ] }
  coordIndex [ 0 1 2 -1 ]
  color Color { color [ 1 0 0, 0 1 0, 0 0 1 ] }
  %s
} }
"""


def test_wrl_colours_follow_the_colour_index(tmp_path) -> None:
    import menpo3d.io as m3io

    (tmp_path / "c.wrl").write_text(_WRL_COLOURS % "colorIndex [ 2 1 0 -1 ]")
    mesh = m3io.import_mesh(tmp_path / "c.wrl")
    assert isinstance(mesh, _ColouredTriMesh)
    np.testing.assert_allclose(mesh.colours[:, :3], [[0, 0, 1], [0, 1, 0], [1, 0, 0]])


def test_wrl_per_face_colours_are_not_taken_as_per_vertex(tmp_path) -> None:
    import menpo3d.io as m3io

    (tmp_path / "f.wrl").write_text(
        (_WRL_COLOURS % "colorPerVertex FALSE").replace(
            "color [ 1 0 0, 0 1 0, 0 0 1 ]", "color [ 1 0 0 ]"
        )
    )
    with pytest.warns(UserWarning, match="per face"):
        mesh = m3io.import_mesh(tmp_path / "f.wrl")
    assert not isinstance(mesh, _ColouredTriMesh)
