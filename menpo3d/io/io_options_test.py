from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import warnings

import pytest
from menpo.shape import TexturedTriMesh, TriMesh

import menpo3d.io as m3io


@pytest.fixture
def textured_ply(tmp_path: Path) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mesh = m3io.import_builtin_asset.james_obj()
    m3io.export_textured_mesh(mesh, tmp_path / "james.ply")
    return tmp_path


def test_export_textured_mesh_passes_the_exporter_options_on(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mesh = m3io.import_builtin_asset.james_obj()
    m3io.export_textured_mesh(mesh, tmp_path / "ascii.ply")
    m3io.export_textured_mesh(mesh, tmp_path / "binary.ply", binary=True)
    assert b"format ascii" in (tmp_path / "ascii.ply").read_bytes()[:100]
    assert b"format binary" in (tmp_path / "binary.ply").read_bytes()[:100]


def test_import_meshes_loads_the_texture_like_import_mesh(textured_ply: Path) -> None:
    pattern = str(textured_ply / "*.ply")
    assert isinstance(m3io.import_mesh(textured_ply / "james.ply"), TexturedTriMesh)
    assert isinstance(m3io.import_meshes(pattern)[0], TexturedTriMesh)


def test_import_meshes_without_textures_gives_plain_meshes(textured_ply: Path) -> None:
    mesh = m3io.import_meshes(str(textured_ply / "*.ply"), textures=False)[0]
    assert type(mesh) is TriMesh
