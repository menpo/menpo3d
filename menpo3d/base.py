from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from pathlib import Path

    from menpo.shape import TriMesh

import os
from pathlib import Path

#: Any kind of TriMesh: what NICP deforms and gives back, and the instances of the shape model of a morphable model
#: (a model built from coloured or textured meshes is a PCAModel[ColouredTriMesh] or a PCAModel[TexturedTriMesh]).
MeshT = TypeVar("MeshT", bound="TriMesh")


def menpo3d_src_dir_path() -> Path:
    r"""The path to the top of the menpo3d Python package.

    Useful for locating where the data folder is stored.

    Returns
    -------
    path : str
        The full path to the top of the Menpo3d package
    """
    return Path(os.path.abspath(__file__)).parent
