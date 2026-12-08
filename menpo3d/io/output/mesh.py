from __future__ import annotations

import warnings
from typing import Any, TYPE_CHECKING

import numpy as np

from menpo.io.output.base import _enforce_only_paths_supported
from menpo.shape.mesh import ColouredTriMesh, TexturedTriMesh

if TYPE_CHECKING:
    from menpo.shape.mesh.base import TriMesh
    from numpy.typing import NDArray
    from pathlib import Path
    from typing import BinaryIO


def obj_exporter(mesh: TriMesh, file_handle: BinaryIO, **kwargs: Any) -> None:
    r"""
    Given a file handle to write in to (which should act like a Python `file`
    object), write out the mesh data. No value is returned.

    Note that this does not save out textures of textured images, and so should
    not be used in isolation.

    Parameters
    ----------
    file_handle : `str`
        The full path where the obj will be saved out.
    mesh : :map:`TriMesh`
        Any subclass of :map:`TriMesh`. If :map:`TexturedTriMesh` texture
        coordinates will be saved out. A :map:`ColouredTriMesh`'s colours are
        not (OBJ has no standard per-vertex colour): a warning says so, and PLY
        keeps them.
    """
    if isinstance(mesh, ColouredTriMesh):
        warnings.warn(
            "OBJ has no standard per-vertex colour: the mesh's colours are not "
            "exported (PLY keeps them)"
        )
    for v in mesh.points:
        file_handle.write("v {} {} {}\n".format(*v).encode("utf-8"))
    file_handle.write(b"\n")
    if isinstance(mesh, TexturedTriMesh):
        for tc in mesh.tcoords.points:
            file_handle.write("vt {} {}\n".format(*tc).encode("utf-8"))
        file_handle.write(b"\n")
        # triangulation of points and tcoords is identical
        for t in mesh.trilist + 1:
            file_handle.write("f {0}/{0} {1}/{1} {2}/{2}\n".format(*t).encode("utf-8"))
    else:
        # no tcoords - so triangulation is straight forward
        for t in mesh.trilist + 1:
            file_handle.write("f {} {} {}\n".format(*t).encode("utf-8"))


def ply_exporter(
    mesh: TriMesh, file_path: Path | str, binary: bool = False, **kwargs: Any
) -> None:
    r"""
    Given a file path to write in to write out the mesh data.
    No value is returned. Only file paths are supported and if a file handle
    is passed it will be ignored and a warning will be raised.

    Note that this does not save out textures of textured images, and so should
    not be used in isolation.

    Parameters
    ----------
    file_path : `str`
        The full path where the obj will be saved out.
    mesh : :map:`TriMesh`
        Any subclass of :map:`TriMesh`. If :map:`TexturedTriMesh` texture
        coordinates will be saved out. A :map:`ColouredTriMesh`'s colours (in
        [0, 1]) are saved out as 8-bit ``red``, ``green``, ``blue`` (and
        ``alpha`` for four channels; one channel is grey, written as all
        three).
    binary: `bool`, optional
        Specify whether to format output in binary or ascii, defaults to False
    """
    file_path = _enforce_only_paths_supported(file_path, "PLY")

    # float32 vertex data, matching what the previous (VTK based) writer produced
    columns: list[NDArray[Any]] = [mesh.points.astype(np.float32)]
    names = ["x", "y", "z"]
    if isinstance(mesh, TexturedTriMesh):
        columns.append(mesh.tcoords.points.astype(np.float32))
        names += ["u", "v"]
    vertices = np.hstack(columns)
    colours: NDArray[np.uint8] | None = None
    if isinstance(mesh, ColouredTriMesh):
        c = np.asarray(mesh.colours, dtype=np.float64)
        c = np.repeat(c, 3, axis=1) if c.shape[1] == 1 else c
        if c.shape[1] not in (3, 4):
            raise ValueError(
                f"PLY colours are grey, RGB or RGBA: the mesh has {c.shape[1]} channels"
            )
        colours = np.rint(np.clip(c, 0, 1) * 255).astype(np.uint8)
    trilist = np.asarray(mesh.trilist, dtype=np.int32)

    header = ["ply"]
    header.append("format binary_little_endian 1.0" if binary else "format ascii 1.0")
    header.append("comment menpo3d generated PLY File")
    header.append("element vertex {}".format(len(vertices)))
    header += ["property float {}".format(name) for name in names]
    if colours is not None:
        header += [
            "property uchar {}".format(name)
            for name in ("red", "green", "blue", "alpha")[: colours.shape[1]]
        ]
    header.append("element face {}".format(len(trilist)))
    header.append("property list uchar int vertex_indices")
    header.append("end_header")

    with open(str(file_path), "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        if binary:
            if colours is None:
                f.write(vertices.astype("<f4").tobytes())
            else:
                rows = np.empty(
                    len(vertices),
                    dtype=[
                        ("v", "<f4", (vertices.shape[1],)),
                        ("c", "u1", (colours.shape[1],)),
                    ],
                )
                rows["v"], rows["c"] = vertices, colours
                f.write(rows.tobytes())
            faces = np.empty(len(trilist), dtype=[("n", "u1"), ("i", "<i4", (3,))])
            faces["n"] = 3
            faces["i"] = trilist
            f.write(faces.tobytes())
        else:
            if colours is None:
                np.savetxt(f, vertices, fmt="%.9g")
            else:
                for v, c in zip(vertices.tolist(), colours.tolist()):
                    f.write(
                        (
                            " ".join(f"{x:.9g}" for x in v)
                            + " "
                            + " ".join(str(int(x)) for x in c)
                            + "\n"
                        ).encode("ascii")
                    )
            np.savetxt(f, np.hstack([np.full((len(trilist), 1), 3), trilist]), fmt="%d")
