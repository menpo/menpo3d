from __future__ import annotations

from typing import Any, TYPE_CHECKING

from collections import OrderedDict
import numpy as np
from scipy.sparse import csr_matrix

from menpo.shape import PointCloud, LabelledPointUndirectedGraph

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from pathlib import Path


def pts_mesh_importer(
    filepath: Path, asset: Any = None, **kwargs: Any
) -> dict[str, PointCloud]:
    r"""
    Importer for the 3D PTS file format: the points between ``{`` and ``}``,
    one per line, as ``x y z``.

    The coordinates are kept as written: menpo's PTS importer, for 2D image
    landmarks, kept only the first two coordinates and subtracted 1 from them
    (PTS image landmarks are 1-based pixel indices; 3D coordinates are not).

    Landmark set label: PTS
    """
    with filepath.open("r") as f:
        lines = [line.strip() for line in f]
    start = next(i for i, line in enumerate(lines) if line.startswith("{")) + 1
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("}"))
    rows = [[float(v) for v in line.split()] for line in lines[start:end] if line]
    return {"PTS": PointCloud(np.array(rows, dtype=np.float64), copy=False)}


def lm3_importer(
    filepath: Path, asset: Any = None, **kwargs: Any
) -> LabelledPointUndirectedGraph:
    r"""
    Importer for the LM3 file format from the bosphorus dataset. This is a 3D
    landmark type and so it is assumed it only applies to meshes.

    Landmark set label: LM3

    Landmark labels:

    +------------------------+
    | label                  |
    +========================+
    | outer_left_eyebrow     |
    | middle_left_eyebrow    |
    | inner_left_eyebrow     |
    | inner_right_eyebrow    |
    | middle_right_eyebrow   |
    | outer_right_eyebrow    |
    | outer_left_eye_corner  |
    | inner_left_eye_corner  |
    | inner_right_eye_corner |
    | outer_right_eye_corner |
    | nose_saddle_left       |
    | nose_saddle_right      |
    | left_nose_peak         |
    | nose_tip               |
    | right_nose_peak        |
    | left_mouth_corner      |
    | upper_lip_outer_middle |
    | right_mouth_corner     |
    | upper_lip_inner_middle |
    | lower_lip_inner_middle |
    | lower_lip_outer_middle |
    | chin_middle            |
    +------------------------+

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    asset : `object`, optional
        An optional asset that may help with loading. This is unused for this
        implementation.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : :map:`LabelledPointUndirectedGraph`
        The landmarks including appropriate labels.
    """
    with open(str(filepath), "r") as f:
        landmarks = f.read()

    # Remove comments and blank lines
    landmark_text = [l for l in landmarks.splitlines() if (l.rstrip() and "#" not in l)]

    # First line says how many landmarks there are: 24 Landmarks
    # So pop it off the front
    num_points = int(landmark_text.pop(0).split()[0])
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    labels: list[str] = []

    # The lines then alternate between the labels and the coordinates
    for i in range(num_points * 2):
        if i % 2 == 0:  # label
            # Lowercase, remove spaces and replace with underscores
            l = landmark_text[i]
            l = "_".join(l.lower().split())
            labels.append(l)
        else:  # coordinate
            p = landmark_text[i].split()
            xs.append(float(p[0]))
            ys.append(float(p[1]))
            zs.append(float(p[2]))

    x_col = np.array(xs, dtype=np.float64).reshape((-1, 1))
    y_col = np.array(ys, dtype=np.float64).reshape((-1, 1))
    z_col = np.array(zs, dtype=np.float64).reshape((-1, 1))

    points = np.hstack([x_col, y_col, z_col])
    # Create the mask whereby there is one landmark per label
    # (identity matrix)
    identity = np.eye(num_points).astype(bool)
    masks = [np.squeeze(m) for m in np.vsplit(identity, num_points)]
    labels_to_masks = OrderedDict(zip(labels, masks))

    empty_adj_matrix = csr_matrix((num_points, num_points))
    return LabelledPointUndirectedGraph(points, empty_adj_matrix, labels_to_masks)


def lan_importer(filepath: Path, asset: Any = None, **kwargs: Any) -> PointCloud:
    r"""
    Importer for the LAN file format for the GOSH dataset. This is a 3D
    landmark type and so it is assumed it only applies to meshes.

    Landmark set label: LAN

    Note that the exact meaning of each landmark in this set varies,
    so all we can do is import all landmarks found under the label 'LAN'

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    asset : `object`, optional
        An optional asset that may help with loading. This is unused for this
        implementation.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : :map:`LandmarkGroup`
        The landmarks including appropriate labels if available.
    """
    with open(str(filepath), "r") as f:
        points = np.fromfile(f, dtype=np.float32)[3:].reshape([-1, 3]).astype(np.double)
    return PointCloud(points)


def bnd_importer(
    filepath: Path, asset: Any = None, **kwargs: Any
) -> LabelledPointUndirectedGraph:
    r"""
    Importer for the BND file format for the BU-3DFE dataset. This is a 3D
    landmark type and so it is assumed it only applies to meshes.

    Landmark set label: BND

    Landmark labels:

    +---------------+
    | label         |
    +===============+
    | left_eye      |
    | right_eye     |
    | left_eyebrow  |
    | right_eyebrow |
    | nose          |
    | mouth         |
    | chin          |
    +---------------+

    Parameters
    ----------
    filepath : `Path`
        Absolute filepath of the file.
    asset : `object`, optional
        An optional asset that may help with loading. This is unused for this
        implementation.
    \**kwargs : `dict`, optional
        Any other keyword arguments.

    Returns
    -------
    landmarks : :map:`LabelledPointUndirectedGraph`
        The landmarks including appropriate labels.
    """
    with open(str(filepath), "r") as f:
        text = f.read()

    # Remove blank lines
    landmark_text = [l.split() for l in text.splitlines() if l.rstrip()]

    n_points = len(landmark_text)
    points = np.zeros([n_points, 3])
    for i, l in enumerate(landmark_text):
        # Skip the first number as it's an index into the mesh
        points[i, :] = np.array(
            [float(l[1]), float(l[2]), float(l[3])], dtype=np.float64
        )
    labels_to_masks = OrderedDict(
        [
            ("left_eye", _indices_to_mask(n_points, np.arange(8))),
            ("right_eye", _indices_to_mask(n_points, np.arange(8, 16))),
            ("left_eyebrow", _indices_to_mask(n_points, np.arange(16, 26))),
            ("right_eyebrow", _indices_to_mask(n_points, np.arange(26, 36))),
            ("nose", _indices_to_mask(n_points, np.arange(36, 48))),
            ("mouth", _indices_to_mask(n_points, np.arange(48, 68))),
            ("chin", _indices_to_mask(n_points, np.arange(68, 83))),
        ]
    )
    empty_adj_matrix = csr_matrix((n_points, n_points))
    return LabelledPointUndirectedGraph(points, empty_adj_matrix, labels_to_masks)


def _indices_to_mask(n_points: int, indices: NDArray[Any]) -> NDArray[Any]:
    """
    Helper function to turn an array of indices in to a boolean mask.

    Parameters
    ----------
    n_points : `int`
        The total number of points for the mask
    indices : `int` `ndarray`
        An array of integers representing the `True` indices.

    Returns
    -------
    boolean_mask : `bool` `ndarray`
        The mask for the set of landmarks where each index from indices is set
        to `True` and the rest are `False`
    """
    mask = np.zeros(n_points, dtype=bool)
    mask[indices] = True
    return mask
