from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scipy.io import loadmat
from menpo.model import PCAModel
from menpo.shape import TriMesh

if TYPE_CHECKING:
    from pathlib import Path


def lsfm_model_importer(filepath: Path | str, **kwargs: Any) -> PCAModel[TriMesh]:
    m = loadmat(str(filepath))
    mean = TriMesh(m["mean"].reshape([-1, 3]), trilist=m["trilist"])
    return PCAModel[TriMesh].init_from_components(
        m["components"].T, m["eigenvalues"].ravel(), mean, m["n_training_samples"], True
    )
