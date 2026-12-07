from __future__ import annotations

import menpo.io as mio
import menpo3d.io as m3dio
import numpy as np
from menpo3d.correspond import solve_pnp_landmarks


def test_solvepnp() -> None:
    template = m3dio.import_builtin_asset.template_ply()
    image = mio.import_builtin_asset.lenna_png()

    # The mean of 30 runs, with the principal point at the image's centre, ((W - 1) / 2, (H - 1) / 2). With
    # (W / 2, H / 2), as before, the translation was half a pixel sideways: 0.5 * z / f = 500 further along x and y
    expected = np.array(
        [
            [0.9192, 0.1052, 0.3795, -114.504],
            [0.0398, -0.9836, 0.1761, 28553.923],
            [0.3918, -0.1467, -0.9083, 513072.37],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    # Ransac is random and we can't control the seed so we do a fuzzy test
    model_view_t, _ = solve_pnp_landmarks(image, template, group="LJSON")
    actual = model_view_t.h_matrix
    np.testing.assert_allclose(actual[:3, :3], expected[:3, :3], atol=1e-2)
    # the translation is ~5e5 along the optical axis and varies by a few tens
    # between OpenCV versions and RANSAC runs: compare it relative to its size
    error = np.linalg.norm(actual[:3, 3] - expected[:3, 3])
    assert error / np.linalg.norm(expected[:3, 3]) < 1e-3
    np.testing.assert_array_equal(actual[3], expected[3])
