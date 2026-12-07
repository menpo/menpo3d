from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from menpo.shape.mesh.base import TriMesh
    from pathlib import Path

import numpy as np
import pytest

import menpo3d.io as m3io
from menpo.transform import Translation
from menpo3d.correspond import non_rigid_icp


def test_non_rigid_icp_moves_a_mesh_onto_a_translated_copy() -> None:
    # np.in1d, used to mask the landmarks and edges, is deprecated by NumPy 2
    source = m3io.import_builtin_asset.bunny_obj()
    target = Translation([0.01, 0.0, 0.0]).apply(source)
    result = non_rigid_icp(source, target, eps=1e-3)
    extent = np.ptp(target.points, axis=0).max()
    assert np.abs(result.points - target.points).max() < 0.05 * extent
    assert result.n_points == source.n_points


# ---- stdout_redirected: no closing of sys.stdout (it hung in a notebook)
import os
import sys

import scipy.sparse as sp
from menpo3d.correspond import nicp


def test_stdout_redirected_swallows_low_level_writes_and_never_closes_sys_stdout(
    capfd,
) -> None:
    stdout = sys.stdout
    with nicp.stdout_redirected():
        os.write(1, b"from C\n")  # what a C library does
        assert sys.stdout is stdout and not stdout.closed
    assert sys.stdout is stdout and not stdout.closed
    os.write(1, b"after, low level\n")
    out = capfd.readouterr().out
    assert "from C" not in out
    assert "after, low level" in out


def test_stdout_redirected_restores_stdout_when_the_block_raises(capfd) -> None:
    with pytest.raises(RuntimeError):
        with nicp.stdout_redirected():
            raise RuntimeError("boom")
    os.write(1, b"still works\n")
    assert "still works" in capfd.readouterr().out


def test_stdout_redirected_sends_the_output_to_a_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    with nicp.stdout_redirected(to=str(target)):
        os.write(1, b"into the file\n")
    assert "into the file" in target.read_text()


# ---- spsolve: the damping factor
def _rank_deficient_problem() -> tuple[Any, ...]:
    # the second column is the first one: X^T X is singular
    rs = np.random.RandomState(0)
    col = rs.randn(20)
    X = sp.csr_matrix(np.column_stack([col, col, rs.randn(20)]))
    b = sp.csr_matrix(rs.randn(20, 2))
    return X, b


@pytest.fixture
def no_cholmod(monkeypatch) -> None:
    monkeypatch.setattr(nicp, "_cholesky_AAt", None)


def test_spsolve_with_damping_solves_the_regularised_normal_equations(
    no_cholmod,
) -> None:
    X, b = _rank_deficient_problem()
    with pytest.warns(UserWarning, match="suitesparse"):
        x = nicp.spsolve(X, b, damping=1e-3)
    dense_X, dense_b = X.toarray(), b.toarray()
    expected = np.linalg.solve(
        dense_X.T @ dense_X + 1e-3 * np.eye(3), dense_X.T @ dense_b
    )
    np.testing.assert_allclose(x, expected, rtol=1e-6, atol=1e-8)


def test_spsolve_without_damping_is_the_plain_normal_equations(no_cholmod) -> None:
    rs = np.random.RandomState(1)
    X, b = sp.csr_matrix(rs.randn(30, 4)), sp.csr_matrix(rs.randn(30, 2))
    with pytest.warns(UserWarning, match="suitesparse"):
        x = nicp.spsolve(X, b)
    dense_X, dense_b = X.toarray(), b.toarray()
    np.testing.assert_allclose(
        x, np.linalg.lstsq(dense_X, dense_b, rcond=None)[0], atol=1e-8
    )


def test_spsolve_gives_the_damping_to_cholmod_as_beta(monkeypatch):
    calls = {}

    class Factor:
        def __init__(self, A, beta):
            self.A, self.beta = A, beta

        def __call__(self, rhs):
            # solves (A A^T + beta I) x = rhs, as CHOLMOD does
            n = self.A.shape[0]
            normal = (self.A @ self.A.T + self.beta * sp.identity(n)).tocsc()
            return sp.csr_matrix(
                np.linalg.solve(normal.toarray(), np.asarray(rhs.todense()))
            )

    def fake_cholesky_AAt(A, beta=0):
        calls["beta"] = beta
        return Factor(A, beta)

    monkeypatch.setattr(nicp, "_cholesky_AAt", fake_cholesky_AAt)
    X, b = _rank_deficient_problem()
    x = nicp.spsolve(X, b, damping=1e-3)
    assert calls["beta"] == 1e-3
    dense_X, dense_b = X.toarray(), b.toarray()
    np.testing.assert_allclose(
        x,
        np.linalg.solve(dense_X.T @ dense_X + 1e-3 * np.eye(3), dense_X.T @ dense_b),
        rtol=1e-6,
        atol=1e-8,
    )


def test_non_rigid_icp_passes_the_damping_to_every_solve(monkeypatch, no_cholmod):
    seen = []
    real = nicp.spsolve
    monkeypatch.setattr(
        nicp,
        "spsolve",
        lambda X, b, damping=0.0: seen.append(damping) or real(X, b, damping),
    )
    source = m3io.import_builtin_asset.bunny_obj()
    target = Translation([0.01, 0.0, 0.0]).apply(source)
    with pytest.warns(UserWarning):
        nicp.non_rigid_icp(source, target, stiffness_weights=[10, 5], damping=1e-6)
    assert len(seen) >= 2 and set(seen) == {1e-6}
    seen.clear()
    with pytest.warns(UserWarning):
        nicp.non_rigid_icp(source, target, stiffness_weights=[10, 5])
    assert len(seen) >= 2 and set(seen) == {0.0}


def test_stdout_redirected_in_a_fresh_process_swallows_python_prints_too() -> None:
    import subprocess

    code = (
        "import sys\n"
        "from menpo3d.correspond import nicp\n"
        "with nicp.stdout_redirected():\n"
        "    print('hidden')\n"
        "    sys.stdout.write('hidden too\\n')\n"
        "print('shown')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "shown\n"


def test_flushing_the_c_library_never_raises(monkeypatch) -> None:
    # whatever the platform, a C library that can not be found or loaded is
    # nothing to flush, not an error (CDLL(None) is a TypeError on Windows)
    import ctypes

    def cannot_load(name):
        raise TypeError("LoadLibrary() argument 1 must be str, not None")

    monkeypatch.setattr(ctypes, "CDLL", cannot_load)
    nicp._flush_all_stdout()
    monkeypatch.setattr(
        ctypes, "CDLL", lambda name: (_ for _ in ()).throw(OSError(name))
    )
    nicp._flush_all_stdout()


# ---- the edge mask: which nearest triangles of the *target* are on its boundary
def _grid(n, z: float = 0.0):
    # a flat n x n grid with its centre at the origin and a bounding box
    # diagonal of 1, so NICP's own normalisation (centre, scale to a diagonal of
    # 1) changes nothing and the points it sees are these ones
    from menpo.shape import TriMesh

    mesh = TriMesh.init_2d_grid((n, n))
    xy = mesh.points - mesh.points.mean(axis=0)
    xy = xy / np.sqrt((np.ptp(xy, axis=0) ** 2).sum())
    return TriMesh(np.column_stack([xy, np.full(len(xy), z)]), mesh.trilist, copy=False)


def test_the_edge_mask_is_about_the_boundary_triangles_of_the_target() -> None:
    from menpo.shape.mesh.closest_point import ClosestPointLocator

    # a 7 x 7 source over a 5 x 5 target: different triangulations, so a mask
    # taken from the source's triangles would be wrong for the target's
    target = _grid(5)
    source = _grid(7, z=0.05)
    nearest_tri = ClosestPointLocator.from_trimesh(target)(source.points)[1]
    expected_edge = target.boundary_tri_index()[nearest_tri]
    assert expected_edge.any() and not expected_edge.all()  # a real test

    _, info = next(
        non_rigid_icp(source, target, stiffness_weights=[10], generate_instances=True)
    )
    np.testing.assert_array_equal(info["mask_edges"], ~expected_edge)
    assert info["prop_omitted_edges"] == pytest.approx(expected_edge.mean())
    # the edge constraint is not applied (it was found to be noisy): the
    # weights are the normals' only
    np.testing.assert_array_equal(info["mask_all"], info["mask_normals"])


# ---- the formulation and its options (Amberg et al., "Optimal Step Nonrigid ICP Algorithms for Surface
# Registration", CVPR 2007)
from menpo.shape import PointCloud, TriMesh as _TriMesh
from menpo.transform import AlignmentAffine, Rotation, UniformScale


def bumpy_sheet(n: int = 12, bump: float = 0.0) -> _TriMesh:
    grid = _TriMesh.init_2d_grid((n, n))
    xy = grid.points / (n - 1)
    z = 0.05 * np.sin(xy[:, 0] * 3) + bump * np.exp(-((xy - 0.5) ** 2).sum(axis=1) * 20)
    return _TriMesh(np.column_stack([xy, z]), trilist=grid.trilist)


def paper_nicp(source, target, alphas, eps=1e-3, max_iters=200):
    # an independent implementation: absolute transforms of the source's own vertices, menpo3d's normalisation
    # and its correspondence rule (nearest point, normals agreeing to 0.9)
    from menpo.shape.mesh.closest_point import ClosestPointLocator

    c = source.centre()
    s = 1 / np.sqrt((source.range() ** 2).sum())
    P = (source.points - c) * s
    T = _TriMesh((target.points - c) * s, target.trilist)
    locate, target_normals = ClosestPointLocator.from_trimesh(T), T.tri_normals()
    n = len(P)
    edges = source.unique_edge_indices()
    m = len(edges)
    M = sp.csr_matrix(
        (
            np.r_[-np.ones(m), np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[edges[:, 0], edges[:, 1]]),
        ),
        shape=(m, n),
    )
    MG = sp.kron(M, sp.identity(4))
    D = sp.csr_matrix(
        (np.c_[P, np.ones(n)].ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))),
        shape=(n, 4 * n),
    )
    X = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    for a in alphas:
        for _ in range(max_iters):
            v = D @ X
            U, tri = locate(v)
            w = (
                (
                    _TriMesh(v, source.trilist).vertex_normals() * target_normals[tri]
                ).sum(1)
                > 0.9
            ).astype(float)
            A = sp.vstack([a * MG, sp.diags(w) @ D]).tocsc()
            B = np.vstack([np.zeros((MG.shape[0], 3)), U * w[:, None]])
            X_new = sp.linalg.spsolve((A.T @ A).tocsc(), A.T @ B)
            step = np.linalg.norm(X_new - X) / np.sqrt(X.size)
            X = X_new
            if step < eps:
                break
    return (D @ X) / s + c


def non_affine(source, result) -> float:
    aligned = AlignmentAffine(
        PointCloud(source.points), PointCloud(result.points)
    ).apply(PointCloud(source.points))
    return float(np.linalg.norm(aligned.points - result.points, axis=1).mean())


def test_non_rigid_icp_is_amberg_et_al(no_cholmod) -> None:
    import scipy.sparse.linalg  # noqa: F401

    source, target = bumpy_sheet(), bumpy_sheet(bump=0.15)
    alphas = [50, 5, 0.5]
    result = non_rigid_icp(source, target, stiffness_weights=alphas)
    np.testing.assert_allclose(
        result.points, paper_nicp(source, target, alphas), atol=1e-6
    )


def test_the_stiffness_limits_the_deformation_at_convergence(no_cholmod) -> None:
    # stiff: close to an affine map of the source; supple: onto the bump. (Rebuilding the system from the current
    # deformation, the stiffness only limited each step: run to convergence, both fitted the bump.)
    source, target = bumpy_sheet(), bumpy_sheet(bump=0.15)
    stiff = non_rigid_icp(source, target, stiffness_weights=[5.0], eps=1e-6)
    supple = non_rigid_icp(source, target, stiffness_weights=[0.5], eps=1e-6)
    assert non_affine(source, stiff) < 0.25 * non_affine(source, supple)


def test_a_vertex_in_no_triangle_does_not_break_the_system(no_cholmod) -> None:
    source = bumpy_sheet(6)
    lonely = _TriMesh(
        np.vstack([source.points, [[0.5, 0.5, 1.0]]]), trilist=source.trilist
    )
    # nothing constrains its transform: damping (towards the identity) keeps it where it is
    result = non_rigid_icp(
        lonely, bumpy_sheet(6, bump=0.1), stiffness_weights=[10, 1], damping=1e-6
    )
    assert result.n_points == lonely.n_points
    np.testing.assert_allclose(result.points[-1], lonely.points[-1], atol=1e-3)


def with_landmarks(mesh, vertices, points=None):
    mesh = mesh.copy()
    mesh.landmarks["L"] = PointCloud(
        mesh.points[vertices] if points is None else points
    )
    return mesh


def test_two_landmarks_on_one_vertex_both_count(monkeypatch, no_cholmod) -> None:
    # each landmark has its row of the system, with the vertex's coordinates (the second of two on one vertex had
    # an empty row)
    source = with_landmarks(bumpy_sheet(6), [7, 7, 20, 30])
    target = with_landmarks(bumpy_sheet(6), [7, 8, 20, 30])
    systems = []
    real = nicp.spsolve
    monkeypatch.setattr(
        nicp,
        "spsolve",
        lambda A, b, damping=0.0: systems.append(A) or real(A, b, damping),
    )
    non_rigid_icp(
        source, target, landmark_group="L", stiffness_weights=[10], landmark_weights=[1]
    )
    landmark_rows = systems[0][-4:].toarray()
    assert (np.count_nonzero(landmark_rows, axis=1) == 4).all()
    np.testing.assert_allclose(landmark_rows[0], landmark_rows[1])


def test_the_landmark_error_is_the_mean_distance_in_the_targets_units(
    no_cholmod,
) -> None:
    source = with_landmarks(bumpy_sheet(8), [3, 20, 40, 60])
    target = UniformScale(7.0, 3).apply(
        with_landmarks(bumpy_sheet(8, bump=0.1), [3, 20, 40, 60])
    )
    for result, info in non_rigid_icp(
        source,
        target,
        landmark_group="L",
        stiffness_weights=[10, 1],
        landmark_weights=[1, 0],
        generate_instances=True,
    ):
        expected = np.linalg.norm(
            result.landmarks["L"].points - target.landmarks["L"].points, axis=1
        ).mean()
        assert info["lm_err"] == pytest.approx(expected, rel=1e-9)


def test_excluding_the_boundary_leaves_what_the_target_does_not_cover(
    no_cholmod,
) -> None:
    # the target covers half of the source: with the boundary excluded the other half is not dragged onto the
    # target's edge
    source = bumpy_sheet(14)
    half = source.points[:, 0] <= 0.5
    keep = half[source.trilist].all(axis=1)
    target = _TriMesh(source.points, trilist=source.trilist[keep]).from_mask(half)
    uncovered = source.points[:, 0] > 0.75
    moved = {}
    for exclude in (False, True):
        result = non_rigid_icp(
            source, target, stiffness_weights=[10, 2], exclude_boundary=exclude
        )
        moved[exclude] = np.linalg.norm(
            result.points[uncovered] - source.points[uncovered], axis=1
        ).mean()
    assert moved[True] < 0.25 * moved[False]


def test_damping_holds_the_source_undeformed(no_cholmod) -> None:
    # towards the identity (it pulled the transforms towards zero, collapsing the source)
    source, target = bumpy_sheet(8), bumpy_sheet(8, bump=0.2)
    result = non_rigid_icp(source, target, stiffness_weights=[1.0], damping=1e6)
    np.testing.assert_allclose(result.points, source.points, atol=1e-3)


def test_active_non_rigid_icp_works_whatever_the_targets_frame(no_cholmod) -> None:
    # the iterate was projected onto the model in the target's frame: right only for a target already in the model's
    from menpo.model import PCAModel

    from menpo3d.correspond.nicp import active_non_rigid_icp

    rng = np.random.RandomState(0)
    meshes = [bumpy_sheet(10, bump=b) for b in rng.uniform(-0.2, 0.2, 8)]
    model = PCAModel(meshes)
    # landmarks give NICP its first, similarity alignment (without one no NICP fits a target this far off)
    vertices = [0, 9, 45, 54, 90, 99]
    truth = with_landmarks(bumpy_sheet(10, bump=0.12), vertices)
    turn = Rotation.init_from_3d_ccw_angle_around_y(30).compose_before(
        UniformScale(10.0, 3)
    )
    target = turn.apply(truth)
    result = active_non_rigid_icp(
        model,
        target,
        landmark_group="L",
        model_mean_landmarks=PointCloud(model.mean().points[vertices]),
        stiffness_weights=[10, 2, 0.5],
        landmark_weights=[1, 0.5, 0],
    )
    extent = np.linalg.norm(target.range())
    assert np.linalg.norm(result.points - target.points, axis=1).mean() < 0.01 * extent
