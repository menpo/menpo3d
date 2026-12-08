from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from menpo.shape.mesh.base import TriMesh
    from pathlib import Path

import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import menpo3d.io as m3io
from menpo.shape import PointCloud, TriMesh as _TriMesh
from menpo.shape.mesh.closest_point import ClosestPointLocator
from menpo.transform import AlignmentAffine, Rotation, UniformScale
from menpo.transform import Translation
from menpo3d.correspond import nicp, non_rigid_icp


def test_non_rigid_icp_moves_a_mesh_onto_a_translated_copy() -> None:
    # np.in1d, used to mask the landmarks and edges, is deprecated by NumPy 2
    source = m3io.import_builtin_asset.bunny_obj()
    target = Translation([0.01, 0.0, 0.0]).apply(source)
    result = non_rigid_icp(source, target, eps=1e-3)
    extent = np.ptp(target.points, axis=0).max()
    assert np.abs(result.points - target.points).max() < 0.05 * extent
    assert result.n_points == source.n_points


# ---- stdout_redirected: no closing of sys.stdout (it hung in a notebook)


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
    monkeypatch.setattr(nicp, "_CholeskyFactor", None)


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


class _FakeCholeskyFactor:
    # CHOLMOD's CholeskyFactor, densely: factorize(N, beta) then solve, recording the calls
    analyses: list[Any] = []

    def __init__(self, N) -> None:
        self.analyses.append(N.copy())
        self.betas: list[float] = []

    def factorize(self, N, beta=0.0):
        self.betas.append(beta)
        self.normal = N.toarray() + beta * np.eye(N.shape[0])
        return self

    def solve(self, rhs):
        return np.linalg.solve(self.normal, np.asarray(rhs))


@pytest.fixture
def fake_cholmod(monkeypatch) -> None:
    _FakeCholeskyFactor.analyses = []
    monkeypatch.setattr(nicp, "_CholeskyFactor", _FakeCholeskyFactor)


def test_spsolve_gives_the_damping_to_cholmod_as_beta(fake_cholmod) -> None:
    X, b = _rank_deficient_problem()
    cache = nicp.FactorCache()
    x = nicp.spsolve(X, b, damping=1e-3, cache=cache)
    assert cache._factor.betas == [1e-3]
    dense_X, dense_b = X.toarray(), b.toarray()
    np.testing.assert_allclose(
        x,
        np.linalg.solve(dense_X.T @ dense_X + 1e-3 * np.eye(3), dense_X.T @ dense_b),
        rtol=1e-6,
        atol=1e-8,
    )


def test_the_factor_cache_keeps_the_analysis_while_the_pattern_is_within_it(
    fake_cholmod,
) -> None:
    # NICP's data blocks vanish for vertices of no weight: the analysis covers the union, and the values are laid
    # on it with explicit zeros
    rs = np.random.RandomState(3)
    full = sp.csr_matrix(rs.randn(12, 4))
    fewer = sp.csr_matrix(
        np.where(np.arange(4) == 3, 0.0, rs.randn(12, 4))
    )  # column 3 empty: fewer entries
    fewer.eliminate_zeros()
    cache = nicp.FactorCache(cg_max_iters=0)  # factorise every system
    b = sp.csr_matrix(rs.randn(12, 2))
    nicp.spsolve(full, b, damping=1e-3, cache=cache)
    x = nicp.spsolve(fewer, b, damping=1e-3, cache=cache)
    assert cache.n_analyses == 1
    # what was factorised has the analysed pattern, and the values of the second system
    on_pattern = cache._factor.normal - 1e-3 * np.eye(4)
    dense = fewer.toarray()
    np.testing.assert_allclose(on_pattern, dense.T @ dense, atol=1e-12)
    np.testing.assert_allclose(
        x,
        np.linalg.solve(dense.T @ dense + 1e-3 * np.eye(4), dense.T @ b.toarray()),
        atol=1e-10,
    )
    # a system outside the pattern is analysed again, on the union
    cache2 = nicp.FactorCache(cg_max_iters=0)
    nicp.spsolve(fewer, b, damping=1e-3, cache=cache2)
    nicp.spsolve(full, b, damping=1e-3, cache=cache2)
    assert cache2.n_analyses == 2
    assert (_FakeCholeskyFactor.analyses[-1].toarray() != 0).all()


def test_non_rigid_icp_analyses_once_for_all_its_iterations(fake_cholmod) -> None:
    source = _grid(5, z=0.05)
    target = Translation([0.01, 0.0, 0.0]).apply(_grid(5))
    nicp.non_rigid_icp(source, target, stiffness_weights=[10, 5], damping=1e-6)
    assert len(_FakeCholeskyFactor.analyses) == 1


def test_non_rigid_icp_passes_the_damping_to_every_solve(monkeypatch, no_cholmod):
    seen = []
    real = nicp.spsolve
    monkeypatch.setattr(
        nicp,
        "spsolve",
        lambda X, b, damping=0.0, cache=None: (
            seen.append(damping) or real(X, b, damping, cache)
        ),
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
        # a flat source: the transforms' z column is the translation's, so the system is singular without damping
        non_rigid_icp(
            source,
            target,
            stiffness_weights=[10],
            damping=1e-6,
            generate_instances=True,
        )
    )
    np.testing.assert_array_equal(info["mask_edges"], ~expected_edge)
    assert info["prop_omitted_edges"] == pytest.approx(expected_edge.mean())
    # the edge constraint is not applied (it was found to be noisy): the
    # weights are the normals' only
    np.testing.assert_array_equal(info["mask_all"], info["mask_normals"])


def test_the_scipy_solve_is_the_general_one_on_a_mesh_shaped_system(no_cholmod) -> None:
    # factorised as symmetric (4.5x faster on a 53k-vertex template), the solution is the general LU's
    from scipy.sparse.linalg import spsolve as general_spsolve

    rs = np.random.RandomState(2)
    n = 300
    edges = np.array(
        [[i, i + 1] for i in range(n - 1)] + [[i, i + 10] for i in range(n - 10)]
    )
    m = len(edges)
    M = sp.csr_matrix(
        (
            np.r_[-np.ones(m), np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[edges[:, 0], edges[:, 1]]),
        ),
        shape=(m, n),
    )
    D = sp.csr_matrix(
        (
            np.c_[rs.randn(n, 3), np.ones(n)].ravel(),
            (np.repeat(np.arange(n), 4), np.arange(4 * n)),
        ),
        shape=(n, 4 * n),
    )
    X = sp.vstack([5.0 * sp.kron(M, sp.identity(4)), D]).tocsr()
    b = sp.csr_matrix(np.vstack([np.zeros((4 * m, 3)), rs.randn(n, 3)]))
    with pytest.warns(UserWarning, match="suitesparse"):
        x = nicp.spsolve(X, b)
    expected = general_spsolve((X.T @ X).tocsc(), (X.T @ b).toarray())
    np.testing.assert_allclose(x, expected, rtol=1e-8, atol=1e-10)


def test_a_singular_system_without_damping_raises(no_cholmod) -> None:
    X, b = _rank_deficient_problem()
    with pytest.warns(UserWarning, match="suitesparse"), pytest.raises(RuntimeError):
        nicp.spsolve(X, b)


def _nicp_like_system(weights: Any, alpha: float = 5.0) -> tuple[Any, Any]:
    # a chain of vertices: the stiffness of their affine transforms, and each vertex's weighted data row
    rs = np.random.RandomState(4)
    n = 60
    edges = np.array([[i, i + 1] for i in range(n - 1)])
    m = len(edges)
    M = sp.csr_matrix(
        (
            np.r_[-np.ones(m), np.ones(m)],
            (np.r_[np.arange(m), np.arange(m)], np.r_[edges[:, 0], edges[:, 1]]),
        ),
        shape=(m, n),
    )
    D = sp.csr_matrix(
        (
            np.c_[rs.randn(n, 3), np.ones(n)].ravel(),
            (np.repeat(np.arange(n), 4), np.arange(4 * n)),
        ),
        shape=(n, 4 * n),
    )
    X = sp.vstack([alpha * sp.kron(M, sp.identity(4)), sp.diags(weights) @ D]).tocsr()
    b = sp.csr_matrix(
        np.vstack([np.zeros((4 * m, 3)), rs.randn(n, 3) * weights[:, None]])
    )
    return X, b


def _direct(X: Any, b: Any, damping: float) -> Any:
    N = (X.T @ X).toarray() + damping * np.eye(X.shape[1])
    return np.linalg.solve(N, (X.T @ b).toarray())


def test_within_a_stage_the_cache_solves_by_preconditioned_conjugate_gradients(
    no_cholmod,
) -> None:
    # the weights of a few vertices change from one system to the next, as NICP's do within a stage
    rs = np.random.RandomState(5)
    weights = np.ones(60)
    cache = nicp.FactorCache()
    for _ in range(4):
        X, b = _nicp_like_system(weights)
        with pytest.warns(UserWarning, match="scikit-sparse"):
            x = nicp.spsolve(X, b, damping=1e-6, cache=cache)
        expected = _direct(X, b, 1e-6)
        np.testing.assert_allclose(x, expected, atol=1e-5 * np.abs(expected).max())
        weights = weights.copy()
        weights[rs.choice(60, 3, replace=False)] = rs.choice([0.0, 1.0], 3)
    assert cache.n_factorisations == 1 and cache.n_cg_solves == 3
    # a new stage factorises again
    cache.new_stage()
    with pytest.warns(UserWarning):
        nicp.spsolve(*_nicp_like_system(weights, alpha=0.5), damping=1e-6, cache=cache)
    assert cache.n_factorisations == 2


def test_the_cache_factorises_a_system_conjugate_gradients_does_not_solve_in_time(
    no_cholmod,
) -> None:
    cache = nicp.FactorCache(cg_max_iters=1)
    X, b = _nicp_like_system(np.ones(60), alpha=5.0)
    with pytest.warns(UserWarning):
        nicp.spsolve(X, b, damping=1e-6, cache=cache)
        # far from the factorised one: one iteration is not enough, and it is factorised
        X2, b2 = _nicp_like_system(
            np.where(np.arange(60) % 2 == 0, 1.0, 0.0), alpha=0.05
        )
        x = nicp.spsolve(X2, b2, damping=1e-6, cache=cache)
    assert cache.n_factorisations == 2 and cache.n_cg_solves == 0
    np.testing.assert_allclose(x, _direct(X2, b2, 1e-6), rtol=1e-8, atol=1e-10)


def _bumpy(n: int, height: float) -> Any:
    # not flat: a flat source leaves its transforms' z column undetermined, and conjugate gradients' small
    # residual then moves the solution in that direction
    from menpo.shape import TriMesh

    grid = _grid(n)
    x, y = grid.points[:, 0], grid.points[:, 1]
    z = height * np.cos(3 * x) * np.cos(2 * y)
    return TriMesh(np.column_stack([x, y, z]), grid.trilist)


def test_conjugate_gradients_does_not_change_the_fit(monkeypatch, no_cholmod) -> None:
    source = _bumpy(9, 0.05)
    target = Translation([0.02, 0.01, 0.0]).apply(_bumpy(9, 0.08))
    kwargs = dict(stiffness_weights=[10, 5, 2])
    with pytest.warns(UserWarning):
        with_cg = nicp.non_rigid_icp(source, target, **kwargs)
    monkeypatch.setattr(nicp.FactorCache, "__init__", _no_cg_init)
    with pytest.warns(UserWarning):
        without = nicp.non_rigid_icp(source, target, **kwargs)
    np.testing.assert_allclose(with_cg.points, without.points, atol=1e-6)
    assert with_cg.points.shape == source.points.shape


_real_init = nicp.FactorCache.__init__


def _no_cg_init(self: Any, cg_max_iters: int = 15, cg_rtol: float = 1e-6) -> None:
    _real_init(self, cg_max_iters=0, cg_rtol=cg_rtol)


# ---- NICP's options and its landmarks


def bumpy_sheet(n: int = 12, bump: float = 0.0) -> _TriMesh:
    grid = _TriMesh.init_2d_grid((n, n))
    xy = grid.points / (n - 1)
    z = 0.05 * np.sin(xy[:, 0] * 3) + bump * np.exp(-((xy - 0.5) ** 2).sum(axis=1) * 20)
    return _TriMesh(np.column_stack([xy, z]), trilist=grid.trilist)


def non_affine(source, result) -> float:
    aligned = AlignmentAffine(
        PointCloud(source.points), PointCloud(result.points)
    ).apply(PointCloud(source.points))
    return float(np.linalg.norm(aligned.points - result.points, axis=1).mean())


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
    # each landmark has its row of the system, with the vertex's coordinates, also two on one vertex
    source = with_landmarks(bumpy_sheet(6), [7, 7, 20, 30])
    target = with_landmarks(bumpy_sheet(6), [7, 8, 20, 30])
    systems = []
    real = nicp.spsolve
    monkeypatch.setattr(
        nicp,
        "spsolve",
        lambda A, b, damping=0.0, cache=None: (
            systems.append(A) or real(A, b, damping, cache)
        ),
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
    # a large damping holds the transforms at the identity: the source is left as it is
    source, target = bumpy_sheet(8), bumpy_sheet(8, bump=0.2)
    result = non_rigid_icp(source, target, stiffness_weights=[1.0], damping=1e6)
    np.testing.assert_allclose(result.points, source.points, atol=1e-3)


def test_active_non_rigid_icp_works_whatever_the_targets_frame(no_cholmod) -> None:
    # the iterate is projected onto the model in the model's frame, so a target in any frame is fitted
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


def test_a_source_wound_the_other_way_says_so(no_cholmod) -> None:
    # its normals point away from the target's: no vertex could be matched
    target = _grid(7, z=0.0)
    reversed_source = _TriMesh(target.points + [0.01, 0, 0.02], target.trilist[:, ::-1])
    with pytest.raises(ValueError, match="wind the other way"):
        non_rigid_icp(reversed_source, target, stiffness_weights=[10])
    # wound the same way, it fits
    same = _TriMesh(target.points + [0.01, 0, 0.02], target.trilist)
    with pytest.warns(UserWarning):
        non_rigid_icp(same, target, stiffness_weights=[10], damping=1e-6)


def test_non_rigid_icp_gives_the_nearest_point_search_its_workers(
    monkeypatch, no_cholmod
) -> None:
    seen = []
    real = ClosestPointLocator.from_trimesh.__func__

    def spy(cls, trimesh, workers=1):
        seen.append(workers)
        return real(cls, trimesh, workers=workers)

    monkeypatch.setattr(ClosestPointLocator, "from_trimesh", classmethod(spy))
    source = _grid(5, z=0.05)
    target = Translation([0.01, 0.0, 0.0]).apply(_grid(5, z=0.05))
    with pytest.warns(UserWarning):
        non_rigid_icp(source, target, stiffness_weights=[10], damping=1e-6, workers=3)
        non_rigid_icp(source, target, stiffness_weights=[10], damping=1e-6)
    assert seen == [3, -1]
