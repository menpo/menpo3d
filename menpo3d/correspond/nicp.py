from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING, TextIO, overload

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence
    from menpo.model import PCAModel
    from menpo.shape import LabelledPointUndirectedGraph
    from numpy.typing import NDArray

import os
import sys
import warnings
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
from menpo.shape import TriMesh, PointCloud
from menpo.transform import Similarity, Translation, UniformScale, AlignmentSimilarity
from menpo3d.morphablemodel.shapemodel import ShapeModel
from menpo3d.base import MeshT
from menpo.shape.mesh.closest_point import ClosestPointLocator

# scikit-sparse >= 0.5 (CHOLMOD): CholeskyFactor keeps its symbolic analysis to refactorise
_CholeskyFactor: Any
try:
    from sksparse import cholmod as _cholmod  # type: ignore[import-not-found,import-untyped,unused-ignore]

    _CholeskyFactor = _cholmod.CholeskyFactor
except ImportError:
    _CholeskyFactor = None


def _flush_all_stdout() -> None:
    # what was written is in the buffers of Python's streams and of the C
    # library (what CHOLMOD / METIS print): flush them while the descriptor
    # still points where it should, or it comes out after the redirection ended
    streams: tuple[TextIO | None, ...] = (sys.stdout, sys.__stdout__)
    for stream in streams:
        try:
            if stream is not None:  # sys.__stdout__ is None without a console
                stream.flush()
        except (AttributeError, ValueError):
            pass
    try:
        import ctypes

        # CDLL(None) is the C library of the process on Unix; on Windows it is
        # the universal C runtime (CDLL(None) raises a TypeError there)
        ctypes.CDLL("ucrtbase" if sys.platform == "win32" else None).fflush(None)
    except (OSError, AttributeError, TypeError):
        # no C library to flush: nothing that C code printed is buffered
        pass


@contextmanager
def stdout_redirected(to: str = os.devnull) -> Generator[None, None, None]:
    r"""
    Sends what low-level code writes to the standard output of the process
    (file descriptor 1, e.g. the prints of a C library) to ``to`` while the
    block runs, and puts it back afterwards.

    ``sys.stdout`` is never closed or replaced, so this also works where it is
    not a plain file, such as a Jupyter notebook (closing it used to hang
    there). It is the descriptor that C code writes to that is redirected,
    which is not always the one of ``sys.stdout``.

    import os

    with stdout_redirected(to=filename):
        print("from Python")
        os.system("echo non-Python applications are also supported")
    """
    fd = 1  # what C's stdout writes to
    _flush_all_stdout()
    saved = os.dup(fd)
    try:
        with open(to, "w") as file:
            os.dup2(file.fileno(), fd)  # fd writes to 'to'
            try:
                yield  # allow code to be run with the redirected stdout
            finally:
                _flush_all_stdout()
    finally:
        os.dup2(saved, fd)  # restore
        os.close(saved)


class FactorCache:
    r"""
    CHOLMOD's analysis of the normal equations, kept across the solves of a
    sequence of systems with the same sparsity, such as NICP's iterations.

    The analysis (the fill-reducing ordering and the factor's structure) is a
    third of a factorisation. It is reused while each system's pattern is within
    the one analysed: a system is laid on that pattern, with explicit zeros
    where it has no entry (e.g. the data blocks of vertices with no weight), so
    that CHOLMOD refactorises it with the supernodal method. A system with an
    entry outside it is analysed again, on the union of the two patterns.

    Between factorisations, :meth:`solve` solves a system by conjugate gradients
    preconditioned with the last factor, from the last solution: within one of
    NICP's stiffness stages consecutive systems differ only in the data weights
    and the nearest points, and it converges in a few iterations (a solve each
    with the factor, instead of a factorisation). If it has not converged in
    ``cg_max_iters`` the system is factorised. :meth:`new_stage` forgets the
    factor, for a system that differs more (a new stiffness).

    Parameters
    ----------
    cg_max_iters : `int`, optional
        The most conjugate gradient iterations before factorising instead
        (``0``: always factorise).
    cg_rtol : `float`, optional
        Conjugate gradients stops when each column's residual is below this
        times its right-hand side.
    """

    def __init__(self, cg_max_iters: int = 15, cg_rtol: float = 1e-6) -> None:
        self._factor: Any = None
        self._pattern: sp.csc_matrix | None = None  # canonical: sorted, no duplicates
        self._keys: NDArray[Any] = np.empty(0, dtype=np.int64)
        self.n_analyses = 0
        self.cg_max_iters = cg_max_iters
        self.cg_rtol = cg_rtol
        # the factor of the last factorised system and the last solution, for conjugate gradients
        self._preconditioner: Any = None
        self._last_solution: NDArray[Any] | None = None
        self.n_factorisations = 0
        self.n_cg_solves = 0

    def new_stage(self) -> None:
        r"""Factorise the next system (it differs too much for the last factor)."""
        self._preconditioner = None
        self._last_solution = None

    def _conjugate_gradients(
        self, N: sp.csc_matrix, rhs: NDArray[Any], damping: float
    ) -> NDArray[Any] | None:
        # every column at once, each with its own step sizes; None if it does not converge
        assert self._last_solution is not None
        precondition = self._preconditioner.solve

        def apply(V: NDArray[Any]) -> NDArray[Any]:
            return np.asarray(N @ V) + damping * V

        X = self._last_solution.copy()
        R = rhs - apply(X)
        Z = np.asarray(precondition(R))
        P = Z.copy()
        rz = (R * Z).sum(axis=0)
        tolerance = self.cg_rtol * np.linalg.norm(rhs, axis=0)
        for _ in range(self.cg_max_iters):
            AP = apply(P)
            alpha = rz / (P * AP).sum(axis=0)
            X += alpha * P
            R -= alpha * AP
            if np.all(np.linalg.norm(R, axis=0) <= tolerance):
                return X
            Z = np.asarray(precondition(R))
            rz_new = (R * Z).sum(axis=0)
            P = Z + (rz_new / rz) * P
            rz = rz_new
        return None

    def solve(
        self, N: sp.spmatrix, rhs: NDArray[Any], damping: float = 0.0
    ) -> NDArray[Any]:
        r"""The solution of ``(N + damping * I) x = rhs``, for ``N`` symmetric positive definite."""
        N = sp.csc_matrix(N)
        if self._preconditioner is not None and self.cg_max_iters > 0:
            x = self._conjugate_gradients(N, rhs, damping)
            if x is not None:
                self.n_cg_solves += 1
                self._last_solution = x
                return x
        if _CholeskyFactor is not None:
            factor = self.factorise(N, damping)
            # a later factorisation refactorises this factor in place: conjugate gradients uses it until then
        else:
            factor = _superlu(N, damping)
        self.n_factorisations += 1
        x = np.asarray(factor.solve(rhs))
        self._preconditioner, self._last_solution = factor, x
        return x

    @staticmethod
    def _keys_of(N: sp.csc_matrix) -> NDArray[Any]:
        # each entry's position in column-major order: sorted for a canonical matrix
        columns = np.repeat(np.arange(N.shape[1], dtype=np.int64), np.diff(N.indptr))
        return columns * N.shape[0] + N.indices

    def _positions(self, N: sp.csc_matrix) -> NDArray[Any] | None:
        # where N's entries are in the analysed pattern, or None if one is outside it
        if self._pattern is None or self._pattern.shape != N.shape:
            return None
        keys = self._keys_of(N)
        pos = np.minimum(np.searchsorted(self._keys, keys), len(self._keys) - 1)
        return pos if np.array_equal(self._keys[pos], keys) else None

    def cover(self, X: sp.csc_matrix) -> None:
        r"""Analyse the pattern of ``X^T X`` (with the diagonal), whatever the values.

        For the structure of every system to come (e.g. with all its weights
        nonzero), so that a sequence is analysed once.
        """
        ones = X.copy()
        ones.data[:] = 1.0
        self._analyse((ones.T @ ones).tocsc())

    def _analyse(self, N: sp.csc_matrix) -> None:
        # analyse N's pattern, with the diagonal and the pattern analysed before (of the same shape)
        pattern = sp.csc_matrix(
            (np.ones(N.nnz), N.indices, N.indptr), shape=N.shape
        ) + sp.identity(N.shape[0], format="csc")
        if self._pattern is not None and self._pattern.shape == N.shape:
            pattern = pattern + self._pattern
        pattern = sp.csc_matrix(pattern)
        pattern.sum_duplicates()
        pattern.data[:] = 1.0
        self._pattern, self._keys = pattern, self._keys_of(pattern)
        with stdout_redirected():  # METIS prints
            self._factor = _CholeskyFactor(pattern)
        self.n_analyses += 1

    def factorise(self, N: sp.spmatrix, damping: float = 0.0) -> Any:
        r"""The factor of ``N + damping * I``, for ``N`` symmetric positive definite."""
        N = sp.csc_matrix(N)
        N.sum_duplicates()  # also sorts the indices
        pos = self._positions(N)
        if pos is None:
            self._analyse(N)
            pos = self._positions(N)
            assert pos is not None
        assert self._pattern is not None
        data = np.zeros(len(self._keys))
        data[pos] = N.data
        on_pattern = sp.csc_matrix(
            (data, self._pattern.indices, self._pattern.indptr), shape=N.shape
        )
        self._factor.factorize(on_pattern, beta=damping)
        return self._factor


def spsolve(
    sparse_X: sp.csr_matrix,
    dense_b: sp.csr_matrix,
    damping: float = 0.0,
    cache: FactorCache | None = None,
) -> NDArray[Any]:
    r"""
    Solves the least squares problem ``min |X x - b|`` through its normal
    equations ``(X^T X + damping * I) x = X^T b``.

    ``damping`` is added to the diagonal of ``X^T X``. With ``0.0`` (the
    default) the equations are solved as they are; ``X^T X`` is not invertible
    when X does not have a full rank (e.g. many vertices have a data weight of
    0), and then a small positive value (``1e-6``) makes it so. (Without it,
    the solvers then raise: scikit-sparse's ``CholmodNotPositiveDefiniteError``,
    scipy's ``RuntimeError``.)

    A ``cache`` keeps CHOLMOD's analysis for the next system of the same
    sparsity, and solves the next systems by preconditioned conjugate gradients
    until :meth:`FactorCache.new_stage` (see :class:`FactorCache`).
    """
    rhs = np.asarray(sp.csr_matrix(sparse_X.T.dot(dense_b)).toarray(), dtype=np.float64)
    if _CholeskyFactor is None:
        warnings.warn(
            "scikit-sparse (>= 0.5, with suitesparse) is not installed - NICP will "
            "run considerably slower. If possible install it."
        )
    if cache is None:
        cache = FactorCache(cg_max_iters=0)
    return cache.solve(sparse_X.T.dot(sparse_X), rhs, damping)


def _superlu(N: sp.csc_matrix, damping: float) -> Any:
    # scipy's fallback. The normal equations are symmetric positive definite: factorise them as such, with a
    # symmetric fill-reducing ordering and no pivoting. spsolve's general LU (COLAMD ordering, partial pivoting) was
    # 4.5x slower on a 53k-vertex template (39 s a solve against 8.5 s), for the same solution to 1e-10.
    from scipy.sparse.linalg import splu

    if damping:
        N = sp.csc_matrix(N + damping * sp.identity(N.shape[0], format="csc"))
    return splu(
        N,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options=dict(SymmetricMode=True),
    )


def node_arc_incidence_matrix(source: TriMesh) -> tuple[sp.coo_matrix, NDArray[Any]]:
    unique_edge_pairs = source.unique_edge_indices()
    m = unique_edge_pairs.shape[0]

    # Generate a "node-arc" (i.e. vertex-edge) incidence matrix.
    row = np.hstack((np.arange(m), np.arange(m)))
    col = unique_edge_pairs.T.ravel()
    data = np.hstack((-1 * np.ones(m), np.ones(m)))
    # a column for every vertex, whether or not it is in an edge
    return sp.coo_matrix(
        (data, (row, col)), shape=(m, source.n_points)
    ), unique_edge_pairs


def validate_weights(
    label: str,
    weights: Sequence[Any],
    n_points: float,
    n_iterations: float | None = None,
    verbose: bool = False,
) -> None:
    if n_iterations is not None and len(weights) != n_iterations:
        raise ValueError(
            "Invalid {label}: - due to other weights there are "
            "{n_iterations} iterations but {n_weights} {label} "
            "were provided".format(
                label=label, n_iterations=n_iterations, n_weights=len(weights)
            )
        )
    invalid = []
    for i, weight in enumerate(weights):
        is_per_vertex = isinstance(weight, np.ndarray)
        if is_per_vertex and weight.shape != (n_points,):
            invalid.append("({}): {}".format(i, weight.shape[0]))

    if verbose and len(weights) >= 1:
        is_per_vertex = isinstance(weights[0], np.ndarray)
        if is_per_vertex:
            print("Using per-vertex {label}".format(label=label))
        else:
            print("Using global {label}".format(label=label))

    if len(invalid) != 0:
        raise ValueError(
            "Invalid {label}: expected shape ({n_points},) got: {invalid_cases}".format(
                label=label,
                n_points=n_points,
                invalid_cases="{}".format(", ".join(invalid)),
            )
        )


@overload
def non_rigid_icp(
    source: MeshT,
    target: TriMesh,
    eps: float = ...,
    landmark_group: str | None = ...,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = ...,
    data_weights: Sequence[float | NDArray[Any] | None] | None = ...,
    landmark_weights: Sequence[float | None] | None = ...,
    damping: float = ...,
    exclude_boundary: bool = ...,
    workers: int = ...,
    generate_instances: Literal[False] = ...,
    verbose: bool = ...,
) -> MeshT: ...
@overload
def non_rigid_icp(
    source: MeshT,
    target: TriMesh,
    eps: float = ...,
    landmark_group: str | None = ...,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = ...,
    data_weights: Sequence[float | NDArray[Any] | None] | None = ...,
    landmark_weights: Sequence[float | None] | None = ...,
    damping: float = ...,
    exclude_boundary: bool = ...,
    workers: int = ...,
    *,
    generate_instances: Literal[True],
    verbose: bool = ...,
) -> Iterator[tuple[MeshT, dict[str, Any]]]: ...
def non_rigid_icp(
    source: MeshT,
    target: TriMesh,
    eps: float = 1e-3,
    landmark_group: str | None = None,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = None,
    data_weights: Sequence[float | NDArray[Any] | None] | None = None,
    landmark_weights: Sequence[float | None] | None = None,
    damping: float = 0.0,
    exclude_boundary: bool = False,
    workers: int = -1,
    generate_instances: bool = False,
    verbose: bool = False,
) -> MeshT | Iterator[tuple[MeshT, dict[str, Any]]]:
    r"""
    Non-rigid ICP: deforms the ``source`` trimesh to align optimally with the
    ``target``.

    ``damping`` (default ``0.0``) is added to the diagonal of the normal
    equations that are solved at every iteration. When many vertices have a
    weight of 0 (``data_weights``, ``landmark_weights``) the equations are
    singular: the fast solver (scikit-sparse) then raises
    ``CholmodNotPositiveDefiniteError`` and the scipy one gives wrong answers
    or warns. A small value, e.g. ``1e-6``, makes them solvable at the cost of
    pulling the transforms towards the identity (the undeformed source) by that
    much.

    ``exclude_boundary`` (default ``False``) leaves out of each solve the
    vertices whose nearest point is on a triangle at the target's boundary: set
    it when the target covers only part of the source (a partial scan), so the
    rest of the source is not dragged onto the target's edge.

    ``workers`` is the number of threads that find the target's nearest points
    each iteration (as SciPy's ``workers``: ``-1``, the default, uses every CPU;
    ``1`` finds them in turn).
    """
    # call the generator version of NICP, always returning a generator
    generator = non_rigid_icp_generator(
        source,
        target,
        eps=eps,
        stiffness_weights=stiffness_weights,
        verbose=verbose,
        landmark_group=landmark_group,
        landmark_weights=landmark_weights,
        data_weights=data_weights,
        damping=damping,
        exclude_boundary=exclude_boundary,
        workers=workers,
    )
    # the handler decides whether the user get's details and each iteration
    # returned, or just the final result.
    return non_rigid_icp_generator_handler(generator, generate_instances)


@overload
def active_non_rigid_icp(
    model: PCAModel[MeshT],
    target: TriMesh,
    eps: float = ...,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = ...,
    data_weights: Sequence[float | NDArray[Any] | None] | None = ...,
    landmark_group: str | None = ...,
    landmark_weights: Sequence[float | None] | None = ...,
    model_mean_landmarks: LabelledPointUndirectedGraph | PointCloud | None = ...,
    damping: float = ...,
    exclude_boundary: bool = ...,
    workers: int = ...,
    generate_instances: Literal[False] = ...,
    verbose: bool = ...,
) -> MeshT: ...
@overload
def active_non_rigid_icp(
    model: PCAModel[MeshT],
    target: TriMesh,
    eps: float = ...,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = ...,
    data_weights: Sequence[float | NDArray[Any] | None] | None = ...,
    landmark_group: str | None = ...,
    landmark_weights: Sequence[float | None] | None = ...,
    model_mean_landmarks: LabelledPointUndirectedGraph | PointCloud | None = ...,
    damping: float = ...,
    exclude_boundary: bool = ...,
    workers: int = ...,
    *,
    generate_instances: Literal[True],
    verbose: bool = ...,
) -> Iterator[tuple[MeshT, dict[str, Any]]]: ...
def active_non_rigid_icp(
    model: PCAModel[MeshT],
    target: TriMesh,
    eps: float = 1e-3,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = None,
    data_weights: Sequence[float | NDArray[Any] | None] | None = None,
    landmark_group: str | None = None,
    landmark_weights: Sequence[float | None] | None = None,
    model_mean_landmarks: LabelledPointUndirectedGraph | PointCloud | None = None,
    damping: float = 0.0,
    exclude_boundary: bool = False,
    workers: int = -1,
    generate_instances: bool = False,
    verbose: bool = False,
) -> MeshT | Iterator[tuple[MeshT, dict[str, Any]]]:
    r"""
    Non-rigid ICP: deforms the ``source`` trimesh to align optimally with the
    ``target``.

    ``damping`` (default ``0.0``) is added to the diagonal of the normal
    equations that are solved at every iteration. When many vertices have a
    weight of 0 (``data_weights``, ``landmark_weights``) the equations are
    singular: the fast solver (scikit-sparse) then raises
    ``CholmodNotPositiveDefiniteError`` and the scipy one gives wrong answers
    or warns. A small value, e.g. ``1e-6``, makes them solvable at the cost of
    pulling the transforms towards the identity (the undeformed source) by that
    much.

    ``exclude_boundary`` (default ``False``) leaves out of each solve the
    vertices whose nearest point is on a triangle at the target's boundary: set
    it when the target covers only part of the source (a partial scan), so the
    rest of the source is not dragged onto the target's edge.

    ``workers`` is the number of threads that find the target's nearest points
    each iteration (as SciPy's ``workers``: ``-1``, the default, uses every CPU;
    ``1`` finds them in turn).
    """
    model_mean = model.mean()

    if landmark_group is not None:
        # user better have provided model landmarks!
        if model_mean_landmarks is None:
            raise ValueError(
                "For Active NICP with landmarks the model_mean_landmarks "
                "need to be provided."
            )

        shape_model = ShapeModel(model)
        source_lms = model_mean_landmarks
        target_lms = target.landmarks[landmark_group]
        model_lms_index = model_mean.distance_to(source_lms).argmin(axis=0)
        shape_model_lms = shape_model.mask_points(model_lms_index)

        # Sim align the target lms to the mean before projecting
        target_lms_aligned = AlignmentSimilarity(target_lms, source_lms).apply(
            target_lms
        )

        # project to learn the weights for the landmark model
        weights = shape_model_lms.project(target_lms_aligned, n_components=20)

        # use these weights on the dense shape model to generate an improved
        # instance
        source = model.instance(weights)

        # update the source landmarks (for the alignment below)
        source.landmarks[landmark_group] = PointCloud(source.points[model_lms_index])
    else:
        # Start from the mean of the model
        source = model_mean

    # project onto the shape model to restrict the basis
    def project_onto_model(instance: MeshT) -> MeshT:
        return model.reconstruct(instance)

    # call the generator version of NICP, always returning a generator
    generator = non_rigid_icp_generator(
        source,
        target,
        eps=eps,
        stiffness_weights=stiffness_weights,
        data_weights=data_weights,
        landmark_weights=landmark_weights,
        landmark_group=landmark_group,
        v_i_update_func=project_onto_model,
        damping=damping,
        exclude_boundary=exclude_boundary,
        workers=workers,
        verbose=verbose,
    )
    # the handler decides whether the user get's details and each iteration
    # returned, or just the final result.
    return non_rigid_icp_generator_handler(generator, generate_instances)


@overload
def non_rigid_icp_generator_handler(
    generator: Iterator[tuple[MeshT, dict[str, Any]]],
    generate_instances: Literal[False],
) -> MeshT: ...
@overload
def non_rigid_icp_generator_handler(
    generator: Iterator[tuple[MeshT, dict[str, Any]]],
    generate_instances: Literal[True],
) -> Iterator[tuple[MeshT, dict[str, Any]]]: ...
@overload
def non_rigid_icp_generator_handler(
    generator: Iterator[tuple[MeshT, dict[str, Any]]], generate_instances: bool
) -> MeshT | Iterator[tuple[MeshT, dict[str, Any]]]: ...
def non_rigid_icp_generator_handler(
    generator: Iterator[tuple[MeshT, dict[str, Any]]], generate_instances: bool
) -> MeshT | Iterator[tuple[MeshT, dict[str, Any]]]:
    if generate_instances:
        # the user wants to inspect results per-iteration - return the iterator
        # directly to them
        return generator
    else:
        # the user is not interested in per-iteration results. Exhaust the
        # generator ourselves and return the last result only.
        while True:
            try:
                instance = next(generator)
            except StopIteration:
                return instance[0]


def non_rigid_icp_generator(
    source: MeshT,
    target: TriMesh,
    eps: float = 1e-3,
    stiffness_weights: Sequence[float | NDArray[Any]] | None = None,
    data_weights: Sequence[float | NDArray[Any] | None] | None = None,
    landmark_group: str | None = None,
    landmark_weights: Sequence[float | None] | None = None,
    v_i_update_func: Callable[[MeshT], MeshT] | None = None,
    damping: float = 0.0,
    exclude_boundary: bool = False,
    workers: int = -1,
    verbose: bool = False,
) -> Iterator[tuple[MeshT, dict[str, Any]]]:
    r"""
    Deforms the source trimesh to align optimally with the target (a generator
    that yields the result of every iteration).

    ``damping`` (default ``0.0``) is added to the diagonal of the normal
    equations that are solved at every iteration. When many vertices have a
    weight of 0 (``data_weights``, ``landmark_weights``) the equations are
    singular: the fast solver (scikit-sparse) then raises
    ``CholmodNotPositiveDefiniteError`` and the scipy one gives wrong answers
    or warns. A small value, e.g. ``1e-6``, makes them solvable at the cost of
    pulling the transforms towards the identity (the undeformed source) by that
    much.

    ``exclude_boundary`` (default ``False``) leaves out of each solve the
    vertices whose nearest point is on a triangle at the target's boundary: set
    it when the target covers only part of the source (a partial scan), so the
    rest of the source is not dragged onto the target's edge.

    ``workers`` is the number of threads that find the target's nearest points
    each iteration (as SciPy's ``workers``: ``-1``, the default, uses every CPU;
    ``1`` finds them in turn).
    """

    # If landmarks are provided, we should always start with a simple
    # AlignmentSimilarity between the landmarks to initialize optimally.
    lm_align = Similarity.init_identity(source.n_dims)
    if landmark_group is not None:
        if verbose:
            print(
                "'{}' landmarks will be used as a landmark constraint.".format(
                    landmark_group
                )
            )
            print("performing similarity alignment using landmarks")
        lm_align = AlignmentSimilarity(
            source.landmarks[landmark_group], target.landmarks[landmark_group]
        ).as_non_alignment()
        source = lm_align.apply(source)

    # Scale factors completely change the behavior of the algorithm - always
    # rescale the source down to a sensible size (so it fits inside box of
    # diagonal 1) and is centred on the origin. We'll undo this after the fit
    # so the user can use whatever scale they prefer.
    # the normalisation's scale: distances in the NICP frame times it are in the target's units
    scale = float(np.sqrt(np.sum(source.range() ** 2)))
    tr = Translation(-1 * source.centre())
    sc = UniformScale(1.0 / scale, 3)
    prepare = tr.compose_before(sc)

    source = prepare.apply(source)
    target = prepare.apply(target)

    # store how to undo the similarity transform (to the target's frame, where the result is), and how to take
    # the deformed source back to the frame it was given in (where v_i_update_func works: an active NICP's model)
    restore = prepare.pseudoinverse()
    to_source_frame = restore.compose_before(lm_align.pseudoinverse())
    from_source_frame = lm_align.compose_before(prepare)

    n_dims = source.n_dims
    # Homogeneous dimension (1 extra for translation effects)
    h_dims = n_dims + 1
    points, trilist = source.points, source.trilist
    n = points.shape[0]  # record number of points

    # the triangles of the *target* that are on its boundary (the nearest point
    # found below is on a triangle of the target): their indices, not the
    # boolean mask that boundary_tri_index() gives
    edge_tris = np.flatnonzero(target.boundary_tri_index())

    M_s, unique_edge_pairs = node_arc_incidence_matrix(source)

    # weight matrix
    G = np.identity(n_dims + 1)

    M_kron_G_s = sp.kron(M_s, G)

    # build octree for finding closest points on target.
    closest_points_on_target = ClosestPointLocator.from_trimesh(target, workers=workers)

    # save out the target normals. We need them for the weight matrix.
    target_tri_normals = target.tri_normals()

    # each iteration's transforms map the current deformation: the identity leaves it as it is
    X_identity = np.tile(np.vstack([np.eye(n_dims), np.zeros((1, n_dims))]), (n, 1))
    X_prev = np.tile(np.zeros((n_dims, h_dims)), n).T
    v_i = points

    if stiffness_weights is not None:
        if verbose:
            print("using user-defined stiffness_weights")
        validate_weights(
            "stiffness_weights", stiffness_weights, source.n_points, verbose=verbose
        )
    else:
        # these values have been empirically found to perform well for well
        # rigidly aligned facial meshes
        stiffness_weights = [50, 20, 5, 2, 0.8, 0.5, 0.35, 0.2]
        if verbose:
            print("using default stiffness_weights: {}".format(stiffness_weights))

    n_iterations = len(stiffness_weights)

    if landmark_weights is not None:
        if verbose:
            print("using user defined landmark_weights: {}".format(landmark_weights))
    elif landmark_group is not None:
        # these values have been empirically found to perform well for well
        # rigidly aligned facial meshes
        landmark_weights = [5, 2, 0.5, 0, 0, 0, 0, 0]
        if verbose:
            print("using default landmark_weights: {}".format(landmark_weights))
    else:
        # no landmark_weights provided - no landmark_group in use. We still
        # need a landmark group for the iterator
        landmark_weights = [None] * n_iterations

    # We should definitely have some landmark weights set now - check the
    # number is correct.
    # Note we say verbose=False, as we have done custom reporting above, and
    # per-vertex landmarks are not supported.
    validate_weights(
        "landmark_weights",
        landmark_weights,
        source.n_points,
        n_iterations=n_iterations,
        verbose=False,
    )

    if data_weights is not None:
        if verbose:
            print("using user-defined data_weights")
        validate_weights(
            "data_weights",
            data_weights,
            source.n_points,
            n_iterations=n_iterations,
            verbose=verbose,
        )
    else:
        data_weights = [None] * n_iterations
        if verbose:
            print("Not customising data_weights")

    # we need to prepare some indices for efficient construction of the D
    # sparse matrix.
    row = np.hstack(
        (np.repeat(np.arange(n)[:, None], n_dims, axis=1).ravel(), np.arange(n))
    )

    x = np.arange(n * h_dims).reshape((n, h_dims))
    col = np.hstack((x[:, :n_dims].ravel(), x[:, n_dims]))
    o = np.ones(n)

    if landmark_group is not None:
        source_lm_index = source.distance_to(source.landmarks[landmark_group]).argmin(
            axis=0
        )
        target_lms = target.landmarks[landmark_group]
        U_L = target_lms.points

    # the systems of every iteration have the same sparsity: CHOLMOD's analysis is kept across them
    factor_cache = FactorCache()
    if _CholeskyFactor is not None:
        # every system's structure: the stiffness's and each vertex's data block (the landmarks' are among them)
        factor_cache.cover(
            sp.vstack(
                [
                    M_kron_G_s,
                    sp.coo_matrix(
                        (np.ones(len(row)), (row, col)), shape=(n, n * h_dims)
                    ),
                ],
                format="csc",
            )
        )
    for i, (alpha, beta, gamma) in enumerate(
        zip(stiffness_weights, landmark_weights, data_weights), 1
    ):
        # a new stiffness (and landmark and data weights): the last factor no longer preconditions well
        factor_cache.new_stage()
        if isinstance(alpha, np.ndarray):
            # stiffness is provided per-vertex
            if alpha.shape[0] != source.n_points:
                raise ValueError()
            alpha_per_edge = alpha[unique_edge_pairs].mean(axis=1)
            alpha_M_s = sp.diags(alpha_per_edge).dot(M_s)
            alpha_M_kron_G_s = sp.kron(alpha_M_s, G)
        else:
            # stiffness is global - just a scalar multiply. Note that here
            # we don't have to recalculate M_kron_G_s
            alpha_M_kron_G_s = alpha * M_kron_G_s

        if verbose:
            a_str = (
                alpha
                if not isinstance(alpha, np.ndarray)
                else "min: {:.2f}, max: {:.2f}".format(alpha.min(), alpha.max())
            )
            i_str = "{}/{}: stiffness: {}".format(i, len(stiffness_weights), a_str)
            if landmark_group is not None:
                i_str += "  lm_weight: {}".format(beta)
            print(i_str)

        j = 0
        while True:  # iterate until convergence
            j += 1  # track the iterations for this alpha/landmark weight

            # find nearest neighbour and the normals
            U, tri_indices = closest_points_on_target(v_i)

            # ---- WEIGHTS ----
            # 1.  Edges
            # Are any of the corresponding tris on the edge of the target?
            # Where they are we return a false weight (we *don't* want to
            # include these points in the solve)
            w_i_e = np.isin(tri_indices, edge_tris, invert=True)

            # 2. Normals
            # Calculate the normals of the current v_i
            v_i_tm = TriMesh(v_i, trilist=trilist, copy=False)
            v_i_n = v_i_tm.vertex_normals()
            # Extract the corresponding normals from the target
            u_i_n = target_tri_normals[tri_indices]
            # If the dot of the normals is lt 0.9 don't contrib to deformation
            agreement = (u_i_n * v_i_n).sum(axis=1)
            w_i_n = agreement > 0.9
            if (
                i == 1
                and j == 1
                and not w_i_n.any()
                and np.mean(agreement < -0.9) > 0.5
            ):
                # every vertex would have no weight: the normals point the other way, so the triangles wind the
                # other way from the target's
                raise ValueError(
                    "The source's normals point away from the target's (its triangles wind the other way): no "
                    "vertex can be matched. Reverse one mesh's triangles, e.g. "
                    "TriMesh(mesh.points, mesh.trilist[:, ::-1])."
                )

            # 3. Self-intersection
            # This adds approximately 12% to the running cost and doesn't seem
            # to be very critical in helping mesh fitting performance so for
            # now it's removed. Revisit later.
            # # Build an intersector for the current deformed target
            # intersect = build_intersector(to_vtk(v_i_tm))
            # # budge the source points 1% closer to the target
            # source = v_i + ((U - v_i) * 0.5)
            # # if the vector from source to target intersects the deformed
            # # template we don't want to include it in the optimisation.
            # problematic = [i for i, (s, t) in enumerate(zip(source, U))
            #                if len(intersect(s, t)[0]) > 0]
            # print(len(problematic) * 1.0 / n)
            # w_i_i = np.ones(v_i_tm.n_points, dtype=bool)
            # w_i_i[problematic] = False

            # Form the overall w_i from the normals and, if asked, the target's boundary
            # (self-intersection could be added at a later date too)
            w_i = np.logical_and(w_i_n, w_i_e) if exclude_boundary else w_i_n

            prop_w_i = (n - w_i.sum() * 1.0) / n
            prop_w_i_n = (n - w_i_n.sum() * 1.0) / n
            prop_w_i_e = (n - w_i_e.sum() * 1.0) / n

            if gamma is not None:
                w_i = w_i * gamma

            # Build the sparse diagonal weight matrix
            W_s = sp.diags(w_i.astype(np.float64)[None, :], [0])

            data = np.hstack((v_i.ravel(), o))
            D_s = sp.coo_matrix((data, (row, col)), shape=(n, n * h_dims)).tocsr()

            to_stack_A = [alpha_M_kron_G_s, W_s.dot(D_s)]
            to_stack_B: list[NDArray[Any]] = [
                np.zeros((alpha_M_kron_G_s.shape[0], n_dims)),
                U * w_i[:, None],
            ]  # nullify nearest points by w_i

            if landmark_group is not None:
                # landmark weights are given, or defaulted, whenever there is a landmark group
                assert beta is not None
                # a row of D per landmark (two landmarks on the same vertex each have one)
                D_L = D_s[source_lm_index]
                to_stack_A.append(beta * D_L)
                to_stack_B.append(beta * U_L)

            A_s = sp.vstack(to_stack_A).tocsr()
            B = np.vstack(to_stack_B)
            # solve for the change from the identity, so the damping pulls the transforms towards it (leaving the
            # deformation as it is)
            B_s = sp.csr_matrix(B - A_s.dot(X_identity))
            X = X_identity + spsolve(A_s, B_s, damping=damping, cache=factor_cache)

            # deform template
            v_i_prev = v_i
            v_i = D_s.dot(X)
            delta_v_i = v_i - v_i_prev

            if v_i_update_func:
                # custom logic is provided to update the current template
                # deformation. This is typically used by Active NICP.

                # take the v_i points matrix and convert back to a TriMesh in
                # the frame the source was given in (an active NICP's model's)
                def_template = to_source_frame.apply(source.from_vector(v_i.ravel()))

                # perform the update
                updated_def_template = v_i_update_func(def_template)

                # convert back to points in the NICP space
                v_i = from_source_frame.apply(updated_def_template.points)

            err = np.linalg.norm(X_prev - X, ord="fro")
            stop_criterion = err / np.sqrt(np.size(X_prev))

            if landmark_group is not None:
                src_lms = v_i[source_lm_index]
                # the mean distance, in the target's units
                lm_err = np.linalg.norm(src_lms - U_L, axis=1).mean() * scale

            if verbose:
                v_str = (
                    " - {} stop crit: {:.3f}  "
                    "total: {:.0%}  norms: {:.0%}  "
                    "edges: {:.0%}".format(
                        j, stop_criterion, prop_w_i, prop_w_i_n, prop_w_i_e
                    )
                )
                if landmark_group is not None:
                    v_str += "  lm_err: {:.4f}".format(lm_err)

                print(v_str)

            X_prev = X

            # track the progress of the algorithm per-iteration
            info_dict = {
                "alpha": alpha,
                "iteration": j,
                "prop_omitted": prop_w_i,
                "prop_omitted_norms": prop_w_i_n,
                "prop_omitted_edges": prop_w_i_e,
                "delta": err,
                "mask_normals": w_i_n,
                "mask_edges": w_i_e,
                "mask_all": w_i,
                "nearest_points": restore.apply(U),
                "deformation_per_step": delta_v_i,
            }

            current_instance = source.copy()
            current_instance.points = v_i.copy()

            if landmark_group:
                info_dict["beta"] = beta
                info_dict["lm_err"] = lm_err
                current_instance.landmarks[landmark_group] = PointCloud(src_lms)

            yield restore.apply(current_instance), info_dict

            if stop_criterion < eps:
                break
