r"""Auxiliary-space preconditioners for H(curl) and H(div) problems (experimental).

:class:`~tensormesh.space.AMS` preconditions the matrix ``A`` of the coercive
H(curl) form

.. code-block:: text

    a(u, v) = (α curl u, curl v) + (β u, v),        α > 0, β > 0,

on an ``"N1curl"`` space, :class:`~tensormesh.space.ADS` the matrix of the
coercive H(div) form ``(α div u, div v) + (β u, v)`` on an ``"RT"`` space,
with ``α`` and ``β`` (piecewise) positive functions, for conjugate
gradients. They are the auxiliary-space preconditioners of Hiptmair and Xu
(Nodal auxiliary space preconditioning in H(curl) and H(div) spaces, SIAM J.
Numer. Anal. 45, 2007) in the form of Kolev and Vassilevski (Parallel
auxiliary space AMG for H(curl) problems, J. Comput. Math. 27, 2009;
Parallel auxiliary space AMG solver for H(div) problems, SIAM J. Sci.
Comput. 34, 2012), the AMS and ADS of hypre.

*AMS.* A point smoother ``S`` on ``A`` handles the oscillatory part of the
error; what it leaves is, by the regular decomposition of H(curl), a
gradient plus the interpolant of a smooth vector field. Both are corrected
in nodal spaces of the same degree ``k``: with the discrete gradient ``G``
(:func:`~tensormesh.space.discrete_gradient`, ``"Lagrange"`` ``k`` →
``"N1curl"`` ``k``) and the interpolation ``Π`` of vector ``"Lagrange"``
``k`` fields (:func:`~tensormesh.space.nodal_interpolation`), the Galerkin
matrices ``A_G = Gᵀ A G`` (the H1 form ``(β ∇φ, ∇ψ)``) and ``A_Π = Πᵀ A Π``
(close to the vector form ``(α ∇u, ∇v) + (β u, v)``) are H1-elliptic, and
the auxiliary solvers ``B_G ≈ A_G⁻¹`` and ``B_Π ≈ A_Π⁻¹`` are scalable
solvers for them, algebraic multigrid V-cycles by default. ``Π`` is taken
by components, ``Π_c = Π[:, c::D]`` (the vector DOFs are node-major), each
with a solver ``B_c`` of the scalar matrix ``Π_cᵀ A Π_c``, and the
multiplicative cycle takes the corrections one after another and back
(hypre's cycle ``"013454310"`` in 3-D):

.. code-block:: text

    x = S r
    for P, B in (G, B_G), (Π_0, B_0), (Π_1, B_1), (Π_2, B_2), (Π_1, B_1), (Π_0, B_0), (G, B_G):
        x += P B Pᵀ (r - A x)
    x += S (r - A x)

It is symmetric, and positive definite when every step reduces the error in
the energy norm (as the smoothers and exact solves do, and V-cycles with a
convergent smoother), so that its condition number with ``A`` is bounded
independently of the mesh size and of ``β / α`` (Hiptmair and Xu, 2007),
given auxiliary solvers that are uniform themselves. Summing the corrections
of the components in one step instead (hypre's ``"01(3+4+5)10"``) saves
``D - 1`` auxiliary solves per cycle, but that step can enlarge the error (a
sum of projections): in our measurements it took 1.2 to 1.9 times as many
iterations for AMS and 1.4 to 4.6 times for ADS (summed in both of its
cycles), the most at coefficient jumps and with exact auxiliary solves, and
it saved at most 15 % of the time of a solve
(``examples/maxwell/README.md``). ``"additive"`` sums all terms.

*Degree k > 1.* ``G`` comes from the ``"Lagrange"`` space of degree ``k``:
its range is the kernel of the curl in ``"N1curl"`` ``k`` (up to the
harmonic fields of a domain with holes), which the smoother cannot reduce
when ``β`` is small, so a lower-degree ``G`` would lose the robustness in
``β``. ``Π`` comes from the vector ``"Lagrange"`` space of the same degree
(as in MFEM's high-order AMS), so that the nodal space carries all smooth
fields of the degree and the point smoother only has to handle what
oscillates on the scale of a cell. The smoother works with the l1-diagonal
``D_l1`` (the row sums ``Σ_j |a_ij|``), for which the spectrum of
``D_l1⁻¹ A`` lies in ``(0, 1]`` for every symmetric positive definite ``A``:
by default a Chebyshev polynomial of degree 2 in ``D_l1⁻¹ A`` (its upper end
estimated by a few power steps), or ``sweeps`` l1-Jacobi sweeps
``x += D_l1⁻¹ (r - A x)``, convergent without a damping parameter. Both are
made of matrix-vector products only, so they run unchanged on a GPU; in our
measurements the Chebyshev smoother took 0.5 to 0.7 times the iterations and
the time of a solve with one l1-Jacobi sweep, and fewer of both than with
two. The dependence on ``k`` of the point smoother is not removed: the
iteration counts grow with ``k`` at a fixed mesh size.

*ADS.* The same with the discrete curl ``C`` (``"N1curl"`` ``k`` → ``"RT"``
``k``) in place of ``G`` and ``Π`` into ``"RT"``: the error left by the
smoother is a curl plus the interpolant of a smooth field. ``Cᵀ A C`` is
the matrix of the singular H(curl) form ``(β curl u, curl v)``, which the
auxiliary solver of ``C`` approximates with an
:class:`~tensormesh.space.AMS` cycle without gradient correction (its
gradient matrix ``Gᵀ Cᵀ A C G`` vanishes). Both cycles take their
corrections one after another and back (``C, Π_0, Π_1, Π_2, Π_1, Π_0, C``
outside, ``Π_0, Π_1, Π_2, Π_1, Π_0`` inside), so that the step of ``C``
does not enlarge the error either.

*Auxiliary solvers* are pluggable: ``solver`` is ``"amg"``, ``"amgx"``,
``"direct"``, ``"auto"`` or a callable that receives an auxiliary matrix
(:class:`~tensormesh.sparse.SparseMatrix`) and returns a callable
``r ↦ z ≈ A_aux⁻¹ r`` on vectors of its device and dtype. ``"amg"`` is a
V-cycle of classical AMG (Ruge–Stüben coarsening with the second pass) with
an l1-Jacobi sweep before and after the coarse-grid correction on every
level and the inverse of the coarsest matrix computed once, a fixed
symmetric positive definite map (the hierarchy is built by PyAMG on the
CPU, the cycle runs with ``torch.sparse`` on the device of the matrix; it
needs the optional dependency ``pyamg``; see
:func:`~tensormesh.space.auxiliary.amg_solver`). ``"direct"`` is a sparse
factorization (torch-sla's ``SparseTensor.factorize``: SuperLU on the CPU,
cuDSS on a GPU; SciPy's SuperLU where torch-sla has no ``factorize``), exact
but of superlinear cost. ``"amgx"`` is a V-cycle of NVIDIA AmgX with PMIS
coarsening, distance-two interpolation and l1-Jacobi smoothing, set up and
run on the GPU (torch-sla's AmgX backend; needs ``torch-amgx`` and CUDA
matrices; see :func:`~tensormesh.space.auxiliary.amgx_solver`). ``"auto"``
(default) takes ``"amgx"`` for CUDA matrices where it is installed,
``"amg"`` where PyAMG is installed, and ``"direct"`` otherwise. With exact
auxiliary solves the iteration counts stay nearly level under refinement and
in ``β``; with V-cycles they grow as fast as those of the V-cycles on the
auxiliary problems do (``examples/maxwell/README.md`` has the measurements).

*Use in a Krylov solve.* The preconditioners are callables ``r ↦ z``
(``[n]`` vectors). :meth:`~tensormesh.space.AMS.solve` runs preconditioned conjugate
gradients on ``A x = b`` and is differentiable with respect to ``b`` and the
values of ``A`` (adjoint method: the backward pass solves with ``A`` again,
preconditioned alike); the preconditioner itself is a fixed linear map
built without a graph, which changes how fast the iteration converges, not
the solution. torch-sla's ``solve`` takes named preconditioners only, so the
conjugate gradients live here for now.

**Experimental:** the interface may still change.
"""
import importlib.util
import json
import math
import time
import types
import warnings
from typing import Callable, Dict, Optional, Union

import torch

from ..sparse import SparseMatrix
from .derham import discrete_curl, discrete_gradient, nodal_interpolation
from .families import N1curlFamily, RTFamily
from .space import FunctionSpace

__all__ = ["AMS", "ADS", "amg_solver", "amgx_solver", "direct_solver"]


# ---------------------------------------------------------------------------
# sparse helpers
# ---------------------------------------------------------------------------
def _parts(A):
    """``(values, row, col, shape)`` of a torch-sla sparse matrix, detached."""
    shape = tuple(int(s) for s in A.shape)
    if len(shape) != 2:
        raise ValueError(f"expected a sparse matrix of two dimensions, got the shape {shape}")
    return A.values.detach(), A.row_indices, A.col_indices, shape


def _csr(values, row, col, shape) -> torch.Tensor:
    """A coalesced ``torch.sparse_csr_tensor`` (duplicates summed)."""
    coo = torch.sparse_coo_tensor(torch.stack([row, col]), values, shape).coalesce()
    return coo.to_sparse_csr()


def _identity(values, row, col, shape):
    """What identifies a matrix and the state of its values: storage, version counter, indices and shape."""
    return (values.data_ptr(), values._version, values.dtype, row.data_ptr(), col.data_ptr(), tuple(shape))


def _mv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (A @ x.unsqueeze(-1)).squeeze(-1)


#: Intermediate products per block of the sparse-sparse products of :func:`_galerkin`, by device type: about
#: 1 GiB on a GPU, whose product (cuSPARSE's SpGEMM) holds them all at once. The product of torch on the CPU
#: holds only the result, and every block costs a sort of ``A`` and ``Pᵀ`` (torch-sla's product coalesces its
#: operands), so the CPU takes all columns at once.
_GALERKIN_BUDGET = {"cuda": 2 ** 26}


def _out_of_resources(error: BaseException) -> bool:
    """Whether ``error`` is a lack of memory (PyTorch's allocators) or of cuSPARSE's resources."""
    text = str(error)
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        part in text for part in ("out of memory", "insufficient resources", "not enough memory"))


def _block_product(Pt: SparseMatrix, A: SparseMatrix, block: SparseMatrix) -> SparseMatrix:
    return Pt @ (A @ block)


def _galerkin(P: SparseMatrix, A: SparseMatrix) -> SparseMatrix:
    """``Pᵀ A P`` with torch-sla's sparse-sparse products, as a :class:`SparseMatrix` without a graph.

    On a GPU the product of torch (cuSPARSE's SpGEMM) holds all intermediate products ``A[i, k] P[k, j]`` at
    once, many more than the entries of the result at high degree, so the columns of ``P`` are taken in blocks
    of about ``_GALERKIN_BUDGET`` intermediate products of ``A P`` each, and the cache of PyTorch's allocator
    is emptied after each block; the CPU takes them all at once. Those of ``Pᵀ (A P)`` are not counted (a
    cheap bound overestimates them several times), so a block that runs out of memory or of cuSPARSE's
    resources is split in two and taken again.
    """
    Av, Ar, Ac, As = _parts(A)
    Pv, Pr, Pc, Ps = _parts(P)
    budget = _GALERKIN_BUDGET.get(Pv.device.type)
    with torch.no_grad():
        blocks, total = 1, 0
        if budget:
            per_column = torch.zeros(Ps[1], dtype=torch.long, device=Pv.device)   # products of A P per column
            per_column.index_add_(0, Pc, torch.bincount(Ac, minlength=As[1])[Pr])
            total = int(per_column.sum())
            blocks = max(1, -(-total // budget))
        if blocks == 1:
            try:
                values, row, col, shape = _parts(_block_product(P.T, A, P))
                return SparseMatrix(values, row, col, shape=shape)
            except RuntimeError as error:                   # torch.cuda.OutOfMemoryError is one as well
                if Ps[1] < 2 or not _out_of_resources(error):
                    raise
            if Pv.is_cuda:
                torch.cuda.empty_cache()
            bounds = [0, Ps[1] // 2, Ps[1]]
        else:
            bounds = torch.searchsorted(torch.cumsum(per_column, 0), torch.arange(1, blocks, device=Pv.device)
                                        * (total / blocks))
            bounds = [0] + sorted(set(int(b) for b in bounds.tolist())) + [Ps[1]]
        Pt, rows, cols, values = P.T, [], [], []
        pending = [(start, stop) for start, stop in zip(bounds[:-1], bounds[1:]) if stop > start]
        while pending:
            start, stop = pending.pop(0)
            keep = (Pc >= start) & (Pc < stop)
            block = SparseMatrix(Pv[keep], Pr[keep], Pc[keep] - start, shape=(Ps[0], stop - start))
            failed = False
            try:
                v, r, c, _ = _parts(_block_product(Pt, A, block))
            except RuntimeError as error:
                if stop - start < 2 or not _out_of_resources(error):
                    raise
                failed = True                               # split once the traceback (and its tensors) is gone
            del keep, block
            if Pv.is_cuda:
                # the blocks differ in size: free cached blocks would pile up instead of being reused
                torch.cuda.empty_cache()
            if failed:
                middle = (start + stop) // 2
                pending[:0] = [(start, middle), (middle, stop)]
                continue
            rows.append(r)
            cols.append(c + start)
            values.append(v)
        row, col, values = torch.cat(rows), torch.cat(cols), torch.cat(values)
        order = torch.argsort(row * Ps[1] + col)
    return SparseMatrix(values[order], row[order], col[order], shape=(Ps[1], Ps[1]))


def _auxiliary_matrix(P: SparseMatrix, A: SparseMatrix, name: str, cause: str) -> SparseMatrix:
    """``Pᵀ A P``, checked against the round-off of its products.

    Every column of ``P`` is a nonzero vector that a positive definite ``A`` does not annihilate, so the diagonal
    is positive. A Galerkin matrix that vanishes in exact arithmetic (``Gᵀ A G`` and ``Cᵀ A C`` at ``β = 0``) is
    the round-off of the products, mostly with diagonal entries that are zero or of both signs, which no auxiliary
    solver can take for a positive definite matrix: a ``ValueError`` that gives ``cause``. Its diagonal can also
    come out positive (where ``A`` is assembled from products of rounded values, ``cᵀ A c`` is a sum of squares;
    which of the two depends on how the machine rounds the assembly): a diagonal no larger than the bound
    ``eps · max|P| · max(|P|ᵀ l1)`` of that round-off (``l1`` the row sums of ``|A|``) warns, as it may also be a
    very small ``β``.
    """
    Q = _galerkin(P, A)
    values, row, col, shape = _parts(Q)
    on = row == col
    diagonal = torch.zeros(shape[0], dtype=values.dtype, device=values.device).index_add_(0, row[on], values[on])
    bad = int((~(diagonal > 0)).sum())
    if bad:
        raise ValueError(f"the auxiliary matrix {name} is not positive definite: {bad} of its {shape[0]} diagonal "
                         f"entries are not positive (they lie in [{float(diagonal.min()):.2e}, "
                         f"{float(diagonal.max()):.2e}]). {cause}")
    Av, Ar, _, As = _parts(A)
    Pv, Pr, Pc, Ps = _parts(P)
    l1 = torch.zeros(As[0], dtype=Av.dtype, device=Av.device).index_add_(0, Ar, Av.abs())
    weights = torch.zeros(Ps[1], dtype=Pv.dtype, device=Pv.device).index_add_(0, Pc, Pv.abs() * l1[Pr])
    bound = torch.finfo(values.dtype).eps * float(Pv.abs().max()) * float(weights.max())
    if float(diagonal.max()) <= bound:
        warnings.warn(f"the auxiliary matrix {name} is no larger than the round-off of its products (diagonal "
                      f"entries up to {float(diagonal.max()):.2e}, round-off up to {bound:.2e}). {cause}")
    return Q


def _columns(P: SparseMatrix, start: int, step: int) -> SparseMatrix:
    """The columns ``start::step`` of ``P``, renumbered."""
    values, row, col, (n_rows, n_cols) = _parts(P)
    keep = col % step == start
    return SparseMatrix(values[keep], row[keep], torch.div(col[keep], step, rounding_mode="floor"),
                        shape=(n_rows, (n_cols - start + step - 1) // step))


# ---------------------------------------------------------------------------
# auxiliary solvers
# ---------------------------------------------------------------------------
def _pyamg_available() -> bool:
    return importlib.util.find_spec("pyamg") is not None


def _scipy_csr(matrix, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A SciPy sparse matrix as a ``torch.sparse_csr_tensor`` (duplicates summed, column indices sorted)."""
    import numpy as np

    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr.astype(np.int64)),
                                   torch.from_numpy(matrix.indices.astype(np.int64)),
                                   torch.from_numpy(np.ascontiguousarray(matrix.data, dtype=np.float64)),
                                   size=matrix.shape).to(dtype=dtype, device=device)


def _coarse_inverse(dense: torch.Tensor) -> torch.Tensor:
    """The inverse of a symmetric positive (semi)definite dense matrix, in float64: from its Cholesky factor, or,
    when that fails, the pseudo-inverse from its eigenvalues (a singular coarsest matrix); symmetric."""
    factor, info = torch.linalg.cholesky_ex(dense)
    if int(info) == 0:
        inverse = torch.cholesky_inverse(factor)
    else:
        w, V = torch.linalg.eigh(dense)
        keep = w > w.abs().max() * dense.shape[0] * torch.finfo(dense.dtype).eps
        inverse = (V[:, keep] / w[keep]) @ V[:, keep].T
    return (inverse + inverse.T) / 2


class _AMGCycle:
    """One symmetric V-cycle over the levels of an algebraic multigrid hierarchy of PyAMG.

    ``sweeps`` l1-Jacobi sweeps ``x += D_l1⁻¹ (b - A_l x)`` before and after the coarse-grid correction, the
    transpose of the interpolation as restriction, and on the coarsest level the product with an inverse
    computed once at the setup. Every step reduces the error in the energy norm (the spectrum of
    ``D_l1⁻¹ A_l`` lies in ``(0, 1]`` for every symmetric positive definite ``A_l``), so the cycle is a fixed
    symmetric positive definite linear map for every matrix and degree.
    """

    #: The size up to which the coarsest level is inverted as a dense matrix; a larger one is factored sparse.
    DENSE_COARSE = 4096

    def __init__(self, hierarchy, dtype: torch.dtype, device: torch.device, sweeps: int):
        import numpy as np

        self.sweeps = sweeps
        self.levels = []                                    # (A_l, P_l, P_lᵀ, D_l1⁻¹) above the coarsest level
        for level in hierarchy.levels[:-1]:
            l1 = np.asarray(abs(level.A).sum(axis=1), dtype=np.float64).ravel()
            dinv = torch.from_numpy(np.where(l1 > 0, 1.0 / np.where(l1 > 0, l1, 1.0), 0.0))
            self.levels.append((_scipy_csr(level.A, dtype, device), _scipy_csr(level.P, dtype, device),
                                _scipy_csr(level.P.T, dtype, device), dinv.to(dtype=dtype, device=device)))
        coarse = hierarchy.levels[-1].A
        self.sizes = [int(level.A.shape[0]) for level in hierarchy.levels]
        if coarse.shape[0] <= self.DENSE_COARSE:
            dense = torch.from_numpy(np.asarray(coarse.toarray(), dtype=np.float64))
            self._coarse = _coarse_inverse(dense).to(dtype=dtype, device=device)
            self._coarse_solve = None
        else:
            values = torch.from_numpy(np.asarray(coarse.tocoo().data, dtype=np.float64)).to(dtype=dtype, device=device)
            row = torch.from_numpy(coarse.tocoo().row.astype(np.int64)).to(device)
            col = torch.from_numpy(coarse.tocoo().col.astype(np.int64)).to(device)
            self._coarse_solve = direct_solver(SparseMatrix(values, row, col, shape=tuple(coarse.shape)))

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        return self._cycle(0, r)

    def _cycle(self, index: int, b: torch.Tensor) -> torch.Tensor:
        if index == len(self.levels):
            return self._coarse @ b if self._coarse_solve is None else self._coarse_solve(b)
        A, P, Pt, dinv = self.levels[index]
        x = dinv * b
        for _ in range(self.sweeps - 1):
            x = x + dinv * (b - _mv(A, x))
        x = x + _mv(P, self._cycle(index + 1, _mv(Pt, b - _mv(A, x))))
        for _ in range(self.sweeps):
            x = x + dinv * (b - _mv(A, x))
        return x

    def __repr__(self) -> str:
        return f"_AMGCycle(sizes={self.sizes}, sweeps={self.sweeps})"


def amg_solver(method: str = "ruge_stuben", *, sweeps: int = 1, **options) -> Callable:
    r"""A factory of algebraic multigrid V-cycles for auxiliary matrices (experimental).

    PyAMG builds the hierarchy (the coarse matrices and the interpolations)
    on the CPU; the V-cycle runs here, with ``torch.sparse`` on the device
    and in the dtype of the matrix: ``sweeps`` l1-Jacobi sweeps
    ``x += D_l1⁻¹ (b - A_l x)`` before and after the coarse-grid
    correction, the transpose of the interpolation as restriction, and on
    the coarsest level the product with its inverse, computed once at the
    setup. The spectrum of ``D_l1⁻¹ A_l`` lies in ``(0, 1]`` for every
    symmetric positive definite matrix, so every sweep reduces the error in
    the energy norm and the cycle is a fixed symmetric positive definite
    linear map, whatever the degree of the auxiliary space.

    Parameters
    ----------
    method : {'ruge_stuben', 'smoothed_aggregation'}
        The coarsening of PyAMG. Default ``"ruge_stuben"``: classical AMG with
        the second pass of the Ruge–Stüben splitting
        (``CF=("RS", {"second_pass": True})`` unless ``CF`` is given;
        ``CF="RS"`` is the first pass alone).
    sweeps : int, optional
        The l1-Jacobi sweeps before and after the coarse-grid correction on
        every level. Default 1.
    **options
        Passed to PyAMG's ``ruge_stuben_solver`` or
        ``smoothed_aggregation_solver``, e.g. ``max_coarse`` (default 64),
        ``max_levels`` (default 10), ``strength`` (a threshold of the
        classical, or for smoothed aggregation the symmetric, strength of
        connection, default 0.25; or a strength option of PyAMG) and ``CF``.
        PyAMG's smoother and coarse-solver options build its own cycle,
        which is not used.

    Notes
    -----
    PyAMG's classical interpolation reaches the neighbours only. With the
    first pass of the Ruge–Stüben splitting alone the iteration counts grow
    under refinement on unstructured tetrahedral meshes; the second pass,
    which gives every pair of strongly connected fine points a common coarse
    point, keeps them nearly level (``examples/maxwell/README.md`` has the
    measurements). At a jump of a coefficient, classical interpolation can
    leave one near-null mode of the auxiliary problem almost uncorrected
    (an eigenvalue of ``B A`` below ``1e-4``); ``interpolation="direct"``
    corrected it in the measurements there, but took two to three times
    the iterations for ``ADS`` at degree 2 and ``AMS`` at degree 3, so it
    is not the default.
    torch-sla's own cycle of the PyAMG hierarchy smooths with point Jacobi
    of the fixed weight ``2/3``, which diverges on the levels of
    the auxiliary matrices of degree 3 and 4 (``2/3 · λ_max(D⁻¹ A_l)`` up to
    6), and solves the coarsest level by a least-squares solve in every
    cycle, whose result varies between calls with Intel MKL: neither is a
    fixed positive definite preconditioner for conjugate gradients, so it is
    not used.

    Returns
    -------
    Callable
        ``factory(A) -> cycle``: for a :class:`~tensormesh.sparse.SparseMatrix`
        ``A``, the cycle on its hierarchy, a callable ``r ↦ z`` on vectors
        of the device and dtype of ``A``.

    Raises
    ------
    ImportError
        When the factory is called without PyAMG installed.
    """
    if method not in ("smoothed_aggregation", "ruge_stuben"):
        raise ValueError(f"method must be 'ruge_stuben' or 'smoothed_aggregation', got {method!r}")
    if not isinstance(sweeps, int) or isinstance(sweeps, bool) or sweeps < 1:
        raise ValueError(f"sweeps must be a positive integer, got {sweeps!r}")
    strength_kind = "classical" if method == "ruge_stuben" else "symmetric"
    options.setdefault("max_levels", 10)
    options.setdefault("max_coarse", 64)
    strength = options.setdefault("strength", 0.25)
    if isinstance(strength, (int, float)) and not isinstance(strength, bool):
        options["strength"] = (strength_kind, {"theta": float(strength)})
    if method == "ruge_stuben":
        options.setdefault("CF", ("RS", {"second_pass": True}))

    def build(A: SparseMatrix):
        if not _pyamg_available():
            raise ImportError("the 'amg' auxiliary solver needs PyAMG: pip install pyamg (or the extra "
                              "tensormesh-fem[pyamg]); or pass solver='direct' or a callable")
        import pyamg

        values = A.values.detach()
        matrix = A.to_scipy_coo().tocsr().astype("float64")
        create = pyamg.ruge_stuben_solver if method == "ruge_stuben" else pyamg.smoothed_aggregation_solver
        return _AMGCycle(create(matrix, **options), values.dtype, values.device, sweeps)

    build.options = dict(options, method=method, sweeps=sweeps)
    return build


#: The AmgX configuration of :func:`~tensormesh.space.auxiliary.amgx_solver` (the solver block of a ``config_version`` 2
#: configuration): one V-cycle of classical AMG with PMIS coarsening, distance-two interpolation and one
#: l1-Jacobi sweep before and after, a symmetric positive definite cycle. The configuration torch-sla
#: builds for ``method="amg"`` (torch-amgx's preset) stops at an absolute residual of 1e-3 and leaves
#: the smoother and the coarsening to AmgX's defaults, which does not make a fixed symmetric cycle for
#: conjugate gradients. The residual is monitored with tolerance 0 (one cycle, never fewer):
#: torch-amgx reads the residual history after each solve, and AmgX reports an error there when there
#: is none. Read-only: pass changes to :func:`~tensormesh.space.auxiliary.amgx_solver`.
AMGX_CONFIG = types.MappingProxyType({
    "solver": "AMG", "scope": "main", "algorithm": "CLASSICAL", "selector": "PMIS", "interpolator": "D2",
    "max_iters": 1, "cycle": "V", "presweeps": 1, "postsweeps": 1, "max_levels": 50, "min_coarse_rows": 32,
    "coarse_solver": "DENSE_LU_SOLVER", "monitor_residual": 1, "store_res_history": 1, "tolerance": 0.0,
    "convergence": "ABSOLUTE", "norm": "L2", "print_solve_stats": 0,
    "smoother": types.MappingProxyType({"scope": "smoother", "solver": "JACOBI_L1"}),
})


def _plain(config):
    """A configuration as plain, independent dicts (for JSON and for changes that must not reach the original)."""
    if isinstance(config, (dict, types.MappingProxyType)):
        return {key: _plain(value) for key, value in config.items()}
    return config


def amgx_solver(config: Union[None, dict, str] = None) -> Callable:
    r"""A factory of AmgX V-cycles on the GPU for auxiliary matrices (experimental).

    One V-cycle of the algebraic multigrid of NVIDIA AmgX, set up and run on
    the GPU, through torch-sla's AmgX backend (``amgx_preconditioner``; needs
    the optional package ``torch-amgx`` and CUDA matrices).

    Parameters
    ----------
    config : dict or str, optional
        A dict updates the entries of the solver block of
        :data:`~tensormesh.space.auxiliary.AMGX_CONFIG` (e.g. ``{"presweeps": 2, "postsweeps": 2}``); a
        string is a complete AmgX configuration (``config_version`` 2) and
        is used as it is. Keep the cycle symmetric (as many sweeps of a
        symmetric smoother before as after, one iteration): conjugate
        gradients needs a symmetric positive definite preconditioner.

    Returns
    -------
    Callable
        ``factory(A) -> cycle`` for a CUDA :class:`~tensormesh.sparse.SparseMatrix`;
        ``factory.config`` is the configuration string.

    Notes
    -----
    torch-sla keeps the setup in its solver cache (a few entries, keyed on the
    matrix), which holds GPU memory until it is evicted.
    """
    if isinstance(config, str):
        text = config
    elif config is None or isinstance(config, (dict, types.MappingProxyType)):
        text = json.dumps({"config_version": 2, "solver": {**_plain(AMGX_CONFIG), **_plain(config or {})}})
    else:
        raise TypeError(f"config must be None, a dict or an AmgX configuration string, got {type(config).__name__}")
    if "config_version" not in text:
        raise ValueError("an AmgX configuration string must set config_version (use 2)")

    def build(A: SparseMatrix):
        values = A.values.detach()
        if values.device.type != "cuda":
            raise ValueError("the AmgX auxiliary solver needs a CUDA matrix; use solver='amg' or 'direct' on the CPU")
        if not _amgx_available():
            raise ImportError("the 'amgx' auxiliary solver needs torch-amgx (pip install torch-amgx) and CUDA")
        from torch_sla.backends.amgx_backend import amgx_preconditioner     # not exported by torch-sla (0.4)

        return amgx_preconditioner(values, A.row_indices, A.col_indices, tuple(int(n) for n in A.shape), method=text)

    build.config = text
    return build


def direct_solver(A: SparseMatrix) -> Callable:
    r"""An exact auxiliary solver: a sparse factorization of ``A`` (experimental).

    torch-sla's ``SparseTensor.factorize`` (SuperLU on the CPU, cuDSS on a
    GPU) where it exists, SciPy's SuperLU on the CPU otherwise (the vectors
    are moved to the CPU and back). Cost and memory grow faster than the
    number of unknowns; use it on moderate auxiliary problems or to measure
    the preconditioner with exact auxiliary solves.
    """
    values, row, col, shape = _parts(A)
    matrix = SparseMatrix(values, row, col, shape=shape)
    if hasattr(matrix, "factorize"):
        try:
            factors = matrix.factorize(matrix_type="spd")
            return lambda r: factors.solve(r)
        except Exception as error:          # only a backend that is not there falls back, with a warning
            if not _unavailable(error):
                raise
            warnings.warn(f"the sparse factorization of torch-sla is not available for this matrix ({error}); "
                          "SciPy's SuperLU factors it on the CPU instead")
    elif values.device.type != "cpu":
        warnings.warn("this torch-sla has no SparseTensor.factorize: SciPy's SuperLU factors the auxiliary matrix "
                      "on the CPU, and every solve moves the vectors there and back")
    import numpy as np
    from scipy.sparse.linalg import splu

    lu = splu(matrix.to_scipy_coo().tocsc())

    def apply(r: torch.Tensor) -> torch.Tensor:
        z = lu.solve(r.detach().cpu().numpy().astype(np.float64))
        return torch.from_numpy(z).to(dtype=r.dtype, device=r.device)

    return apply


def _unavailable(error: BaseException) -> bool:
    """Whether ``error`` says that a backend is not installed or not supported (cuDSS for a CUDA matrix, an older
    torch-sla), rather than that the factorization failed (a singular matrix, out of memory)."""
    return isinstance(error, (ImportError, NotImplementedError, AttributeError)) or (
        isinstance(error, RuntimeError) and "not available" in str(error))


def _amgx_available() -> bool:
    if importlib.util.find_spec("torch_amgx") is None:
        return False
    try:
        from torch_sla import is_amgx_available
        return bool(is_amgx_available())
    except ImportError:                     # an older torch-sla without the AmgX backend
        return False


def _resolve(solver, device: torch.device, vector: str):
    """The auxiliary solver that ``"auto"`` stands for: AmgX on a GPU where it is installed, else PyAMG where it
    is installed, else the direct solver; always the direct solver for the vector matrix of ``"block"``."""
    if not isinstance(solver, str) or solver != "auto":
        return solver
    if vector == "block":
        return "direct"
    if device.type == "cuda" and _amgx_available():
        return "amgx"
    return "amg" if _pyamg_available() else "direct"


def _solver_factory(solver):
    if callable(solver):
        return solver
    if solver == "amg":
        return amg_solver()
    if solver == "amgx":
        return amgx_solver()
    if solver == "direct":
        return direct_solver
    raise ValueError(f"solver must be 'auto', 'amg', 'amgx', 'direct' or a callable, got {solver!r}")


# ---------------------------------------------------------------------------
# conjugate gradients with the adjoint
# ---------------------------------------------------------------------------
def _pcg(matvec, b: torch.Tensor, precond, x0: Optional[torch.Tensor], rtol: float, atol: float,
         maxiter: int) -> Dict:
    """Preconditioned conjugate gradients, stopping at ``||r||_2 <= max(atol, rtol ||b||_2)``.

    ``b = 0`` gives ``x = 0`` (``A`` is nonsingular), whatever ``x0``. The iteration stops early, not converged,
    on a breakdown, which ``breakdown`` describes: a residual that is not finite, ``pᵀ A p <= 0`` (``A`` not
    positive definite) or ``rᵀ z <= 0`` (the preconditioner not positive definite); ``x`` is then the last iterate
    before the failed step.
    """
    b_norm = float(torch.linalg.vector_norm(b))
    tol = max(float(atol), float(rtol) * b_norm) if math.isfinite(b_norm) else float(atol)
    if b_norm == 0.0:
        return dict(x=torch.zeros_like(b), iterations=0, converged=True, residual_norms=[0.0], tolerance=tol,
                    breakdown=None)
    x = torch.zeros_like(b) if x0 is None else x0.detach().clone()
    r = b.clone() if x0 is None else b - matvec(x)
    norms = [float(torch.linalg.vector_norm(r))]
    converged, breakdown, iterations = norms[0] <= tol, None, 0
    if not math.isfinite(norms[0]):
        converged, breakdown = False, "the initial residual is not finite"
    if not converged and breakdown is None:
        z = precond(r)
        rz = torch.dot(r, z)
        p = z.clone()
        while iterations < maxiter:
            q = matvec(p)
            pq = torch.dot(p, q)
            alpha = rz / pq
            x_next = x + alpha * p
            r_next = r - alpha * q
            # one transfer to the host per iteration, as for the residual norm alone: rᵀ z of the residual that
            # made p, pᵀ A p, and the norm of the next residual; a step that fails a check is not taken
            rz_value, pq_value, norm = torch.stack([rz, pq, torch.linalg.vector_norm(r_next)]).tolist()
            if not rz_value > 0:
                where = "for the first residual" if iterations == 0 else f"after iteration {iterations}"
                breakdown = f"rᵀ z = {rz_value:.3e} {where}: the preconditioner is not positive definite"
                break
            if not pq_value > 0:
                breakdown = (f"pᵀ A p = {pq_value:.3e} in iteration {iterations + 1}: A is not positive definite "
                             "(or the iteration reached the round-off of A)")
                break
            if not math.isfinite(norm):
                breakdown = f"the residual is not finite in iteration {iterations + 1}"
                break
            x, r = x_next, r_next
            iterations += 1
            norms.append(norm)
            if norm <= tol:
                converged = True
                break
            z = precond(r)
            rz_new = torch.dot(r, z)
            p = z + (rz_new / rz) * p
            rz = rz_new
    return dict(x=x, iterations=iterations, converged=converged, residual_norms=norms, tolerance=tol,
                breakdown=breakdown)


def _not_converged(what: str, out: Dict, maxiter: int) -> str:
    if out.get("breakdown"):
        return f"{what} broke down after {out['iterations']} iterations: {out['breakdown']}"
    return (f"{what} did not converge in {maxiter} iterations (residual {out['residual_norms'][-1]:.3e}, "
            f"tolerance {out['tolerance']:.3e})")


class _CGSolve(torch.autograd.Function):
    """``x = A⁻¹ b`` by preconditioned CG; the backward pass solves ``Aᵀ λ = ∂L/∂x`` alike (A symmetric)."""

    @staticmethod
    def forward(ctx, values, row, col, shape, b, x0, precond, options, report):
        A = precond._system(values, row, col, shape)
        out = _pcg(lambda v: _mv(A, v), b.detach(), precond, x0, **options)
        report.update({key: out[key] for key in ("iterations", "converged", "residual_norms", "tolerance",
                                                 "breakdown")})
        ctx.save_for_backward(row, col, out["x"])
        ctx.A, ctx.precond, ctx.options, ctx.report = A, precond, options, report
        return out["x"]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_x):
        row, col, x = ctx.saved_tensors
        # The adjoint system for the unit vector ∂L/∂x / ||∂L/∂x||, scaled back after (as torch-sla's adjoint
        # solves do), to the relative tolerance rtol of the forward solve: an absolute tolerance does not scale
        # with ∂L/∂x and would end the iteration before the first step (zero gradients) once ||∂L/∂x|| <= atol,
        # and early above. atol only where rtol is 0, then relative to ||∂L/∂x||.
        norm = float(torch.linalg.vector_norm(grad_x))
        options = dict(ctx.options, atol=0.0 if ctx.options["rtol"] > 0 else ctx.options["atol"])
        if norm == 0.0:
            lam, adjoint = torch.zeros_like(grad_x), dict(iterations=0, converged=True, breakdown=None)
        else:
            adjoint = _pcg(lambda v: _mv(ctx.A, v), (grad_x / norm).contiguous(), ctx.precond, None, **options)
            lam = adjoint["x"] * norm
        ctx.report.update(adjoint_iterations=adjoint["iterations"], adjoint_converged=adjoint["converged"],
                          adjoint_breakdown=adjoint["breakdown"])
        if not adjoint["converged"]:
            warnings.warn(_not_converged("the adjoint conjugate gradients of the backward pass (for ∂L/∂x scaled "
                                         "to norm 1)", adjoint, options["maxiter"]))
        grad_values = -lam[row] * x[col] if ctx.needs_input_grad[0] else None
        grad_b = lam if ctx.needs_input_grad[4] else None
        return grad_values, None, None, None, grad_b, None, None, None, None


# ---------------------------------------------------------------------------
# the preconditioners
# ---------------------------------------------------------------------------
_SMOOTHERS = ("l1_jacobi", "chebyshev")
_CYCLES = ("multiplicative", "additive")
_VECTORS = ("components", "block")


class _AuxiliarySpace:
    """A smoother on ``A`` and corrections in auxiliary spaces ``P B Pᵀ``, as a symmetric cycle."""

    def _setup(self, A, transfers, solver, smoother, sweeps, cycle):
        if smoother not in _SMOOTHERS:
            raise ValueError(f"smoother must be one of {_SMOOTHERS}, got {smoother!r}")
        if not isinstance(sweeps, int) or isinstance(sweeps, bool) or sweeps < 1:
            raise ValueError(f"sweeps must be a positive integer, got {sweeps!r}")
        if cycle not in _CYCLES:
            raise ValueError(f"cycle must be one of {_CYCLES}, got {cycle!r}")
        self.smoother, self.sweeps, self.cycle = smoother, sweeps, cycle
        values, row, col, shape = _parts(A)
        self.n = shape[0]
        self.dtype, self.device = values.dtype, values.device
        self._A = _csr(values, row, col, shape)
        self._source = _identity(values, row, col, shape)
        coo = self._A.to_sparse_coo().coalesce()
        l1 = torch.zeros(self.n, dtype=values.dtype, device=values.device)
        l1.index_add_(0, coo.indices()[0], coo.values().abs())
        del coo
        self._dinv = 1.0 / torch.where(l1 > 0, l1, torch.ones_like(l1))
        if smoother == "chebyshev":
            # the spectrum of D_l1⁻¹ A lies in (0, 1]; a few power steps tighten the upper end
            top = 1.0
            if self.n:
                v = torch.randn(self.n, dtype=values.dtype, device=values.device,
                                generator=torch.Generator(device=values.device).manual_seed(0))
                for _ in range(12):
                    w = self._dinv * _mv(self._A, v)
                    top = float(torch.dot(v, w / self._dinv) / torch.dot(v, v / self._dinv))
                    v = w / torch.linalg.vector_norm(w)
                if not (math.isfinite(top) and top > 0):
                    raise ValueError(f"the power iteration on D_l1⁻¹ A gives the Rayleigh quotient {top:.3e} for "
                                     "the top of its spectrum, which lies in (0, 1] for a symmetric positive "
                                     "definite A: A is not symmetric positive definite")
            self._bounds = (0.3 * min(1.0, 1.1 * top), min(1.0, 1.1 * top))
        if self.device.type == "cuda" and isinstance(solver, str) and solver in ("amgx", "direct"):
            # AmgX and cuDSS allocate outside PyTorch: release the blocks the sparse products left in its cache
            torch.cuda.empty_cache()
        # transfers: a list of (name, P, factory or prebuilt solver) for the corrections
        self._corrections = {}
        for name, P, build in transfers:
            t0 = time.perf_counter()
            Pv, Pr, Pc, Ps = _parts(P)
            P_csr, Pt_csr = _csr(Pv, Pr, Pc, Ps), _csr(Pv, Pc, Pr, (Ps[1], Ps[0]))
            solve = build()
            self._corrections[name] = (P_csr, Pt_csr, solve)
            self.timings[name] = time.perf_counter() - t0

    def _residual(self, r, x):
        return r - _mv(self._A, x)

    def _system(self, values, row, col, shape):
        """The CSR matrix of the setup while the matrix is unchanged since (same storage, indices and version
        counter of the values), else a new one: a solve after an in-place change of the values uses them."""
        if _identity(values, row, col, shape) == self._source:
            return self._A
        return _csr(values.detach(), row, col, shape)

    def _smooth(self, r, x=None):
        if self.smoother == "chebyshev":
            return self._chebyshev(r, x)
        for sweep in range(self.sweeps):
            if x is None:
                x = self._dinv * r
            else:
                x = x + self._dinv * self._residual(r, x)
        return x

    def _chebyshev(self, r, x=None):
        """The Chebyshev polynomial of degree ``sweeps`` in ``D_l1⁻¹ A`` on ``[λ_low, λ_top]`` (Saad, Alg. 12.1)."""
        low, top = self._bounds
        theta, delta = (top + low) / 2, (top - low) / 2
        sigma = theta / delta
        rho = 1.0 / sigma
        res = r if x is None else self._residual(r, x)
        d = self._dinv * res / theta
        x = d if x is None else x + d
        for _ in range(self.sweeps - 1):
            res = res - _mv(self._A, d)
            rho_new = 1.0 / (2.0 * sigma - rho)
            d = (rho_new * rho) * d + (2.0 * rho_new / delta) * (self._dinv * res)
            x = x + d
            rho = rho_new
        return x

    def _correct(self, name, res):
        P, Pt, solve = self._corrections[name]
        return _mv(P, solve(_mv(Pt, res)))

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        """``z ≈ A⁻¹ r`` for a vector ``r`` of length ``n`` (one cycle)."""
        if not isinstance(r, torch.Tensor) or r.dim() != 1 or r.shape[0] != self.n:
            raise ValueError(f"expected a vector of length {self.n}, got "
                             f"{tuple(r.shape) if isinstance(r, torch.Tensor) else type(r).__name__}")
        if r.is_complex():
            raise TypeError(f"r must be real, got {r.dtype}: AMS and ADS are for real symmetric positive definite "
                            "matrices")
        r = r.detach().to(dtype=self.dtype, device=self.device)
        if self.cycle == "additive":
            z = self._smooth(r)
            for step in self._steps:
                z = z + self._step(step, r)
            return z
        # symmetric: the steps forward and back (the last one once), a group of names added up
        x = self._smooth(r)
        for step in self._steps + self._steps[-2::-1]:
            x = x + self._step(step, self._residual(r, x))
        return self._smooth(r, x)

    def _step(self, step, res):
        names = step if isinstance(step, tuple) else (step,)
        z = self._correct(names[0], res)
        for name in names[1:]:
            z = z + self._correct(name, res)
        return z

    def solve(self, b: torch.Tensor, *, x0: Optional[torch.Tensor] = None, rtol: float = 1e-8,
              atol: float = 0.0, maxiter: Optional[int] = None, return_info: bool = False):
        r"""Solve ``A x = b`` by conjugate gradients preconditioned with this cycle.

        Parameters
        ----------
        b : torch.Tensor
            ``[n]`` right-hand side.
        x0 : torch.Tensor, optional
            Initial guess (default zero).
        rtol, atol : float
            Stop when ``||b - A x||_2 <= max(atol, rtol ||b||_2)`` (the
            recursively updated residual). Default ``1e-8`` and ``0``.
        maxiter : int, optional
            Default ``max(100, n)``.
        return_info : bool
            Also return a dict with ``iterations``, ``converged``,
            ``residual_norms`` (``[iterations + 1]``), ``tolerance`` and
            ``breakdown`` (``None``, or why the iteration stopped early: a
            residual that is not finite, ``pᵀ A p <= 0`` or ``rᵀ z <= 0``);
            a backward pass adds ``adjoint_iterations``,
            ``adjoint_converged`` and ``adjoint_breakdown``.

        Returns
        -------
        torch.Tensor or (torch.Tensor, dict)
            ``x``, differentiable with respect to ``b`` and the values of the
            matrix given to the constructor. The backward pass solves
            ``A λ = ∂L/∂x`` for ``∂L/∂x`` scaled to norm 1, to the relative
            tolerance ``rtol`` (``atol`` where ``rtol`` is 0), and scales
            ``λ`` back, so that the gradients are as accurate for small as
            for large ``∂L/∂x``. A solve, forward or adjoint, that does not
            converge or breaks down warns.
        """
        A = self._matrix
        if not isinstance(b, torch.Tensor) or b.dim() != 1 or b.shape[0] != self.n:
            raise ValueError(f"b must be a vector of length {self.n}")
        if x0 is not None and (not isinstance(x0, torch.Tensor) or x0.dim() != 1 or x0.shape[0] != self.n):
            raise ValueError(f"x0 must be a vector of length {self.n}")
        for name, vector in (("b", b), ("x0", x0)):
            if vector is not None and vector.is_complex():
                raise TypeError(f"{name} must be real, got {vector.dtype}: AMS and ADS are for real symmetric "
                                "positive definite matrices")
        tolerances = {}
        for name, value in (("rtol", rtol), ("atol", atol)):
            try:
                tolerances[name] = float(value)
            except (TypeError, ValueError):
                tolerances[name] = math.nan
            if not (math.isfinite(tolerances[name]) and tolerances[name] >= 0):
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        maxiter = max(100, self.n) if maxiter is None else int(maxiter)
        if maxiter < 0:
            raise ValueError(f"maxiter must be >= 0, got {maxiter}")
        report: Dict = {}
        options = dict(tolerances, maxiter=maxiter)
        values = A.values
        x = _CGSolve.apply(values, A.row_indices, A.col_indices, (self.n, self.n),
                           b.to(dtype=values.dtype, device=values.device),
                           None if x0 is None else x0.to(dtype=values.dtype, device=values.device),
                           self, options, report)
        if not report["converged"]:
            warnings.warn(_not_converged("conjugate gradients", report, maxiter))
        return (x, report) if return_info else x

    def _check_matrix(self, A, space, family, name):
        if not isinstance(space, FunctionSpace) or not isinstance(space.family, family):
            raise ValueError(f"{name} needs a FunctionSpace of the family {family.name!r}, got "
                             f"{getattr(getattr(space, 'family', None), 'name', type(space).__name__)!r}")
        values, row, col, shape = _parts(A)
        if shape[0] != shape[1]:
            raise ValueError(f"A must be square, got the shape {shape}")
        if not values.is_floating_point() or values.is_complex():
            raise TypeError(f"A must have real floating values, got {values.dtype}")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("A has values that are not finite")
        on = row == col
        diagonal = torch.zeros(shape[0], dtype=values.dtype, device=values.device).index_add_(0, row[on], values[on])
        negative = int((diagonal < 0).sum())
        if negative:
            raise ValueError(f"A has {negative} negative diagonal entries: it is not symmetric positive definite")
        self._matrix = A


class AMS(_AuxiliarySpace):
    r"""The auxiliary-space Maxwell preconditioner of an ``"N1curl"`` matrix (experimental).

    For the matrix ``A`` of ``(α curl u, curl v) + (β u, v)`` with ``α > 0``,
    ``β > 0`` (see :mod:`tensormesh.space.auxiliary` for the algorithm).

    Parameters
    ----------
    A : SparseMatrix
        The symmetric positive definite matrix on the DOFs of ``space``, or
        on its free DOFs ``~space.boundary_dofs(selector)`` (in their order)
        when ``essential`` is given, e.g. the inner block of a
        :class:`~tensormesh.Condenser` with ``dirichlet_mask =
        space.boundary_dofs(selector)``.
    space : FunctionSpace
        The ``"N1curl"`` space of degree ``k``.
    essential : None, bool, str or torch.Tensor, optional
        The facets with the essential condition ``n × u = 0``, as for
        :func:`~tensormesh.space.discrete_derivative`: ``True`` for every
        boundary facet, a side-set name, a boolean facet mask or facet ids.
        The auxiliary spaces then vanish on these facets too. Default none.
    solver : 'auto', 'amg', 'amgx', 'direct' or collections.abc.Callable, optional
        The auxiliary solvers (see the module notes). Default ``"auto"``.
    smoother : 'chebyshev' or 'l1_jacobi', optional
        The smoother on ``A`` (see the module notes). Default
        ``"chebyshev"``.
    sweeps : int, optional
        The degree of the Chebyshev polynomial, or the number of l1-Jacobi
        sweeps, before and after the corrections. Default 2.
    cycle : 'multiplicative' or 'additive', optional
        Default ``"multiplicative"``.
    vector : 'components' or 'block', optional
        ``"components"`` (default): one correction per component,
        ``Π_c B_c Π_cᵀ`` with ``Π_c = Π[:, c::D]`` and ``B_c`` the solver of
        ``Π_cᵀ A Π_c`` (``D`` scalar auxiliary problems), taken one after
        another (see the module notes). ``"block"``: one solver for the vector
        matrix ``Πᵀ A Π`` (node-major), ``"direct"`` or a callable only
        (``"auto"`` is ``"direct"``): it takes fewer iterations with exact
        solves, but needs a systems AMG to scale, which torch-sla does not
        provide.
    gradient : bool, optional
        Correct in the gradient space (default). ``False`` leaves it out, for
        the singular matrix of ``(β curl u, curl v)`` whose gradient matrix
        vanishes (as inside :class:`ADS`).

    Attributes
    ----------
    G : SparseMatrix
        The discrete gradient (restricted with ``essential``).
    Pi : SparseMatrix
        The interpolation (restricted with ``essential``).
    auxiliary_solver : str or collections.abc.Callable
        The auxiliary solver in use (``"auto"`` resolved).
    timings : dict
        Seconds spent in the setup: ``"maps"`` (``G`` and ``Π``),
        ``"galerkin"`` (the auxiliary matrices) and one entry per correction
        (``"G"``, ``"Pi"`` or ``"Pi0"``, ``"Pi1"``, ...) for its solver.

    Examples
    --------
    .. code-block:: python

        W = FunctionSpace(mesh, "N1curl", 1)
        K = CurlCurlMass.from_spaces({"E": W})(element_data={"alpha": alpha, "beta": beta})
        condenser = Condenser(W.boundary_dofs())
        A, f = condenser(K, load)
        ams = AMS(A, W, essential=True)
        x, info = ams.solve(f, rtol=1e-8, return_info=True)
        info["iterations"]
    """

    def __init__(self, A, space, *, essential=None, solver="auto", smoother: str = "chebyshev",
                 sweeps: int = 2, cycle: str = "multiplicative", vector: str = "components",
                 gradient: bool = True):
        self._check_matrix(A, space, N1curlFamily, "AMS")
        if vector not in _VECTORS:
            raise ValueError(f"vector must be one of {_VECTORS}, got {vector!r}")
        self.space, self.essential, self.vector, self.gradient = space, essential, vector, bool(gradient)
        values, row, col, shape = _parts(A)
        dtype, device = values.dtype, values.device
        self.timings = {}
        t0 = time.perf_counter()
        with torch.no_grad():
            nodal = FunctionSpace(space.mesh, "Lagrange", space.degree)
            self.G = discrete_gradient(nodal, space, essential=essential, dtype=dtype, device=device)
            Pi = nodal_interpolation(nodal, space, essential=essential, dtype=dtype, device=device)
            self.Pi = SparseMatrix(*_parts(Pi)[:3], shape=_parts(Pi)[3])
        if self.G.shape[0] != shape[0]:
            raise ValueError(f"A has {shape[0]} rows, the space has {self.G.shape[0]} DOFs"
                             + (" off the essential facets" if essential not in (None, False) else "")
                             + ": pass the matrix on those DOFs and the essential facets that removed the others")
        self.timings["maps"] = time.perf_counter() - t0
        matrix = SparseMatrix(values, row, col, shape=shape)
        solver = self.auxiliary_solver = _resolve(solver, device, vector)
        factory = _solver_factory(solver)
        t0 = time.perf_counter()
        dim = space.dim
        maps = [("G", self.G, factory)] if self.gradient else []
        if vector == "components":
            maps += [(f"Pi{c}", _columns(self.Pi, c, dim), factory) for c in range(dim)]
        else:
            maps.append(("Pi", self.Pi, _block_factory(solver, factory)))
        if self.gradient:
            causes = {"G": "Gᵀ A G is the matrix of (β ∇φ, ∇ψ): β = 0, or β / α below the precision of "
                           f"{dtype}, leaves it zero up to round-off and A singular. Add a mass term β > 0, or "
                           "pass gradient=False to precondition a singular curl-curl matrix (for consistent "
                           "right-hand sides)", "Pi": "A is not symmetric positive definite"}
        else:
            causes = {"Pi": "A is not symmetric positive semidefinite, or its values are of the order of their "
                            "round-off (inside ADS: β = 0, or β / α below the precision of the dtype)"}
        transfers, order = [], []
        for name, P, build in maps:
            if shape[0] and P.shape[1]:                     # an empty space needs no correction
                Q = _auxiliary_matrix(P, matrix, f"{_label(name)}ᵀ A {_label(name)}", causes[name[:2]])
                transfers.append((name, P, _bind(build, Q)))
                order.append(name)
        self.timings["galerkin"] = time.perf_counter() - t0
        self._setup(A, transfers, solver, smoother, sweeps, cycle)
        self._steps = order

    def __repr__(self) -> str:
        return (f"AMS(n={self.n}, degree={self.space.degree}, cycle={self.cycle!r}, vector={self.vector!r}, "
                f"gradient={self.gradient}, sweeps={self.sweeps}, dtype={self.dtype}, device={self.device})")


class ADS(_AuxiliarySpace):
    r"""The auxiliary-space divergence preconditioner of an ``"RT"`` matrix (experimental).

    For the matrix ``A`` of ``(α div u, div v) + (β u, v)`` with ``α > 0``,
    ``β > 0`` in 3-D (see :mod:`tensormesh.space.auxiliary`): the smoother of
    :class:`AMS`, the correction ``C B_C Cᵀ`` with the discrete curl ``C`` and
    an :class:`AMS` cycle (without gradient correction) of ``Cᵀ A C`` as
    ``B_C``, and the corrections ``Π_c B_c Π_cᵀ`` of the components of the
    interpolation ``Π`` of vector ``"Lagrange"`` fields of the same degree,
    in the order ``C, Π_0, Π_1, Π_2, Π_1, Π_0, C``.

    Parameters
    ----------
    A : SparseMatrix
        The symmetric positive definite matrix on the DOFs of ``space`` or on
        its free DOFs (with ``essential``), as for :class:`AMS`.
    space : FunctionSpace
        The ``"RT"`` space of degree ``k`` on a tetrahedral mesh.
    essential, solver, smoother, sweeps, cycle, vector
        As for :class:`AMS`; ``essential`` gives the facets with ``n · u =
        0``, and the inner :class:`AMS` gets the same facets.

    Attributes
    ----------
    C : SparseMatrix
        The discrete curl (restricted with ``essential``).
    Pi : SparseMatrix
        The interpolation (restricted with ``essential``).
    auxiliary_solver : str or collections.abc.Callable
        The auxiliary solver in use (``"auto"`` resolved).
    inner : AMS or None
        The cycle that approximates ``(Cᵀ A C)⁻¹`` (``None`` for an empty
        matrix).
    timings : dict
        As for :class:`AMS`, with ``"curl"`` for the inner cycle.
    """

    def __init__(self, A, space, *, essential=None, solver="auto", smoother: str = "chebyshev",
                 sweeps: int = 2, cycle: str = "multiplicative", vector: str = "components"):
        self._check_matrix(A, space, RTFamily, "ADS")
        if space.dim != 3:
            raise ValueError("ADS is for 3-D 'RT' spaces; in 2-D an 'RT' space is a rotated 'N1curl' space, "
                             "precondition it with AMS")
        if vector not in _VECTORS:
            raise ValueError(f"vector must be one of {_VECTORS}, got {vector!r}")
        self.space, self.essential, self.vector = space, essential, vector
        values, row, col, shape = _parts(A)
        dtype, device = values.dtype, values.device
        self.timings = {}
        t0 = time.perf_counter()
        with torch.no_grad():
            edges = FunctionSpace(space.mesh, "N1curl", space.degree)
            nodal = FunctionSpace(space.mesh, "Lagrange", space.degree)
            self.C = discrete_curl(edges, space, essential=essential, dtype=dtype, device=device)
            Pi = nodal_interpolation(nodal, space, essential=essential, dtype=dtype, device=device)
            self.Pi = SparseMatrix(*_parts(Pi)[:3], shape=_parts(Pi)[3])
        if self.C.shape[0] != shape[0]:
            raise ValueError(f"A has {shape[0]} rows, the space has {self.C.shape[0]} DOFs"
                             + (" off the essential facets" if essential not in (None, False) else "")
                             + ": pass the matrix on those DOFs and the essential facets that removed the others")
        self.timings["maps"] = time.perf_counter() - t0
        matrix = SparseMatrix(values, row, col, shape=shape)
        solver = self.auxiliary_solver = _resolve(solver, device, vector)
        factory = _solver_factory(solver)
        transfers, order, self.inner = [], [], None
        self.timings["galerkin"] = self.timings["curl"] = 0.0
        if shape[0] and self.C.shape[1]:                    # an empty space needs no correction
            t0 = time.perf_counter()
            A_C = _auxiliary_matrix(
                self.C, matrix, "Cᵀ A C",
                "Cᵀ A C is the matrix of (β curl u, curl v): β = 0, or β / α below the precision of "
                f"{dtype}, leaves it zero up to round-off and A singular. Add a mass term β > 0")
            self.timings["galerkin"] = time.perf_counter() - t0
            t1 = time.perf_counter()
            self.inner = AMS(A_C, edges, essential=essential, solver=solver, smoother=smoother, sweeps=sweeps,
                             cycle=cycle, vector=vector, gradient=False)
            self.timings["curl"] = time.perf_counter() - t1
            transfers.append(("C", self.C, lambda: self.inner))
            order.append("C")
        t0 = time.perf_counter()
        dim = space.dim
        if vector == "components":
            maps = [(f"Pi{c}", _columns(self.Pi, c, dim), factory) for c in range(dim)]
        else:
            maps = [("Pi", self.Pi, _block_factory(solver, factory))]
        for name, P, build in maps:
            if shape[0] and P.shape[1]:
                Q = _auxiliary_matrix(P, matrix, f"{_label(name)}ᵀ A {_label(name)}",
                                      "A is not symmetric positive definite")
                transfers.append((name, P, _bind(build, Q)))
                order.append(name)
        self.timings["galerkin"] += time.perf_counter() - t0
        self._setup(A, transfers, solver, smoother, sweeps, cycle)
        self._steps = order

    def __repr__(self) -> str:
        return (f"ADS(n={self.n}, degree={self.space.degree}, cycle={self.cycle!r}, vector={self.vector!r}, "
                f"sweeps={self.sweeps}, dtype={self.dtype}, device={self.device})")


def _bind(factory, matrix):
    return lambda: factory(matrix)


def _label(name: str) -> str:
    """The symbol of a correction in messages: ``"Pi0"`` is ``Π_0``."""
    return "Π" + (f"_{name[2:]}" if name[2:] else "") if name.startswith("Pi") else name


def _block_factory(solver, factory):
    """The solver of the vector matrix ``Πᵀ A Π``: ``"auto"`` is ``"direct"``; algebraic multigrid is refused."""
    if solver in ("amg", "amgx"):
        raise ValueError("vector='block' needs solver='direct' or a callable: the scalar coarsening of 'amg' "
                         "(PyAMG) and 'amgx' (AmgX) does not keep the iteration counts of the vector matrix level; "
                         "use vector='components' with them")
    return factory
