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
V-cycle of classical AMG (Ruge–Stüben coarsening with the second pass) via
``torch_sla.amg`` (``backend="pyamg"``): l1-Jacobi smoothing before and
after the coarse-grid correction on every level and the coarsest level
inverted once at setup (with a scaled pseudo-inverse for singular coarsest
matrices such as pure Neumann conditions), a fixed symmetric positive
definite map (PyAMG builds the hierarchy on the CPU, the cycle runs with
``torch.sparse`` on the device of the matrix; needs the optional dependency
``pyamg``; see :func:`~tensormesh.space.auxiliary.amg_solver`). ``"direct"``
is a sparse factorization (torch-sla's ``SparseTensor.factorize``: SuperLU
on the CPU, cuDSS on a GPU; SciPy's SuperLU where a backend is unavailable),
exact but of superlinear cost. ``"amgx"`` is a V-cycle of NVIDIA AmgX with
PMIS coarsening, distance-two interpolation and l1-Jacobi smoothing, set up
and run on the GPU via ``torch_sla.amg`` (``backend="amgx"``; needs
``torch-amgx`` and CUDA matrices; see
:func:`~tensormesh.space.auxiliary.amgx_solver`). ``"auto"`` (default) takes
``"amgx"`` for CUDA matrices where it is installed, ``"amg"`` where PyAMG is
installed, and ``"direct"`` otherwise. With exact auxiliary solves the
iteration counts stay nearly level under refinement and in ``β``; with
V-cycles they grow as fast as those of the V-cycles on the auxiliary
problems do (``examples/maxwell/README.md`` has the measurements). Call :meth:`~tensormesh.space.AMS.free` (or use a ``with`` block) to release
the auxiliary hierarchies and factorizations owned by the preconditioner
immediately (solvers returned by a caller-supplied ``solver=`` callable are
not freed).

*Use in a Krylov solve.* The preconditioners are callables ``r ↦ z``
(``[n]`` vectors) and can be passed directly to ``torch_sla.solve``.
:meth:`~tensormesh.space.AMS.solve` delegates to ``torch_sla.solve``
(``backend="pytorch"``, ``method="cg"``, ``preconditioner=self``) and is
differentiable (including second derivatives via ``create_graph=True``) with
respect to ``b`` and the values of ``A`` (adjoint method: the backward pass
solves with ``A`` again, preconditioned alike); the preconditioner itself is
a fixed linear map built without a graph, which changes how fast the
iteration converges, not the solution.

**Experimental:** the interface may still change.
"""
import importlib.util
import json
import math
import time
import types
import warnings
from typing import Callable, Optional, Union

import torch
import torch_sla

from ..sparse import SparseMatrix
from .derham import discrete_curl, discrete_gradient, nodal_interpolation
from .families import N1curlFamily, RTFamily
from .space import FunctionSpace

__all__ = ["AMS", "ADS", "amg_solver", "amgx_solver", "direct_solver"]


def _load_amgx_config():
    """Import ``torch_sla.multigrid.AMGX_CONFIG`` and verify torch-sla >= 0.5.0 public APIs."""
    cause = None
    try:
        from torch_sla.multigrid import AMGX_CONFIG as config
    except ImportError as exc:
        missing = "torch_sla.multigrid"
        cause = exc
    else:
        missing = next((name for name in ("amg", "galerkin_product", "solve")
                        if not hasattr(torch_sla, name)), None)
        if missing is None:
            return config
    version = getattr(torch_sla, "__version__", "unknown")
    raise ImportError(
        f"tensormesh.space.auxiliary (AMS, ADS) requires torch-sla >= 0.5.0 "
        f"(missing {missing}); found torch-sla {version}. "
        f'Upgrade with: pip install "torch-sla>=0.5.0"'
    ) from cause


AMGX_CONFIG = _load_amgx_config()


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


def _mv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def _auxiliary_matrix(P: SparseMatrix, A: SparseMatrix, name: str, cause: str) -> SparseMatrix:
    """``Pᵀ A P`` via ``torch_sla.galerkin_product``, checked against the round-off of its products.

    Every column of ``P`` is a nonzero vector that a positive definite ``A`` does not annihilate, so the diagonal
    is positive. A Galerkin matrix that vanishes in exact arithmetic (``Gᵀ A G`` and ``Cᵀ A C`` at ``β = 0``) is
    the round-off of the products, mostly with diagonal entries that are zero or of both signs, which no auxiliary
    solver can take for a positive definite matrix: a ``ValueError`` that gives ``cause``. Its diagonal can also
    come out positive (where ``A`` is assembled from products of rounded values, ``cᵀ A c`` is a sum of squares;
    which of the two depends on how the machine rounds the assembly): a diagonal no larger than the bound
    ``eps · max|P| · max(|P|ᵀ l1)`` of that round-off (``l1`` the row sums of ``|A|``) warns, as it may also be a
    very small ``β``.
    """
    with torch.no_grad():
        Q_sla = torch_sla.galerkin_product(A, P)
    Q = SparseMatrix(Q_sla.values.detach(), Q_sla.row_indices, Q_sla.col_indices,
                     shape=tuple(int(s) for s in Q_sla.sparse_shape))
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


def amg_solver(method: str = "ruge_stuben", *, sweeps: int = 1, **options) -> Callable:
    r"""A factory of algebraic multigrid V-cycles for auxiliary matrices (experimental).

    Delegates to ``torch_sla.amg`` (``backend="pyamg"``): PyAMG builds the
    hierarchy on the CPU and torch-sla runs the V-cycle with ``torch.sparse``
    on the device and in the dtype of the matrix, with ``sweeps`` l1-Jacobi
    sweeps before and after the coarse-grid correction (default weight 4/3, in
    ``(0, 2)`` so every sweep reduces the energy error for any symmetric
    positive definite matrix) and the coarsest level inverted once at setup
    (with a scaled eigendecomposition pseudo-inverse for singular coarsest
    matrices such as pure Neumann conditions). The cycle is a fixed symmetric
    positive definite linear map at every polynomial degree.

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
        Passed to ``torch_sla.amg`` (``backend="pyamg"``), e.g.
        ``max_coarse`` (default 64), ``max_levels`` (default 10), ``strength``
        (default 0.25, or a PyAMG strength option), ``smoother``, ``omega``,
        ``seed``, ``CF`` and ``interpolation``. PyAMG's own cycle options
        (``presmoother``, ``postsmoother``, ``coarse_solver``, ``keep``) are
        rejected by ``torch_sla.amg``.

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

    Returns
    -------
    Callable
        ``factory(A) -> AMGPreconditioner``: for a
        :class:`~tensormesh.sparse.SparseMatrix` ``A``, a
        ``torch_sla.AMGPreconditioner`` callable ``r ↦ z`` on vectors of
        the device and dtype of ``A`` (with ``free()`` to release its
        hierarchy).

    Raises
    ------
    ImportError
        When the factory is called without PyAMG installed.
    """
    if method not in ("smoothed_aggregation", "ruge_stuben"):
        raise ValueError(f"method must be 'ruge_stuben' or 'smoothed_aggregation', got {method!r}")
    if not isinstance(sweeps, int) or isinstance(sweeps, bool) or sweeps < 1:
        raise ValueError(f"sweeps must be a positive integer, got {sweeps!r}")
    options.setdefault("max_levels", 10)
    options.setdefault("max_coarse", 64)
    options.setdefault("strength", 0.25)
    if method == "ruge_stuben":
        options.setdefault("CF", ("RS", {"second_pass": True}))

    def build(A: SparseMatrix):
        if not _pyamg_available():
            raise ImportError("the 'amg' auxiliary solver needs PyAMG: pip install pyamg (or the extra "
                              "tensormesh-fem[pyamg]); or pass solver='direct' or a callable")
        return torch_sla.amg(A, backend="pyamg", method=method, sweeps=sweeps, **options)

    build.options = dict(options, method=method, sweeps=sweeps)
    build._tensormesh_owned = True
    return build


def _plain(config):
    """A configuration as plain, independent dicts (for JSON and for changes that must not reach the original)."""
    if isinstance(config, (dict, types.MappingProxyType)):
        return {key: _plain(value) for key, value in config.items()}
    return config


def amgx_solver(config: Union[None, dict, str] = None) -> Callable:
    r"""A factory of AmgX V-cycles on the GPU for auxiliary matrices (experimental).

    One V-cycle of the algebraic multigrid of NVIDIA AmgX, set up and run on
    the GPU, through ``torch_sla.amg`` (``backend="amgx"``; needs the
    optional package ``torch-amgx`` and CUDA matrices).

    Parameters
    ----------
    config : dict or str, optional
        A dict updates the entries of the solver block of
        :data:`~tensormesh.space.auxiliary.AMGX_CONFIG` (re-exported from
        ``torch_sla.multigrid.AMGX_CONFIG``, e.g.
        ``{"presweeps": 2, "postsweeps": 2}``); a string is a complete AmgX
        configuration (``config_version`` 2) and is used as it is. Keep the
        cycle symmetric (as many sweeps of a symmetric smoother before as
        after, one iteration): conjugate gradients needs a symmetric positive
        definite preconditioner.

    Returns
    -------
    Callable
        ``factory(A) -> AMGPreconditioner`` for a CUDA
        :class:`~tensormesh.sparse.SparseMatrix`; ``factory.config`` is the
        configuration string. The returned ``torch_sla.AMGPreconditioner``
        is not held in ``SOLVER_CACHE`` and releases its AmgX resources when
        freed or garbage-collected.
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
        return torch_sla.amg(A, backend="amgx", config=text)

    build.config = text
    build._tensormesh_owned = True
    return build


class _FactorizedApply:
    """Callable wrapper around a ``torch_sla.SparseFactorization`` exposing ``free()`` and ``freed``."""

    def __init__(self, factors):
        self._factors = factors

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        return self._factors.solve(r)

    @property
    def freed(self) -> bool:
        return bool(self._factors.freed)

    def free(self) -> None:
        self._factors.free()


def direct_solver(A: SparseMatrix) -> Callable:
    r"""An exact auxiliary solver: a sparse factorization of ``A`` (experimental).

    torch-sla's ``SparseTensor.factorize`` (SuperLU on the CPU, cuDSS on a
    GPU) where available, SciPy's SuperLU on the CPU otherwise (the vectors
    are moved to the CPU and back). Cost and memory grow faster than the
    number of unknowns; use it on moderate auxiliary problems or to measure
    the preconditioner with exact auxiliary solves.
    """
    values, row, col, shape = _parts(A)
    matrix = SparseMatrix(values, row, col, shape=shape)
    try:
        factors = matrix.factorize(matrix_type="spd")
    except Exception as error:          # only a backend that is not there falls back, with a warning
        if not _unavailable(error):
            raise
        warnings.warn(f"the sparse factorization of torch-sla is not available for this matrix ({error}); "
                      "SciPy's SuperLU factors it on the CPU instead")
    else:
        return _FactorizedApply(factors)
    import numpy as np
    from scipy.sparse.linalg import splu

    lu = splu(matrix.to_scipy_coo().tocsc())

    def apply(r: torch.Tensor) -> torch.Tensor:
        z = lu.solve(r.detach().cpu().numpy().astype(np.float64))
        return torch.from_numpy(z).to(dtype=r.dtype, device=r.device)

    return apply


direct_solver._tensormesh_owned = True


def _unavailable(error: BaseException) -> bool:
    """Whether ``error`` says that a backend is not installed or not supported (cuDSS for a CUDA matrix, an older
    torch-sla), rather than that the factorization failed (a singular matrix, out of memory)."""
    return isinstance(error, (ImportError, NotImplementedError, AttributeError)) or (
        isinstance(error, RuntimeError) and "not available" in str(error))


def _amgx_available() -> bool:
    if importlib.util.find_spec("torch_amgx") is None:
        return False
    return bool(torch_sla.is_amgx_available())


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
# solve report bridge (dict view over torch_sla.SolveInfo)
# ---------------------------------------------------------------------------
# Warn when a solve reports convergence yet the true residual ||b - A x||_2
# exceeds min(1000 * tol, max(0.1 * ||b||_2, 2 * tol)) (or 1000 * eps * ||b||_2
# when tol == 0, or > 0 when tol == ||b||_2 == 0), or is not finite.
_TRUE_RESIDUAL_WARN_FACTOR = 1000.0
_TRUE_RESIDUAL_REL_CEILING = 0.1


def _true_residual_limit(tol: float, b_norm: float, dtype: torch.dtype):
    """Return ``(limit, reason)`` above which a converged solve's true residual warns."""
    if tol == 0.0:
        if b_norm > 0.0:
            limit = _TRUE_RESIDUAL_WARN_FACTOR * float(torch.finfo(dtype).eps) * b_norm
            return limit, f"exceeds the zero-tolerance round-off floor ({limit:.2e})"
        return 0.0, "is nonzero at tolerance 0"
    scaled = _TRUE_RESIDUAL_WARN_FACTOR * tol
    if b_norm > 0.0:
        ceiling = max(_TRUE_RESIDUAL_REL_CEILING * b_norm, 2.0 * tol)
        if ceiling < scaled:
            if ceiling == _TRUE_RESIDUAL_REL_CEILING * b_norm:
                return ceiling, f"exceeds {100 * _TRUE_RESIDUAL_REL_CEILING:g}% of ||b||_2 ({ceiling:.2e})"
            return ceiling, f"exceeds 2x the tolerance ({ceiling:.2e})"
    return scaled, f"exceeds {int(_TRUE_RESIDUAL_WARN_FACTOR)}x the tolerance"


def _warn_if_residual_drifted(cls_name: str, sla_info, b_norm: float, tol: float, dtype: torch.dtype) -> None:
    if not sla_info.converged:
        return
    true_res = float(sla_info.residual)
    rec = sla_info.residual_norms[-1] if sla_info.residual_norms else float("nan")
    hint = ("consider float64 or a looser tolerance" if dtype == torch.float32
            else "consider a looser tolerance or rescaling the system")
    if not math.isfinite(true_res):
        warnings.warn(
            f"{cls_name}.solve reported convergence (recursive residual {rec:.2e} < "
            f"tolerance {tol:.2e}), but the true residual ||b - A x||_2 = {true_res} is not finite; "
            f"the recursive residual drifted due to {dtype} round-off ({hint})",
            UserWarning,
            stacklevel=3,
        )
        return
    limit, reason = _true_residual_limit(tol, b_norm, dtype)
    if true_res > limit:
        rel = f" (true relative residual {true_res / b_norm:.2e})" if b_norm > 0.0 else ""
        warnings.warn(
            f"{cls_name}.solve reported convergence (recursive residual {rec:.2e} < "
            f"tolerance {tol:.2e}), but the true residual ||b - A x||_2 = {true_res:.2e}{rel} {reason}; "
            f"the recursive residual drifted due to {dtype} round-off ({hint})",
            UserWarning,
            stacklevel=3,
        )


class _SolveReport(dict):
    """Report dict returned by :meth:`AMS.solve` / :meth:`ADS.solve` when ``return_info=True``.

    Mirrors ``adjoint_iter_count``, ``adjoint_converged`` and ``adjoint_breakdown`` from
    ``torch_sla.SolveInfo`` into ``adjoint_iterations``, ``adjoint_converged`` and
    ``adjoint_breakdown`` once a backward pass through the solution has run.
    """

    def __init__(self, sla_info, tolerance: float):
        super().__init__(
            iterations=sla_info.iter_count,
            converged=sla_info.converged,
            residual_norms=sla_info.residual_norms,
            true_residual=float(sla_info.residual),
            tolerance=tolerance,
            breakdown=sla_info.breakdown,
        )
        self._sla_info = sla_info

    def _sync(self):
        info = self._sla_info
        if info.adjoint_iter_count is not None:
            super().__setitem__("adjoint_iterations", info.adjoint_iter_count)
            super().__setitem__("adjoint_converged", info.adjoint_converged)
            super().__setitem__("adjoint_breakdown", info.adjoint_breakdown)

    def __getitem__(self, key):
        self._sync()
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._sync()
        return super().get(key, default)

    def __contains__(self, key):
        self._sync()
        return super().__contains__(key)

    def keys(self):
        self._sync()
        return super().keys()

    def values(self):
        self._sync()
        return super().values()

    def items(self):
        self._sync()
        return super().items()

    def __iter__(self):
        self._sync()
        return super().__iter__()

    def __len__(self):
        self._sync()
        return super().__len__()

    def __repr__(self):
        self._sync()
        return super().__repr__()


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
        self._freed = False
        values, row, col, shape = _parts(A)
        self.n = shape[0]
        self.dtype, self.device = values.dtype, values.device
        self._A = _csr(values, row, col, shape)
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
        # transfers: a list of (name, P, build, owned) for the corrections
        self._corrections = {}
        self._owned_solvers = []
        for name, P, build, owned in transfers:
            t0 = time.perf_counter()
            Pv, Pr, Pc, Ps = _parts(P)
            P_csr, Pt_csr = _csr(Pv, Pr, Pc, Ps), _csr(Pv, Pc, Pr, (Ps[1], Ps[0]))
            solve = build()
            self._corrections[name] = (P_csr, Pt_csr, solve)
            if owned:
                self._owned_solvers.append(solve)
            self.timings[name] = time.perf_counter() - t0

    @property
    def freed(self) -> bool:
        """Whether :meth:`free` has released the owned auxiliary solvers and cached solver matrices."""
        return self._freed

    def free(self) -> None:
        """Release owned auxiliary hierarchies/factorizations and cached CSR solver state (idempotent).

        Frees only the auxiliary solvers constructed by this preconditioner
        (built-in ``"amg"``, ``"amgx"``, ``"direct"``, the
        :func:`~tensormesh.space.auxiliary.amg_solver` /
        :func:`~tensormesh.space.auxiliary.amgx_solver` /
        :func:`~tensormesh.space.auxiliary.direct_solver` factories, and
        ``ADS.inner``). Solvers returned by a caller-supplied ``solver=``
        callable are not freed (references to them are simply dropped). The
        cached CSR copy of ``A`` and the smoother diagonal are released; the
        transfer matrices (``G``, ``Pi``, ``C``) and the reference to ``A``
        stay on the instance until the preconditioner object is dropped.
        """
        if self._freed:
            return
        for solve in self._owned_solvers:
            if hasattr(solve, "free"):
                solve.free()
        self._owned_solvers.clear()
        self._corrections.clear()
        self._A = None
        self._dinv = None
        self._freed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.free()

    def _residual(self, r, x):
        return r - _mv(self._A, x)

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
        if self._freed:
            raise RuntimeError(f"this {type(self).__name__} preconditioner was freed")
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

        Delegates to ``torch_sla.solve`` (``backend="pytorch"``,
        ``method="cg"``, ``preconditioner=self``).

        Parameters
        ----------
        b : torch.Tensor
            ``[n]`` right-hand side.
        x0 : torch.Tensor, optional
            Initial guess (default zero).
        rtol, atol : float
            Stop when ``||b - A x||_2 < max(atol, rtol ||b||_2)`` (the
            recursively updated residual). Default ``1e-8`` and ``0``.
        maxiter : int, optional
            Default ``max(100, n)``.
        return_info : bool
            Also return a dict with ``iterations``, ``converged``,
            ``residual_norms`` (``[iterations + 1]``, the recursively updated
            residual), ``true_residual`` (``||b - A x||_2``, computed directly
            after the solve), ``tolerance`` and ``breakdown`` (``None``, or
            why the iteration stopped early: a residual that is not finite,
            ``p^H A p <= 0`` or ``r^H z <= 0``); a backward pass adds
            ``adjoint_iterations``, ``adjoint_converged`` and
            ``adjoint_breakdown``.

        Notes
        -----
        *Recursive vs true residual.* PCG's stopping test checks the
        recursively updated residual ``r_k = r_{k-1} - α_k A p_k``, whereas
        the direct residual ``||b - A x||_2`` cannot fall below the
        finite-precision floor ``O(eps * ||A|| * ||x||_2)``. Even a
        well-converged ``float64`` solve on an ill-conditioned system can
        therefore finish with ``true_residual`` a few hundred times
        ``tolerance`` — e.g. ``376x``–``452x`` at ``rtol=1e-8`` on
        ``"N1curl"`` degree 4 with ``β = 1e-6`` or a ``1e6`` jump
        (``true_rel = 3.8e-6``–``4.5e-6``), and ``1373x`` at ``rtol=1e-10``
        on ``"N1curl"`` degree 2 with ``β = 1e-6`` (``||x|| ≈ 1.65e8``,
        ``true_rel = 1.37e-7``, tighter than direct LU's ``2.95e-7``). When
        a solve reports ``converged=True`` yet ``true_residual`` is not
        finite or exceeds ``min(1000 * tol, max(0.1 * ||b||_2, 2 * tol))``
        (for ``tol == 0``: ``1000 * eps * ||b||_2``, or ``0`` when
        ``||b||_2 == 0``), a ``UserWarning`` is emitted. This check runs
        whenever ``return_info=True`` (at no extra cost) and always for
        ``float32`` solves (including ``return_info=False``); ``float64``
        solves with ``return_info=False`` run no extra product. When the
        warning fires, switch to ``float64`` (for ``float32`` inputs),
        loosen ``rtol`` above ``O(eps * cond(A))``, or rescale the system.

        Returns
        -------
        torch.Tensor or (torch.Tensor, dict)
            ``x``, differentiable (including second derivatives via
            ``create_graph=True``) with respect to ``b`` and the values of the
            matrix given to the constructor. The backward pass solves
            ``A λ = ∂L/∂x`` for ``∂L/∂x`` scaled to norm 1, to the relative
            tolerance ``rtol`` (``atol`` where ``rtol`` is 0), and scales
            ``λ`` back, so that the gradients are as accurate for small as
            for large ``∂L/∂x``. A solve, forward or adjoint, that does not
            converge or breaks down warns.
        """
        if self._freed:
            raise RuntimeError(f"this {type(self).__name__} preconditioner was freed")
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
        values = A.values
        b_t = b.to(dtype=values.dtype, device=values.device)
        if self.n == 0:
            x = b_t * 0
            if not return_info:
                return x
            return x, dict(iterations=0, converged=True, residual_norms=[0.0],
                           true_residual=0.0, tolerance=float(tolerances["atol"]), breakdown=None)
        x0_t = None if x0 is None else x0.to(dtype=values.dtype, device=values.device)
        adj_rtol = tolerances["rtol"] if tolerances["rtol"] > 0 else tolerances["atol"]
        # Always verify true_residual on float32 solves (even without return_info) so drifted
        # single-precision solves never pass silently; keep float64 opt-in via return_info=True.
        need_info = return_info or (values.dtype == torch.float32)
        # Pin every SolverConfig-scoped option so enclosing torch_sla.SolverConfig scopes
        # cannot alter or break this solve, and silence torch-sla's generic float32 advisory.
        with warnings.catch_warnings():
            if values.dtype == torch.float32:
                warnings.filterwarnings("ignore", message="Using float64 is recommended", category=UserWarning)
            out = torch_sla.solve(
                A, b_t,
                backend="pytorch",
                method="cg",
                preconditioner=self,
                atol=tolerances["atol"],
                rtol=tolerances["rtol"],
                maxiter=maxiter,
                restart=30,
                x0=x0_t,
                matrix_type=None,
                mixed_precision=False,
                return_info=need_info,
                verbose=False,
                cudss_options=None,
                check_residual=None,
                on_failure="raise",
                adjoint_rtol=adj_rtol,
            )
        if not need_info:
            return out
        x, sla_info = out
        b_norm = float(torch.linalg.vector_norm(b_t.detach()))
        tol = max(tolerances["atol"], tolerances["rtol"] * b_norm) if math.isfinite(b_norm) else tolerances["atol"]
        _warn_if_residual_drifted(type(self).__name__, sla_info, b_norm, tol, values.dtype)
        if not return_info:
            return x
        return x, _SolveReport(sla_info, tol)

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
        solves; torch-sla's systems AMG (smoothed aggregation with a constant
        near-null space) roughly doubled the iteration counts in our
        measurements compared with ``"components"`` and Ruge–Stüben AMG, so
        ``"components"`` stays the default and ``"amg"`` / ``"amgx"`` are
        refused here.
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

    Notes
    -----
    *Double precision (``float64``) residual floor.* PCG stops on its
    recursively updated residual, while the direct residual ``||b - A x||_2``
    cannot drop below ``O(eps * ||A|| * ||x||_2)``. On ill-conditioned
    ``float64`` systems a well-converged solve can therefore have
    ``true_residual`` a few hundred times ``tolerance`` — e.g. ``376x``–``452x``
    at ``rtol=1e-8`` on ``"N1curl"`` degree 4 with ``β = 1e-6`` or a ``1e6``
    jump (``true_rel = 3.8e-6``–``4.5e-6``), and ``1373x`` at ``rtol=1e-10``
    on degree 2 with ``β = 1e-6`` (``true_rel = 1.37e-7`` vs ``2.95e-7`` for
    direct LU). Use a tolerance above ``O(eps * cond(A))`` (such as the
    default ``rtol=1e-8``), rescale the system, or inspect
    ``info["true_residual"]``.

    *Single precision (``float32``).* On smooth problems (``β = 1``) and
    moderate coefficient jumps (up to ``1e2`` at degrees 1–3, or ``1e3`` at
    degree 1 and coarse degree 2), ``AMS`` with ``solver="amg"`` resolves
    ``float32`` systems cleanly at ``rtol=1e-4`` (true relative residual
    ``1e-4`` to ``8e-2``). At larger contrasts or higher degrees — e.g. an
    ``α`` or ``β`` jump of ``1e3`` on ``"N1curl"`` degree 3 at ``h = 0.2`` or
    degree 2 at ``h = 0.1``, or ``1e4`` at degree 1, ``h = 0.1`` — the
    stiffness matrix exceeds single-precision dynamic range, the Galerkin
    product ``Gᵀ A G`` emits its round-off warning (with up to ~10%
    non-symmetric round-off), and PCG's recursively updated residual can reach
    ``rtol`` while the true relative residual ``||b - A x||_2 / ||b||_2``
    drifts to ``0.3``–``6.4``. ``AMS.solve`` checks ``||b - A x||_2`` on
    every ``float32`` solve (even without ``return_info=True``) and warns on
    large drift; use ``float64`` for large coefficient jumps or high degrees.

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
        owned = bool(getattr(factory, "_tensormesh_owned", False))
        transfers, order = [], []
        for name, P, build in maps:
            if shape[0] and P.shape[1]:                     # an empty space needs no correction
                Q = _auxiliary_matrix(P, matrix, f"{_label(name)}ᵀ A {_label(name)}", causes[name[:2]])
                transfers.append((name, P, _bind(build, Q), owned))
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

    Notes
    -----
    *Pure Neumann ``β`` jumps.* Under pure Neumann conditions
    (``essential=None``) with a large jump in ``β``, the inner auxiliary
    matrices ``Π_cᵀ (Cᵀ A C) Π_c`` are formed by two outer Galerkin products
    and can carry a tiny negative round-off eigenvalue on their null space
    beyond the single-matrix round-off floor that ``torch_sla.amg`` estimates:
    ``torch_sla.amg`` then emits a warning about an indefinite coarsest level.
    In ``float64`` that null-space mode is annihilated by ``C Π_c`` so ``ADS``
    stays symmetric positive definite and converges cleanly; in ``float32``,
    jumps near ``1e6`` reach single-precision round-off and can lose
    definiteness.

    *Double precision (``float64``) residual floor.* As in :class:`AMS`, PCG
    stops on its recurrence residual while ``||b - A x||_2`` is floored by
    ``O(eps * ||A|| * ||x||_2)``: on ``"RT"`` degree 2 with ``1e6`` jumps in
    ``float64``, ``true_residual`` reaches ``19x``–``64x`` ``tolerance`` at
    ``rtol=1e-8`` (``true_rel = 1.9e-7``–``6.4e-7``) and ``2.1e5x`` at
    ``rtol=1e-12``. Keep ``rtol`` above ``O(eps * cond(A))``, rescale the
    system, or inspect ``info["true_residual"]``.

    *Single precision (``float32``).* On smooth problems (``β = 1``) and
    moderate coefficient jumps (up to ``1e2`` at degrees 1–2, or ``1e3`` at
    degree 1 and coarse degree 2), ``ADS`` with ``solver="amg"`` resolves
    ``float32`` systems cleanly at ``rtol=1e-4`` (true relative residual
    ``3e-4`` to ``8e-2``). At larger contrasts on finer meshes — e.g. an ``α``
    or ``β`` jump of ``1e3`` on ``"RT"`` degree 2 at ``h = 0.1``, or ``1e4``
    at degree 1, ``h = 0.1`` or degree 2, ``h = 0.2`` — ``Cᵀ A C`` reaches
    single-precision round-off and PCG breaks down or drifts to true relative
    residuals ``>= 1.0``. ``ADS.solve`` checks ``||b - A x||_2`` on every
    ``float32`` solve (even without ``return_info=True``) and warns on large
    drift; use ``float64`` for large coefficient jumps or high degrees.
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
            transfers.append(("C", self.C, lambda: self.inner, True))
            order.append("C")
        t0 = time.perf_counter()
        dim = space.dim
        owned = bool(getattr(factory, "_tensormesh_owned", False))
        if vector == "components":
            maps = [(f"Pi{c}", _columns(self.Pi, c, dim), factory) for c in range(dim)]
        else:
            maps = [("Pi", self.Pi, _block_factory(solver, factory))]
        for name, P, build in maps:
            if shape[0] and P.shape[1]:
                Q = _auxiliary_matrix(P, matrix, f"{_label(name)}ᵀ A {_label(name)}",
                                      "A is not symmetric positive definite")
                transfers.append((name, P, _bind(build, Q), owned))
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
