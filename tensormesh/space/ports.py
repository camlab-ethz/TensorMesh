r"""Wave ports of H(curl) problems (experimental).

A wave port is a cross-section of a waveguide, a set of boundary facets,
through which one mode enters and leaves the computational domain. With the
time convention ``e^{+iωt}``, a port ``p`` with the real transverse mode
profile ``e_p``, the coefficient ``γ_p`` of that mode and the incident
amplitude ``a_p`` adds the term ``γ_p ∮ (n × E) · (n × F)`` to the matrix of
the time-harmonic Maxwell problem and ``2 γ_p a_p ∮ (n × e_p) · (n × F)`` to
its right-hand side (see :mod:`tensormesh.space.forms` for the whole weak
form). On a mesh that right-hand side launches the discrete mode ``P_h e_p``,
the projection of the profile onto the tangential traces of the discrete
space that vanish on the Dirichlet DOFs of the port's rim, of norm
``m_P = c_Fᵀ T_FF⁻¹ c_F ≤ ∮ |n × e_p|²`` (``T`` the port operator, ``c`` the
vector ``∮ (n × e_p) · (n × F)``, ``F`` the port's free DOFs). The field it
leaves on the port has the modal amplitude ``(E_F · c_F) / m_P``: the
incident plus the reflected amplitude on the driven port, the transmitted
amplitude on the others.

:class:`WavePort` holds these quantities for one port, on the spaces and the
numbering of a volume assembler, and :func:`rectangular_te` gives the
``TE_mn`` profiles of a rectangular cross-section:

.. code-block:: python

    import math
    import torch
    from tensormesh import Condenser
    from tensormesh.space import (CurlCurl, FunctionSpace, TimeHarmonicMaxwell, VectorMass, WavePort,
                                  rectangular_te)

    V = FunctionSpace(mesh, "N1curl", 1)
    vol = TimeHarmonicMaxwell.from_spaces({"E": V})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, element_data={"c": eps_r})
    mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
    p1 = WavePort(vol, "port1", mode, dirichlet="pec")       # the side set of the Condenser below
    p2 = WavePort(vol, "port2", mode, dirichlet="pec")
    T = p1.operator(like=S) + p2.operator(like=S)
    cond = Condenser(vol.layout.boundary_mask("E", selector="pec"))
    for k0 in sweep:
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)          # TE mode in vacuum at the ports
        A_, b_ = cond(S - k0 ** 2 * M + gamma * T, p1.source(gamma))
        E = cond.recover(A_.solve(b_, method="lu"))
        S11 = p1.amplitude(E) - 1
        S21 = torch.sqrt(p2.norm / p1.norm) * p2.amplitude(E)   # same gamma at both ports

A single-mode port terminates every other mode with the admittance of its
own, so an obstacle close to it reflects the higher modes it excites
spuriously. :class:`MultiModeWavePort` terminates each listed mode with its
own modal admittance (the modes of :func:`rectangular_modes`, ``TE`` and
``TM`` of a rectangular cross-section, homogeneously filled), launches and
reads them as ``T``-orthonormal discrete modes, and :class:`PortSystem`
solves the bordered system of one or more such ports and returns the
S-parameters of all their modes with one factorisation:

.. code-block:: python

    from tensormesh.space import MultiModeWavePort, PortSystem, rectangular_modes

    modes = rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 4, kinds=("TE",))   # WR-90: TE10, TE20, TE01, TE11
    p1 = MultiModeWavePort(vol, "port1", modes, dirichlet="pec")
    p2 = MultiModeWavePort(vol, "port2", modes, dirichlet="pec")
    system = PortSystem(S, [p1, p2])
    cond = Condenser(system.mask(vol.layout.boundary_mask("E", selector="pec")))

    def solve(A, B):
        A_, B_ = cond(A, B)
        return cond.recover(A_.solve(B_))

    S_par = system.sparameters(S - k0 ** 2 * M, k0, solve)     # [8, 8], receiver x driver

Cross-sections with dielectric loads or interior conductors have no analytic
modes: :func:`~tensormesh.space.port_modes` computes the modes of the port's
own discrete trace space, and a :class:`MultiModeWavePort` built on the
:class:`~tensormesh.space.PortModes` it returns launches and terminates them
exactly (biorthogonal modes, no projection); :meth:`MultiModeWavePort.set_modes`
replaces them for the next frequency of a sweep, with the same
:class:`PortSystem` and ``Condenser``:

.. code-block:: python

    from tensormesh.space import port_modes

    modes = port_modes(mesh, "port1", k0, eps=eps_r, n_modes=3)       # eps_r [E] per tetrahedron
    p1 = MultiModeWavePort(vol, "port1", modes)                        # the modes' PEC rim, their facet rule
    ...
    p1.set_modes(port_modes(mesh, "port1", k0_next, eps=eps_r, n_modes=3))

**Experimental:** the interface may still change.
"""
import copyreg
import dataclasses
import inspect
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch

from ..sparse import SparseMatrix
from .assembler import SpaceAssembler, SpaceField, _complex_of, _python_number
from .evaluate import _version_counter
from .facet_assembler import SpaceFacetAssembler
from .forms import tangential
from .tables import embed, geometry_tables, jacobian

__all__ = ["WavePort", "MultiModeWavePort", "PortSystem", "PortMode", "rectangular_te", "rectangular_modes"]

#: bases of the names the private forms of a port use; extended with ``_`` while they collide
_TEST_NAME, _PROFILE_NAME = "_port_test", "_port_profile"

#: relative tolerance of the orthogonality of the edge vectors in :func:`rectangular_te`
ORTHOGONALITY_RTOL = 1e-6

#: a mode is at its cut-off when ``|β| <= CUTOFF_RTOL · max(k0, kc)``
CUTOFF_RTOL = 1e-12

#: cut-off wavenumbers of :func:`rectangular_modes` within this relative distance are a tie (TE first, then (m, n))
TIE_RTOL = 1e-12

#: the error for nearly dependent modes names every mode whose entry in the eigenvector of the smallest eigenvalue
#: of the equilibrated Gram matrix is at least this share of the largest entry (in magnitude)
DEPENDENT_SHARE = 0.5

#: after equilibration, a pivot or eigenvalue of the face matrix counts as zero below ``eps^PIVOT_RTOL_POWER``,
#: ``eps`` of the precision the matrix was computed in: 3.7e-11 for the float64 face matrix of every port
PIVOT_RTOL_POWER = 2.0 / 3.0

#: seed of the start vector of the inverse iteration that checks the face factorisation for a null vector
INVERSE_ITERATION_SEED = 20261202

#: numerical modes: the Rayleigh admittance ``N_k / (x_kᵀ T x_k)`` is undefined when ``|x_kᵀ T x_k| <= 1e-8 x_kᴴ T x_k``
RAYLEIGH_RTOL = 1e-8

#: the default of ``eps`` and ``mu`` of :class:`MultiModeWavePort`: 1 for analytic modes, refused with PortModes
_UNSET = object()

#: apply the fixed congruence ``[[I, -I/2], [2 I, I]]`` to the 2K corner of a port on PortModes with a remainder, so
#: that its diagonal has no zero block (for factorisations that pivot on the diagonal only)
CORNER_CONGRUENCE = False


def _port_modes_type():
    """:class:`~tensormesh.space.PortModes`, imported on use (its module imports this one)."""
    from .port_modes import PortModes
    return PortModes


def _pivot_rtol(dtype: torch.dtype) -> float:
    """The relative tolerance of the face factorisation for face matrices computed in ``dtype`` (``eps^(2/3)``)."""
    return torch.finfo(dtype).eps ** PIVOT_RTOL_POWER


def _fresh(base: str, taken) -> str:
    """``base`` with ``_`` appended until it is not in ``taken``."""
    name = base
    while name in taken:
        name += "_"
    return name


def _keyword_signature(*names: str) -> inspect.Signature:
    return inspect.Signature([inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY) for name in names])


def _operator_integrand(trial: str, test: str) -> Callable:
    r"""``(n × E) · (n × F)`` with ``E`` and ``F`` named ``trial`` and ``test`` (dispatch by name).

    The integrand receives its arguments as keywords, named by its
    ``__signature__``. Every integrand made here shares one code object and
    differs only in the names its closure captures; the verdict of the
    bilinearity probe is kept per code object and captured values, and each
    port builds its integrands once, so its assembler probes them once.
    """
    def integrand(**arguments):
        n = arguments["n"]
        return (tangential(n, arguments[trial]) * tangential(n, arguments[test])).sum()
    integrand.__signature__ = _keyword_signature(trial, test, "n")
    return integrand


def _vector_integrand(test: str, profile: str) -> Callable:
    r"""``(n × e) · (n × F)`` with ``F`` named ``test`` and the profile ``e`` the data key ``profile``."""
    def integrand(**arguments):
        n = arguments["n"]
        return (tangential(n, arguments[profile]) * tangential(n, arguments[test])).sum()
    integrand.__signature__ = _keyword_signature(test, "n", profile)
    return integrand


# ---------------------------------------------------------------------------
# the face solve
# ---------------------------------------------------------------------------
class _NotPositiveDefinite(ValueError):
    """The face matrix of a port failed the positive-definiteness test of :func:`_spd_factor` (private)."""


class _ScaledFactor:
    """Solves ``A x = b`` with the factors of the equilibrated ``S A S`` (``S = diag(s)``): ``x = S (SAS)⁻¹ S b``."""

    def __init__(self, lu, s: np.ndarray):
        self.lu, self.s = lu, s

    def solve(self, b: np.ndarray) -> np.ndarray:
        s = self.s if b.ndim == 1 else self.s[:, None]
        return s * self.lu.solve(s * b)


def _spd_factor(values: np.ndarray, rows: np.ndarray, cols: np.ndarray, n: int, rtol: float) -> _ScaledFactor:
    r"""Factors of the symmetric matrix ``A = (values, (rows, cols))`` ``[n, n]``, checked positive definite.

    Duplicate entries are summed. ``A`` is first equilibrated, ``S A S`` with
    ``S = diag(A)^{-1/2}``, a congruence that keeps the inertia and gives a
    unit diagonal, so that edges of very different lengths (a graded port)
    or a uniform scale do not count against it; a diagonal entry that is not
    positive is itself a rejection. SuperLU then factorises ``S A S`` keeping
    the diagonal pivots (``diag_pivot_thresh = 0``, symmetric mode) after a
    symmetric fill-reducing ordering, so ``U`` holds the pivots ``d`` of
    ``P (SAS) Pᵀ = L D Lᵀ``: the matrix is positive definite iff every pivot
    is positive (Sylvester). A singular matrix (a facet rule of too low an
    order) is factorised without complaint, with pivots of round-off size and
    of either sign in place of its zero ones, so two tests follow, on the
    equilibrated matrix:

    * every pivot is above ``rtol`` times the largest (this catches
      indefinite matrices, and most singular ones);
    * the smallest eigenvalue, bounded from above by the Rayleigh quotient
      ``xᵀ (SAS) x`` after two steps of inverse iteration from a fixed start,
      is above ``rtol``. The last pivot of a singular matrix is its zero
      eigenvalue's round-off divided by the square of the null vector's
      component on the last eliminated DOF, so a small component can lift it
      above the first test; inverse iteration finds the null vector at once
      and is not lifted. A Rayleigh quotient is never below the smallest
      eigenvalue, so a matrix whose equilibrated condition is below
      ``1 / rtol`` always passes.

    Returns
    -------
    _ScaledFactor
        With ``solve(b)`` for ``A``, ``b`` ``[n]`` or ``[n, K]``.

    Raises
    ------
    _NotPositiveDefinite
        With the reason: a diagonal entry that is not positive, an exactly
        zero pivot (SuperLU's ``RuntimeError`` for an exactly singular
        matrix, on the platforms whose arithmetic reaches one), a pivot
        SuperLU had to move off the diagonal, pivots that are not finite, a
        pivot not above ``rtol`` times the largest, or a smallest eigenvalue
        not above ``rtol``.
    RuntimeError
        Any other error of SuperLU, unchanged.
    """
    A = scipy.sparse.csc_matrix((values, (rows, cols)), shape=(n, n))
    diagonal = A.diagonal()
    if not bool((diagonal > 0).all()):                   # also nan
        bad = int((~(diagonal > 0)).sum())
        raise _NotPositiveDefinite(f"{bad} of its {n} diagonal entries are not positive (smallest "
                                   f"{float(np.nanmin(diagonal)):.3e})")
    s = 1.0 / np.sqrt(diagonal)
    scaled = scipy.sparse.diags(s) @ A @ scipy.sparse.diags(s)
    scaled = scipy.sparse.csc_matrix(scaled)
    try:
        lu = scipy.sparse.linalg.splu(scaled, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                      options=dict(SymmetricMode=True))
    except RuntimeError as error:
        # SuperLU's own error for an exactly singular matrix (a column left without a non-zero pivot). Whether a
        # singular matrix reaches it or leaves round-off pivots for the tests below depends on the platform's
        # arithmetic, so it is the same rejection; any other RuntimeError is not about the matrix and propagates.
        if "exactly singular" not in str(error):
            raise
        raise _NotPositiveDefinite(f"it is exactly singular: the factorisation met an exactly zero pivot "
                                   f"(SuperLU: {error})") from None
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise _NotPositiveDefinite("SuperLU had to move a pivot off the diagonal (a zero diagonal entry during "
                                   "the elimination), which a positive definite matrix never needs")
    pivots = lu.U.diagonal()
    if not bool(np.isfinite(pivots).all()):
        raise _NotPositiveDefinite(f"{int((~np.isfinite(pivots)).sum())} of its {n} pivots are not finite")
    top = float(pivots.max())
    if not (top > 0 and bool((pivots > rtol * top).all())):
        raise _NotPositiveDefinite(f"{int((pivots <= rtol * top).sum())} of its {n} pivots, after equilibration, "
                                   f"are negative or below {rtol:.1e} of the largest (smallest "
                                   f"{float(pivots.min()):.3e}, largest {top:.3e})")
    x = np.random.default_rng(INVERSE_ITERATION_SEED).standard_normal(n)
    with np.errstate(all="ignore"):                      # a singular matrix may overflow: nan fails the test below
        for _ in range(2):
            x = lu.solve(x / np.linalg.norm(x))
        x = x / np.linalg.norm(x)
        low = float(x @ (scaled @ x))
    if not low > rtol:
        raise _NotPositiveDefinite(f"its smallest eigenvalue after equilibration is at most {low:.3e}, below "
                                   f"{rtol:.1e}: the matrix is singular to its precision")
    return _ScaledFactor(lu, s)


class _FaceGram(torch.autograd.Function):
    r"""``G = Cᵀ T⁻¹ C`` for a sparse symmetric positive definite ``T`` and ``C`` ``[n]`` or ``[n, K]`` (private).

    ``T`` is given by its COO ``values`` ``[nnz]`` (duplicates summed) at the
    CPU long tensors ``rows`` and ``cols``. The forward factorises ``T`` on the
    CPU in float64 (:func:`_spd_factor`) and solves ``U = T⁻¹ C``; ``G`` is
    0-d for a vector ``C`` (the norm ``m_P`` of a port) and ``[K, K]`` for a
    matrix (the Gram matrix of several profiles), returned in the dtype and on
    the device of ``C``. The backward reuses ``U``, no second solve:
    ``∂G/∂C`` gives ``U (Ḡ + Ḡᵀ)`` (``2 ḡ u`` for a vector) and the stored
    entry ``k`` of ``T`` receives ``−(U Ḡ Uᵀ)[rows[k], cols[k]]``
    (``−ḡ u_i u_j``), cast back to the dtype and device of ``values``. It
    cannot be differentiated twice: a backward with ``create_graph=True``
    raises :class:`RuntimeError`.
    """

    @staticmethod
    def forward(ctx, values, rhs, rows, cols):
        n = int(rhs.shape[0])
        lu = _spd_factor(values.detach().to(device="cpu", dtype=torch.float64).numpy(), rows.numpy(), cols.numpy(),
                         n, _pivot_rtol(values.dtype))
        R = rhs.detach().to(device="cpu", dtype=torch.float64)
        U = torch.from_numpy(np.ascontiguousarray(lu.solve(R.numpy()))).reshape(R.shape)
        G = (R * U).sum() if R.dim() == 1 else R.T @ U
        ctx.save_for_backward(U)
        ctx.rows, ctx.cols = rows, cols
        ctx.specs = ((values.device, values.dtype), (rhs.device, rhs.dtype))
        return G.to(device=rhs.device, dtype=rhs.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("the face solve of a port (the norm of a WavePort, the Gram matrix of a "
                               "MultiModeWavePort) is differentiable once: a backward with create_graph=True through "
                               "it (a second derivative) is not supported")
        U, = ctx.saved_tensors
        (value_device, value_dtype), (rhs_device, rhs_dtype) = ctx.specs
        g = grad.detach().to(device="cpu", dtype=torch.float64)
        grad_values = grad_rhs = None
        if U.dim() == 1:
            if ctx.needs_input_grad[0]:
                grad_values = -g * U[ctx.rows] * U[ctx.cols]
            if ctx.needs_input_grad[1]:
                grad_rhs = (2 * g) * U
        else:
            if ctx.needs_input_grad[0]:
                grad_values = -((U[ctx.rows] @ g) * U[ctx.cols]).sum(-1)
            if ctx.needs_input_grad[1]:
                grad_rhs = U @ (g + g.T)
        if grad_values is not None:
            grad_values = grad_values.to(device=value_device, dtype=value_dtype)
        if grad_rhs is not None:
            grad_rhs = grad_rhs.to(device=rhs_device, dtype=rhs_dtype)
        return grad_values, grad_rhs, None, None


def _closure_dofs(V, facets: np.ndarray) -> np.ndarray:
    """``[F, n_t]`` DOFs of the space ``V`` on the closure of every facet: its vertices, edges (3-D) and itself."""
    ent = V.mesh.entities
    k = V.dofs_per_entity
    n = len(facets)
    parts = []
    if k[0]:
        corners = ent.facets.detach().cpu().numpy()[facets]                  # mesh point ids
        vertices = ent.vertex_g2l.detach().cpu().numpy()[corners]
        parts.append(V.entity_dofs(0).numpy()[vertices].reshape(n, -1))
    if V.dim == 3:
        if k[1]:
            parts.append(V.entity_dofs(1).numpy()[ent.face_edges.detach().cpu().numpy()[facets]].reshape(n, -1))
        if k[2]:
            parts.append(V.entity_dofs(2).numpy()[facets].reshape(n, -1))
    elif k[1]:
        parts.append(V.entity_dofs(1).numpy()[facets].reshape(n, -1))
    if not parts:
        return np.zeros((n, 0), dtype=np.int64)
    return np.concatenate(parts, axis=1).astype(np.int64)


class _InverseSqrt(torch.autograd.Function):
    r"""``Y = A^{-1/2}`` of a small symmetric positive definite matrix ``A`` ``[K, K]``, in float64 (private).

    The forward symmetrises ``A`` (``eigh`` reads one triangle only), takes
    ``λ, Q = eigh(A)`` and returns ``Q diag(λ^{-1/2}) Qᵀ`` in the dtype of
    ``A``; :class:`ValueError` unless every ``λ`` is finite and positive. The
    backward is that of Daleckii and Krein, from ``Y dY + dY Y = -A⁻¹ dA
    A⁻¹``: with ``g = (Ȳ + Ȳᵀ) / 2``, ``s = λ^{1/2}`` and ``D_ij = s_i s_j (s_i
    + s_j)``, ``Ā = -Q [(Qᵀ g Q) ⊘ D] Qᵀ``. It divides by no difference of
    eigenvalues, so it is exact at degenerate eigenvalues (where the backward
    of ``eigh`` is not defined), whatever eigenbasis ``eigh`` returned. It
    cannot be differentiated twice: a backward with ``create_graph=True``
    raises :class:`RuntimeError`.
    """

    @staticmethod
    def forward(ctx, A):
        sym = A.detach().to(torch.float64)
        sym = (sym + sym.T) / 2
        lam, Q = torch.linalg.eigh(sym)
        if not bool((torch.isfinite(lam) & (lam > 0)).all()):
            raise ValueError(f"A^(-1/2) needs a symmetric positive definite matrix, got the eigenvalues "
                             f"{lam.tolist()}")
        s = lam.sqrt()
        ctx.save_for_backward(Q, s)
        ctx.dtype = A.dtype
        return ((Q / s) @ Q.T).to(A.dtype)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError("the orthonormalisation of the modes of a MultiModeWavePort is differentiable once: a "
                               "backward with create_graph=True through it (a second derivative) is not supported")
        Q, s = ctx.saved_tensors
        g = grad.detach().to(torch.float64)
        g = (g + g.T) / 2
        D = s[:, None] * s[None, :] * (s[:, None] + s[None, :])
        return (-(Q @ ((Q.T @ g @ Q) / D) @ Q.T)).to(ctx.dtype)


# ---------------------------------------------------------------------------
# the machinery of a port
# ---------------------------------------------------------------------------
class _PortBase:
    r"""What :class:`WavePort` and :class:`MultiModeWavePort` share (private).

    The private facet assembler on the spaces and the numbering of a volume
    assembler, the profile checks, the Dirichlet DOFs of the port (given, or
    inferred on its rim), the frozen index structures of the face solve on
    the port's free DOFs ``F``, the float64 twin, the traces of the closure
    DOFs of the facets, the port operator and the attributes of the port's
    facets. A subclass calls :meth:`_setup` first; see :class:`WavePort` for
    what each part does.
    """

    def _setup(self, asm, facets, field: Optional[str], quadrature_order: Optional[int]) -> None:
        """Checks ``asm`` and the port's field, builds the private facet assembler and the private forms."""
        kind = type(self).__name__
        if not isinstance(asm, (SpaceAssembler, SpaceFacetAssembler)):
            raise TypeError(f"{kind} needs a SpaceAssembler or a SpaceFacetAssembler, got {type(asm).__name__}")
        layout = asm.layout
        names = layout.names
        if field is None:
            if len(names) != 1:
                raise ValueError(f"the assembler has the fields {names}; name the port's field with field=")
            field = names[0]
        declared = layout.field(field)                       # KeyError for an unknown field
        V = layout.space(field)
        if declared.components != 1 or tuple(V.value_shape) != (V.dim,) or V.derivative != "curl":
            raise ValueError(f"the port's field {field!r} must be an H(curl) field (value shape [D], derivative "
                             f"'curl', components = 1), got {V!r} with components = {declared.components}")
        if "n" in names:
            raise ValueError("a field of the assembler has the trial name 'n', which the facet assembler of the "
                             "port reserves for the unit outward normal; rename the field (test names are free)")
        # the private forms: the trial names and components of asm (from_assembler matches them), test
        # names and a data key that collide with none of its names
        taken = set(names)
        tests = []
        for k in range(len(names)):
            tests.append(_fresh(f"{_TEST_NAME}{k}", taken))
            taken.add(tests[-1])
        profile = _fresh(_PROFILE_NAME, taken)
        fields = [SpaceField(trial=name, test=test, components=layout.field(name).components)
                  for name, test in zip(names, tests)]
        forms = type(f"{kind}Forms", (SpaceFacetAssembler,), {"fields": fields, "__module__": __name__})
        self._asm = forms.from_assembler(asm, facets, quadrature_order)
        rule = self._asm._evaluators[0]._canonical["w"]                 # the facet rule's weights [Qf]
        if not bool((rule > 0).all()):
            default = max(1, 2 * max(int(layout.space(name).degree) for name in names))
            raise ValueError(f"the facet rule of quadrature_order = {self._asm.quadrature_order} has a negative weight "
                             f"({float(rule.min()):.4g}), which the port refuses: m_P <= profile_norm and the "
                             f"positive definiteness of the face matrix need positive weights. Pass the default "
                             f"(quadrature_order = {default}, 2 * the largest degree) or another order whose rule "
                             f"has positive weights (on triangles, every order but 3 and 7)")
        self._asm64: Optional[SpaceFacetAssembler] = None             # the float64 twin, made when needed
        # [F, Qf, D] of port.x from static quantities: reading x for its shape would evaluate the
        # geometry again when the points require grad (nothing is cached then)
        self._shape = (int(self._asm.facets.shape[0]), int(self._asm.n_quadrature), int(V.dim))
        self._field = field
        self._space = V
        self._offset = int(layout.offsets[field])
        self._slot = self._asm._field_slots[names.index(field)]
        self._profile = profile
        test = tests[names.index(field)]
        self._operator_form = _operator_integrand(field, test)
        self._vector_form = _vector_integrand(test, profile)

    # ------------------------------------------------------------------ #
    # the profile
    # ------------------------------------------------------------------ #
    def _check_profile(self, value, what: str, shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """``value`` as a real floating tensor of ``shape`` (default ``[F, Qf, D]``), not yet converted."""
        shape = self._shape if shape is None else tuple(shape)
        if not isinstance(value, torch.Tensor):
            try:
                value = torch.as_tensor(np.asarray(value))
            except Exception:
                raise TypeError(f"{what} must be a callable or a real floating tensor [F, Qf, D], got "
                                f"{type(value).__name__}") from None
        if not value.is_floating_point():
            raise TypeError(f"{what} must be a real floating tensor (the transverse profile of the mode is real), "
                            f"got {value.dtype}")
        if tuple(value.shape) != shape:
            where = "of port.x" if shape == self._shape else "of the points it was given"
            raise ValueError(f"{what} must have the shape {list(shape)} {where}, got {list(value.shape)}")
        return value

    # ------------------------------------------------------------------ #
    # the Dirichlet DOFs of the port
    # ------------------------------------------------------------------ #
    def _dirichlet_argument(self, dirichlet) -> Optional[np.ndarray]:
        """The ``dirichlet`` argument as a bool NumPy mask ``[N]`` over the global DOFs; ``None`` to infer it."""
        N = self.n_dofs
        if dirichlet is None:
            return None
        if dirichlet is False:
            return np.zeros(N, dtype=bool)
        if isinstance(dirichlet, torch.Tensor):
            if dirichlet.dtype != torch.bool:
                raise TypeError(f"a dirichlet mask must be a boolean tensor [N] over the global DOFs, got a "
                                f"{dirichlet.dtype} tensor")
            if tuple(dirichlet.shape) != (N,):
                raise ValueError(f"a dirichlet mask must have the shape [N] = [{N}] of the global DOFs, got "
                                 f"{list(dirichlet.shape)}")
            return dirichlet.detach().cpu().numpy().astype(bool)
        if isinstance(dirichlet, str):
            names = [dirichlet]
        elif isinstance(dirichlet, Sequence) and not isinstance(dirichlet, (bytes, bytearray)) \
                and all(isinstance(name, str) for name in dirichlet):
            names = list(dirichlet)
        else:
            raise TypeError(f"dirichlet must be None, False, a boolean tensor [N], a side-set name or a sequence of "
                            f"side-set names, got {dirichlet!r}"[:300])
        layout = self._asm.layout
        mask = np.zeros(N, dtype=bool)
        for name in names:                           # KeyError for an unknown side set
            mask |= layout.boundary_mask(self._field, selector=name).cpu().numpy()
        return mask

    def _rim_edges(self) -> np.ndarray:
        """Ascending ids of the edges of the port's facets that also belong to a boundary facet outside the port."""
        V = self._space
        if V.dim != 3:
            return np.zeros(0, dtype=np.int64)
        ent = V.mesh.entities
        port = self._asm.facets.detach().cpu().numpy()
        boundary = ent.boundary_facets.detach().cpu().numpy()
        others = boundary[~np.isin(boundary, port)]
        face_edges = ent.face_edges.detach().cpu().numpy()
        return np.intersect1d(face_edges[port].reshape(-1), face_edges[others].reshape(-1))

    def _rim_geometry(self, rim: np.ndarray):
        """Gauss points ``[R, Q_e, D]``, tangents ``∂x/∂r`` ``[R, Q_e, D]`` and weights ``[Q_e]`` of the rim edges."""
        V = self._space
        points = self._asm._evaluators[0].points.detach()
        dtype, device = points.dtype, points.device
        elements = V.mesh.elements()
        n_q = 2 * V.degree + 2
        nodes, weights = np.polynomial.legendre.leggauss(n_q)
        r = torch.tensor((nodes + 1) / 2, dtype=torch.float64)[:, None]
        weights = torch.tensor(weights / 2, dtype=torch.float64, device=device)
        where = torch.full((V.mesh.entities.n_edge,), -1, dtype=torch.long)
        where[torch.from_numpy(rim)] = torch.arange(len(rim))
        x = torch.zeros(len(rim), n_q, V.dim, dtype=dtype, device=device)
        tangent = torch.zeros_like(x)
        for ids, cells, loc in V._embedding_groups(1):
            at = where[ids]
            chosen = at >= 0
            if not bool(chosen.any()):
                continue
            xi, jac = embed(V.cell, loc, r)
            N, dN = geometry_tables(V.cell, V.mesh_order, xi)
            nodes_of = elements[cells[chosen].to(elements.device)].to(device)
            coords = points[nodes_of]                                     # [n, n_geom, D]
            rows = at[chosen].to(device)
            x[rows] = torch.einsum("qb,nbd->nqd", N.to(dtype=dtype, device=device), coords)
            Jt = jacobian(coords, dN.to(dtype=dtype, device=device))
            tangent[rows] = torch.einsum("nqij,i->nqj", Jt, jac[:, 0].to(dtype=dtype, device=device))
        return x, tangent, weights

    def _rim_vanishes(self, geometry, profile_fn: Callable, tangent_q: torch.Tensor, eps_profile: float,
                      what: str) -> np.ndarray:
        """Bool ``[R]``: the rim edges on which the tangential component of one profile vanishes (see WavePort).

        ``geometry`` is :meth:`_rim_geometry`, ``tangent_q`` the profile's
        tangential part at the port's quadrature points and ``eps_profile`` the
        machine epsilon of the dtype the profile came in. Call under
        ``torch.no_grad()``.
        """
        x, t, w = geometry
        raw = self._check_profile(profile_fn(x), what, shape=tuple(x.shape))
        eps = max(torch.finfo(self.dtype).eps, eps_profile, torch.finfo(raw.dtype).eps)
        e = raw.to(device=x.device, dtype=torch.float64)
        t = t.to(torch.float64)
        tq = tangent_q.detach().to(torch.float64)
        top = tq.abs().max() if tq.dim() == 2 else torch.linalg.vector_norm(tq, dim=-1).max()
        along = (e * t).sum(-1)                                       # e · ∂x/∂r
        speed = torch.linalg.vector_norm(t, dim=-1)                   # |∂x/∂r|
        square = (w * along * along / speed).sum(-1)                  # ‖e · t‖² on each edge
        length = (w * speed).sum(-1)
        return (square <= eps * top * top * length).cpu().numpy()

    def _index_face(self, dirichlet: np.ndarray) -> None:
        """The frozen index structures of the face solve on ``F = P \\ D``, outside inference mode.

        ``P`` are the DOFs on the closure of the port's facets, ``D`` the
        Dirichlet DOFs given or inferred. Kept: the port's Dirichlet DOFs
        ``D ∩ P`` and its free DOFs ``F`` as masks ``[N]`` on the device; the
        position of every closure DOF of a facet in the local basis of its
        cell (``[F, n_t]``, on the device); the entries of the local trace
        matrices ``[F, n_t, n_t]`` with both DOFs free (flat positions, on
        the device) and their rows and columns in ``F`` (CPU).
        """
        V = self._space
        N = self.n_dofs
        facets = self._asm.facets.detach().cpu().numpy()
        closure = _closure_dofs(V, facets)                                # [F, n_t] DOFs of V
        local = self._asm._evaluators[self._slot].cell_dofs("minus").detach().cpu().numpy()   # [F, nb]
        hit = local[:, :, None] == closure[:, None, :]                    # [F, nb, n_t]
        if not bool((hit.sum(1) == 1).all()):
            raise RuntimeError(f"{type(self).__name__}: a DOF on the closure of a facet is not a DOF of the cell "
                               f"behind it exactly once (inconsistent numbering)")
        f, i, j = np.nonzero(hit)
        position = np.zeros(closure.shape, dtype=np.int64)
        position[f, j] = i
        glob = self._offset + closure                                     # [F, n_t] global DOFs
        on_port = np.zeros(N, dtype=bool)
        on_port[glob.reshape(-1)] = True
        own = dirichlet & on_port
        free = on_port & ~own
        free_ids = np.flatnonzero(free)
        if free_ids.size == 0:
            raise ValueError(f"no DOF of the port is free: all {int(on_port.sum())} DOFs on the closure of its facets "
                             f"are Dirichlet DOFs, so no mode can be launched there")
        where = np.full(N, -1, dtype=np.int64)
        where[free_ids] = np.arange(free_ids.size)
        at = where[glob]                                                  # [F, n_t], -1 at Dirichlet DOFs
        keep = (at[:, :, None] >= 0) & (at[:, None, :] >= 0)
        rows = np.broadcast_to(at[:, :, None], keep.shape)[keep]
        cols = np.broadcast_to(at[:, None, :], keep.shape)[keep]
        device = self.device
        with torch.inference_mode(False):            # index tensors that autograd can use later
            self._dirichlet = torch.from_numpy(own).to(device)
            self._free_mask = torch.from_numpy(free).to(device)
            self._free_ids = torch.from_numpy(free_ids).to(device)
            self._trace_position = torch.from_numpy(position).to(device)
            self._entries = torch.from_numpy(np.flatnonzero(keep)).to(device)
            self._closure_entries = torch.from_numpy(np.flatnonzero(at >= 0)).to(device)
            self._closure_free = torch.from_numpy(np.ascontiguousarray(at[at >= 0])).to(device)
            self._rows = torch.from_numpy(np.ascontiguousarray(rows))
            self._cols = torch.from_numpy(np.ascontiguousarray(cols))

    # ------------------------------------------------------------------ #
    # the face solve
    # ------------------------------------------------------------------ #
    def _twin(self) -> SpaceFacetAssembler:
        """The private forms in float64, at the port's current points cast to float64 (the port's own if float64).

        The face matrix and ``c_F`` of the norm are assembled in float64 whatever
        the port's precision, so that their positive definiteness is judged to
        float64 round-off and their rounding does not enter ``m_P``. The twin is
        built on the first need (a port in single or half precision, also after
        :meth:`update_points` changed the precision) and is moved to the port's
        points at every use; the cast keeps the graph of points that require
        grad.
        """
        asm = self._asm
        if asm.dtype == torch.float64:
            return asm
        twin = self._asm64
        if twin is None or twin.device != asm.device:
            with torch.inference_mode(False):        # index tensors that autograd can use later
                twin = type(asm).from_assembler(asm, asm.facets, asm.quadrature_order)
            twin.to(torch.float64)
            self._asm64 = twin
        twin.update_points(asm._evaluators[0].points.to(torch.float64))
        return twin

    def _face_traces(self, twin: SpaceFacetAssembler, weights: torch.Tensor,
                     normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The traces ``n × φ_t`` of the closure DOFs of every facet ``[F, Qf, n_t(, 3)]`` and the entries of ``T_FF``.

        In the dtype of ``twin`` (float64) with its facet rule and the given
        ``weights`` and ``normal`` of its frame, in the autograd graph of the
        points; the entries are not summed (duplicates at shared DOFs).
        """
        table = twin._evaluators[self._slot].basis("minus", derivative=False)["value"]   # [F, Qf, nb, D]
        n_facet, n_q, _, dim = table.shape
        position = self._trace_position
        n_t = position.shape[1]
        phi = torch.gather(table, 2, position[:, None, :, None].expand(n_facet, n_q, n_t, dim))
        trace = tangential(normal[:, :, None, :].expand(n_facet, n_q, n_t, dim), phi)    # [F, Qf, n_t(, 3)]
        if dim == 2:
            local = torch.bmm((trace * weights[:, :, None]).transpose(1, 2), trace)
        else:
            weighted = (trace * weights[:, :, None, None]).permute(0, 2, 1, 3).reshape(n_facet, n_t, n_q * dim)
            plain = trace.permute(0, 2, 1, 3).reshape(n_facet, n_t, n_q * dim)
            local = torch.bmm(weighted, plain.transpose(1, 2))                         # [F, n_t, n_t]
        return trace, local.reshape(-1).index_select(0, self._entries)

    def _face_error(self, error: Exception) -> str:
        """The message of a face matrix that is not positive definite."""
        k = self._space.degree
        return (f"the face matrix of the port, ∮ (n × E) · (n × F) on its {int(self._free_ids.shape[0])} "
                f"free DOFs, is not positive definite ({error}). There are two possible causes: its "
                f"facet rule (quadrature_order = {self.quadrature_order}) is of too low an order to "
                f"integrate the products of the degree-{k} traces exactly, which makes it singular "
                f"(pass quadrature_order >= {2 * k}; the default is 2 * the largest degree), or the face "
                f"matrix is singular to double precision even with an exact rule, as for extremely "
                f"stretched facets (aspect ratios of about 1e5 and more)")

    # ------------------------------------------------------------------ #
    # the points the port's quantities were computed at
    # ------------------------------------------------------------------ #
    def _facet_nodes(self) -> torch.Tensor:
        """``[n]`` long, ascending: the mesh nodes of the port's facets (all their geometry nodes), on its device."""
        nodes = getattr(self, "_nodes", None)
        if nodes is None:
            V = self._space
            ent = V.mesh.entities
            facets = self._asm.facets.detach().cpu()
            cells = ent.facet_cells.detach().cpu()[facets, 0]
            local = ent.facet_local.detach().cpu()[facets, 0]
            table = torch.as_tensor(V.cell.get_facet(V.mesh_order), dtype=torch.long).cpu()   # [D + 1, nodes]
            elements = V.mesh.elements().detach().cpu()
            ids = torch.unique(torch.gather(elements[cells], 1, table[local]))
            with torch.inference_mode(False):
                nodes = self._nodes = ids.to(self.device)
        return nodes

    def _mark_points(self) -> None:
        """Records the points the port's quantities were just computed at: the tensor itself (held, so compared as an
        object), its version counter and the node coordinates."""
        points = self._asm._evaluators[0].points
        with torch.inference_mode(False), torch.no_grad():
            self._marked = (_version_counter(points), points[self._facet_nodes()])
        self._marked_points = points

    def _stale(self) -> Tuple[str, str]:
        """``(what, remedy)`` of the message of :meth:`_check_points`."""
        return "its quantities", "call port.update_points() to recompute them at the current points"

    def _check_points(self) -> None:
        """``ValueError`` if the nodes of the port's facets moved since its quantities were computed.

        The port computes its quantities (vector, norms, columns, Gram matrix) at construction and in
        ``update_points`` (``set_modes`` on ``PortModes``) only. Its facet assembler aliases the points tensor it was
        given (``mesh.points`` when the volume assembler did), whose in-place changes the facet geometry follows but
        those quantities do not. A change of the tensor is seen through its version counter (the coordinates are
        compared for inference tensors, which have none), as by the cached geometry of the evaluators, so a write
        through ``.data`` is not seen; a change that leaves the nodes of the port's facets where they were, as a move
        of nodes of the volume, is accepted. The counter is used only for the tensor recorded: another tensor in its
        place (a load, a cast, a copy of the port) has a counter of its own, which can show the recorded number,
        and its coordinates are compared.
        """
        marked = getattr(self, "_marked", None)
        if marked is None:
            return
        points = self._asm._evaluators[0].points
        version = _version_counter(points)
        if version is not None and version == marked[0] and points is getattr(self, "_marked_points", None):
            return
        with torch.inference_mode(False), torch.no_grad():
            now = points[self._facet_nodes()]
            if torch.equal(now, marked[1]):
                self._marked, self._marked_points = (version, marked[1]), points
                return
            shift = float((now - marked[1]).abs().max())
        what, remedy = self._stale()
        held = getattr(self, "_marked_points", None)                   # None in a copy before its first check
        how = ("in place" if points is held else "in a new points tensor" if held is not None
               else "in place or in a new points tensor")
        raise ValueError(f"the port's facet coordinates changed {how} after {what} were computed: a node of its "
                         f"facets moved by {shift:.3e}; {remedy}")

    def __getstate__(self):
        # A copy (copy, deepcopy, pickling) compares the coordinates at its first check: its points tensor starts
        # a version counter of its own, which can show the recorded number. The attributes that a subclass keeps in
        # __slots__ are copied, as by the default state.
        state = self.__dict__.copy()
        state.pop("_marked_points", None)
        slots = {name: getattr(self, name) for name in copyreg._slotnames(type(self)) if hasattr(self, name)}
        return (state, slots) if slots else state

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def dirichlet(self) -> torch.Tensor:
        """``[N]`` bool: the port's Dirichlet DOFs, among those on the closure of its facets; a copy, on its device."""
        return self._dirichlet.clone()

    @property
    def field(self) -> str:
        """Trial name of the port's field."""
        return self._field

    @property
    def n_dofs(self) -> int:
        """``N``: the number of DOFs of all fields of the assembler the port was built on."""
        return self._asm.n_dofs

    @property
    def facets(self) -> torch.Tensor:
        """``[F]`` long: the port's facet ids, on its device."""
        return self._asm.facets

    @property
    def x(self) -> torch.Tensor:
        """``[F, Qf, D]`` physical quadrature points (where a callable ``mode`` is evaluated)."""
        return self._asm.x

    @property
    def normal(self) -> torch.Tensor:
        """``[F, Qf, D]`` unit outward normals at the quadrature points (real)."""
        return self._asm.normal

    @property
    def FxW(self) -> torch.Tensor:
        """``[F, Qf]`` facet quadrature weights times the area element."""
        return self._asm.FxW

    @property
    def quadrature_order(self) -> int:
        """Exactness degree of the facet rule."""
        return self._asm.quadrature_order

    @property
    def dtype(self) -> torch.dtype:
        """The port's precision, the real dtype of its points."""
        return self._asm.dtype

    @property
    def device(self) -> torch.device:
        """The device of the port's points, vector and norms."""
        return self._asm.device

    def operator(self, like: Optional[SparseMatrix] = None) -> SparseMatrix:
        r"""The port operator ``T = ∮ (n × E) · (n × F)`` on the port's field.

        Assembled at every call (keep the result in a loop); only the map
        onto the pattern of ``like`` is cached, by the facet assembler.

        Parameters
        ----------
        like : SparseMatrix, optional
            A matrix ``[N, N]`` on the port's device whose pattern holds the
            port's entries, typically the volume matrix: the result is on its
            row and column tensors, so that ``K + T`` keeps the
            ``layout_signature`` of ``K``. Without it, the port's own
            pattern.

        Returns
        -------
        SparseMatrix
            ``[N, N]``, real, in the port's precision.

        Raises
        ------
        TypeError, ValueError
            For an invalid ``like``, as :meth:`SpaceFacetAssembler.__call__`.
        """
        return self._asm(func=self._operator_form, like=like)

    def _coefficients(self, *arguments) -> Tuple[list, torch.dtype]:
        """The scalar ``arguments`` as 0-d tensors of their common dtype on the port's device, and that dtype."""
        precision = self.dtype
        dtype = precision
        values = []
        for name, value in arguments:
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bool:
                    raise TypeError(f"{name} must be a number or a numeric 0-d tensor, got a {value.dtype} tensor")
                if value.dim() != 0:
                    raise ValueError(f"{name} must be a number or a 0-d tensor, got the shape {list(value.shape)}")
                dtype = torch.promote_types(dtype, value.dtype)
                values.append(value)
                continue
            number = _python_number(value)
            if number is None or isinstance(number, bool):
                raise TypeError(f"{name} must be a number or a numeric 0-d tensor, got {type(value).__name__}")
            if isinstance(number, complex):
                dtype = torch.promote_types(dtype, _complex_of(precision))
            values.append(number)
        device = self.device
        out = [v.to(device=device, dtype=dtype) if isinstance(v, torch.Tensor)
               else torch.tensor(v, dtype=dtype, device=device) for v in values]
        return out, dtype


# ---------------------------------------------------------------------------
# the port
# ---------------------------------------------------------------------------
class WavePort(_PortBase):
    r"""A single-mode wave port on a set of boundary facets (experimental).

    The port holds, on the spaces and the global numbering of ``asm``, the
    quantities of one port of a time-harmonic H(curl) problem with the real
    transverse mode profile ``e`` (``n`` the unit outward normal, ``F`` the
    test function of the port's field, ``E`` a field):

    * the operator ``T = ∮ (n × E) · (n × F)``, a real
      :class:`~tensormesh.sparse.SparseMatrix` ``[N, N]`` (:meth:`operator`),
      and ``γ T`` (:meth:`matrix`), the absorbing term of the mode;
    * the vector ``c = ∮ (n × e) · (n × F)`` ``[N]`` (:attr:`vector`) and the
      source ``2 γ a c`` of the incident amplitude ``a`` (:meth:`source`);
    * the norm ``m_P = c_Fᵀ T_FF⁻¹ c_F`` of the discrete mode the source
      launches (:attr:`norm`), on the port's free DOFs ``F`` (those on the
      closure of its facets that are not Dirichlet, :attr:`dirichlet`), and
      the norm ``m = ∮ |n × e|²`` of the profile itself
      (:attr:`profile_norm`), real, ``0 < m_P <= m``;
    * the modal amplitude ``(E_F · c_F) / m_P`` of a solution
      (:meth:`amplitude`).

    Only the tangential part of the profile enters: ``e`` and ``e + s n``
    give the same vector, norms, Dirichlet DOFs, source and amplitude.

    Time convention ``e^{+iωt}``: the incident mode enters the domain as
    ``e^{-iβζ}``, ``ζ`` the distance from the port, and a passive lossy
    material has ``Im εr < 0``. The port term ``γ T`` absorbs power when
    ``Im γ > 0``, as for a propagating mode (``γ = iβ / μr`` with ``β > 0``
    for ``TE``); an evanescent mode has a real ``γ`` and carries none.

    Parameters
    ----------
    asm : SpaceAssembler or SpaceFacetAssembler
        The assembler whose spaces, numbering, device, precision and current
        points the port takes, with any number of fields.
    facets : None, str, torch.Tensor or sequence
        The port's facets, a selector as in
        :meth:`SpaceFacetAssembler.from_spaces`: the name of a side set, a
        boolean mask, facet ids, or ``None`` (every boundary facet).
        Boundary facets only.
    mode : Callable or torch.Tensor
        The real transverse profile ``e``: a callable ``x [..., D] → e [...,
        D]`` that takes points of any leading shape, in the port's dtype and
        on its device, and returns a real floating tensor of the same shape
        (converted to the port's device and precision), or a real floating
        tensor ``[F, Qf, D]`` at the points :attr:`x` (converted likewise). A
        callable is evaluated at :attr:`x` (``[F, Qf, D]``) and, when
        ``dirichlet`` is inferred, once at points on the rim edges of the port
        (``[R, Q_e, D]``, see the notes).
    field : str, optional
        The trial name of the field the port acts on, an H(curl) field
        (value shape ``[D]``, derivative ``curl``, ``components = 1``). May be
        omitted when ``asm`` has exactly one field.
    quadrature_order : int, optional
        Exactness degree of the facet rule. Default: that of
        :meth:`SpaceFacetAssembler.from_assembler` on the spaces of ``asm``,
        ``max(1, 2 * max degree)`` over its fields; not the order of ``asm``.
    dirichlet : None, ``False``, str, sequence of str or torch.Tensor, optional
        The Dirichlet DOFs of the problem (those the
        :class:`~tensormesh.Condenser` removes, with zero values) that the
        launched mode must vanish on. ``None`` (default): inferred from the
        profile on the rim of the port (see the notes). A boolean tensor
        ``[N]`` over the global DOFs, typically the mask given to the
        ``Condenser`` (moved to the port's device). The name of a side set,
        or a sequence of names: the port unites
        ``asm.layout.boundary_mask(field, selector=name)`` of each. ``False``:
        none (a port bounded by natural boundaries). Only the DOFs of the port
        itself, those on the closure of its facets, are used
        (:attr:`dirichlet`); the set is fixed at construction.

    Attributes
    ----------
    vector : torch.Tensor
        ``[N]``, ``c = ∮ (n × e) · (n × F)``, the source: zero outside the
        port's field and off the closure of its facets, but not at its
        Dirichlet DOFs (:meth:`amplitude` leaves those out).
    norm : torch.Tensor
        0-d, ``m_P = c_Fᵀ T_FF⁻¹ c_F``, the norm of the launched discrete mode.
        A read-out by hand, ``(E @ vector) / norm``, equals :meth:`amplitude`
        only for ``E`` that vanishes at the port's Dirichlet DOFs (as after a
        :class:`~tensormesh.Condenser` with zero values).
    profile_norm : torch.Tensor
        0-d, ``m = ∮ |n × e|²``; ``1 - norm / profile_norm`` is the relative
        deficit of the discrete mode, ``O(h^{2k})`` at degree ``k``.
    dirichlet : torch.Tensor
        ``[N]`` bool, the port's Dirichlet DOFs (among those on the closure of
        its facets), on its device; a copy.
    field : str
        Trial name of the port's field.
    n_dofs : int
        ``N = asm.layout.n_dofs``, all fields: the size of :attr:`vector`
        and of the matrices, and the trailing size of ``E`` in
        :meth:`amplitude`.
    facets, x, normal, FxW, quadrature_order
        Of the port's facets, as in :class:`SpaceFacetAssembler`: ``[F]``
        facet ids, ``[F, Qf, D]`` points, ``[F, Qf, D]`` unit outward
        normals, ``[F, Qf]`` weights.
    dtype, device
        The port's precision (the real dtype of its points) and device.

    Raises
    ------
    TypeError
        If ``asm`` is not a :class:`SpaceAssembler` or
        :class:`SpaceFacetAssembler`; for a complex or otherwise not real
        floating profile (also at the rim points); for a ``dirichlet`` that
        is ``True``, a number, a tensor that is not boolean, a sequence that
        is not of strings, or of another type.
    ValueError
        If ``field`` is omitted and ``asm`` has several fields; for a field
        that is not H(curl) (value shape, derivative, components); for a
        field of ``asm`` with the trial name ``n``, which the facet assembler
        reserves for the normal (test names are free); for a
        ``quadrature_order`` whose facet rule has a negative weight (orders 3
        and 7 on triangles); for a profile of the wrong shape or whose
        tangential part vanishes (``profile_norm`` zero to round-off); for a
        ``dirichlet`` mask of a shape other than
        ``[N]``; for a tensor profile without ``dirichlet`` on a port with rim
        edges; if no DOF of the port is free; if the face matrix ``T_FF`` is
        not positive definite (a facet rule of too low an order to integrate
        the products of the traces exactly makes it singular, and so do
        extremely stretched facets, to double precision) or the projection
        of the profile vanishes (``norm <= eps · profile_norm``);
        and as :meth:`SpaceFacetAssembler.from_assembler` (an interior facet,
        an invalid ``quadrature_order``). :attr:`vector`, :attr:`norm`,
        :attr:`profile_norm`, :meth:`source` and :meth:`amplitude` raise it
        after an in-place change of the port's points that moved a node of
        its facets, until :meth:`update_points`.
    KeyError
        For an unknown ``field``, or an unknown side set (``facets`` or
        ``dirichlet``).

    Notes
    -----
    *Construction.* The port builds a private
    :class:`SpaceFacetAssembler` through :meth:`~SpaceFacetAssembler.from_assembler`:
    it declares the trial names and components of every field of ``asm``,
    so that it numbers like ``asm``, with test names and a data key of its
    own, so that any valid names of ``asm`` work (``e``, ``f``, ``g``,
    ``gamma``, a test name ``n``). It takes the device, the precision and the
    current points of ``asm`` at construction and does not follow later
    casts, moves or :meth:`update_points` of ``asm``: build a new port, or
    call :meth:`update_points`. Its points are the tensor ``asm`` holds
    (``mesh.points`` when ``asm`` aliased it), and an in-place change of
    that tensor reaches :attr:`x`, :attr:`normal`, :attr:`FxW` and
    :meth:`operator` but not :attr:`vector`, :attr:`norm` and
    :attr:`profile_norm`, which are computed at construction and by
    :meth:`update_points` only: when the change moves a node of the port's
    facets, they (and :meth:`source` and :meth:`amplitude`) raise
    :class:`ValueError` until :meth:`update_points` recomputes them; a
    change elsewhere (nodes of the volume) is accepted. The port itself is a plain object, not a
    :class:`torch.nn.Module`, and it cannot be pickled (its private
    assembler is an instance of a class made for the port, and its
    integrands are closures): rebuild it from its arguments instead. The
    profiles of :func:`rectangular_te` pickle. The checks run in this order:
    the facets and the facet rule, the profile, ``dirichlet``, the rim, then
    the face solve. A facet rule with a negative weight is refused: ``m_P <=
    m`` and the positive definiteness of ``T_FF`` need positive weights.

    *The launched mode.* With Dirichlet DOFs ``D`` (zero values) the source
    ``2 γ a c`` drives the system exactly as the discrete trace ``a P_h e``
    would, ``P_h e = T_FF⁻¹ c_F`` the ``T``-projection of the profile onto the
    traces that vanish on ``D``, whose norm is ``m_P = c_Fᵀ T_FF⁻¹ c_F = m -
    ‖e - P_h e‖²``. :meth:`amplitude` divides by ``m_P``: the amplitude of
    ``a P_h e`` itself is ``a``. Dividing by ``m`` instead would bias every
    amplitude by ``δ = 1 - m_P / m``, ``O(h²)`` at degree 1 and ``O(h⁴)`` at
    degree 2 (``1 - |S21|`` of an empty guide ``≈ δ``). :meth:`amplitude`
    reads ``E`` on the free DOFs only, ``E_F · c_F``; a read-out by hand,
    ``(E @ port.vector) / port.norm``, is the same only when ``E`` vanishes at
    the port's Dirichlet DOFs, where ``c`` does not (it differs by
    ``(E_D · c_D) / m_P``). Non-zero Dirichlet values on the rim of the port
    are outside the scope (the rim then exchanges power); on walls away from
    the rim they are fine.

    *The rim and its Dirichlet DOFs.* The launched mode depends on which of
    the port's DOFs are Dirichlet, so the port must know them; with
    ``dirichlet=None`` it infers them from the profile. In 3-D the rim of the
    port is the set of edges of its facets that also belong to a boundary
    facet outside the port (in 2-D the facets of the port share no DOF with
    other facets: there is no rim, and ``dirichlet`` given explicitly is
    still honoured). The DOFs of a rim edge are Dirichlet when the
    tangential component of the profile vanishes on it,
    ``‖e · t‖_{L²(edge)} <= sqrt(ε) · max|n × e| · sqrt(|edge|)``, with a
    Gauss rule of ``2 k + 2`` points on the edge (``k`` the degree of the
    port's field) and the edge geometry of the port's points (curved edges
    on curved cells), ``ε`` the larger machine epsilon of the port's dtype
    and of the dtype the profile returns, ``max|n × e|`` over the port's
    quadrature points; this is evaluated without gradients. The mode of a
    perfectly conducting wall satisfies this; the mode at a natural
    (magnetic, symmetry) wall does not, and its edges stay free. Known
    errors, each removed by an explicit ``dirichlet``: an edge of a PEC
    wall on which ``e · t`` exceeds that tolerance (a curved wall on
    straight-sided cells, ``e · t = O(h)`` on the chords; a wall off the
    plane of an analytic profile) stays free, which biases :attr:`norm` by
    ``+O(h^{2k+1})`` relative (``1.3e-4`` at degree 1 and ``1.4e-7`` at
    degree 2 on the WR-90 port of the waveguide example at ``n = 24`` and
    ``12``); a free edge on which the tangential part of the profile
    vanishes (an impedance, absorbing or symmetry wall, or an edge shared
    with another port, with a profile polarised along it) is constrained,
    a bias of ``-O(h^{2k+1})`` (the profile vanishes there too). The
    ``O(h)`` error of constraining an edge on which ``e · t = O(1)``
    (``-4.8e-2`` at degree 1, ``n = 24``, for the natural wall of a half
    guide: 8 to 11 % spurious power gain) does not occur. A tensor profile
    cannot be evaluated on the rim edges: pass ``dirichlet`` when the port
    has any.

    *The face solve.* ``T_FF`` and ``c_F`` are assembled on the port's
    device from the traces of the DOFs on the closure of each facet, with the
    port's facet rule and geometry (the entries of :meth:`operator` and
    :attr:`vector` on ``F``), in float64 whatever the port's precision (a
    port in single or half precision uses its points cast to float64 and its
    profile cast to float64), in the autograd graph of the points.
    ``T_FF`` is equilibrated by its diagonal (a congruence, so that the
    lengths of the edges, very different on a graded port, do not count
    against it) and factorised on the CPU by
    SuperLU with a symmetric fill-reducing ordering and diagonal pivots, the
    pivots of ``L D Lᵀ``. It must be positive definite: every pivot above
    ``rtol = ε^{2/3}`` of the largest (``ε`` of float64: 3.7e-11), and its
    smallest eigenvalue, estimated from above by two steps of inverse
    iteration, above ``rtol``. That holds for a facet rule (with positive
    weights) that integrates the products of the traces exactly (the default
    order ``2 k`` on straight facets), on facets that are not extremely
    stretched: the equilibration does not remove the conditioning of thin
    facets, and the smallest eigenvalue of the equilibrated ``T_FF`` of right
    triangles with legs in the ratio ``α`` is about ``3 / α²`` at degree 1,
    so such ports pass up to ``α`` of about 3e5. A rule of too low an order
    (order 1 at degree 2, say) gives a singular but consistent ``T_FF``,
    which an unchecked factorisation solves without complaint into a
    plausible ``m_P``; these tests catch it, in every precision of the port.
    ``m_P`` is cast to the port's dtype and moved to its device, so ports in
    single or half precision and on a GPU need no GPU solver.

    *S-parameters.* With incident amplitude ``a_p`` at port ``p`` only,
    ``S_pp = p.amplitude(E) / a_p - 1``. For lossless propagating ports
    (``Re γ = 0``, ``Im γ > 0``), ``S_qp = sqrt(Im(γ_q) m_P,q / (Im(γ_p)
    m_P,p)) q.amplitude(E) / a_p`` (``m_P = norm``), with the sign following
    the relative orientation of the two profiles: passive and reciprocal,
    with ``1 - Σ_q |S_qp|² = Σ_q Im(γ_q) ‖E_t - t_q P_h e_q‖²_{T_q} /
    (Im(γ_p) m_P,p |a_p|²) >= 0``, ``t_q = q.amplitude(E)``: only the part of
    the port traces that is not the launched discrete mode is absorbed. When
    the two ports carry the same mode with the same ``γ`` on congruent port
    meshes (two cross-sections of a structured guide), ``m_P,q = m_P,p`` and
    ``S_qp = q.amplitude(E) / a_p``. Lossy or evanescent ports have no such
    formula. The port returns amplitudes, not S-parameters.

    *Limits.* The condition is exact for the one mode whose ``γ`` is used.
    Another mode ``k`` arriving at the port is reflected with ``R_k = (γ_k -
    γ) / (γ_k + γ)``, of modulus 1 for an evanescent mode, so a
    discontinuity that converts modes must sit far enough from the port for
    its evanescent fields to decay (``e^{-2 α_k d}`` over the round trip).
    A dielectric section can also trap a higher mode that is below cut-off
    outside it.

    *Gradients.* :attr:`vector`, :attr:`norm` and :attr:`profile_norm` are
    computed at construction and by :meth:`update_points`; with points that
    require grad they come from one evaluation and may share a graph, so
    call ``update_points(points)`` again (or keep the graph) before a second
    backward. :attr:`norm` is differentiable in the points (and in a profile
    that depends on them) through the one face solve: its backward reuses
    the solution, ``∂m_P = 2 u_Fᵀ ∂c_F - u_Fᵀ ∂T_FF u_F``, and cannot be
    differentiated again (``create_graph=True`` through it raises).
    :meth:`operator` is assembled at every call, differentiable in the
    points; :meth:`matrix`, :meth:`source` and :meth:`amplitude` carry the
    gradients of their arguments.

    Examples
    --------
    .. code-block:: python

        mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))
        port = WavePort(vol, "port1", mode, dirichlet="pec")
        T = port.operator(like=S)                       # real, on the row and column tensors of S
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
        A = S - k0 ** 2 * M + gamma * T                 # or + port.matrix(gamma, like=S)
        b = port.source(gamma)                          # incident amplitude 1
        ...
        S11 = port.amplitude(E) - 1
        delta = 1 - port.norm / port.profile_norm       # deficit of the discrete mode
    """

    def __init__(self, asm, facets, mode, *, field: Optional[str] = None,
                 quadrature_order: Optional[int] = None, dirichlet=None):
        self._setup(asm, facets, field, quadrature_order)
        if callable(mode):
            self._mode_fn, self._mode_tensor = mode, None
        else:
            self._mode_fn, self._mode_tensor = None, self._check_profile(mode, "mode")
        self._vector: Optional[torch.Tensor] = None
        self._norm: Optional[torch.Tensor] = None
        self._profile_norm: Optional[torch.Tensor] = None
        self._readout: Optional[torch.Tensor] = None
        # in this order: the profile, then the dirichlet argument, then the rim, then the face solve
        stage = self._profile_stage()
        given = self._dirichlet_argument(dirichlet)
        rim = self._infer_dirichlet(stage) if given is None else given
        self._index_face(rim)
        self._finish(stage)

    # ------------------------------------------------------------------ #
    # the profile
    # ------------------------------------------------------------------ #
    def _profile_stage(self):
        """The profile at the current points, the facet frame and ``profile_norm`` (checked), nothing stored.

        The points, the weights and the normals are each evaluated once (with
        points that require grad nothing geometric is cached, and every read
        of ``x``, ``FxW`` or ``normal`` would compute it again). Returns
        ``(profile, weights, normal, tangent, profile_norm, eps)``, ``eps`` the
        machine epsilon of the dtype the profile came in.
        """
        asm = self._asm
        if self._shape[0] == 0:
            raise ValueError("the port selects no facets: its profile has no tangential part to drive it with")
        if self._mode_fn is not None:
            raw = self._check_profile(self._mode_fn(asm.x), "the profile returned by mode")
        else:
            raw = self._mode_tensor
        eps = torch.finfo(raw.dtype).eps
        profile = raw.to(device=asm.device, dtype=asm.dtype)
        weights, normal, _ = asm._evaluators[0]._frame()                 # FxW and the normals together
        tangent = tangential(normal, profile)
        square = tangent * tangent if tangent.dim() == weights.dim() else (tangent * tangent).sum(-1)
        norm = (weights * square).sum()
        # the tangential part must not vanish: profile_norm positive, not merely non-zero (no abs), which the check
        # of _finish relies on (the weights are positive, see __init__)
        scale = (weights.abs() * (profile * profile).sum(-1)).sum()
        if not bool(norm.detach() > torch.finfo(norm.dtype).eps * scale.detach()):
            raise ValueError(f"the tangential part of the mode profile vanishes on the port's facets (profile_norm "
                             f"= {float(norm):.3e} is not positive): a profile normal to the port, or zero, cannot "
                             f"drive it")
        return profile, weights, normal, tangent, norm, eps

    # ------------------------------------------------------------------ #
    # the Dirichlet DOFs of the port
    # ------------------------------------------------------------------ #
    def _infer_dirichlet(self, stage) -> np.ndarray:
        """The Dirichlet DOFs of the rim inferred from the profile (bool NumPy mask ``[N]``), see the class notes."""
        N = self.n_dofs
        mask = np.zeros(N, dtype=bool)
        rim = self._rim_edges()
        if rim.size == 0:
            return mask
        if self._mode_fn is None:
            raise ValueError(f"pass dirichlet=: the rim of a tensor profile cannot be inferred (the port has "
                             f"{rim.size} rim edges, on which a tensor given at port.x cannot be evaluated); give the "
                             f"Dirichlet DOFs as a mask, side-set names, or False")
        _, _, _, tangent_q, _, eps_profile = stage
        with torch.no_grad():
            vanish = self._rim_vanishes(self._rim_geometry(rim), self._mode_fn, tangent_q, eps_profile,
                                        "the profile returned by mode at the rim edges")
        dofs = self._space.entity_dofs(1).numpy()[rim[vanish]].reshape(-1)
        mask[self._offset + dofs] = True
        return mask

    # ------------------------------------------------------------------ #
    # the vector, the face solve and the norms
    # ------------------------------------------------------------------ #
    def _face_quantities(self, profile: torch.Tensor, weights: torch.Tensor,
                         normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The entries of ``T_FF`` (duplicates not summed) and ``c_F``, in float64 on the device.

        Both from the traces of the closure DOFs of each facet, with the
        facet rule and geometry of the port in float64: ``weights`` and
        ``normal`` (of the port's frame) and ``profile`` (at :attr:`x`) are
        used as they are on a float64 port; otherwise the frame is that of the
        float64 twin (:meth:`_twin`) and the profile is cast. In the autograd
        graph of the points and of the profile.
        """
        twin = self._twin()
        if twin is not self._asm:
            weights, normal, _ = twin._evaluators[0]._frame()
            profile = profile.to(torch.float64)
        trace, values = self._face_traces(twin, weights, normal)                         # [F, Qf, n_t(, 3)]
        mode = tangential(normal, profile)                                                # [F, Qf(, 3)]
        if trace.dim() == 3:
            c_local = torch.einsum("fq,fqt,fq->ft", weights, trace, mode)
        else:
            c_local = torch.einsum("fq,fqtd,fqd->ft", weights, trace, mode)
        c_free = torch.zeros(self._free_ids.shape[0], dtype=c_local.dtype, device=c_local.device).index_add(
            0, self._closure_free, c_local.reshape(-1).index_select(0, self._closure_entries))
        return values, c_free

    def _finish(self, stage) -> None:
        """:attr:`vector`, the face solve and the checks; stores vector, norms and read-out only if all pass."""
        profile, weights, normal, _, profile_norm, _ = stage
        asm = self._asm
        vector = asm.assemble_vector(func=self._vector_form, quadrature_data={self._profile: profile})
        values, c_free = self._face_quantities(profile, weights, normal)
        try:
            norm64 = _FaceGram.apply(values, c_free, self._rows, self._cols)
        except _NotPositiveDefinite as error:
            raise ValueError(self._face_error(error)) from None
        norm = norm64.to(asm.dtype)
        # profile_norm > 0 here (_profile_stage), so a vanishing or negative norm fails
        if not bool(norm64.detach() > torch.finfo(asm.dtype).eps * profile_norm.detach().to(torch.float64)
                    and norm.detach() > 0):
            raise ValueError(f"the projection of the mode profile onto the port's free traces vanishes (norm = "
                             f"{float(norm64):.3e}, profile_norm = {float(profile_norm):.3e}): the discrete port "
                             f"cannot launch this profile (a mode that the mesh of the port does not resolve, or "
                             f"one supported on Dirichlet DOFs only)")
        readout = vector.masked_fill(~self._free_mask, 0)
        self._vector, self._norm, self._profile_norm, self._readout = vector, norm, profile_norm, readout
        self._mark_points()

    def _stale(self) -> Tuple[str, str]:
        return "its vector and norms", "call port.update_points() to recompute them at the current points"

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def vector(self) -> torch.Tensor:
        """``[N]``: ``c = ∮ (n × e) · (n × F)``, real, in the port's precision and on its device (the source)."""
        self._check_points()
        return self._vector

    @property
    def norm(self) -> torch.Tensor:
        """0-d: ``m_P = c_Fᵀ T_FF⁻¹ c_F``, the norm of the launched discrete mode, real, in the port's precision.

        :meth:`amplitude` divides ``E_F · c_F`` by it. A read-out by hand,
        ``(E @ port.vector) / port.norm``, gives the same only for ``E`` that
        vanishes at the port's Dirichlet DOFs (:attr:`dirichlet`), as after a
        :class:`~tensormesh.Condenser` with zero values; otherwise it differs
        by ``(E_D · c_D) / m_P``, since :attr:`vector` is not zero there.
        """
        self._check_points()
        return self._norm

    @property
    def profile_norm(self) -> torch.Tensor:
        """0-d: ``m = ∮ |n × e|² > 0``, the norm of the profile itself (``>= norm``), real, in the port's precision."""
        self._check_points()
        return self._profile_norm

    def update_points(self, points: Optional[torch.Tensor] = None) -> None:
        r"""Move the port to ``points`` and recompute :attr:`vector`, :attr:`norm` and :attr:`profile_norm`.

        A callable ``mode`` is evaluated again at the new :attr:`x` (not at
        the rim: the Dirichlet DOFs fixed at construction are kept, so that
        :attr:`norm` is smooth in the points); a tensor ``mode`` is kept and
        converted to the port's (possibly new) precision. If the new profile
        or the face solve fails its checks, the port keeps its previous
        points, vector and norms.

        Parameters
        ----------
        points : torch.Tensor, optional
            ``[n_points, D]`` real coordinates of all mesh nodes, moved to
            the port's device; their dtype becomes the port's precision, and
            they may require grad. ``None`` (default): the points the port
            holds, e.g. after an in-place change of ``mesh.points``, which
            the port aliases when ``asm`` did at construction.

        Raises
        ------
        TypeError
            If ``points`` is not a real floating-point tensor, or a callable
            ``mode`` returns a complex profile.
        ValueError
            If ``points`` has the wrong shape, the profile has the wrong
            shape or no tangential part, the face matrix is not positive
            definite or the projection of the profile vanishes.
        """
        asm = self._asm
        held = asm._evaluators[0].points
        asm.update_points(held if points is None else points)
        try:
            self._finish(self._profile_stage())
        except BaseException:
            asm.update_points(held)
            raise

    # ------------------------------------------------------------------ #
    # matrices, vectors and amplitudes
    # ------------------------------------------------------------------ #
    def matrix(self, gamma, like: Optional[SparseMatrix] = None) -> SparseMatrix:
        r"""``gamma * port.operator(like=like)``, the port's term of the system matrix.

        Parameters
        ----------
        gamma : numbers.Number or torch.Tensor
            The coefficient of the mode (``i β / μr`` for a ``TE`` mode): a
            Python number or a 0-d tensor, real or complex, on any device
            (moved to the port's); it may require grad.
        like : SparseMatrix, optional
            As in :meth:`operator`; the result holds the row and column
            tensors of ``like``.

        Returns
        -------
        SparseMatrix
            ``[N, N]`` in ``torch.promote_types`` of the port's precision and
            the dtype of ``gamma`` (a Python ``float`` or ``int`` counts as
            the port's real dtype, a Python ``complex`` as its complex dtype,
            a 0-d tensor with its own dtype).

        Raises
        ------
        TypeError
            For a ``bool`` or non-numeric ``gamma``.
        ValueError
            For a tensor ``gamma`` that is not 0-d; as :meth:`operator`.
        """
        (g,), dtype = self._coefficients(("gamma", gamma))
        T = self.operator(like=like)
        return SparseMatrix(g * T.values.to(dtype), T.row_indices, T.col_indices, tuple(T.shape))

    def source(self, gamma, amplitude=1.0) -> torch.Tensor:
        r"""``(2 * gamma * amplitude) * port.vector``, the right-hand side of the incident mode.

        Parameters
        ----------
        gamma : numbers.Number or torch.Tensor
            The coefficient of the mode, as in :meth:`matrix`.
        amplitude : numbers.Number or torch.Tensor, optional
            The incident amplitude ``a``, a Python number or a 0-d tensor,
            real or complex; default 1.

        Returns
        -------
        torch.Tensor
            ``[N]`` on the port's device, in the promotion of the port's
            precision with the dtypes of ``gamma`` and ``amplitude`` (rules
            of :meth:`matrix`); it carries their gradients.

        Raises
        ------
        TypeError
            For a ``bool`` or non-numeric argument.
        ValueError
            For a tensor argument that is not 0-d.
        """
        (g, a), dtype = self._coefficients(("gamma", gamma), ("amplitude", amplitude))
        self._check_points()
        return (2 * g * a) * self._vector.to(dtype)

    def amplitude(self, E: torch.Tensor) -> torch.Tensor:
        r"""The modal amplitude ``(E_F · c_F) / m_P`` of DOF vectors ``E``, without conjugation.

        ``E`` is contracted with :attr:`vector` restricted to the port's free
        DOFs (zero at its Dirichlet DOFs and outside the port) and divided by
        :attr:`norm`. Only for ``E`` with zero values at the Dirichlet DOFs
        (:attr:`dirichlet`; a :class:`~tensormesh.Condenser` with zero values
        gives that) is it ``(E @ port.vector) / port.norm``: otherwise that
        read-out by hand differs by ``(E_D · c_D) / m_P``, because
        :attr:`vector`, the source, is not zero at the Dirichlet DOFs.

        Parameters
        ----------
        E : torch.Tensor
            ``[..., N]``, real or complex floating, on any device (moved to
            the port's).

        Returns
        -------
        torch.Tensor
            ``[...]`` in ``torch.promote_types(E.dtype, port.vector.dtype)``,
            on the port's device: ``a + r`` on the driven port of incident
            amplitude ``a``, the transmitted amplitude on another port with
            the same mode. Linear in ``E`` (no conjugate is taken), and
            differentiable in ``E`` and in the points.

        Raises
        ------
        TypeError
            If ``E`` is not a floating or complex tensor (``bool`` and
            integer tensors included).
        ValueError
            If ``E`` is 0-d or its trailing size is not :attr:`n_dofs`.
        """
        if not isinstance(E, torch.Tensor) or not (E.is_floating_point() or E.is_complex()):
            got = E.dtype if isinstance(E, torch.Tensor) else type(E).__name__
            raise TypeError(f"amplitude() takes a floating or complex tensor [..., N], got {got}")
        if E.dim() == 0 or E.shape[-1] != self.n_dofs:
            raise ValueError(f"amplitude() takes a tensor [..., N] = [..., {self.n_dofs}], got {list(E.shape)}")
        self._check_points()
        c, m = self._readout, self._norm
        dtype = torch.promote_types(E.dtype, c.dtype)
        E = E.to(device=c.device, dtype=dtype)
        return (E @ c.to(dtype)) / m.to(dtype)

    def __repr__(self) -> str:
        return (f"WavePort(field={self._field!r}, n_facet={int(self._asm.facets.shape[0])}, n_dofs={self.n_dofs}, "
                f"n_free={int(self._free_ids.shape[0])}, n_dirichlet={int(self._dirichlet.sum())}, "
                f"quadrature_order={self.quadrature_order}, dtype={self.dtype}, device={self.device})")


# ---------------------------------------------------------------------------
# analytic profiles
# ---------------------------------------------------------------------------
def _edge_vector(value, name: str) -> torch.Tensor:
    """``value`` as a float64 CPU tensor ``(3,)`` of finite entries (a new tensor).

    A tensor is cast from its own precision (a float32 tensor holds the
    caller's float32 values). Anything else goes through NumPy, so that
    Python floats reach float64 unrounded: ``torch.as_tensor`` would make
    them torch's default float32 first.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise TypeError(f"{name} must hold real numbers, got {value.dtype}")
        t = value.detach().to(device="cpu", dtype=torch.float64).clone()
    else:
        try:
            array = np.asarray(value)
        except Exception:
            raise TypeError(f"{name} must be a sequence or tensor of 3 real numbers, got "
                            f"{type(value).__name__}") from None
        kind = array.dtype.kind
        if kind == "O":                                     # Python objects: real numbers only (None is not)
            if not all(isinstance(item, numbers.Real) and not isinstance(item, bool) for item in array.reshape(-1)):
                raise TypeError(f"{name} must be a sequence or tensor of 3 real numbers, got "
                                f"{type(value).__name__}")
            array = array.astype(np.float64)
        elif kind not in "iuf":                            # bool, complex, strings, ...
            raise TypeError(f"{name} must hold real numbers, got {array.dtype}")
        t = torch.as_tensor(array, dtype=torch.float64).clone()
    if tuple(t.shape) != (3,):
        raise ValueError(f"{name} must have the shape (3,), got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} must have finite entries, got {t.tolist()}")
    return t


def rectangular_te(m: int, n: int, corner, u, v) -> Tuple[Callable[[torch.Tensor], torch.Tensor], float]:
    r"""The transverse profile of the ``TE_mn`` mode of a rectangular cross-section, and its cut-off.

    The cross-section is the rectangle with one corner at ``corner`` and edge
    vectors ``u`` and ``v``, of lengths ``a = |u|`` and ``b = |v|``. With
    ``û = u / a``, ``v̂ = v / b``, ``s = (x - corner) · û`` and ``t = (x -
    corner) · v̂``, the profile is

    .. code-block:: text

        e = (n/b) cos(mπ s/a) sin(nπ t/b) û − (m/a) sin(mπ s/a) cos(nπ t/b) v̂

    (``TE_10``: ``−(1/a) sin(π s/a) v̂``): tangential to the plane of the
    rectangle, divergence-free in it, with ``−Δ_t e = kc² e`` and the
    component along each wall vanishing on that wall.

    Parameters
    ----------
    m, n : int
        Non-negative mode indices along ``u`` and ``v``, not both zero.
    corner, u, v : sequence or torch.Tensor
        Three real numbers each, converted to float64 on the CPU; ``u`` and
        ``v`` non-zero and orthogonal within ``|u · v| <= 1e-6 a b``.

    Returns
    -------
    mode : callable
        ``mode(x)``: ``x [..., 3]`` real floating → ``e [..., 3]`` in the
        dtype and on the device of ``x`` (differentiable in ``x``), for
        :class:`WavePort`.
    kc : float
        The cut-off wavenumber ``sqrt((mπ/a)² + (nπ/b)²)``; the ``TE``
        coefficient of a port in a guide filled with ``εr``, ``μr`` is
        ``γ = i β / μr``, with ``β² = k0² εr μr − kc²`` on the branch of
        :meth:`MultiModeWavePort.gamma`. For a lossless medium, above the
        cut-off ``β > 0``, or ``β < 0`` for real ``εr, μr < 0`` (a backward
        wave), so that ``Im γ > 0``; below it ``β = −iα`` with
        ``α = sqrt(kc² − k0² εr μr)``, so that ``γ = α / μr``. (The principal
        root of ``k0² εr μr − kc²`` would give the incoming wave for
        ``εr, μr < 0`` and ``−α / μr`` below the cut-off.)

    Raises
    ------
    TypeError
        For ``m`` or ``n`` that are not integers (``bool`` included), for
        ``corner``, ``u``, ``v`` with complex or boolean data or that are not
        numeric; ``mode(x)`` for an ``x`` that is not a real floating tensor.
    ValueError
        For negative ``m`` or ``n``, or both zero; for ``corner``, ``u``,
        ``v`` of a shape other than ``(3,)`` or with non-finite entries, a
        zero edge vector, or edge vectors that are not orthogonal;
        ``mode(x)`` for an ``x`` whose trailing size is not 3.

    Notes
    -----
    :func:`rectangular_modes` lists the ``TE`` and ``TM`` modes of the
    rectangle in the order of their cut-offs, for :class:`MultiModeWavePort`
    (its ``TE`` profiles are these). No 2-D helper is provided: the ``TEM``
    profile of a parallel-plate guide is the constant unit vector normal to
    the plates, passed as ``lambda x: e0.to(x).expand_as(x)``.

    Examples
    --------
    .. code-block:: python

        mode, kc = rectangular_te(1, 0, corner=(0, 0, 0), u=(a, 0, 0), v=(0, b, 0))   # WR-90: a = 22.86 mm
        port = WavePort(vol, "port1", mode)
        gamma = 1j * math.sqrt(k0 ** 2 - kc ** 2)
    """
    for name, k in (("m", m), ("n", n)):
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise TypeError(f"{name} must be an integer, got {k!r}")
        if k < 0:
            raise ValueError(f"{name} must be non-negative, got {k}")
    m, n = int(m), int(n)
    if m == 0 and n == 0:
        raise ValueError("m and n must not both be zero: TE_00 is not a mode")
    mode = _RectangularTE(m, n, *_rectangle(corner, u, v))
    return mode, mode.kc


def _rectangle(corner, u, v) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """The checked rectangle ``(corner, û, v̂, a, b)``: float64 CPU vectors, unit edge vectors and edge lengths."""
    corner = _edge_vector(corner, "corner")
    u = _edge_vector(u, "u")
    v = _edge_vector(v, "v")
    a = float(torch.linalg.vector_norm(u))
    b = float(torch.linalg.vector_norm(v))
    if not (a > 0 and b > 0):
        raise ValueError(f"the edge vectors u and v must be non-zero, got the lengths {a} and {b}")
    if abs(float(u @ v)) > ORTHOGONALITY_RTOL * a * b:
        raise ValueError(f"the edge vectors u and v must be orthogonal (|u · v| <= {ORTHOGONALITY_RTOL} |u| |v|), "
                         f"got u · v = {float(u @ v):.3e} with |u| = {a:.6g}, |v| = {b:.6g}")
    return corner, u / a, v / b, a, b


class _RectangularTE:
    r"""The profile of the ``TE_mn`` mode that :func:`rectangular_te` returns (private).

    A callable object rather than a closure, so that it pickles and
    deep-copies. It keeps ``m``, ``n``, ``kc``, the edge lengths ``a``, ``b``
    and float64 CPU copies of the corner and the unit edge vectors.
    """

    def __init__(self, m: int, n: int, corner: torch.Tensor, u_hat: torch.Tensor, v_hat: torch.Tensor, a: float,
                 b: float):
        self.m, self.n, self.a, self.b = m, n, a, b
        self.kc = math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)
        self.corner, self.u_hat, self.v_hat = corner, u_hat, v_hat

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        r"""``e(x)`` of ``TE_mn``: ``x [..., 3]`` real floating → ``[..., 3]`` in its dtype and on its device."""
        m, n = self.m, self.n
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            got = x.dtype if isinstance(x, torch.Tensor) else type(x).__name__
            raise TypeError(f"the TE_{m}{n} profile takes a real floating tensor [..., 3], got {got}")
        if x.dim() == 0 or x.shape[-1] != 3:
            raise ValueError(f"the TE_{m}{n} profile takes points [..., 3], got the shape {list(x.shape)}")
        ka, kb = m * math.pi / self.a, n * math.pi / self.b
        origin = self.corner.to(device=x.device, dtype=x.dtype)
        du = self.u_hat.to(device=x.device, dtype=x.dtype)
        dv = self.v_hat.to(device=x.device, dtype=x.dtype)
        r = x - origin
        s = (r * du).sum(-1, keepdim=True)
        t = (r * dv).sum(-1, keepdim=True)
        return ((n / self.b) * torch.cos(ka * s) * torch.sin(kb * t)) * du \
            + ((-m / self.a) * torch.sin(ka * s) * torch.cos(kb * t)) * dv

    def __repr__(self) -> str:
        return f"rectangular_te({self.m}, {self.n}) profile (a = {self.a:.6g}, b = {self.b:.6g}, kc = {self.kc:.6g})"


class _RectangularTM:
    r"""The profile of the ``TM_mn`` mode of a rectangle that :func:`rectangular_modes` returns (private).

    ``e = (m/a) cos(mπ s/a) sin(nπ t/b) û + (n/b) sin(mπ s/a) cos(nπ t/b) v̂``,
    the transverse gradient of ``sin(mπ s/a) sin(nπ t/b)`` divided by ``π``
    (scaled like the ``TE`` profiles), ``m, n >= 1``. A callable object, as
    :class:`_RectangularTE`.
    """

    def __init__(self, m: int, n: int, corner: torch.Tensor, u_hat: torch.Tensor, v_hat: torch.Tensor, a: float,
                 b: float):
        self.m, self.n, self.a, self.b = m, n, a, b
        self.kc = math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)
        self.corner, self.u_hat, self.v_hat = corner, u_hat, v_hat

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        r"""``e(x)`` of ``TM_mn``: ``x [..., 3]`` real floating → ``[..., 3]`` in its dtype and on its device."""
        m, n = self.m, self.n
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            got = x.dtype if isinstance(x, torch.Tensor) else type(x).__name__
            raise TypeError(f"the TM_{m}{n} profile takes a real floating tensor [..., 3], got {got}")
        if x.dim() == 0 or x.shape[-1] != 3:
            raise ValueError(f"the TM_{m}{n} profile takes points [..., 3], got the shape {list(x.shape)}")
        ka, kb = m * math.pi / self.a, n * math.pi / self.b
        origin = self.corner.to(device=x.device, dtype=x.dtype)
        du = self.u_hat.to(device=x.device, dtype=x.dtype)
        dv = self.v_hat.to(device=x.device, dtype=x.dtype)
        r = x - origin
        s = (r * du).sum(-1, keepdim=True)
        t = (r * dv).sum(-1, keepdim=True)
        return ((m / self.a) * torch.cos(ka * s) * torch.sin(kb * t)) * du \
            + ((n / self.b) * torch.sin(ka * s) * torch.cos(kb * t)) * dv

    def __repr__(self) -> str:
        return f"TM_{self.m}{self.n} profile (a = {self.a:.6g}, b = {self.b:.6g}, kc = {self.kc:.6g})"


@dataclasses.dataclass(frozen=True)
class PortMode:
    r"""One mode of the cross-section of a port (experimental).

    An immutable record (a frozen dataclass), as :func:`rectangular_modes`
    lists them for :class:`MultiModeWavePort`; it pickles when its profile
    does (those of :func:`rectangular_modes` do). A copy with other fields,
    ``dataclasses.replace(mode, profile=...)`` or
    ``mode._replace(profile=...)``, is a mode too (a scaled profile, say).

    Attributes
    ----------
    kind : str
        ``"TE"`` or ``"TM"``: the modal admittance the port gives the mode
        (see :meth:`MultiModeWavePort.gamma`).
    index : tuple of int
        ``(m, n)``: the half periods of the mode along ``u`` and ``v``.
    kc : float
        The cut-off wavenumber ``sqrt((mπ/a)² + (nπ/b)²)``.
    profile : Callable
        The real transverse electric field of the mode, ``x [..., 3] → e
        [..., 3]`` in the dtype and on the device of ``x``, tangential to the
        plane of the rectangle.
    norm_hint : float
        ``∮ |e|²`` over the rectangle, exactly: ``(ab/4) ((m/a)² (1 + δ_n0) +
        (n/b)² (1 + δ_m0))`` for ``TE``, ``(ab/4) ((m/a)² + (n/b)²)`` for ``TM``.
        For information: the port normalises by the discrete modes it
        launches, not by this.
    """

    kind: str
    index: Tuple[int, int]
    kc: float
    profile: Callable[[torch.Tensor], torch.Tensor]
    norm_hint: float

    def _replace(self, **changes) -> "PortMode":
        """A copy with the given fields replaced, ``dataclasses.replace(self, **changes)`` (as on a named tuple)."""
        return dataclasses.replace(self, **changes)

    @property
    def name(self) -> str:
        """``"TE10"``, ``"TM11"``, ... (``"TE(10, 0)"`` from index 10 on), for messages."""
        m, n = self.index
        return f"{self.kind}{m}{n}" if m < 10 and n < 10 else f"{self.kind}({m}, {n})"


def rectangular_modes(corner, u, v, n_modes: int, *, kinds=("TE", "TM")) -> List[PortMode]:
    r"""The ``n_modes`` modes of lowest cut-off of a rectangular cross-section.

    The rectangle is that of :func:`rectangular_te`: one corner at
    ``corner``, edge vectors ``u`` and ``v`` of lengths ``a = |u|`` and
    ``b = |v|``, ``s`` and ``t`` the coordinates along ``û = u/a`` and
    ``v̂ = v/b`` from ``corner``. The profiles are

    .. code-block:: text

        TE_mn:  e = (n/b) cos(mπ s/a) sin(nπ t/b) û − (m/a) sin(mπ s/a) cos(nπ t/b) v̂     (m, n >= 0, not both 0)
        TM_mn:  e = (m/a) cos(mπ s/a) sin(nπ t/b) û + (n/b) sin(mπ s/a) cos(nπ t/b) v̂     (m, n >= 1)

    (the ``TE`` ones are those of :func:`rectangular_te`, the ``TM`` ones the
    transverse gradients of ``sin(mπ s/a) sin(nπ t/b)`` divided by ``π``),
    with the component along each wall vanishing on that wall. Distinct modes
    are exactly orthogonal on the rectangle, also ``TE_mn`` and ``TM_mn``
    (divergence-free against curl-free).

    Parameters
    ----------
    corner, u, v : sequence or torch.Tensor
        As in :func:`rectangular_te`: three real numbers each, ``u`` and ``v``
        non-zero and orthogonal.
    n_modes : int
        How many modes, at least 1.
    kinds : tuple or list of str, optional
        The kinds of modes listed, distinct among ``"TE"`` and ``"TM"``:
        both (default), ``("TE",)`` or ``("TM",)``. A bare string is refused.

    Returns
    -------
    list of PortMode
        Sorted by the cut-off wavenumber ``kc``; cut-offs within a relative
        ``1e-12`` of each other are a tie, broken by ``TE`` before ``TM``,
        then by ``(m, n)`` ascending (on a square ``TE01``, ``TE10``, ``TE11``,
        ``TM11``, ``TE02``, ``TE20``, ...).

    Raises
    ------
    TypeError
        For an ``n_modes`` that is not an integer (``bool`` included), a
        ``kinds`` that is a string or not a tuple or list, and as
        :func:`rectangular_te` for ``corner``, ``u``, ``v``.
    ValueError
        For ``n_modes < 1``, an empty ``kinds``, a kind other than ``"TE"``
        and ``"TM"`` or one listed twice, and as :func:`rectangular_te`.

    Examples
    --------
    .. code-block:: python

        modes = rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 5)     # WR-90: TE10, TE20, TE01, TE11, TM11
        odd = [m for m in rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 12, kinds=("TE",))
               if m.index[1] == 0 and m.index[0] % 2 == 1]               # TE10, TE30, TE50, ... (a symmetric iris)
    """
    if isinstance(n_modes, bool) or not isinstance(n_modes, numbers.Integral):
        raise TypeError(f"n_modes must be an integer, got {n_modes!r}")
    if n_modes < 1:
        raise ValueError(f"n_modes must be at least 1, got {n_modes}")
    n_modes = int(n_modes)
    if isinstance(kinds, str) or not isinstance(kinds, (tuple, list)):
        raise TypeError(f"kinds must be a tuple or a list of 'TE' and 'TM' (a bare string is not), got {kinds!r}")
    if len(kinds) == 0:
        raise ValueError("kinds must name at least one of 'TE' and 'TM'")
    for kind in kinds:
        if not isinstance(kind, str) or kind not in ("TE", "TM"):
            raise ValueError(f"kinds may hold 'TE' and 'TM' only, got {kind!r}")
    if len(set(kinds)) != len(kinds):
        raise ValueError(f"the kinds must be distinct, got {kinds!r}")
    corner, u_hat, v_hat, a, b = _rectangle(corner, u, v)

    def cutoff(m: int, n: int) -> float:
        return math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)

    # n_modes modes along one line bound the n_modes-th smallest cut-off; every mode up to it is a candidate
    if "TE" in kinds:
        bound = min(cutoff(n_modes, 0), cutoff(0, n_modes))
    else:
        bound = min(cutoff(n_modes, 1), cutoff(1, n_modes))
    limit = bound * (1 + 1e-9)
    m_max, n_max = int(limit * a / math.pi) + 1, int(limit * b / math.pi) + 1
    candidates = []
    for order, kind in enumerate(("TE", "TM")):
        if kind not in kinds:
            continue
        first = 0 if kind == "TE" else 1
        for m in range(first, m_max + 1):
            for n in range(first, n_max + 1):
                if m == 0 and n == 0:
                    continue
                kc = cutoff(m, n)
                if kc <= limit:
                    candidates.append((kc, order, m, n, kind))
    candidates.sort()
    ordered, i = [], 0
    while i < len(candidates):                   # a tie: TE before TM, then (m, n)
        j = i + 1
        while j < len(candidates) and candidates[j][0] - candidates[i][0] <= TIE_RTOL * candidates[i][0]:
            j += 1
        ordered += sorted(candidates[i:j], key=lambda c: (c[1], c[2], c[3]))
        i = j
    modes = []
    for _, _, m, n, kind in ordered[:n_modes]:
        if kind == "TE":
            profile = _RectangularTE(m, n, corner, u_hat, v_hat, a, b)
            hint = a * b / 4 * ((m / a) ** 2 * (1 + (n == 0)) + (n / b) ** 2 * (1 + (m == 0)))
        else:
            profile = _RectangularTM(m, n, corner, u_hat, v_hat, a, b)
            hint = a * b / 4 * ((m / a) ** 2 + (n / b) ** 2)
        modes.append(PortMode(kind, (m, n), profile.kc, profile, hint))
    return modes


# ---------------------------------------------------------------------------
# the multi-mode port
# ---------------------------------------------------------------------------
class MultiModeWavePort(_PortBase):
    r"""A wave port that terminates several modes, each with its own modal admittance (experimental).

    The port holds, on the spaces and the global numbering of ``asm``, the
    quantities of one port of a time-harmonic H(curl) problem (convention
    ``e^{+iωt}``, ``n`` the unit outward normal, ``F`` the test function of
    the port's field) with the ``K`` listed modes ``e_k`` of a homogeneously
    filled cross-section (:func:`rectangular_modes`):

    * the discrete modes it launches: with ``c_k = ∮ (n × e_k) · (n × F)``
      restricted to the port's free DOFs ``F`` (those on the closure of its
      facets that are not Dirichlet, :attr:`dirichlet`, as in
      :class:`WavePort`) and ``T_FF`` the face matrix there, the projections
      ``T_FF⁻¹ c_k`` of the profiles, their Gram matrix ``G = C_Fᵀ T_FF⁻¹ C_F``
      (:attr:`gram`), and the ``T``-orthonormal discrete modes of the
      equilibrated (symmetric) Löwdin orthonormalisation, whose port
      functionals are the columns ``W`` (:attr:`columns`, ``[N, K]``, zero
      outside ``F``): with ``Dg = diag(G)``, ``W_F = C_F Dg^{-1/2} Ĝ^{-1/2}``,
      ``Ĝ = Dg^{-1/2} G Dg^{-1/2}``, so that ``W_Fᵀ T_FF⁻¹ W_F = I``;
    * the modal admittances ``γ_k`` (:meth:`gamma`) and the remainder
      admittance ``γ_r`` (:meth:`remainder_gamma`), and with them the port
      term ``P(E, F) = γ_r ∮ (n × E) · (n × F) + Σ_k (γ_k − γ_r) (w_k · E)
      (w_k · F)`` (:meth:`apply`; solved through :class:`PortSystem`);
    * the source ``2 W Γ a`` of incident modal amplitudes ``a``
      (:meth:`source`) and the total modal amplitudes ``t = Wᵀ E``
      (:meth:`amplitudes`): an outgoing discrete mode of amplitude ``a`` reads
      ``a``, with no further norm.

    Each orthonormal mode keeps the admittance of the profile it comes from.
    Because ``G = diag(G) (I + O(h^{2k}))`` at degree ``k``, this mixes the
    modes only at ``O(h^{2k})``, keeps the port term complex symmetric (exact
    reciprocity) and the power balance exact for a zero or real remainder.
    With ``K = 1`` and ``remainder="first"`` the port is the single-mode
    :class:`WavePort`: the same matrix and S-parameters (to round-off), with
    ``source(k0, [a])`` equal to ``WavePort.source(γ, a / sqrt(m_P))`` on
    ``F`` (zero on the port's Dirichlet DOFs) and ``amplitudes(E)[0] ==
    sqrt(m_P) · WavePort.amplitude(E)``.

    Built on the :class:`~tensormesh.space.PortModes` of
    :func:`~tensormesh.space.port_modes` instead (any cross-section, also
    inhomogeneous, lossy or with interior conductors), the port uses those
    exact discrete modes: see *Numerical modes* in the notes.

    Parameters
    ----------
    asm : SpaceAssembler or SpaceFacetAssembler
        As in :class:`WavePort`.
    facets : None, str, torch.Tensor or sequence
        The port's facets, as in :class:`WavePort` (with ``PortModes``, the
        facets of the modes).
    modes : sequence of PortMode, or PortModes
        The ``K >= 1`` modes the port launches and terminates: analytic modes
        of a homogeneously filled cross-section, typically from
        :func:`rectangular_modes`, or the numerical modes of
        :func:`~tensormesh.space.port_modes` (the order is the order of
        :meth:`gamma`, :meth:`amplitudes` and the S-parameters).
    eps, mu : numbers.Number or torch.Tensor, optional
        Analytic modes only: the relative permittivity and permeability of the
        (homogeneous) port medium: Python numbers or 0-d tensors, real or
        complex (``Im εr < 0`` for a passive lossy medium), not zero; tensors
        may require grad. Default 1. With ``PortModes`` they must not be given
        (the materials are those of the modes).
    remainder : float, complex, str, torch.Tensor or Callable, optional
        The admittance ``γ_r`` that terminates the part of the tangential
        trace outside the listed modes. ``0.0`` (default): those modes see a
        natural boundary (the truncated modal Dirichlet-to-Neumann map; the
        remainder term and ``T`` drop out). ``"first"``: ``γ_r = γ_1`` of the
        first mode (absorbing; with ``K = 1`` the port is :class:`WavePort`).
        A number or a 0-d tensor (real or complex; it may require grad), or a
        callable ``k0 → γ_r`` called with ``k0`` as given (a number or a 0-d
        tensor). See the notes before choosing a real non-zero one.
    field : str, optional
        As in :class:`WavePort`.
    quadrature_order : int, optional
        As in :class:`WavePort`. With ``PortModes``: default the modes' own
        order; another one raises.
    dirichlet : None, ``False``, str, sequence of str or torch.Tensor, optional
        The Dirichlet DOFs of the port's rim, as in :class:`WavePort`; the
        default infers them from all listed profiles (see the notes). With
        ``PortModes``: default the PEC DOFs of the modes (their rim and
        interior conductors); an explicit value (a mask, side-set names) must
        agree with them on the port's own DOFs, otherwise
        :class:`ValueError`.

    Attributes
    ----------
    columns : torch.Tensor
        ``[N, K]``: ``W``, the port functionals of the orthonormal discrete
        modes, real, in the port's precision, zero outside ``F`` (a new tensor
        at every access, assembled from its entries on ``F``). With
        ``PortModes``: ``R``, the functionals ``r_k`` of the modes, complex.
    gram : torch.Tensor
        ``[K, K]``: ``G = C_Fᵀ T_FF⁻¹ C_F``; its diagonal holds the norms
        ``m_P,k`` of the launched projections (``WavePort.norm`` of each mode).
        With ``PortModes``: ``G = Xᵀ T X`` of the modes' DOF vectors ``X``,
        complex and unconjugated (dense on inhomogeneous cross-sections).
    profile_norms : torch.Tensor
        ``[K]``: ``m_k = ∮ |n × e_k|²`` of the profiles at the port's points.
        With ``PortModes``: the diagonal of :attr:`gram`.
    modes : tuple of PortMode or PortModes
        The listed modes.
    n_modes : int
        ``K``.
    eps, mu, remainder
        As given (``eps`` and ``mu`` are ``None`` with ``PortModes``).
    dirichlet, field, n_dofs, facets, x, normal, FxW, quadrature_order, dtype, device
        As in :class:`WavePort`.

    Raises
    ------
    TypeError
        As :class:`WavePort`; for ``modes`` that is not a sequence of
        :class:`PortMode` (a single ``PortMode`` included) or a
        ``PortModes``, for ``eps`` or ``mu`` that are not numbers or numeric
        0-d tensors (``bool`` included), for a ``remainder`` of another type.
    ValueError
        As :class:`WavePort`; for an empty ``modes``, ``eps`` or ``mu`` that
        are zero or not 0-d (or given with ``PortModes``), a string
        ``remainder`` other than ``"first"``; with ``PortModes``, for a field
        that is not ``"N1curl"`` of the modes' degree, other facets, another
        mesh topology or other points than the modes' (also points that were
        changed in place after :func:`~tensormesh.space.port_modes`), another
        ``quadrature_order`` or ``dirichlet``, and for ``"first"`` when the
        Rayleigh admittance of mode 0 is undefined or mode 0 belongs to a
        degenerate cluster; from :attr:`columns`, :attr:`gram`,
        :attr:`profile_norms` and the methods that read them (with
        ``PortModes``, every method that takes ``k0``) after an in-place change
        of the port's points that moved a node of its facets, until
        :meth:`update_points` (with ``PortModes``, :meth:`set_modes`);
        for a profile whose tangential part vanishes (named); for a mode whose
        projection onto the port's free traces vanishes, ``G_kk <= ε ·
        m_k`` or ``G_kk`` zero in the port's precision (named: a mode the port
        mesh does not resolve, or one supported on Dirichlet DOFs only); for
        nearly dependent projections, the smallest eigenvalue of ``Ĝ`` not
        above ``ε^{2/3}`` (``ε`` the larger machine epsilon of the port's dtype
        and of the profiles' dtypes: ``3.7e-11`` in float64), stating both and
        naming every mode whose entry in its eigenvector is at least half the
        largest in magnitude (aliased modes, or a mode listed twice).
    KeyError
        As :class:`WavePort`.

    Notes
    -----
    *The remainder.* The default ``0.0`` is passive and free of port
    resonances. A real non-zero remainder is passive too, but in 3-D it
    creates exact spurious port resonances inside the band: an evanescent
    ``TE`` remainder admittance (real, positive) cancels the admittance of an
    unlisted evanescent ``TM`` mode (real, negative) at some frequency, and
    the other way round (on WR-90 with ``K = 1`` and ``γ_r = γ_TE20`` the
    system is singular at 10.18, 10.92 and 11.57 GHz). Do not use one.
    ``"first"`` (``Im γ_r > 0``) is resonance-free; an absorbing remainder
    is passive only when the port's Dirichlet DOFs are among the
    :class:`~tensormesh.Condenser`'s: on a rim that is partly free (a
    symmetry or magnetic wall), pass the ``Condenser``'s mask as
    ``dirichlet`` with such a remainder, or the inferred rim (which marks a
    free edge Dirichlet when every listed profile vanishes on it) can make
    the port active. The default and real remainders are passive in any
    case.

    *Limits.* Unlisted modes are terminated with ``γ_r``: with the default,
    as by a natural (magnetic) wall, so they are reflected. List every
    propagating mode and the evanescent modes an obstacle near the port
    excites (for an H-plane obstacle, the ``TE_m0`` modes; for a symmetric
    one, the odd ones), and resolve them on the port mesh.

    *The rim.* With ``dirichlet=None`` a rim edge is Dirichlet when the
    tangential component of every listed profile vanishes on it, each tested
    as in :class:`WavePort` against its own ``max|n × e_k|`` and its own
    machine epsilon: a mode of a PEC wall vanishes there, a mode at a
    symmetry or magnetic wall need not, and that edge stays free.

    *In-place changes of the points.* As for :class:`WavePort`, the port's
    points are the tensor ``asm`` holds (``mesh.points`` when ``asm``
    aliased it), and :attr:`columns`, :attr:`gram` and :attr:`profile_norms`
    are computed at construction and by :meth:`update_points` only (on
    ``PortModes``, by :meth:`set_modes`): after an in-place change of that
    tensor that moves a node of the port's facets they, the methods that
    read them and :class:`PortSystem` raise :class:`ValueError` until then; a
    change elsewhere is accepted.

    *Gradients.* :attr:`columns`, :attr:`gram` and :attr:`profile_norms` are
    computed at construction and by :meth:`update_points`, differentiable once
    in the points (through the face solve of :class:`WavePort` and through
    ``Ĝ^{-1/2}``, whose backward is exact also at degenerate eigenvalues, as
    for modes of equal norm on a square); a backward with
    ``create_graph=True`` through them raises :class:`RuntimeError`. With
    points that require grad they share one graph: call
    ``update_points(points)`` again (or keep the graph) before a second
    backward. Computed under ``torch.no_grad()`` or
    ``torch.inference_mode()`` they carry no gradient of the points until the
    next ``update_points`` that tracks gradients; the other gradients still
    flow (a port built under inference mode uses a copy of its columns). :meth:`gamma`, :meth:`apply`, :meth:`source` and
    :meth:`amplitudes` are differentiable in ``k0``, ``eps``, ``mu``, the
    remainder and their tensor arguments.

    *Numerical modes (PortModes).* The modes of
    :func:`~tensormesh.space.port_modes` live in the port's own trace space,
    so the port uses them exactly: no projection, no orthonormalisation, no
    rim inference. With ``X`` the DOF vectors ``x_k`` of the modes on the
    port's free DOFs, ``R`` their functionals ``r_k = ∮ g_k · F`` (``g_k =
    μr⁻¹ (iβ_k e_t,k + ∇_t e_z,k)``, ``∝ n × H``) and ``H = sym(Xᵀ R)`` (the
    modes are biorthogonal, ``x_kᵀ r_l = 0`` for ``k ≠ l``, so ``H`` is
    diagonal up to the accuracy of the eigenvectors, which
    ``PortModes.biorthogonality`` reports; they are not orthogonal in ``L²``
    on inhomogeneous cross-sections; ``N_k = H_kk``), the port term is ``R
    H⁻¹ Rᵀ`` with the default remainder ``0``, the source of incident
    amplitudes ``a`` is ``2 R a`` (an incident ``a_k`` puts ``a_k e_k`` on the
    port) and the total amplitudes are ``t = H⁻¹ Rᵀ E``. A non-zero remainder
    terminates the rest of the trace through the oblique projection ``Π = X
    H⁻¹ Rᵀ`` onto the listed modes: ``γ_r (I − Π)ᵀ T (I − Π) + R H⁻¹ Rᵀ = γ_r
    T + B M Bᵀ`` with ``B = [γ_r C, R]``, ``C = T X`` (zero at the port's
    Dirichlet DOFs), ``G = Xᵀ T X`` and ``M = [[0, −H⁻¹], [−H⁻¹, H⁻¹ + γ_r H⁻¹
    G H⁻¹]]``, which vanishes on the listed modes. ``"first"`` is the Rayleigh
    admittance ``γ_r = N_0 / (x_0ᵀ T x_0)`` of mode 0 (its ``γ_0`` for a
    ``TE``, ``TM`` or ``TEM`` mode; :class:`ValueError` when ``|x_0ᵀ T x_0|
    <= 1e-8 x_0ᴴ T x_0`` and when mode 0 belongs to a degenerate cluster,
    whose basis is arbitrary; a warning when mode 0 is evanescent: a real
    remainder creates port resonances). :meth:`gamma` gives the Rayleigh
    admittances of all modes (``nan`` where undefined) and
    :meth:`propagating` the modes' own flags. Inside a degenerate cluster the
    per-mode S-parameters depend on the cluster's basis (it may differ
    between platforms); only invariants of the cluster compare.
    **Passivity:** the default
    remainder ``0`` is passive. A non-zero remainder with ``Im γ_r >= 0`` is
    passive (with the port's Dirichlet DOFs among the ``Condenser``'s) when
    ``Π`` is real: lossless real modes, and complete conjugate pairs. With
    lossy modes ``Π`` is complex, and the remainder term is then not
    passive in general: a lossy port with a non-zero remainder can be
    active, so use the default remainder there. Every method that takes
    ``k0`` checks that it equals the modes' ``k0`` (relative tolerance
    ``max(1e-12, 10 ε)``, ``ε`` the larger machine epsilon of the two
    values' precisions): numerical modes hold at one wavenumber. They also
    hold at the points they were computed at, whose port vertices
    ``PortModes`` keep a copy of: the port compares its own points with it
    at construction and in :meth:`set_modes` (where the port moves to the
    points of the new modes), and with its points when its quantities were
    computed at every use, so modes computed before an in-place change of
    ``mesh.points`` that moved the port are refused.
    :meth:`set_modes` replaces them for another ``k0`` (or for new mesh
    points) with the same facets, PEC DOFs and count, so that one
    :class:`PortSystem` and one ``Condenser`` serve a sweep;
    :meth:`update_points` raises :class:`NotImplementedError`. The quantities
    are differentiable through the modes (in ``k0``, the materials and the
    points, see :func:`~tensormesh.space.port_modes`) and through the port's
    face matrix in its points.

    Examples
    --------
    .. code-block:: python

        modes = rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 3, kinds=("TE",))
        port = MultiModeWavePort(vol, "port1", modes, dirichlet="pec")
        gamma = port.gamma(k0)                       # [3]: i beta for TE10, real positive for evanescent TE20, TE01
        b = port.source(k0, [1, 0, 0])               # TE10 incident
        t = port.amplitudes(E)                       # [3]: TE10 incident + reflected, TE20 and TE01 outgoing

        # a dielectric-loaded guide: numerical modes, for one k0 at a time
        port = MultiModeWavePort(vol, "port1", port_modes(mesh, "port1", k0, eps=eps_r, n_modes=3))
        port.set_modes(port_modes(mesh, "port1", k0_next, eps=eps_r, n_modes=3))
    """

    def __init__(self, asm, facets, modes, *, eps=_UNSET, mu=_UNSET, remainder=0.0, field: Optional[str] = None,
                 quadrature_order: Optional[int] = None, dirichlet=None):
        self._numerical = None
        if isinstance(modes, _port_modes_type()):
            self._init_numerical(asm, facets, modes, eps, mu, remainder, field, quadrature_order, dirichlet)
            return
        eps = 1.0 if eps is _UNSET else eps
        mu = 1.0 if mu is _UNSET else mu
        self._setup(asm, facets, field, quadrature_order)
        self._modes = self._check_modes(modes)
        self._eps = self._material(eps, "eps")
        self._mu = self._material(mu, "mu")
        self._remainder, self._remainder_kind = self._check_remainder(remainder)
        if self._remainder_kind == "first":                   # modes whose admittance is gamma_r by construction
            first = self._modes[0]
            self._bordered = tuple(k for k, mode in enumerate(self._modes)
                                   if not (mode.kind == first.kind and mode.kc == first.kc))
        else:
            self._bordered = tuple(range(len(self._modes)))
        self._wf: Optional[torch.Tensor] = None
        self._gram: Optional[torch.Tensor] = None
        self._profile_norms: Optional[torch.Tensor] = None
        self._generation = 0
        # the profiles, then the dirichlet argument, then the rim, then the face solve (as WavePort)
        stage = self._profile_stage()
        given = self._dirichlet_argument(dirichlet)
        rim = self._infer_dirichlet(stage) if given is None else given
        self._index_face(rim)
        self._finish(stage)

    # ------------------------------------------------------------------ #
    # arguments
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_modes(modes) -> Tuple[PortMode, ...]:
        if isinstance(modes, PortMode):
            raise TypeError("modes must be a sequence of PortMode, got a single PortMode: pass [mode]")
        if isinstance(modes, (str, bytes)) or not isinstance(modes, Sequence):
            raise TypeError(f"modes must be a sequence of PortMode (from rectangular_modes), got "
                            f"{type(modes).__name__}")
        modes = tuple(modes)
        if not modes:
            raise ValueError("a MultiModeWavePort needs at least one mode")
        for k, mode in enumerate(modes):
            if not isinstance(mode, PortMode):
                raise TypeError(f"modes[{k}] must be a PortMode (from rectangular_modes), got {type(mode).__name__}")
            if mode.kind not in ("TE", "TM"):
                raise ValueError(f"modes[{k}] has the kind {mode.kind!r}; 'TE' and 'TM' are known")
            if not (isinstance(mode.kc, numbers.Real) and math.isfinite(mode.kc) and mode.kc >= 0):
                raise ValueError(f"modes[{k}] has the cut-off wavenumber {mode.kc!r}, not a finite number >= 0")
            if not callable(mode.profile):
                raise TypeError(f"the profile of modes[{k}] must be callable, got {type(mode.profile).__name__}")
        return modes

    @staticmethod
    def _material(value, name: str):
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool or not (value.is_floating_point() or value.is_complex()):
                raise TypeError(f"{name} must be a number or a floating or complex 0-d tensor, got a {value.dtype} "
                                f"tensor")
            if value.dim() != 0:
                raise ValueError(f"{name} must be a number or a 0-d tensor, got the shape {list(value.shape)}")
            if float(value.detach().abs()) == 0:
                raise ValueError(f"{name} must not be zero")
            return value
        number = _python_number(value)
        if number is None or isinstance(number, bool):
            raise TypeError(f"{name} must be a number or a 0-d tensor, got {type(value).__name__}")
        if number == 0:
            raise ValueError(f"{name} must not be zero")
        return number

    @staticmethod
    def _check_remainder(remainder):
        if isinstance(remainder, str):
            if remainder == "first":
                return remainder, "first"
            hint = (" ('next' is not offered: a real non-zero remainder creates port resonances)"
                    if remainder == "next" else "")
            raise ValueError(f"remainder must be 0.0 (default), 'first', a number, a 0-d tensor or a callable k0 -> "
                             f"gamma_r, got {remainder!r}{hint}")
        if isinstance(remainder, torch.Tensor):
            if remainder.dtype == torch.bool or not (remainder.is_floating_point() or remainder.is_complex()):
                raise TypeError(f"a tensor remainder must be a floating or complex 0-d tensor, got {remainder.dtype}")
            if remainder.dim() != 0:
                raise ValueError(f"a tensor remainder must be 0-d, got the shape {list(remainder.shape)}")
            return remainder, "tensor"
        if callable(remainder):
            return remainder, "callable"
        number = _python_number(remainder)
        if number is None or isinstance(number, bool):
            raise TypeError(f"remainder must be 0.0, 'first', a number, a 0-d tensor or a callable k0 -> gamma_r, got "
                            f"{type(remainder).__name__}")
        return number, ("zero" if number == 0 else "number")

    def _mode_names(self, indices) -> str:
        if self._numerical is not None:
            kinds = self._numerical.kinds
            return ", ".join(f"mode {k} ({kinds[k]})" for k in indices)
        return ", ".join(f"mode {k} ({self._modes[k].name})" for k in indices)

    # ------------------------------------------------------------------ #
    # numerical modes (PortModes)
    # ------------------------------------------------------------------ #
    def _init_numerical(self, asm, facets, modes, eps, mu, remainder, field, quadrature_order, dirichlet) -> None:
        """The construction on :class:`~tensormesh.space.PortModes` (see the class notes)."""
        if eps is not _UNSET or mu is not _UNSET:
            raise ValueError("eps and mu are not taken with PortModes: the port's materials are those its modes were "
                             "computed with (port_modes(..., eps=, mu=))")
        if quadrature_order is None:
            quadrature_order = modes.quadrature_order
        elif quadrature_order != modes.quadrature_order:
            raise ValueError(f"quadrature_order = {quadrature_order!r} differs from the order {modes.quadrature_order} "
                             f"of the modes: a port on PortModes uses the facet rule its modes were computed with "
                             f"(omit quadrature_order)")
        self._setup(asm, facets, field, quadrature_order)
        V = self._space
        family = getattr(V.family, "name", V.family)
        if family != "N1curl" or V.degree != modes.degree:
            raise ValueError(f"the port's field is {family!r} of degree {V.degree}, the modes were computed for "
                             f"'N1curl' of degree {modes.degree}")
        self._check_against(modes, points=True)
        self._numerical = self._modes = modes
        self._eps = self._mu = None
        self._remainder, self._remainder_kind = self._check_remainder(remainder)
        self._bordered = tuple(range(modes.n_modes))
        self._wf = self._gram = self._profile_norms = None
        self._generation = 0
        own = self._lift_dirichlet(modes)
        given = self._dirichlet_argument(dirichlet)
        if given is not None:
            on_port = self._on_port()
            if not np.array_equal(given & on_port, own):
                count = int(((given & on_port) ^ own).sum())
                raise ValueError(f"dirichlet differs from the PEC DOFs of the modes on {count} of the port's DOFs: a "
                                 f"port on PortModes uses the essential conditions its modes were computed with "
                                 f"(port_modes(..., pec=, natural=)); omit dirichlet to adopt them")
        self._index_face(own)
        if not np.array_equal(self._free_ids.detach().cpu().numpy() - self._offset, modes._section.free3):
            raise RuntimeError("MultiModeWavePort: the port's free DOFs differ from those of its modes")
        self._store_numerical(self._numerical_stage(modes))

    def _on_port(self) -> np.ndarray:
        """Bool NumPy ``[N]``: the DOFs of the port's field on the closure of its facets."""
        on = np.zeros(self.n_dofs, dtype=bool)
        on[self._offset + _closure_dofs(self._space, self._asm.facets.detach().cpu().numpy()).reshape(-1)] = True
        return on

    def _lift_dirichlet(self, modes) -> np.ndarray:
        """Bool NumPy ``[N]``: the PEC DOFs of ``modes``, on the port's field (its offset applied)."""
        mask = np.zeros(self.n_dofs, dtype=bool)
        mask[self._offset + np.flatnonzero(modes._section.dirichlet3)] = True
        return mask

    def _check_against(self, modes, points: bool) -> None:
        """``modes`` fit the port: the topology of its mesh, its facets and (with ``points``) its points."""
        mesh, theirs = self._space.mesh, modes._mesh
        if mesh is not theirs:
            mine, other = mesh.elements(), theirs.elements()
            same = (mesh.n_points == theirs.n_points and isinstance(mine, torch.Tensor)
                    and isinstance(other, torch.Tensor) and tuple(mine.shape) == tuple(other.shape)
                    and torch.equal(mine.detach().cpu(), other.detach().cpu()))
            if not same:
                raise ValueError("the modes were computed on a mesh of another topology than the port's")
        facets = np.sort(self._asm.facets.detach().cpu().numpy())
        if not np.array_equal(facets, modes._section.ids):
            common = int(np.intersect1d(facets, modes._section.ids).size)
            raise ValueError(f"the modes were computed on other facets than the port's ({modes._section.ids.size} "
                             f"facets of the modes, {facets.size} of the port, {common} in common)")
        if points:
            held = self._asm._evaluators[0].points
            with torch.inference_mode(False), torch.no_grad():
                at = torch.from_numpy(modes._section.verts).to(held.device)
                same = torch.equal(held[at], modes._vertices.to(device=held.device, dtype=held.dtype))
            if not same:
                shift = _modes_shift(modes)
                why = (f"the points the modes were computed at were changed in place after port_modes (a vertex of "
                       f"the port moved by {shift:.3e}): compute the modes again at the current points"
                       if shift else "build the port and its modes on the same points (set_modes moves a port to its "
                                     "new modes' points)")
                raise ValueError(f"the modes were computed at other points of the port than the port's own: {why}")

    def _numerical_stage(self, modes) -> dict:
        """``X_F``, ``R_F``, ``H``, ``C_F = T_FF X_F``, ``G = X_Fᵀ T_FF X_F`` and ``x_kᴴ T x_k``, checked; nothing stored.

        ``H = sym(X_Fᵀ R_F)`` is the biorthogonality matrix of the modes (its
        diagonal the norms ``N_k``). ``T_FF`` is the port's own face matrix
        (float64, in the graph of the points), the matrix of :meth:`operator`
        on ``F``, so that the remainder ``γ_r T + B M Bᵀ`` vanishes on the
        listed modes exactly.
        """
        device = self.device
        twin = self._twin()
        weights, normal, _ = twin._evaluators[0]._frame()
        _, values = self._face_traces(twin, weights, normal)
        X = _usable(modes._X).to(device=device, dtype=torch.complex128)
        R = _usable(modes._R).to(device=device, dtype=torch.complex128)
        H = (X.T @ R + R.T @ X) / 2
        rows, cols = self._rows.to(device), self._cols.to(device)
        TX = torch.zeros(X.shape, dtype=torch.complex128, device=device).index_add(
            0, rows, values.to(torch.complex128)[:, None] * X.index_select(0, cols))
        G = X.T @ TX
        hermitian = (X.conj() * TX).sum(0).real
        if self._remainder_kind == "first":
            cluster = next((c for c in modes.clusters if 0 in c), None)
            if cluster is not None:
                raise ValueError(f"remainder='first' takes the Rayleigh admittance of mode 0, which belongs to the "
                                 f"degenerate cluster {cluster} of the modes: the basis inside a cluster is arbitrary "
                                 f"(it may differ between platforms), and so is that admittance; give the remainder as "
                                 f"a number")
            if not float(G[0, 0].detach().abs()) > RAYLEIGH_RTOL * float(hermitian[0].detach()):
                raise ValueError(f"remainder='first' takes the Rayleigh admittance N_0 / (x_0ᵀ T x_0) of mode 0, whose "
                                 f"denominator vanishes here (|x_0ᵀ T x_0| = {float(G[0, 0].detach().abs()):.3e} against "
                                 f"x_0ᴴ T x_0 = {float(hermitian[0].detach()):.3e}: a complex mode); give the remainder "
                                 f"as a number")
            if not bool(modes.propagating[0]):
                warnings.warn("remainder='first' with an evanescent mode 0 is a real remainder admittance, which "
                              "creates spurious port resonances in 3-D; prefer the default remainder 0", stacklevel=3)
        ctype = _complex_of(self.dtype)
        return {"x": X.to(ctype), "r": R.to(ctype), "h": H.to(ctype), "c": TX.to(ctype), "g": G.to(ctype),
                "hermitian": hermitian.to(self.dtype)}

    def _store_numerical(self, stage: dict) -> None:
        self._xf, self._rf, self._hk, self._cf = stage["x"], stage["r"], stage["h"], stage["c"]
        self._nk = torch.diagonal(stage["h"])
        self._gram, self._hermitian = stage["g"], stage["hermitian"]
        self._profile_norms = torch.diagonal(stage["g"])
        self._generation += 1
        self._mark_points()

    def set_modes(self, modes) -> None:
        r"""Replace the modes of a port built on :class:`~tensormesh.space.PortModes`.

        For another ``k0`` of a sweep, or for new mesh points (shape
        optimisation: the port moves to the points of the new modes, so that
        :class:`PortSystem` assembles its remainder operator there). The new
        modes must have the port's facets, PEC DOFs, degree, facet rule and
        count, so that the port's border in a :class:`PortSystem` and a
        ``Condenser`` built on its matrices stay valid; the mesh may be
        another object of the same topology. If a check fails, the port keeps
        its modes and points.

        Parameters
        ----------
        modes : PortModes
            From :func:`~tensormesh.space.port_modes`.

        Raises
        ------
        TypeError
            On a port built on analytic modes (:class:`PortMode`), or for
            ``modes`` that are not ``PortModes``.
        ValueError
            For other facets, PEC DOFs, degree, facet rule, mesh topology, or
            another number of modes (a crossing of modes at the truncation
            boundary changes the count, since degenerate clusters and
            conjugate pairs are never cut: choose another ``n_modes`` for the
            sweep); for ``remainder="first"`` with an undefined Rayleigh
            admittance of mode 0, or with mode 0 in a degenerate cluster; for
            modes whose points (``mesh.points`` of
            :func:`~tensormesh.space.port_modes`) were changed in place since
            they were computed, so that they no longer hold there.
        """
        if self._numerical is None:
            raise TypeError("set_modes replaces numerical modes (PortModes); this port was built on analytic modes "
                            "(PortMode): build a new port")
        if not isinstance(modes, _port_modes_type()):
            raise TypeError(f"set_modes takes PortModes (from port_modes), got {type(modes).__name__}")
        old = self._numerical
        if modes.degree != old.degree or modes.quadrature_order != self.quadrature_order:
            raise ValueError(f"the new modes have the degree {modes.degree} and the facet rule of order "
                             f"{modes.quadrature_order}, the port {old.degree} and {self.quadrature_order}")
        self._check_against(modes, points=False)
        if not np.array_equal(self._lift_dirichlet(modes), self._dirichlet.detach().cpu().numpy()):
            raise ValueError("the new modes have other PEC DOFs than the port (port_modes(..., pec=, natural=))")
        if modes.n_modes != self.n_modes:
            raise ValueError(f"the new modes count {modes.n_modes} modes at k0 = {modes.k0!r} ({list(modes.kinds)}), "
                             f"the port {self.n_modes} (at k0 = {old.k0!r}): a crossing of modes at the truncation "
                             f"boundary changed the count (degenerate clusters and conjugate pairs are never cut), and "
                             f"the border of a PortSystem is fixed; compute the sweep with another n_modes")
        shift = _modes_shift(modes)
        if shift:
            raise ValueError(f"the points the new modes were computed at were changed in place after port_modes (a "
                             f"vertex of the port moved by {shift:.3e}), and set_modes would move the port to them: "
                             f"compute the modes again at the current points")
        held = self._asm._evaluators[0].points
        source = _usable(modes._points)
        # a converted copy keeps the kind of its source (as in update_points): made from ordinary points it is
        # an ordinary tensor also under inference mode, so that the port never holds inference points that a later
        # call tracking gradients would use
        with torch.inference_mode(source.is_inference()):
            points = source.to(device=self.device, dtype=self.dtype)
        moved = points is not held
        if moved:
            self._asm.update_points(points)
        try:
            stage = self._numerical_stage(modes)
        except BaseException:
            if moved:
                self._asm.update_points(held)
            raise
        self._numerical = self._modes = modes
        self._store_numerical(stage)

    def _check_modes_k0(self, k0) -> torch.Tensor:
        """``k0`` checked and equal to the modes' ``k0`` (relative ``max(1e-12, 10 ε)``), the modes at the port's
        points (:meth:`_check_points`); as :meth:`_wavenumber`."""
        self._check_points()
        k = self._wavenumber(k0)
        if isinstance(k0, torch.Tensor):
            value, eps = float(k0.detach()), torch.finfo(k0.dtype).eps
        else:
            value, eps = float(k0), torch.finfo(torch.float64).eps
        modes = self._numerical
        ref = modes.k0
        scale = max(abs(value), abs(ref))
        rtol = max(1e-12, 10 * max(eps, modes._k0_eps))
        if abs(value - ref) > rtol * scale:
            raise ValueError(f"k0 = {value!r} differs from the k0 = {ref!r} of the port's modes (relative tolerance "
                             f"{rtol:.1e}): numerical modes hold at one wavenumber; call "
                             f"port.set_modes(port_modes(..., k0, ...)) first")
        return k

    def _rayleigh(self) -> torch.Tensor:
        """``[K]``: ``N_k / (x_kᵀ T x_k)`` on the port's ``T``, ``nan`` where ``|x_kᵀ T x_k| <= 1e-8 x_kᴴ T x_k``."""
        g = torch.diagonal(_usable(self._gram))
        undefined = g.detach().abs() <= RAYLEIGH_RTOL * _usable(self._hermitian).detach()
        safe = torch.where(undefined, torch.ones_like(g), g)
        return torch.where(undefined, torch.full_like(g, complex(math.nan, math.nan)), _usable(self._nk) / safe)

    # ------------------------------------------------------------------ #
    # the protocol of PortSystem
    # ------------------------------------------------------------------ #
    def _border_tags(self, p: int) -> list:
        """The entries ``(port, mode, block)`` of :attr:`PortSystem.border` for this port (index ``p``).

        Block 0 for a port with one block of unknowns (analytic modes, or numerical modes with the default
        remainder) and for the ``γ_r C`` block of a ``2K`` port, block 1 for its ``R`` block.
        """
        if self._numerical is None:
            return [(p, k, 0) for k in self._bordered]
        K = self.n_modes
        if self._remainder_kind == "zero":
            return [(p, k, 0) for k in range(K)]
        return [(p, k, 0) for k in range(K)] + [(p, k, 1) for k in range(K)]

    def _n_border(self) -> int:
        return len(self._border_tags(0))

    def _corner_pattern(self) -> Tuple[np.ndarray, np.ndarray]:
        """Local rows and columns of the corner entries: diagonal (analytic modes), or dense (numerical modes)."""
        m = self._n_border()
        if self._numerical is not None:
            rows, cols = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
            return rows.reshape(-1), cols.reshape(-1)
        return np.arange(m), np.arange(m)

    def _border_blocks(self, k0) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Numerical modes: the border columns ``[n_F, m]`` and the corner values on :meth:`_corner_pattern`.

        Remainder ``0``: columns ``R S`` and the dense corner ``−S H S``, ``S =
        diag(|H_kk|^{-1/2})`` detached (Schur complement ``R H⁻¹ Rᵀ`` in the
        live ``H``). A remainder: columns ``[γ_r C D_1, R D_2]`` and the corner
        ``S (−M⁻¹) S = S [[H + γ_r G, H], [H, 0]] S``, ``S = diag(D_1, D_2)``,
        ``D_1 = diag(σ_k⁻¹ |H_kk|^{-1/2})``, ``D_2 = diag(σ_k |H_kk|^{-1/2})``,
        ``σ_k = sqrt(max(1, |γ_r| x_kᴴ T x_k / |H_kk|))``, all detached (Schur
        complement ``γ_r T + B M Bᵀ`` holomorphic in ``γ_r``, ``H``, ``G``).
        """
        self._check_modes_k0(k0)
        R, H = self._free_columns(), _usable(self._hk)
        size = torch.diagonal(H).detach().abs()
        if self._remainder_kind == "zero":
            s = size.rsqrt().to(H.dtype)
            return R * s.to(R.dtype)[None, :], (-(s[:, None] * H * s[None, :])).reshape(-1)
        gamma_r = self.remainder_gamma(k0)
        dtype = torch.promote_types(R.dtype, gamma_r.dtype)
        g = gamma_r.to(dtype)
        R, H = R.to(dtype), H.to(dtype)
        C, G = _usable(self._cf).to(dtype), _usable(self._gram).to(dtype)
        hermitian = _usable(self._hermitian).detach()
        sigma = torch.clamp(g.detach().abs() * hermitian / size, min=1.0).sqrt()
        root = size.sqrt()
        D1, D2 = (1.0 / (sigma * root)).to(dtype), (sigma / root).to(dtype)
        columns = torch.cat([(g * C) * D1[None, :], R * D2[None, :]], 1)
        top = D1[:, None] * (H + g * G) * D1[None, :]
        side = D1[:, None] * H * D2[None, :]
        corner = torch.cat([torch.cat([top, side], 1), torch.cat([side.T, torch.zeros_like(top)], 1)], 0)
        if CORNER_CONGRUENCE:
            eye = torch.eye(H.shape[0], dtype=dtype, device=H.device)
            Q = torch.cat([torch.cat([eye, -0.5 * eye], 1), torch.cat([2 * eye, eye], 1)], 0)
            columns, corner = columns @ Q, Q.T @ corner @ Q
        return columns, corner.reshape(-1)

    def _sparameter_norms(self, k0) -> torch.Tensor:
        """The norms the S-parameters of :class:`PortSystem` divide by (``sqrt`` of each): ``γ`` or ``H_kk``."""
        if self._numerical is None:
            return self._admittances(k0)[0]
        self._check_modes_k0(k0)
        return torch.diagonal(_usable(self._hk))

    # ------------------------------------------------------------------ #
    # the profiles, the rim, the face solve and the orthonormal modes
    # ------------------------------------------------------------------ #
    def _profile_stage(self):
        """The profiles ``[K, F, Qf, D]`` at the current points, the frame and the profile norms ``[K]``, checked.

        Returns ``(profiles, weights, normal, tangents, profile_norms, eps)``,
        ``eps`` the machine epsilons of the dtypes the profiles came in; nothing
        is stored. The points, weights and normals are evaluated once.
        """
        asm = self._asm
        if self._shape[0] == 0:
            raise ValueError("the port selects no facets: its modes have no tangential part to drive it with")
        x = asm.x
        raws = [self._check_profile(mode.profile(x), f"the profile of mode {k} ({mode.name})")
                for k, mode in enumerate(self._modes)]
        eps = [torch.finfo(raw.dtype).eps for raw in raws]
        profiles = torch.stack([raw.to(device=asm.device, dtype=asm.dtype) for raw in raws])
        weights, normal, _ = asm._evaluators[0]._frame()
        tangents = tangential(normal.expand(profiles.shape), profiles)            # [K, F, Qf(, 3)]
        square = tangents * tangents if tangents.dim() == weights.dim() + 1 else (tangents * tangents).sum(-1)
        norms = (weights * square).sum((-2, -1))
        scale = (weights.abs() * (profiles * profiles).sum(-1)).sum((-2, -1))
        small = (~(norms.detach() > torch.finfo(norms.dtype).eps * scale.detach())).tolist()
        vanishing = [k for k, bad in enumerate(small) if bad]
        if vanishing:
            raise ValueError(f"the tangential part of the profile of {self._mode_names(vanishing)} vanishes on the "
                             f"port's facets: a profile normal to the port, or zero, cannot drive it")
        return profiles, weights, normal, tangents, norms, eps

    def _infer_dirichlet(self, stage) -> np.ndarray:
        """The rim edges on which every listed profile vanishes, as Dirichlet DOFs (bool NumPy mask ``[N]``)."""
        mask = np.zeros(self.n_dofs, dtype=bool)
        rim = self._rim_edges()
        if rim.size == 0:
            return mask
        _, _, _, tangents, _, eps = stage
        vanish = np.ones(rim.size, dtype=bool)
        with torch.no_grad():
            geometry = self._rim_geometry(rim)
            for k, mode in enumerate(self._modes):
                vanish &= self._rim_vanishes(geometry, mode.profile, tangents[k], eps[k],
                                             f"the profile of mode {k} ({mode.name}) at the rim edges")
        dofs = self._space.entity_dofs(1).numpy()[rim[vanish]].reshape(-1)
        mask[self._offset + dofs] = True
        return mask

    def _face_quantities(self, profiles: torch.Tensor, weights: torch.Tensor,
                         normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The entries of ``T_FF`` and ``C_F`` ``[n_F, K]``, in float64 on the device (as WavePort's)."""
        twin = self._twin()
        if twin is not self._asm:
            weights, normal, _ = twin._evaluators[0]._frame()
            profiles = profiles.to(torch.float64)
        trace, values = self._face_traces(twin, weights, normal)
        modes = tangential(normal.expand(profiles.shape), profiles)                # [K, F, Qf(, 3)]
        if trace.dim() == 3:
            c_local = torch.einsum("fq,fqt,kfq->kft", weights, trace, modes)
        else:
            c_local = torch.einsum("fq,fqtd,kfqd->kft", weights, trace, modes)
        K = c_local.shape[0]
        picked = c_local.reshape(K, -1).index_select(1, self._closure_entries)
        C = torch.zeros(K, self._free_ids.shape[0], dtype=c_local.dtype, device=c_local.device).index_add(
            1, self._closure_free, picked)
        return values, C.T.contiguous()

    def _finish(self, stage) -> None:
        """The face solve, ``G``, the checks and ``W``; stores them only if every check passes."""
        profiles, weights, normal, _, profile_norms, eps = stage
        values, C = self._face_quantities(profiles, weights, normal)
        try:
            G = _FaceGram.apply(values, C, self._rows, self._cols)                 # [K, K] float64
        except _NotPositiveDefinite as error:
            raise ValueError(self._face_error(error)) from None
        dtype = self.dtype
        eps_port = torch.finfo(dtype).eps
        diagonal = torch.diagonal(G)
        dg = diagonal.detach()
        m64 = profile_norms.detach().to(torch.float64)
        vanishing = [k for k in range(len(self._modes))
                     if not (bool(dg[k] > eps_port * m64[k]) and bool(dg[k].to(dtype) > 0))]
        if vanishing:
            ratios = ", ".join(f"{float(dg[k] / m64[k]):.2e}" for k in vanishing)
            raise ValueError(f"the projection onto the port's free traces vanishes for {self._mode_names(vanishing)} "
                             f"(G_kk / m_k = {ratios}): the port mesh does not resolve these modes, or they are "
                             f"supported on Dirichlet DOFs only; refine the port or leave them out")
        scale = diagonal.rsqrt()                                                   # Dg^(-1/2)
        G_hat = scale[:, None] * G * scale[None, :]
        rtol = max([eps_port] + list(eps)) ** PIVOT_RTOL_POWER
        with torch.no_grad():
            lam, vec = torch.linalg.eigh((G_hat + G_hat.T) / 2)
        if not (bool(torch.isfinite(lam).all()) and float(lam[0]) > rtol):
            share = vec[:, 0].abs()
            order = torch.argsort(share, descending=True).tolist()
            named = [k for k in order if float(share[k]) >= DEPENDENT_SHARE * float(share.max())]
            raise ValueError(f"the projections of the modes onto the port's free traces are nearly dependent: the "
                             f"equilibrated Gram matrix has the smallest eigenvalue {float(lam[0]):.3e}, not above "
                             f"{rtol:.1e}, and its eigenvector lies on {self._mode_names(named)}: the port mesh does "
                             f"not resolve these modes apart (they alias), or a mode is listed twice")
        W = (C * scale[None, :]) @ _InverseSqrt.apply(G_hat)                         # [n_F, K] float64
        self._wf, self._gram, self._profile_norms = W.to(dtype), G.to(dtype), profile_norms
        self._generation += 1
        self._mark_points()

    def _stale(self) -> Tuple[str, str]:
        if self._numerical is not None:
            return ("its modes", "numerical modes hold at the points they were computed at: compute them at the "
                                 "current points and call port.set_modes(port_modes(mesh, ...))")
        return "its columns and Gram matrix", "call port.update_points() to recompute them at the current points"

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def columns(self) -> torch.Tensor:
        """``[N, K]``: ``W``, zero outside the port's free DOFs, real, in the port's precision (a new tensor).

        With ``PortModes``: ``R``, the functionals of the modes, complex.
        """
        free = self._free_columns()
        W = torch.zeros(self.n_dofs, free.shape[1], dtype=free.dtype, device=free.device)
        return W.index_copy(0, self._free_ids, free)

    def _free_columns(self) -> torch.Tensor:
        """``W_F`` (``R_F`` with ``PortModes``) ``[n_F, K]``; a copy outside inference mode when computed under it."""
        self._check_points()
        return _usable(self._rf if self._numerical is not None else self._wf)

    @property
    def gram(self) -> torch.Tensor:
        """``[K, K]``: ``G = C_Fᵀ T_FF⁻¹ C_F``, real symmetric positive definite, in the port's precision.

        With ``PortModes``: ``G = Xᵀ T X``, complex, unconjugated. Outside
        inference mode a copy when it was computed under it, like :attr:`columns`.
        """
        self._check_points()
        return _usable(self._gram)

    @property
    def profile_norms(self) -> torch.Tensor:
        """``[K]``: ``m_k = ∮ |n × e_k|²``, real, in the port's precision.

        With ``PortModes``: the diagonal of :attr:`gram`. Outside inference
        mode a copy when it was computed under it, like :attr:`columns`.
        """
        self._check_points()
        return _usable(self._profile_norms)

    @property
    def modes(self):
        """The listed modes, in their order: a tuple of :class:`PortMode`, or the ``PortModes``."""
        return self._modes

    @property
    def n_modes(self) -> int:
        """``K``, the number of listed modes."""
        return self._numerical.n_modes if self._numerical is not None else len(self._modes)

    @property
    def eps(self):
        """The relative permittivity of the port medium, as given."""
        return self._eps

    @property
    def mu(self):
        """The relative permeability of the port medium, as given."""
        return self._mu

    @property
    def remainder(self):
        """The remainder, as given (``0.0``, ``"first"``, a number, a 0-d tensor or a callable)."""
        return self._remainder

    def update_points(self, points: Optional[torch.Tensor] = None) -> None:
        r"""Move the port to ``points`` and recompute :attr:`columns`, :attr:`gram` and :attr:`profile_norms`.

        The profiles are evaluated at the new :attr:`x`; the Dirichlet DOFs
        fixed at construction are kept, so that the orthonormal modes are
        smooth in the points. If a check fails, the port keeps its previous
        points and quantities.

        Parameters
        ----------
        points : torch.Tensor, optional
            As in :meth:`WavePort.update_points`.

        Raises
        ------
        TypeError, ValueError
            As :meth:`WavePort.update_points` and the construction.
        NotImplementedError
            On a port built on ``PortModes``, which cannot recompute its modes:
            call ``set_modes(port_modes(...))`` at the new points.
        """
        if self._numerical is not None:
            raise NotImplementedError("a port on PortModes cannot recompute its modes at new points: call "
                                      "port.set_modes(port_modes(mesh, ...)) with the new points, which also moves "
                                      "the port")
        asm = self._asm
        held = asm._evaluators[0].points
        asm.update_points(held if points is None else points)
        try:
            self._finish(self._profile_stage())
        except BaseException:
            asm.update_points(held)
            raise

    # ------------------------------------------------------------------ #
    # admittances
    # ------------------------------------------------------------------ #
    def _wavenumber(self, k0) -> torch.Tensor:
        """``k0`` as a real 0-d tensor on the port's device (a tensor keeps its dtype and graph), checked."""
        if isinstance(k0, torch.Tensor):
            if k0.dtype == torch.bool or k0.is_complex() or not k0.is_floating_point():
                raise TypeError(f"k0 must be a real positive number or a real floating 0-d tensor, got a {k0.dtype} "
                                f"tensor")
            if k0.dim() != 0:
                raise ValueError(f"k0 must be a number or a 0-d tensor, got the shape {list(k0.shape)}")
            value, k = float(k0.detach()), k0.to(self.device)
        else:
            if isinstance(k0, bool) or not isinstance(k0, numbers.Real):
                raise TypeError(f"k0 must be a real positive number or a real 0-d tensor, got {k0!r}")
            value = float(k0)
            k = torch.tensor(value, dtype=self.dtype, device=self.device)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"k0 must be positive and finite, got {value}")
        return k

    def _complex_dtype(self, *values) -> torch.dtype:
        dtype = self.dtype
        for value in values:
            if isinstance(value, torch.Tensor):
                dtype = torch.promote_types(dtype, value.dtype)
            elif isinstance(value, complex):
                dtype = torch.promote_types(dtype, _complex_of(self.dtype))
        return _complex_of(dtype)

    def _squared(self, k0):
        """``(k0, z, dtype)``: ``z = kc² − εr μr k0²`` ``[K]`` (``= −β²``), complex, with ``+0`` for a zero imaginary part."""
        k = self._wavenumber(k0)
        dtype = self._complex_dtype(k, self._eps, self._mu)
        real = torch.empty((), dtype=dtype).real.dtype
        k = k.to(real)
        eps, mu = (value.to(device=self.device, dtype=dtype) if isinstance(value, torch.Tensor)
                   else torch.tensor(value, dtype=dtype, device=self.device) for value in (self._eps, self._mu))
        kc2 = torch.tensor([mode.kc ** 2 for mode in self._modes], dtype=real, device=self.device)
        z = (kc2 - eps * mu * (k * k)) + 0j
        return k, z, dtype, eps, mu

    def _admittances(self, k0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(gamma [K], beta [K], k0)``; ``ValueError`` for a TM mode at its cut-off."""
        k, z, dtype, eps, mu = self._squared(k0)
        beta = -1j * torch.sqrt(z)                  # Im beta <= 0, and Re beta >= 0 when Im beta = 0
        # real εr, μr < 0: a propagating mode is a backward wave, beta < 0, as in the limit of the passive lossy medium
        # and in port_modes (the root above would be the wave that comes in through the port, Im γ < 0)
        backward = (eps.imag == 0) & (mu.imag == 0) & (eps.real < 0) & (z.real < 0)
        beta = torch.where(backward, -beta, beta)
        te = torch.tensor([mode.kind == "TE" for mode in self._modes], device=self.device)
        size = beta.detach().abs().tolist()
        k_value = float(k.detach())
        at_cutoff = [i for i, mode in enumerate(self._modes)
                     if mode.kind == "TM" and size[i] <= CUTOFF_RTOL * max(k_value, mode.kc)]
        if at_cutoff:
            raise ValueError(f"{self._mode_names(at_cutoff)} is at its cut-off at k0 = {k_value!r} (beta = 0): the TM "
                             f"admittance i k0² εr / beta is not defined there")
        gamma_te = 1j * beta / mu
        gamma_tm = 1j * (k * k) * eps / torch.where(te, torch.ones_like(beta), beta)
        return torch.where(te, gamma_te, gamma_tm), beta, k

    def gamma(self, k0) -> torch.Tensor:
        r"""The modal admittances ``γ_k`` of the listed modes at the free-space wavenumber ``k0``.

        With ``β_k = sqrt(εr μr k0² − kc_k²)`` on the branch ``Im β <= 0``
        (``Re β >= 0`` when ``Im β = 0``, except for real ``εr, μr < 0``: there
        a propagating mode is a backward wave, ``β < 0``, the limit of the
        passive lossy medium, as in :func:`~tensormesh.space.port_modes`):
        ``γ = i β / μr`` for ``TE`` and ``γ = i k0² εr / β`` for ``TM``. For a
        lossless medium a propagating mode has a purely imaginary ``γ`` with
        positive imaginary part (it absorbs). An evanescent mode, ``β = −iα``
        with ``α > 0``, has a real ``γ``: ``γ = α / μr`` for ``TE``, of the
        sign of ``μr``, and ``γ = −k0² εr / α`` for ``TM``, of the sign of
        ``−εr``, for all real non-zero ``εr`` and ``μr`` (also single-negative
        media, whose modes are all evanescent).

        Parameters
        ----------
        k0 : float or torch.Tensor
            ``2π f / c``: a real positive number or a real 0-d tensor (it may
            require grad).

        Returns
        -------
        torch.Tensor
            ``[K]`` complex (the complex dtype of the port's precision promoted
            with ``k0``, ``eps``, ``mu``), on the port's device, differentiable
            in ``k0``, ``eps`` and ``mu`` (not at a cut-off).

        Raises
        ------
        TypeError
            For a ``k0`` that is not a real number or a real floating 0-d
            tensor (``bool``, complex and integer tensors included).
        ValueError
            For a ``k0`` that is not positive and finite, or not 0-d; when a
            ``TM`` mode is at its cut-off (``|β| <= 1e-12 max(k0, kc)``);
            with ``PortModes``, for a ``k0`` other than the modes'.

        Notes
        -----
        With ``PortModes``: the Rayleigh admittances ``N_k / (x_kᵀ T x_k)`` on
        the port's operator ``T`` (``γ_k`` of a ``TE``, ``TM`` or ``TEM`` mode),
        in the port's complex dtype; ``nan`` where ``|x_kᵀ T x_k| <= 1e-8
        x_kᴴ T x_k`` (complex modes).
        """
        if self._numerical is not None:
            self._check_modes_k0(k0)
            return self._rayleigh()
        return self._admittances(k0)[0]

    def propagating(self, k0) -> torch.Tensor:
        r"""``[K]`` bool: the modes that propagate at ``k0``, ``Re β² = Re(εr μr k0² − kc²) > 0``.

        ``k0`` as in :meth:`gamma`; no mode raises here. With ``PortModes``:
        the modes' own flags, after the ``k0`` check: for real materials
        ``Re β² > 0`` and ``|Im β²| <= 1e-10 max(|β²|, k0²)`` (the complex modes
        of a lossless guide are not propagating), for lossy materials ``Re β²
        > 0`` (a classification only).
        """
        if self._numerical is not None:
            self._check_modes_k0(k0)
            return self._numerical.propagating.to(self.device)
        return self._squared(k0)[1].real.detach() < 0

    def remainder_gamma(self, k0) -> torch.Tensor:
        r"""The remainder admittance ``γ_r`` at ``k0``, a complex 0-d tensor on the port's device.

        ``0`` for the default, ``γ_1(k0)`` for ``"first"``, the number or
        tensor given, or the callable's value at ``k0`` (as given). Its dtype
        is that of :meth:`gamma` (promoted with a tensor or callable value).

        Raises
        ------
        TypeError, ValueError
            For an invalid ``k0``, as :meth:`gamma`; for a callable that does
            not return a number or a numeric 0-d tensor.

        Notes
        -----
        With ``PortModes``, ``"first"`` is the Rayleigh admittance ``N_0 /
        (x_0ᵀ T x_0)`` of mode 0, and ``k0`` must be the modes'.
        """
        kind = self._remainder_kind
        if self._numerical is not None:
            k = self._check_modes_k0(k0)
            if kind == "first":
                return self._rayleigh()[0]
            dtype = _complex_of(torch.promote_types(self.dtype, k.dtype))
        else:
            if kind == "first":
                return self.gamma(k0)[0]
            k = self._wavenumber(k0)
            dtype = self._complex_dtype(k, self._eps, self._mu)
        if kind in ("zero", "number"):
            return torch.tensor(complex(self._remainder), dtype=dtype, device=self.device)
        value = self._remainder if kind == "tensor" else self._remainder(k0)
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool or not (value.is_floating_point() or value.is_complex()) or value.dim() != 0:
                raise TypeError(f"the remainder must give a number or a floating or complex 0-d tensor, got a "
                                f"{value.dtype} tensor of shape {list(value.shape)}")
            return value.to(device=self.device, dtype=_complex_of(torch.promote_types(dtype, value.dtype)))
        number = _python_number(value)
        if number is None or isinstance(number, bool):
            raise TypeError(f"the remainder callable must return a number or a 0-d tensor, got "
                            f"{type(value).__name__}")
        return torch.tensor(complex(number), dtype=dtype, device=self.device)

    # ------------------------------------------------------------------ #
    # the port term, the source and the amplitudes
    # ------------------------------------------------------------------ #
    def _check_field(self, E, name: str) -> torch.Tensor:
        if not isinstance(E, torch.Tensor) or not (E.is_floating_point() or E.is_complex()):
            got = E.dtype if isinstance(E, torch.Tensor) else type(E).__name__
            raise TypeError(f"{name}() takes a floating or complex tensor [..., N], got {got}")
        if E.dim() == 0 or E.shape[-1] != self.n_dofs:
            raise ValueError(f"{name}() takes a tensor [..., N] = [..., {self.n_dofs}], got {list(E.shape)}")
        return E

    def _operator_apply(self, E: torch.Tensor) -> torch.Tensor:
        """``T E`` ``[..., N]`` without assembling ``T``: the tangential trace tested with every basis function."""
        evaluator = self._asm._evaluators[self._slot]
        start, stop = self._offset, self._offset + self._space.n_dofs
        values = evaluator.value(E[..., start:stop], "minus")                    # [..., F, Qf, D]
        weights, normal, _ = self._asm._evaluators[0]._frame()
        n = normal.to(values.dtype)
        tangent = values - (values * n).sum(-1, keepdim=True) * n               # n × E · n × F = E_t · F
        loaded = evaluator.load("minus", value=tangent * weights.to(values.dtype)[..., None])
        before = E.new_zeros(E.shape[:-1] + (start,))
        after = E.new_zeros(E.shape[:-1] + (self.n_dofs - stop,))
        return torch.cat([before, loaded.to(E.dtype), after], -1)

    def apply(self, E: torch.Tensor, k0) -> torch.Tensor:
        r"""The port term applied to ``E``: ``γ_r T E + W ((Γ − γ_r) ⊙ (Wᵀ E))``, without assembling a matrix.

        ``T E`` is evaluated through the trace of the port's field (the
        tangential part ``E − (E · n) n`` on the cell behind each facet,
        weighted and tested with every basis function); with the default
        remainder ``0`` that term is not computed. Equal to the action on
        ``E`` of the port's part of :meth:`PortSystem.matrix` after
        eliminating its extra unknowns; for residuals and losses.

        Parameters
        ----------
        E : torch.Tensor
            ``[..., N]``, real or complex, on any device (moved to the
            port's); leading dimensions are free.
        k0 : float or torch.Tensor
            As in :meth:`gamma`.

        Returns
        -------
        torch.Tensor
            ``[..., N]`` complex (``E``'s dtype promoted with the admittances'),
            on the port's device, differentiable in ``E``, ``k0``, the port data
            and the points.

        Raises
        ------
        TypeError
            If ``E`` is not a floating or complex tensor; as :meth:`gamma`.
        ValueError
            If ``E`` is 0-d or its trailing size is not :attr:`n_dofs`; as
            :meth:`gamma`.

        Notes
        -----
        With ``PortModes``: ``R H⁻¹ Rᵀ E`` with the default remainder, ``γ_r T E
        + B M Bᵀ E`` with another (``C`` zero at the port's Dirichlet DOFs, as
        the border of :class:`PortSystem`): the Schur complement of the port's
        part of :meth:`PortSystem.matrix` on every ``E``.
        """
        E = self._check_field(E, "apply")
        if self._numerical is not None:
            return self._apply_numerical(E, k0)
        gamma, _, _ = self._admittances(k0)
        gamma_r = self.remainder_gamma(k0)
        d = gamma - gamma_r
        dtype = torch.promote_types(torch.promote_types(E.dtype, d.dtype), self._wf.dtype)
        E = E.to(device=self.device, dtype=dtype)
        W = self._free_columns().to(dtype)                        # real cast to complex before any @
        t = E.index_select(-1, self._free_ids) @ W               # [..., K]
        out = torch.zeros(E.shape, dtype=dtype, device=self.device).index_add(
            -1, self._free_ids, (t * d.to(dtype)) @ W.T)
        if self._remainder_kind != "zero":
            out = out + gamma_r.to(dtype) * self._operator_apply(E)
        return out

    def _apply_numerical(self, E: torch.Tensor, k0) -> torch.Tensor:
        """:meth:`apply` with ``PortModes``: ``R H⁻¹ Rᵀ E``, or ``γ_r T E + B M Bᵀ E`` with a remainder."""
        self._check_modes_k0(k0)
        gamma_r = self.remainder_gamma(k0)
        R = self._free_columns()
        dtype = torch.promote_types(torch.promote_types(E.dtype, R.dtype), gamma_r.dtype)
        E = E.to(device=self.device, dtype=dtype)
        R, Hinv = R.to(dtype), torch.linalg.inv(_usable(self._hk).to(dtype))     # H symmetric: so is H⁻¹
        EF = E.index_select(-1, self._free_ids)
        u = (EF @ R) @ Hinv                                                    # H⁻¹ Rᵀ E, [..., K]
        if self._remainder_kind == "zero":
            return torch.zeros(E.shape, dtype=dtype, device=self.device).index_add(-1, self._free_ids, u @ R.T)
        g = gamma_r.to(dtype)
        C, G = _usable(self._cf).to(dtype), _usable(self._gram).to(dtype)
        w = (g * (EF @ C)) @ Hinv                                              # H⁻¹ γ_r Cᵀ E
        # B M Bᵀ E with M = [[0, −H⁻¹], [−H⁻¹, H⁻¹ + γ_r H⁻¹ G H⁻¹]] (G, H symmetric)
        vF = g * ((-u) @ C.T) + (u - w + g * ((u @ G) @ Hinv)) @ R.T
        out = torch.zeros(E.shape, dtype=dtype, device=self.device).index_add(-1, self._free_ids, vF)
        return out + g * self._operator_apply(E)

    def source(self, k0, amplitudes=None) -> torch.Tensor:
        r"""The right-hand side ``2 W Γ a`` of incident modal amplitudes ``a``.

        The incident orthonormal discrete modes enter the domain as
        ``e^{-iβζ}``; zero outside the port's free DOFs.

        Parameters
        ----------
        k0 : float or torch.Tensor
            As in :meth:`gamma`.
        amplitudes : sequence or torch.Tensor, optional
            ``[K]`` (one excitation) or ``[K, M]`` (``M`` excitations, one per
            column), real or complex; it may require grad. Python numbers (and
            NumPy arrays) take the complex dtype of :meth:`gamma`, so a float32
            port stays complex64; a tensor is promoted with it. Default: one on
            the first mode, zero on the others.

        Returns
        -------
        torch.Tensor
            ``[N]`` or ``[N, M]`` complex (the dtype of :meth:`gamma`, promoted
            with a tensor of amplitudes), on the port's device.

        Raises
        ------
        TypeError
            For amplitudes that are not numeric (``bool`` included); as
            :meth:`gamma`.
        ValueError
            For amplitudes of a shape other than ``[K]`` or ``[K, M]``; as
            :meth:`gamma`.

        Notes
        -----
        With ``PortModes``: ``2 R a`` (an incident ``a_k`` puts ``a_k e_k`` on
        the port), in the port's complex dtype promoted with a tensor of
        amplitudes.
        """
        if self._numerical is not None:
            self._check_modes_k0(k0)
            base, K = self._free_columns().dtype, self.n_modes
        else:
            gamma, _, _ = self._admittances(k0)
            base, K = gamma.dtype, len(self._modes)
        if amplitudes is None:
            a = torch.zeros(K, dtype=base, device=self.device)
            a[0] = 1
        else:
            given = isinstance(amplitudes, torch.Tensor)
            a = amplitudes if given else torch.as_tensor(np.asarray(amplitudes))
            if a.dtype == torch.bool or not (a.is_floating_point() or a.is_complex() or a.dtype in _INTEGER):
                raise TypeError(f"the amplitudes must be numbers, got {a.dtype}")
            if a.dim() not in (1, 2) or a.shape[0] != K:
                raise ValueError(f"the amplitudes must have the shape [K] or [K, M] with K = {K}, got "
                                 f"{list(a.shape)}")
            if not given:                        # Python numbers (or NumPy): the admittances' complex dtype
                a = a.to(dtype=base)
        dtype = _complex_of(torch.promote_types(base, a.dtype))
        a = a.to(device=self.device, dtype=dtype)
        if self._numerical is not None:
            coefficients = 2 * a
        else:
            g = gamma.to(dtype)
            coefficients = 2 * (g[:, None] * a if a.dim() == 2 else g * a)
        b = self._free_columns().to(dtype) @ coefficients                         # [n_F(, M)]
        out = torch.zeros((self.n_dofs,) + tuple(a.shape[1:]), dtype=dtype, device=self.device)
        return out.index_copy(0, self._free_ids, b)

    def amplitudes(self, E: torch.Tensor) -> torch.Tensor:
        r"""The total modal amplitudes ``t = Wᵀ E`` of DOF vectors ``E``, without conjugation.

        On a port driven with incident amplitudes ``a`` the outgoing ones are
        ``t − a``; only the port's free DOFs are read.

        Parameters
        ----------
        E : torch.Tensor
            ``[..., N]``, real or complex, on any device (moved to the port's).

        Returns
        -------
        torch.Tensor
            ``[..., K]`` in ``torch.promote_types(E.dtype, port dtype)``, on the
            port's device; linear in ``E`` and differentiable in ``E`` and the
            points.

        Raises
        ------
        TypeError
            If ``E`` is not a floating or complex tensor.
        ValueError
            If ``E`` is 0-d or its trailing size is not :attr:`n_dofs`.

        Notes
        -----
        With ``PortModes``: ``t = H⁻¹ Rᵀ E`` (complex), ``H = sym(Xᵀ R)``.
        """
        E = self._check_field(E, "amplitudes")
        W = self._free_columns()
        dtype = torch.promote_types(E.dtype, W.dtype)
        t = E.to(device=self.device, dtype=dtype).index_select(-1, self._free_ids) @ W.to(dtype)
        if self._numerical is not None:
            return t @ torch.linalg.inv(_usable(self._hk).to(dtype))
        return t

    def __repr__(self) -> str:
        if self._numerical is not None:
            return (f"MultiModeWavePort(field={self._field!r}, modes=PortModes({list(self._numerical.kinds)}, "
                    f"k0={self._numerical.k0:.6g}), n_facet={int(self._asm.facets.shape[0])}, n_dofs={self.n_dofs}, "
                    f"n_free={int(self._free_ids.shape[0])}, n_dirichlet={int(self._dirichlet.sum())}, "
                    f"remainder={self._remainder!r}, quadrature_order={self.quadrature_order}, dtype={self.dtype}, "
                    f"device={self.device})")
        names = ", ".join(mode.name for mode in self._modes)
        return (f"MultiModeWavePort(field={self._field!r}, modes=[{names}], n_facet={int(self._asm.facets.shape[0])}, "
                f"n_dofs={self.n_dofs}, n_free={int(self._free_ids.shape[0])}, "
                f"n_dirichlet={int(self._dirichlet.sum())}, remainder={self._remainder!r}, "
                f"quadrature_order={self.quadrature_order}, dtype={self.dtype}, device={self.device})")


_INTEGER = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _modes_shift(modes) -> float:
    """How far the port's vertices moved in the points of ``modes`` (``mesh.points``) since :func:`port_modes`: ``0.0``
    when they are where the modes were computed (private)."""
    points = modes._points
    with torch.inference_mode(False), torch.no_grad():
        now = points[torch.from_numpy(modes._section.verts).to(points.device)]
        then = modes._vertices.to(device=now.device, dtype=now.dtype)
        return 0.0 if torch.equal(now, then) else float((now - then).abs().max())


def _usable(value: torch.Tensor) -> torch.Tensor:
    """``value``, or a copy of it outside inference mode when it was computed under it (private).

    An inference tensor cannot be saved for backward: a copy (an ordinary tensor) lets the state of a port built or
    moved under ``torch.inference_mode()`` (its columns, Gram matrix and profile norms) enter computations that are
    differentiated, in ``k0``, the port data or ``E``. The copy carries no gradient of the points until the next
    ``update_points`` outside inference mode.
    """
    if value.is_inference() and not torch.is_inference_mode_enabled():
        return value.clone()
    return value


# ---------------------------------------------------------------------------
# the bordered system
# ---------------------------------------------------------------------------
class PortSystem:
    r"""The bordered system of a volume problem with one or more :class:`MultiModeWavePort` (experimental).

    The port term ``γ_r T + Σ_k d_k w_k w_kᵀ`` (``d_k = γ_k − γ_r``) is a
    sparse part on the pattern of the volume matrix plus a part of rank ``K``
    per port. Solving with the rank-``K`` part by the Sherman–Morrison–Woodbury
    formula fails at the resonances of the volume operator without it (inside
    the band of a lossless guide), so the system is bordered instead: one
    extra unknown ``λ_k = d_k (w_k · E)`` per mode,

    .. code-block:: text

        [ A_vol + Σ_p γ_r,p T_p      s_k w_k        ] [ E ]   [ b ]
        [ s_k w_kᵀ                   −s_k² / d_k    ] [ λ ] = [ 0 ]

    with the real scale ``s_k = sqrt(|d_k|)`` (detached), so that the corner
    has the magnitude 1 and the Schur complement is exactly ``A_vol + γ_r T
    + Σ d_k w_k w_kᵀ``, holomorphic in ``d_k`` (exact gradients with respect
    to ``k0``, ``eps``, ``mu`` and ``γ_r``). The matrix is complex
    symmetric and stays non-singular across the resonances of ``A_vol``.

    The extra unknowns are fixed at construction, one per mode of each port,
    except the modes whose admittance is the remainder by construction
    (``remainder="first"``: the first mode and the modes of its kind and
    cut-off), and their rows and columns are the port's free DOFs (frozen at
    the port's construction). The index tensors of the bordered matrix are
    built once, on the device of ``S``, so that a
    :class:`~tensormesh.Condenser` built on the first matrix accepts every
    later one (``Condenser(system.mask(dirichlet_mask))``).

    A port on :class:`~tensormesh.space.PortModes` (numerical modes, see
    :class:`MultiModeWavePort`) brings its own dense block, with ``H =
    sym(Xᵀ R)`` the biorthogonality matrix of its modes. With the default
    remainder: ``K`` unknowns, columns ``R S`` and the corner ``−S H S`` (``S
    = diag(|H_kk|^{-1/2})``, detached: the Schur complement is ``R H⁻¹ Rᵀ``).
    With a remainder: ``2 K`` unknowns, columns ``[γ_r C D_1, R D_2]`` and the
    corner ``S [[H + γ_r G, H], [H, 0]] S`` (``S = diag(D_1, D_2)`` a detached
    equilibration; the Schur complement is ``γ_r T + B M Bᵀ``, holomorphic in
    ``γ_r``, ``H`` and ``G``). The index tensors of these blocks are those of
    the whole ``K × K`` or ``2K × 2K`` block. The S-parameters divide by
    ``sqrt(H_kk)`` for such ports and by ``sqrt(γ)`` for the others
    (orthonormal modes), so mixed systems stay reciprocal and, lossless,
    unitary.
    :meth:`MultiModeWavePort.set_modes` keeps the layout: one system and one
    ``Condenser`` serve a frequency sweep.

    Parameters
    ----------
    S : SparseMatrix
        ``[N, N]``, a volume matrix of the problem (its values are not used):
        :meth:`matrix` takes volume matrices on its row and column index
        tensors (the same tensor objects, as the ``Condenser`` requires), whose
        references the system keeps.
    ports : MultiModeWavePort or sequence of MultiModeWavePort
        The ports, distinct, on assemblers numbered like ``S`` (``n_dofs ==
        N``). A single-mode port is ``MultiModeWavePort(vol, facets, [mode],
        remainder="first")``, which adds no unknown.

    Attributes
    ----------
    ports : tuple of MultiModeWavePort
    n_dofs : int
        ``N``.
    n_border : int
        ``K'``, the number of extra unknowns.
    border : tuple of tuple of int
        ``(port index, mode index, block)`` of every extra unknown, in their
        order: block ``0`` for the unknowns of a port with one block
        (analytic modes, or numerical modes with the default remainder) and
        for the ``γ_r C`` block of a ``2K`` port, ``1`` for its ``R`` block
        (``len(border) == n_border``).
    shape : tuple of int
        ``(N + K', N + K')``.
    mode_slices : list of slice
        The rows and columns of each port's modes in :meth:`sparameters`
        (ports in their order, then the modes of each port in theirs).
    volume_indices : tuple of torch.Tensor
        The row and column index tensors the volume matrices must be on.

    Raises
    ------
    TypeError
        For an ``S`` that is not a :class:`~tensormesh.sparse.SparseMatrix`,
        for ports that are not :class:`MultiModeWavePort` (a :class:`WavePort`
        included).
    ValueError
        For a non-square ``S``, no port, a port listed twice, or a port whose
        ``n_dofs`` differs from ``N``.

    Notes
    -----
    *Gradients.* :meth:`matrix` reads the ports' columns and admittances at
    every call, so ``update_points`` and gradients with respect to the points,
    ``k0`` and the port data reach it. At ``d_k = 0`` exactly (a user
    remainder equal to ``γ_k(k0)``, or a ``TE`` mode at its cut-off with the
    default remainder) the column is zero and the corner ``−1``: the mode is
    not terminated, and the gradient with respect to that ``d_k`` is zero
    there (not ``NaN``); ``|d_k|`` below ``sqrt(tiny)`` counts as zero. The
    remainder operators ``T_p`` are assembled once per port and kept until the
    port's next ``update_points`` (``set_modes``; after an in-place change of
    the port's points that moved a node of its facets, :meth:`matrix` raises
    :class:`ValueError` until then, as the port does), except that nothing is kept from a call
    under ``torch.inference_mode()``, and kept values without a graph
    (assembled under ``torch.no_grad()`` or while the points did not require
    grad) are assembled again for a call that tracks gradients while the
    port's points require grad. With points that require grad, call
    ``update_points`` before a second backward.

    *Devices.* The index tensors live on the device of ``S``; the ports'
    quantities are moved there at every call. :meth:`to` moves the system (a
    move to the device it is on, ``"cuda"`` for ``cuda:0`` included, changes
    nothing); after a real move, build the volume matrices on
    :attr:`volume_indices` (and a new ``Condenser``).

    Examples
    --------
    .. code-block:: python

        system = PortSystem(S, [p1, p2])                  # each port with the modes [TE10, TE20, TE01]
        cond = Condenser(system.mask(vol.layout.boundary_mask("E", selector="pec")))

        def solve(A, B):                                   # PEC walls condensed, zero values
            A_, B_ = cond(A, B)
            return cond.recover(A_.solve(B_))

        for k0 in sweep:
            S_par = system.sparameters(S - k0 ** 2 * M, k0, solve)          # [6, 6], receiver x driver
            # or by hand: TE10 incident at port 1
            A = system.matrix(S - k0 ** 2 * M, k0)                            # [N + K', N + K']
            E, lam = system.split(solve(A, system.rhs(k0, {p1: [1, 0, 0]})))
            t2 = p2.amplitudes(E)                                             # transmitted modal amplitudes
    """

    def __init__(self, S, ports):
        if not isinstance(S, SparseMatrix):
            raise TypeError(f"S must be a tensormesh.sparse.SparseMatrix, got {type(S).__name__}")
        if len(S.shape) != 2 or S.shape[0] != S.shape[1]:
            raise ValueError(f"S must be a square matrix [N, N], got the shape {list(S.shape)}")
        if isinstance(ports, MultiModeWavePort):
            ports = (ports,)
        if isinstance(ports, (str, bytes)) or not isinstance(ports, Sequence):
            raise TypeError(f"ports must be a MultiModeWavePort or a sequence of them, got {type(ports).__name__}")
        ports = tuple(ports)
        if not ports:
            raise ValueError("a PortSystem needs at least one port")
        N = int(S.shape[0])
        for i, port in enumerate(ports):
            if not isinstance(port, MultiModeWavePort):
                raise TypeError(f"ports[{i}] is a {type(port).__name__}; PortSystem takes MultiModeWavePort only (a "
                                f"single-mode port is MultiModeWavePort(vol, facets, [mode], remainder='first'))")
            if port.n_dofs != N:
                raise ValueError(f"ports[{i}] has n_dofs = {port.n_dofs}, S has N = {N}")
            if any(port is other for other in ports[:i]):
                raise ValueError(f"ports[{i}] is listed twice")
        self._ports = ports
        self._n = N
        self._border = tuple(tag for p, port in enumerate(ports) for tag in port._border_tags(p))
        sizes = [port.n_modes for port in ports]
        starts = np.cumsum([0] + sizes).tolist()
        self._slices = [slice(starts[p], starts[p + 1]) for p in range(len(ports))]
        self._hold(S.row_indices, S.col_indices, S.values.detach())

    def _hold(self, rows: torch.Tensor, cols: torch.Tensor, values: torch.Tensor) -> None:
        """Keeps the volume index tensors and builds the index tensors of the bordered matrix on their device.

        Runs outside inference mode: the index tensors must be ordinary tensors, whose version counters
        ``layout_signature`` reads and which autograd can use.
        """
        N = self._n
        with torch.inference_mode(False):
            self._rows, self._cols = rows, cols
            like = SparseMatrix(values.to(rows.device), rows, cols, (N, N))
            self._signature = like.layout_signature
            self._like = {rows.device: like}
            # port index -> (the port's generation, the values of T_p)
            self._operators: Dict[int, Tuple[int, torch.Tensor]] = {}
            if not self._border:
                self._rows_b, self._cols_b = rows, cols
                return
            device = rows.device
            line, column, corner_rows, corner_cols = [], [], [], []
            start = N
            for port in self._ports:                 # each port's unknowns, then its corner block (fixed patterns)
                m = port._n_border()
                if m == 0:
                    continue
                free = port._free_ids.to(device)
                for j in range(m):
                    line.append(free)
                    column.append(torch.full_like(free, start + j))
                r, c = port._corner_pattern()
                corner_rows.append(torch.from_numpy(r + start).to(device=device, dtype=rows.dtype))
                corner_cols.append(torch.from_numpy(c + start).to(device=device, dtype=rows.dtype))
                start += m
            line, column = torch.cat(line), torch.cat(column)
            self._rows_b = torch.cat([rows, line, column, torch.cat(corner_rows)])
            self._cols_b = torch.cat([cols, column, line, torch.cat(corner_cols)])

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def ports(self) -> Tuple[MultiModeWavePort, ...]:
        """The ports, in their order."""
        return self._ports

    @property
    def n_dofs(self) -> int:
        """``N``: the unknowns of the volume problem."""
        return self._n

    @property
    def n_border(self) -> int:
        """``K'``: the extra unknowns."""
        return len(self._border)

    @property
    def border(self) -> Tuple[Tuple[int, int, int], ...]:
        """``(port index, mode index, block)`` of every extra unknown."""
        return self._border

    @property
    def shape(self) -> Tuple[int, int]:
        """``(N + K', N + K')``."""
        n = self._n + len(self._border)
        return (n, n)

    @property
    def mode_slices(self) -> List[slice]:
        """The rows and columns of each port's modes in :meth:`sparameters`."""
        return list(self._slices)

    @property
    def volume_indices(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The row and column index tensors that :meth:`matrix` requires of the volume matrix."""
        return self._rows, self._cols

    @property
    def device(self) -> torch.device:
        """The device of the index tensors (and of the matrices and right-hand sides the system returns)."""
        return self._rows.device

    def to(self, device) -> "PortSystem":
        """Moves the index tensors to ``device`` (in place; returns the system). See the notes.

        The device is resolved first (``"cuda"`` is the current CUDA device), so a move to the device the system
        is on changes nothing and a :class:`~tensormesh.Condenser` bound to its matrices keeps working; ``None``
        moves nothing either. The move runs outside inference mode (the index tensors stay ordinary tensors).
        """
        if device is None:                       # as Tensor.to and nn.Module.to: nothing to move
            return self
        with torch.inference_mode(False):
            device = torch.empty(0, device=device).device
            if device != self._rows.device:
                values = next(iter(self._like.values())).values
                self._hold(self._rows.to(device), self._cols.to(device), values.to(device))
        return self

    # ------------------------------------------------------------------ #
    # matrix, right-hand side, mask, split
    # ------------------------------------------------------------------ #
    def _check_volume(self, A_vol) -> None:
        if not isinstance(A_vol, SparseMatrix):
            raise TypeError(f"A_vol must be a tensormesh.sparse.SparseMatrix, got {type(A_vol).__name__}")
        N = self._n
        if tuple(A_vol.shape) != (N, N):
            raise ValueError(f"A_vol must have the shape [N, N] = [{N}, {N}], got {list(A_vol.shape)}")
        same = A_vol.has_same_layout(self._signature) and all(
            given.shape == held.shape and given.stride() == held.stride()
            for given, held in ((A_vol.row_indices, self._rows), (A_vol.col_indices, self._cols)))
        if not same:
            raise ValueError("A_vol is not on the row and column index tensors of S (the same tensor objects, as the "
                             "Condenser requires): assemble it with the assembler of S (S - k0**2 * M keeps them), or "
                             "build it on system.volume_indices")

    def _operator_values(self, p: int) -> torch.Tensor:
        """The values of ``T_p`` on the pattern of ``S``, on the system's device.

        Cached per port until its next ``update_points``, with two rules: nothing is cached under
        ``torch.inference_mode()`` (an inference tensor cannot be saved for a later backward), and cached values
        without a graph (computed under ``torch.no_grad()``, or while the points did not require grad, which
        ``points.requires_grad_(True)`` may change in place) never serve a call that tracks gradients while the
        port's points require grad (they would drop ``d(γ_r T_p) / d points``).
        """
        port = self._ports[p]
        port._check_points()                         # not across an in-place change of the port's facets
        inference = torch.is_inference_mode_enabled()
        needs_graph = torch.is_grad_enabled() and not inference and bool(port._asm._evaluators[0].points.requires_grad)
        entry = self._operators.get(p)
        if entry is not None and entry[0] == port._generation and (entry[1].requires_grad or not needs_graph):
            return entry[1]
        like = self._like.get(port.device)
        if like is None:
            base = next(iter(self._like.values()))
            with torch.inference_mode(False):
                like = SparseMatrix(base.values.to(port.device), self._rows.to(port.device),
                                    self._cols.to(port.device), base.shape)
            self._like[port.device] = like
        values = port.operator(like=like).values.to(self._rows.device)
        if not inference:
            self._operators[p] = (port._generation, values)
        return values

    def matrix(self, A_vol, k0) -> SparseMatrix:
        r"""The bordered matrix at ``k0`` for the volume matrix ``A_vol``.

        Parameters
        ----------
        A_vol : SparseMatrix
            ``[N, N]``, the volume matrix (``S − k0² M``, real or complex) on the
            row and column index tensors of ``S`` (checked as the ``Condenser``
            does); without the ports' terms, which are added here (``γ_r T_p``
            for a non-zero remainder, the border for the rest).
        k0 : float or torch.Tensor
            As in :meth:`MultiModeWavePort.gamma`.

        Returns
        -------
        SparseMatrix
            ``[N + K', N + K']`` complex, on the index tensors of the system
            (those of ``S`` when ``K' = 0``), on its device; complex symmetric.

        Raises
        ------
        TypeError
            For an ``A_vol`` that is not a ``SparseMatrix``; as
            :meth:`MultiModeWavePort.gamma`.
        ValueError
            For an ``A_vol`` of another shape or on other index tensors; as
            :meth:`MultiModeWavePort.gamma`.
        """
        self._check_volume(A_vol)
        device = self._rows.device
        values = A_vol.values
        extras = []
        for p, port in enumerate(self._ports):
            if port._remainder_kind != "zero":
                extras.append(port.remainder_gamma(k0).to(device) * self._operator_values(p))
        # per port with extra unknowns, in their order: ("analytic", d [m], W [n_F, m]) with d = gamma - gamma_r, or
        # ("numerical", columns [n_F, m], corner values on the port's corner pattern)
        parts = []
        for port in self._ports:
            if port._numerical is None:
                if port._bordered:
                    index = list(port._bordered)
                    gamma, gamma_r = port._admittances(k0)[0].to(device), port.remainder_gamma(k0).to(device)
                    parts.append(("analytic", gamma[index] - gamma_r, port._free_columns().to(device)[:, index]))
            else:
                columns, corner = port._border_blocks(k0)
                parts.append(("numerical", columns.to(device), corner.to(device)))
        dtypes = [values.dtype] + [e.dtype for e in extras] + [part[1].dtype for part in parts] \
            + [part[2].dtype for part in parts if part[0] == "numerical"]
        dtype = dtypes[0]
        for other in dtypes[1:]:
            dtype = torch.promote_types(dtype, other)
        dtype = _complex_of(dtype)
        values = values.to(dtype)
        for extra in extras:
            values = values + extra.to(dtype)
        if not parts:
            return SparseMatrix(values, self._rows, self._cols, (self._n, self._n))
        column_values, corner_values = [], []
        for kind, first, second in parts:
            if kind == "analytic":
                d, W = first.to(dtype), second
                tiny = math.sqrt(torch.finfo(d.real.dtype).tiny)
                zero = d.detach().abs() <= tiny
                safe = torch.where(zero, torch.ones_like(d), d)
                s = d.detach().abs().sqrt()
                corner_values.append(torch.where(zero, -torch.ones_like(d), -(s * s) / safe))
                column_values += [torch.where(zero[j], torch.zeros_like(W[:, j], dtype=dtype), s[j] * W[:, j].to(dtype))
                                  for j in range(d.shape[0])]
            else:
                column_values += list(first.to(dtype).T)
                corner_values.append(second.to(dtype))
        column = torch.cat(column_values)
        corner = torch.cat(corner_values)
        return SparseMatrix(torch.cat([values, column, column, corner]), self._rows_b, self._cols_b, self.shape)

    def rhs(self, k0, excitations) -> torch.Tensor:
        r"""The right-hand side of incident modal amplitudes at some of the ports.

        Parameters
        ----------
        k0 : float or torch.Tensor
            As in :meth:`MultiModeWavePort.gamma`.
        excitations : Mapping
            From ports (or their indices in :attr:`ports`) to amplitudes
            ``[K_p]`` or ``[K_p, M]`` (as :meth:`MultiModeWavePort.source`);
            ports left out are not driven. With ``[K_p, M]`` every entry has
            the same ``M``.

        Returns
        -------
        torch.Tensor
            ``[N + K']`` or ``[N + K', M]`` complex on the system's device: the
            sources of the ports on the first ``N`` rows, zero on the extra
            unknowns.

        Raises
        ------
        TypeError
            For ``excitations`` that is not a mapping, or a key that is not a
            port of the system or its index; as the sources.
        ValueError
            For amplitudes of different column counts; as the sources.
        """
        if not isinstance(excitations, Mapping):
            raise TypeError(f"excitations must map ports (or their indices) to amplitudes, got "
                            f"{type(excitations).__name__}")
        sources = []
        for key, amplitudes in excitations.items():
            port = self._port(key)
            sources.append(port.source(k0, amplitudes).to(self._rows.device))
        if not sources:
            raise ValueError("excitations must drive at least one port")
        shapes = {tuple(b.shape[1:]) for b in sources}
        if len(shapes) != 1:
            raise ValueError(f"the excitations must all be [K] or all [K, M] with one M, got the column shapes "
                             f"{sorted(shapes)}")
        dtype = sources[0].dtype
        for b in sources[1:]:
            dtype = torch.promote_types(dtype, b.dtype)
        total = sum(b.to(dtype) for b in sources)
        tail = torch.zeros((len(self._border),) + tuple(total.shape[1:]), dtype=dtype, device=total.device)
        return torch.cat([total, tail])

    def _port(self, key) -> MultiModeWavePort:
        if isinstance(key, MultiModeWavePort):
            for port in self._ports:
                if port is key:
                    return port
            raise TypeError("an excitation names a port that is not in the system")
        if isinstance(key, numbers.Integral) and not isinstance(key, bool):
            if not 0 <= int(key) < len(self._ports):
                raise TypeError(f"an excitation names the port index {key}, the system has {len(self._ports)} ports")
            return self._ports[int(key)]
        raise TypeError(f"excitations are keyed by the system's ports or their indices, got {type(key).__name__}")

    def mask(self, dirichlet_mask: torch.Tensor) -> torch.Tensor:
        r"""``[N + K']`` bool: ``dirichlet_mask`` ``[N]`` with the extra unknowns appended, never constrained.

        On the device of ``dirichlet_mask``, for the ``Condenser`` of the
        bordered matrix.

        Raises
        ------
        TypeError
            For a mask that is not a boolean tensor.
        ValueError
            For a mask of another shape than ``[N]``.
        """
        if not isinstance(dirichlet_mask, torch.Tensor) or dirichlet_mask.dtype != torch.bool:
            raise TypeError("the Dirichlet mask must be a boolean tensor [N]")
        if tuple(dirichlet_mask.shape) != (self._n,):
            raise ValueError(f"the Dirichlet mask must have the shape [N] = [{self._n}], got "
                             f"{list(dirichlet_mask.shape)}")
        tail = torch.zeros(len(self._border), dtype=torch.bool, device=dirichlet_mask.device)
        return torch.cat([dirichlet_mask, tail])

    def split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""``x`` ``[N + K', ...]`` → the field ``E`` ``[N, ...]`` and the extra unknowns ``λ`` ``[K', ...]`` (views)."""
        if not isinstance(x, torch.Tensor) or x.dim() == 0 or x.shape[0] != self._n + len(self._border):
            got = list(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__
            raise ValueError(f"split takes a tensor [N + K', ...] = [{self._n + len(self._border)}, ...], got {got}")
        return x[:self._n], x[self._n:]

    def propagating(self, k0) -> torch.Tensor:
        r"""``[K_all]`` bool: the propagating modes of all ports, in the order of :meth:`sparameters`."""
        return torch.cat([port.propagating(k0).to(self._rows.device) for port in self._ports])

    # ------------------------------------------------------------------ #
    # S-parameters
    # ------------------------------------------------------------------ #
    def sparameters(self, A_vol, k0, solve: Callable) -> torch.Tensor:
        r"""The S-parameters of all modes of all ports, with one solve of a matrix right-hand side.

        Builds ``A = matrix(A_vol, k0)``, drives every mode of every port with
        unit amplitude in one call ``solve(A, B)`` (``B`` ``[N + K', K_all]``,
        one factorisation for all excitations) and reads all ports:
        ``S_(q,l),(p,k) = (t_(q,l) − δ) sqrt(γ_(q,l)) / sqrt(γ_(p,k))``, principal
        square roots of each ``γ + 0j`` (so that a ``−0`` imaginary part does not
        flip the branch), with the norms ``N_k = x_kᵀ r_k`` in place of ``γ``
        for a port on ``PortModes``. For lossless propagating modes this is the
        power-normalised S-parameter; for reciprocal structures the matrix is
        symmetric for every pair of modes, propagating or evanescent (the
        evanescent entries are generalised modal scattering parameters, see
        :meth:`propagating`). With a zero or real remainder the propagating
        block is unitary for lossless structures, to round-off.

        Parameters
        ----------
        A_vol : SparseMatrix
            As in :meth:`matrix`.
        k0 : float or torch.Tensor
            As in :meth:`MultiModeWavePort.gamma`.
        solve : Callable
            ``solve(A, B) -> X`` ``[N + K', K_all]``: the caller's linear
            solve, e.g. condensation of the Dirichlet DOFs with zero values
            (``Condenser(system.mask(...))``), ``A_.solve(B_)`` and recovery.

        Returns
        -------
        torch.Tensor
            ``[K_all, K_all]`` complex, receiver × driver, the rows and columns
            ordered by :attr:`mode_slices` (ports in order, then their modes),
            on the system's device; differentiable through ``solve`` when it
            is.

        Raises
        ------
        ValueError
            When a ``TE`` mode is at its cut-off (``γ = 0``: no normalisation)
            or ``solve`` returns another shape; as :meth:`matrix`.
        """
        device = self._rows.device
        gammas = []                                  # the norms of the S-parameters: gamma, or N of numerical modes
        for p, port in enumerate(self._ports):
            if port._numerical is not None:          # N_k != 0 and beta_k != 0: checked by port_modes
                gammas.append(port._sparameter_norms(k0).to(device))
                continue
            gamma, beta, k = port._admittances(k0)
            k_value = float(k.detach())
            size = beta.detach().abs().tolist()
            at_cutoff = [i for i, mode in enumerate(port.modes) if size[i] <= CUTOFF_RTOL * max(k_value, mode.kc)]
            if at_cutoff:
                raise ValueError(f"port {p}: {port._mode_names(at_cutoff)} is at its cut-off at k0 = {k_value!r} "
                                 f"(gamma = 0): its S-parameters are not defined there")
            gammas.append(gamma.to(device))
        A = self.matrix(A_vol, k0)
        K_all = sum(port.n_modes for port in self._ports)
        columns = []
        for p, port in enumerate(self._ports):
            eye = torch.eye(port.n_modes, dtype=gammas[p].dtype, device=port.device)
            columns.append(port.source(k0, eye).to(device))
        dtype = A.values.dtype
        for c in columns:
            dtype = torch.promote_types(dtype, c.dtype)
        B = torch.cat([torch.cat([c.to(dtype) for c in columns], 1),
                       torch.zeros((len(self._border), K_all), dtype=dtype, device=device)])
        X = solve(A, B)
        if not isinstance(X, torch.Tensor) or tuple(X.shape) != (self._n + len(self._border), K_all):
            got = list(X.shape) if isinstance(X, torch.Tensor) else type(X).__name__
            raise ValueError(f"solve(A, B) must return [N + K', K_all] = [{self._n + len(self._border)}, {K_all}], "
                             f"got {got}")
        E = X[:self._n].T                                                         # [K_all (driver), N]
        t = torch.cat([port.amplitudes(E).to(device) for port in self._ports], 1).T   # receiver x driver
        root = torch.sqrt(torch.cat(gammas) + 0j)
        dtype = torch.promote_types(t.dtype, root.dtype)
        identity = torch.eye(K_all, dtype=dtype, device=device)
        return (t.to(dtype) - identity) * root.to(dtype)[:, None] / root.to(dtype)[None, :]

    def __repr__(self) -> str:
        return (f"PortSystem(n_dofs={self._n}, ports={len(self._ports)}, modes={[p.n_modes for p in self._ports]}, "
                f"n_border={len(self._border)}, device={self._rows.device})")
