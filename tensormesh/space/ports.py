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

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
import inspect
import math
import numbers
from collections.abc import Sequence
from typing import Callable, Optional, Tuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch

from ..sparse import SparseMatrix
from .assembler import SpaceAssembler, SpaceField, _complex_of, _python_number
from .facet_assembler import SpaceFacetAssembler
from .forms import tangential
from .tables import embed, geometry_tables, jacobian

__all__ = ["WavePort", "rectangular_te"]

#: bases of the names the private forms of a port use; extended with ``_`` while they collide
_TEST_NAME, _PROFILE_NAME = "_port_test", "_port_profile"

#: relative tolerance of the orthogonality of the edge vectors in :func:`rectangular_te`
ORTHOGONALITY_RTOL = 1e-6

#: after equilibration, a pivot or eigenvalue of the face matrix counts as zero below ``eps^PIVOT_RTOL_POWER``,
#: ``eps`` of the precision the matrix was computed in: 3.7e-11 for the float64 face matrix of every port
PIVOT_RTOL_POWER = 2.0 / 3.0

#: seed of the start vector of the inverse iteration that checks the face factorisation for a null vector
INVERSE_ITERATION_SEED = 20261202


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
    ``__signature__``. Every integrand made here shares one code object,
    which keys the verdict of the bilinearity probe; they differ only in the
    names, so the verdict holds for all of them.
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
            raise RuntimeError("the norm of a WavePort is differentiable once: a backward with create_graph=True "
                               "through it (a second derivative) is not supported")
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


# ---------------------------------------------------------------------------
# the port
# ---------------------------------------------------------------------------
class WavePort:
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
    mode : callable or torch.Tensor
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
    dirichlet : None, False, str, sequence of str or torch.Tensor, optional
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
        an invalid ``quadrature_order``).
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
    call :meth:`update_points`. The port itself is a plain object, not a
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
        if not isinstance(asm, (SpaceAssembler, SpaceFacetAssembler)):
            raise TypeError(f"WavePort needs a SpaceAssembler or a SpaceFacetAssembler, got {type(asm).__name__}")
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
        forms = type("WavePortForms", (SpaceFacetAssembler,), {"fields": fields, "__module__": __name__})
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
        if callable(mode):
            self._mode_fn, self._mode_tensor = mode, None
        else:
            self._mode_fn, self._mode_tensor = None, self._check_profile(mode, "mode")
        self._vector: Optional[torch.Tensor] = None
        self._norm: Optional[torch.Tensor] = None
        self._profile_norm: Optional[torch.Tensor] = None
        self._readout: Optional[torch.Tensor] = None
        # 7.2.4: the profile, then the dirichlet argument, then the rim, then the face solve
        stage = self._profile_stage()
        given = self._dirichlet_argument(dirichlet)
        rim = self._infer_dirichlet(stage) if given is None else given
        self._index_face(rim)
        self._finish(stage)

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
            x, t, w = self._rim_geometry(rim)
            raw = self._check_profile(self._mode_fn(x), "the profile returned by mode at the rim edges",
                                      shape=tuple(x.shape))
            eps = max(torch.finfo(self.dtype).eps, eps_profile, torch.finfo(raw.dtype).eps)
            e = raw.to(device=x.device, dtype=torch.float64)
            t = t.to(torch.float64)
            tq = tangent_q.detach().to(torch.float64)
            top = tq.abs().max() if tq.dim() == 2 else torch.linalg.vector_norm(tq, dim=-1).max()
            along = (e * t).sum(-1)                                       # e · ∂x/∂r
            speed = torch.linalg.vector_norm(t, dim=-1)                   # |∂x/∂r|
            square = (w * along * along / speed).sum(-1)                  # ‖e · t‖² on each edge
            length = (w * speed).sum(-1)
            vanish = (square <= eps * top * top * length).cpu().numpy()
        dofs = self._space.entity_dofs(1).numpy()[rim[vanish]].reshape(-1)
        mask[self._offset + dofs] = True
        return mask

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
            raise RuntimeError("WavePort: a DOF on the closure of a facet is not a DOF of the cell behind it "
                               "exactly once (inconsistent numbering)")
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
    # the vector, the face solve and the norms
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
        table = twin._evaluators[self._slot].basis("minus", derivative=False)["value"]   # [F, Qf, nb, D]
        n_facet, n_q, _, dim = table.shape
        position = self._trace_position
        n_t = position.shape[1]
        phi = torch.gather(table, 2, position[:, None, :, None].expand(n_facet, n_q, n_t, dim))
        trace = tangential(normal[:, :, None, :].expand(n_facet, n_q, n_t, dim), phi)    # [F, Qf, n_t(, 3)]
        mode = tangential(normal, profile)                                                # [F, Qf(, 3)]
        if dim == 2:
            local = torch.bmm((trace * weights[:, :, None]).transpose(1, 2), trace)
            c_local = torch.einsum("fq,fqt,fq->ft", weights, trace, mode)
        else:
            weighted = (trace * weights[:, :, None, None]).permute(0, 2, 1, 3).reshape(n_facet, n_t, n_q * dim)
            plain = trace.permute(0, 2, 1, 3).reshape(n_facet, n_t, n_q * dim)
            local = torch.bmm(weighted, plain.transpose(1, 2))                         # [F, n_t, n_t]
            c_local = torch.einsum("fq,fqtd,fqd->ft", weights, trace, mode)
        values = local.reshape(-1).index_select(0, self._entries)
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
            k = self._space.degree
            raise ValueError(f"the face matrix of the port, ∮ (n × E) · (n × F) on its {int(self._free_ids.shape[0])} "
                             f"free DOFs, is not positive definite ({error}). There are two possible causes: its "
                             f"facet rule (quadrature_order = {self.quadrature_order}) is of too low an order to "
                             f"integrate the products of the degree-{k} traces exactly, which makes it singular "
                             f"(pass quadrature_order >= {2 * k}; the default is 2 * the largest degree), or the face "
                             f"matrix is singular to double precision even with an exact rule, as for extremely "
                             f"stretched facets (aspect ratios of about 1e5 and more)") from None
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

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def vector(self) -> torch.Tensor:
        """``[N]``: ``c = ∮ (n × e) · (n × F)``, real, in the port's precision and on its device (the source)."""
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
        return self._norm

    @property
    def profile_norm(self) -> torch.Tensor:
        """0-d: ``m = ∮ |n × e|² > 0``, the norm of the profile itself (``>= norm``), real, in the port's precision."""
        return self._profile_norm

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
        """The port's precision: the real dtype of its points."""
        return self._asm.dtype

    @property
    def device(self) -> torch.device:
        """The device of the port's points, vector and norms."""
        return self._asm.device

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

    def matrix(self, gamma, like: Optional[SparseMatrix] = None) -> SparseMatrix:
        r"""``gamma * port.operator(like=like)``, the port's term of the system matrix.

        Parameters
        ----------
        gamma : number or torch.Tensor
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
        gamma : number or torch.Tensor
            The coefficient of the mode, as in :meth:`matrix`.
        amplitude : number or torch.Tensor, optional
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
        c, m = self._readout, self._norm
        dtype = torch.promote_types(E.dtype, c.dtype)
        E = E.to(device=c.device, dtype=dtype)
        return (E @ c.to(dtype)) / m.to(dtype)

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
        ``γ = i sqrt(k0² εr μr - kc²) / μr``.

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
    No ``TM`` and no 2-D helper is provided: the ``TEM`` profile of a
    parallel-plate guide is the constant unit vector normal to the plates,
    passed as ``lambda x: e0.to(x).expand_as(x)``.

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
    mode = _RectangularTE(m, n, corner, u / a, v / b, a, b)
    return mode, mode.kc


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
