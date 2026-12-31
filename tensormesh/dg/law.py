r"""Discontinuous Galerkin residuals of systems of conservation laws (experimental).

:class:`ConservationLaw` turns a system ``∂_t u + ∇·F(u) = ∇·G(u, ∇u) + S(u)``,
written as plain batched tensor functions, into its DG spatial residual on a
``"DG"`` :class:`~tensormesh.space.FunctionSpace` over triangles or
tetrahedra, straight or curved:

.. math::

    R_{ic} = \sum_K \int_K \big(F_c(u_h)\cdot\nabla\varphi_i + S_c(u_h)\,\varphi_i\big)
    - \sum_{f\ \mathrm{interior}} \int_f \hat F_c(u^-, u^+, n)\,(\varphi_i^- - \varphi_i^+)
    - \sum_{f\ \mathrm{boundary}} \int_f B_c(u^-, n)\,\varphi_i^- + R^v_{ic},

with ``n`` the unit normal from the minus to the plus cell of an interior
facet (outward on the boundary), ``F̂`` the numerical flux and ``B`` the
boundary flux. The viscous part ``R^v`` (present when the law has a viscous
flux ``G``) is the second scheme of Bassi and Rebay (BR2):

.. math::

    R^v_{ic} = - \sum_K \int_K G_c(u_h, \nabla_h u_h + L)\cdot\nabla\varphi_i
    + \sum_{f\ \mathrm{interior}} \int_f \hat G_c\,(\varphi_i^- - \varphi_i^+)
    + \sum_{f\ \mathrm{boundary}} \int_f B^v_c\,\varphi_i^-,

``L = Σ_f r_f`` the global lifting of the jumps, ``Ĝ = ½ [G(u⁻, ∇u⁻ + η r_f⁻)
+ G(u⁺, ∇u⁺ + η r_f⁺)] · n`` with the local liftings ``r_f`` and the penalty
``η``, and ``B^v`` the boundary viscous flux (see
:class:`ConservationLaw`). Shock capturing
(:class:`~tensormesh.dg.ArtificialViscosity`) adds a cell-wise artificial
viscosity ``ε_K ∇u`` to ``G``, discretised the same way but with the
interior facets only (no boundary lifting, no boundary flux). The
semi-discrete problem is ``M ∂_t u = R(u, t)``; :meth:`ConservationLaw.rhs`
is ``M⁻¹ R``. Everything is batched over leading dimensions of the state and
differentiable in the state, in the parameters of the fluxes and in the mesh
points; no matrix is assembled.

**Experimental:** the interface may still change.
"""
import contextlib
import contextvars
import hashlib
import json
import math
import numbers
import os
import sys
import warnings
import weakref
from collections.abc import Mapping
from types import MappingProxyType
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..space.evaluate import SpaceEvaluator, _version_counter
from ..space.facet_assembler import _select_facets
from ..space.space import FunctionSpace
from ..space.tables import adjugate as _adjugate
from ..space.tables import geometry_tables as _geometry_tables
from ..space.tables import jacobian as _jacobian
from ..space.tables import positive_order as _positive_order
from .admissibility import AdmissibilityReport, InadmissibleStateError, _is_functorch, _location, _minimum
from .shock import ArtificialViscosity, modal_sensor, modal_table

__all__ = ["ConservationLaw"]

#: the viscous calls in progress, per thread and :mod:`contextvars` context: ``{id(law): _Call}`` (see
#: ``ConservationLaw._viscous_scope``); never stored on a law, so laws stay picklable and thread-safe
_VISCOUS_CALLS = contextvars.ContextVar("tensormesh_dg_viscous_calls", default=MappingProxyType({}))
_PENDING = object()                                      # the context of a call that has not been computed yet


def _autograd_mode() -> Tuple[bool, bool]:
    """``(grad mode, inference mode)`` now: an entry of a viscous call is joined, and its cell values reused, only in
    the mode it was made in."""
    return torch.is_grad_enabled(), torch.is_inference_mode_enabled()


class _Call:
    """A viscous call in progress: its law, state and time, autograd mode, context, memo and cells.

    ``memo`` holds the inverse mass factors (keyed by mode, shared with the
    entries of other states and modes); ``cells`` is the state at the cell
    quadrature points of a law with shock capturing (``None`` until
    evaluated), kept per entry like the context. ``mode`` is
    :func:`_autograd_mode` when the entry was made: a call in another grad or
    inference mode (``time_step`` under :func:`torch.no_grad`, a context that
    computes under :func:`torch.inference_mode`) neither joins the entry nor
    fills or reads its context and cells, so no detached or inference values
    reach the terms of a grad-enabled call. Closed, every field released,
    when the method that made it returns: a context copied during the call
    (``contextvars.copy_context``, ``asyncio.create_task``) then holds a dead
    entry, which no law matches.
    """
    __slots__ = ("law", "u", "t", "mode", "context", "memo", "cells")

    def __init__(self, law, u, t, memo: dict, cells=None, mode=None):
        self.law, self.u, self.t, self.memo, self.cells = law, u, t, memo, cells
        self.mode = _autograd_mode() if mode is None else mode
        self.context = _PENDING

    def close(self) -> None:
        self.law = self.u = self.t = self.mode = self.context = self.memo = self.cells = None


# ---------------------------------------------------------------------------
# quadrature orders
# ---------------------------------------------------------------------------
def _check_order(order, name: str) -> int:
    if isinstance(order, bool) or not isinstance(order, numbers.Integral) or order < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {order!r}")
    return int(order)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _default(method):
    """Mark a method of :class:`ConservationLaw` whose override a law is checked for (on the class)."""
    method._dg_default = True
    return method


def _own_loaded_points(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                       error_msgs):
    # Without assign=True a load copies into the points buffer in place, which may be mesh.points or a
    # tensor given to update_points: the copy lands in a tensor of the law's own instead. A load that swaps
    # tensors (torch.__future__.set_swap_module_params_on_conversion) writes into that buffer with
    # assign=True too, and torch.utils.swap_tensors refuses a tensor with weak references (the memos of
    # the mass factors and h, of the limiters): such a load swaps a fresh tensor of the law's own.
    if (not local_metadata.get("assign_to_params_buffers", False)
            or torch.__future__.get_swap_module_params_on_conversion()):
        module._own_points()


def _share_loaded_points(module, incompatible_keys):
    # one points tensor for every evaluator again, whether copied in place or assigned
    module._share_points()


# ---------------------------------------------------------------------------
# the boundary groups in the state_dict
# ---------------------------------------------------------------------------
#: the format and version of the description of the boundary groups that a law saves as its extra state
_GROUPS_FORMAT = "tensormesh.dg.boundary_groups"
_GROUPS_VERSION = 1
#: the key of the description in the state_dict, relative to the law (PyTorch's key of the extra state)
_EXTRA_STATE = "_extra_state"
#: the submodules of a law whose state belongs to no boundary group (every evaluator holds the law's one points
#: tensor, the boundary traces included)
_GLOBAL_MODULES = ("evaluator", "interior", "_boundary_traces", "shock_capturing")


def _facet_fingerprint(mesh, ids: torch.Tensor) -> Tuple[int, str]:
    r"""``(count, digest)`` of a set of facets of ``mesh``, whatever the order of ``ids``.

    ``digest`` is the SHA-256 (hex) of the corner point ids of the facets
    (``mesh.entities.facets``: on a periodic mesh, the representatives) as
    little-endian int64, ascending within a facet and the facets in
    lexicographic order: it identifies the facets by the mesh points they
    join, not by the numbering of the facets.
    """
    ids = ids.detach().to(device="cpu", dtype=torch.long)
    with torch.inference_mode(False):
        rows = mesh.entities.facets.detach().cpu()[ids].sort(dim=-1).values     # [F, D] corner point ids
        for d in reversed(range(rows.shape[-1])):        # lexicographic: stable sorts, the last column first
            rows = rows[rows[:, d].argsort(stable=True)]
        data = rows.numpy().astype("<i8").tobytes()
    return int(ids.numel()), hashlib.sha256(data).hexdigest()


def _encode_groups(description: dict) -> torch.Tensor:
    """The description as a ``uint8`` tensor of its UTF-8 JSON, so that the ``state_dict`` holds tensors only."""
    data = json.dumps(description, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with torch.inference_mode(False):
        return torch.tensor(list(data), dtype=torch.uint8)


def _decode_groups(value) -> dict:
    """The description of the boundary groups encoded by :func:`_encode_groups`; ``ValueError`` if it is not one.

    The tensor may have been cast to any real dtype or moved (a cast or a move
    of the whole ``state_dict``).
    """
    if not isinstance(value, torch.Tensor) or value.dim() != 1 or value.dtype == torch.bool or value.is_complex():
        got = f"a tensor of shape {list(value.shape)} and dtype {value.dtype}" if isinstance(value, torch.Tensor) \
            else type(value).__name__
        raise ValueError(f"expected a 1-D tensor of bytes, got {got}")
    codes = value.detach().to(device="cpu", dtype=torch.float64)
    if not bool(((codes >= 0) & (codes <= 255) & (codes == codes.round())).all()):
        raise ValueError("expected a 1-D tensor of bytes, got values outside 0 ... 255")
    try:
        description = json.loads(bytes(codes.to(torch.uint8).tolist()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"the bytes are not a description of boundary groups: {error}") from None
    if not isinstance(description, dict) or description.get("format") != _GROUPS_FORMAT:
        raise ValueError("the bytes are not a description of boundary groups")
    version = description.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"the description has no valid version: {version!r}")
    if version > _GROUPS_VERSION:
        raise ValueError(f"the description has version {version}, newer than the version {_GROUPS_VERSION} that "
                         f"this version of TensorMesh reads")
    groups = description.get("groups")
    if not isinstance(groups, list) or not all(
            isinstance(g, dict) and isinstance(g.get("name"), str)
            and (g.get("kind") is None or isinstance(g.get("kind"), str))
            and isinstance(g.get("facets"), int) and isinstance(g.get("sha256"), str)
            and isinstance(g.get("state"), dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in g["state"].items()) for g in groups):
        raise ValueError("the description of the groups is malformed")
    names = [g["name"] for g in groups]
    if len(set(names)) != len(names):
        raise ValueError(f"the description repeats a group name: {names}")
    return description


def _reject_bool(name: str, value) -> None:
    """``TypeError`` for a boolean constant (a bool, a boolean tensor, array or sequence)."""
    if value is None or (callable(value) and not isinstance(value, torch.Tensor)):
        return
    if isinstance(value, torch.Tensor):
        is_bool = value.dtype == torch.bool
    elif isinstance(value, bool):
        is_bool = True
    else:
        try:
            is_bool = torch.as_tensor(value).dtype == torch.bool
        except (TypeError, ValueError, RuntimeError):
            return                                       # not convertible: the later checks raise
    if is_bool:
        raise TypeError(f"{name} must be numeric, got a boolean value {value!r}")


def _reject_complex(name: str, value) -> None:
    """``TypeError`` for a complex constant (a complex number, array, sequence, tensor or parameter).

    ``torch.as_tensor(value, dtype=torch.float64)`` would drop the imaginary
    part of NumPy complex values with a warning only.
    """
    if value is None or (callable(value) and not isinstance(value, torch.Tensor)):
        return
    if isinstance(value, torch.Tensor):
        is_complex = value.is_complex()
    elif isinstance(value, complex):
        is_complex = True
    else:
        try:
            is_complex = torch.as_tensor(value).is_complex()
        except (TypeError, ValueError, RuntimeError):
            return                                       # not convertible: the later checks raise
    if is_complex:
        raise TypeError(f"{name} must be real, got a complex value {value!r}")


def _check_penalty(value) -> float:
    r"""The BR2 penalty ``η`` as a ``float``: a finite positive real number.

    Raises
    ------
    TypeError
        For a ``bool`` and anything that is not a real number (tensors
        included).
    ValueError
        For ``η <= 0``, NaN or infinity.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"viscous_penalty must be a finite positive real number, got {type(value).__name__}")
    penalty = float(value)
    if not (math.isfinite(penalty) and penalty > 0):
        raise ValueError(f"viscous_penalty must be a finite positive real number, got {value!r}")
    return penalty


#: the directory of the package, with a trailing separator (frames inside it are not the user's)
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _outside_stacklevel() -> int:
    """The ``stacklevel`` of ``warnings.warn``, called by the caller of this function, that names the first frame
    outside ``tensormesh``: the line of the user that built the law or changed it."""
    frame, level = sys._getframe(1), 1                    # level 1: the frame that calls warnings.warn
    while frame.f_back is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    return level


def _scalar_constant(name: str, value, minimum: float, strict: bool = True):
    r"""Validate a scalar constant of a ready-made law (a viscosity, a ratio, a temperature).

    A number (or a 0-d array) must be finite and ``> minimum`` (``>=`` when
    not ``strict``); a tensor or :class:`~torch.nn.Parameter` must be 0-d
    and its value is not checked; callables are rejected. Returns ``value``
    unchanged (the parameter rule stores it).

    Raises
    ------
    TypeError
        For a callable, a boolean or a complex value (number, array or
        tensor).
    ValueError
        For a non-scalar, a value out of range, NaN or infinity, and
        anything that does not convert to a number.
    """
    if callable(value) and not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a number or a 0-d tensor, not a callable")
    _reject_bool(name, value)
    _reject_complex(name, value)
    if isinstance(value, torch.Tensor):                  # a tensor or a parameter: 0-d, the value unchecked
        if value.dim() != 0:
            raise ValueError(f"a tensor {name} must be 0-d, got the shape {list(value.shape)}")
        return value
    try:
        number = torch.as_tensor(value, dtype=torch.float64)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"{name} must be a number or a 0-d tensor, got {value!r}") from None
    if number.dim() != 0:
        raise ValueError(f"{name} must be a scalar, got the shape {list(number.shape)}")
    x = float(number)
    if not (math.isfinite(x) and (x > minimum if strict else x >= minimum)):
        raise ValueError(f"{name} must be finite and {'>' if strict else '>='} {minimum:g}, got {value!r}")
    return value


def _dot_normal(flux: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """``flux · n``: ``[..., C, D]`` with normals ``[..., D]`` (broadcast from the right) → ``[..., C]``.

    Summed over the ``D`` directions one at a time: no temporary of the size of ``flux``.
    """
    out = flux[..., 0] * n[..., None, 0]
    for d in range(1, flux.shape[-1]):
        out = out + flux[..., d] * n[..., None, d]
    return out


def _left_multiply(matrix: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """``matrix @ data`` for one matrix ``[K', K]`` and ``data [..., K, X]``: ``[..., K', X]``.

    Computed as a single matrix product over all the leading axes, ``(data^T
    matrix^T)^T``, instead of a batched product of small matrices (which
    ``torch.matmul`` would form for a matrix on the left).
    """
    K, X = data.shape[-2], data.shape[-1]
    out = data.transpose(-1, -2).reshape(-1, K) @ matrix.transpose(-1, -2)            # [N X, K']
    return out.reshape(tuple(data.shape[:-2]) + (X, matrix.shape[-2])).transpose(-1, -2)


def _checked_cfl(cfl):
    """``cfl`` of :meth:`ConservationLaw.time_step` checked: a positive real number (a 0-d real tensor as a float)."""
    if isinstance(cfl, torch.Tensor):
        if cfl.is_complex() or cfl.dtype == torch.bool:
            raise TypeError(f"cfl must be a positive real number, got a {cfl.dtype} tensor")
        if cfl.dim() != 0:
            raise ValueError(f"cfl must be a positive real number, got a tensor of shape {list(cfl.shape)}")
        cfl = float(cfl)
    elif isinstance(cfl, bool) or not isinstance(cfl, numbers.Real):
        raise TypeError(f"cfl must be a positive real number, got {type(cfl).__name__}")
    if not cfl > 0:
        raise ValueError(f"cfl must be positive, got {cfl}")
    return cfl


def _neighbour_max(values: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``[..., E]``: the largest of ``values [..., E]`` over the rows of the neighbour table ``[E, D + 1]``.

    A gather (``index_select``) and ``amax``: deterministic, twice differentiable, no ``scatter_reduce``.
    """
    gathered = values.index_select(-1, table.reshape(-1))
    return gathered.reshape(tuple(values.shape[:-1]) + tuple(table.shape)).amax(-1)


def _lattice(dim: int, degree: int) -> torch.Tensor:
    """``[P, D]`` float64: the equispaced lattice of ``degree`` on the reference simplex, vertices included."""
    k = max(1, int(degree))
    if dim == 2:
        pts = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
    else:
        pts = [(i / k, j / k, l / k) for i in range(k + 1) for j in range(k + 1 - i) for l in range(k + 1 - i - j)]
    return torch.tensor(pts, dtype=torch.float64)


def _pick(states, where: str, side: Optional[str] = None, group: Optional[str] = None):
    """The states of one point set in the list of ``ConservationLaw._point_states`` (``None`` if absent)."""
    for entry in states:
        if entry[0] == where and entry[1] == side and entry[2] == group:
            return entry[3]
    return None


class ConservationLaw(nn.Module):
    r"""The DG spatial residual of a system of conservation laws (experimental).

    Subclass, write the flux and the other functions of the system as
    methods, and build with :meth:`from_space`. The state is ``u [...,
    n_dofs, C]``: component last (also for ``C = 1``), any leading batch
    dimensions, a real floating tensor on the law's device in its precision
    (``ValueError`` otherwise, in every method that takes a state). The DOFs
    of cell ``e`` are ``space.cell_dofs[e]``.

    The user functions are **batched**: they receive states ``[*batch,
    *points, C]`` with ``points = [E, Q]`` on cells and ``[F, Qf]`` on facets,
    points ``x`` and unit normals ``n`` ``[*points, D]`` (no batch
    dimensions; they broadcast from the right) and the time ``t``, a 0-d
    tensor in the law's precision on its device. They are not wrapped in
    ``vmap`` (``torch.where`` on values is fine) and must not modify their
    arguments in place.

    ========================================  ===============================  ===============================
    method                                    result                           default
    ========================================  ===============================  ===============================
    ``flux(u, x, t)``                         ``[*batch, *points, C, D]``      required
    ``max_speed(u, n, x, t)``                 ``[*batch, *points]``, ``>= 0``  required by the default
                                                                               ``numerical_flux`` and by
                                                                               :meth:`time_step`
    ``numerical_flux(um, up, n, x, t)``       ``[*batch, *points, C]``         Rusanov
    ``source(u, x, t)``                       ``[*batch, *points, C]``         ``None`` (no source)
    ``boundary_state(name, u, n, x, t)``      ``[*batch, *points, C]``         required by the default
                                                                               ``boundary_flux``
    ``boundary_flux(name, u, n, x, t)``       ``[*batch, *points, C]``         ``numerical_flux(u, ub, n, x,
                                                                               t)``, ``ub`` the boundary
                                                                               state
    ``cell_speed(u, x, t)``                   ``[*batch, *points]``            ``sqrt(D) max_d max_speed(u,
                                                                               e_d, x, t)``
    ========================================  ===============================  ===============================

    ``flux`` and ``numerical_flux`` return the full shape; the results of
    the others may have any shape that broadcasts to the target from the
    right (a 0-d tensor, ``[C]``, the shape without the batch, …), and the
    exterior state is broadcast to the shape of ``u`` before
    ``numerical_flux`` is called, so ``um`` and ``up`` always have equal
    shapes. A result that does not fit raises :class:`ValueError` naming
    the method; results are used in the law's precision.

    *Viscous terms* ``∇·G(u, ∇u)`` (second order) come from four more
    functions, with gradients ``grad_u [*batch, *points, C, D]`` (the
    derivative axis last):

    =======================================================  ============================  ============================
    method                                                   result                        default
    =======================================================  ============================  ============================
    ``viscous_flux(u, grad_u, x, t)``                        ``[*batch, *points, C, D]``,  not overridden: no viscous
                                                             ``G``                         terms
    ``viscous_boundary_state(name, u, n, x, t)``             ``[*batch, *points, C]``,     ``boundary_state(name, u,
                                                             the state ``u_b`` the         n, x, t)``
                                                             viscous terms see on the
                                                             boundary
    ``boundary_viscous_flux(name, u, ub, grad_u, n, x, t)``  ``[*batch, *points, C]``,     ``viscous_flux(ub, grad_u,
                                                             the viscous flux ``G · n``    x, t) · n``
                                                             into the boundary facet
    ``diffusivity(u, x, t)``                                 ``[*batch, *points]``,        required by
                                                             ``>= 0``                      :meth:`time_step` of a
                                                                                           viscous law
    =======================================================  ============================  ============================

    ``viscous_flux`` returns the full shape; the other three may return
    anything that broadcasts to their target from the right. The viscous
    boundary state is broadcast to the shape of ``u`` before it enters the
    jump ``u − u_b`` of the liftings and ``boundary_viscous_flux``, which
    receives the interior state ``u``, ``ub`` and the lifted interior
    gradient ``grad_u = ∇u⁻ + η r_f``. A Dirichlet condition is a viscous
    boundary state; a Neumann or Robin condition returns ``u`` itself from
    ``viscous_boundary_state`` (no jump, no boundary lifting) and the
    prescribed flux from ``boundary_viscous_flux``:

    .. code-block:: python

        def viscous_boundary_state(self, name, u, n, x, t):
            if name == "insulated":
                return u                                  # Neumann: no jump, no boundary lifting
            return torch.zeros_like(u)                    # Dirichlet: u = 0

        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            if name == "insulated":
                return torch.zeros_like(u)                # the prescribed flux, here ν ∂_n u = 0
            return (self.viscous_flux(ub, grad_u, x, t) * n[..., None, :]).sum(-1)

    ``diffusivity`` bounds the spectral radius of the diffusion matrix of
    ``G`` (the largest ``ν`` with which ``G`` acts like ``ν ∇u`` on some
    component). Whether a law has viscous terms is :attr:`has_viscous`
    (overridable): by default, whether the class overrides
    ``viscous_flux`` (the physical viscous terms) or the law has shock
    capturing. A law with a physical viscous flux needs ``p >= 1``
    (:class:`NotImplementedError` at construction otherwise: BR2 on
    piecewise constants is not a consistent diffusion scheme) and may have
    no inviscid terms at all (pure diffusion: none of ``flux``,
    ``numerical_flux``, ``max_speed`` and ``cell_speed`` overridden; the
    inviscid terms are then skipped and not required).

    *Shock capturing* (``shock_capturing``, an
    :class:`~tensormesh.dg.ArtificialViscosity`) adds the artificial
    viscous flux ``G_av = ε_K ∇u`` on every component, with ``ε_K`` constant
    per cell, switched on by a smoothness sensor and scaled with the wave
    speed and ``h / p`` (see :class:`~tensormesh.dg.ArtificialViscosity`).
    It is discretised by BR2 with the interior facets only: in the volume
    ``ε_K (∇_h u + L_int)``, on interior facets ``½ (ε⁻ (∇u⁻ + η r_f⁻) + ε⁺
    (∇u⁺ + η r_f⁺)) · n``, and nothing on boundary facets (a homogeneous
    Neumann condition: no flux, no boundary lifting), so the integral of
    :meth:`rhs` is the same as without it. It needs ``p >= 1`` and a wave
    speed (``max_speed`` or ``cell_speed``), but no viscous boundary state;
    the requirements of the inviscid terms stay. :meth:`sensor` and
    :meth:`viscosity` return ``s_K`` and ``ε_K`` per cell.

    Parameters
    ----------
    space : FunctionSpace
        A space of scalar, identity-mapped, discontinuous functions (every
        DOF belongs to a cell): the ``"DG"`` family, or any family with
        ``mapping == "identity"``, ``value_shape == ()``, no DOF on vertices,
        edges or faces and ``nb > 0``.
    *args
        Passed to :meth:`__post_init__`.
    boundary : Mapping[str, selector], optional
        Boundary groups: names (any strings) to facet selectors as in
        :meth:`~tensormesh.space.FunctionSpace.boundary_dofs` (``None`` for every boundary
        facet, a side-set name, a boolean facet mask, facet ids). Every
        boundary facet must be in exactly one group; a group may be empty.
        Default: one group ``"boundary"`` with every boundary facet (no group
        on a mesh without boundary facets).
    quadrature_order : int, optional
        Exactness degree of the cell rule of the residual. Default
        ``P(max(1, 2p, p - 1 + (D - 1)(m - 1)))``.
    facet_quadrature_order : int, optional
        Exactness degree of the facet rule. Default
        ``P(max(2p + 1, p + (D - 1)(m - 1)))``.
    viscous_penalty : float, optional
        The BR2 penalty ``η``, a finite positive real number (keyword-only);
        default ``D + 2``. On straight cells ``η > D + 1`` (the number of
        facets of a simplex) suffices for the viscous operator to be negative
        semi-definite (see the notes on the liftings); on curved cells no
        penalty independent of the geometry is known to suffice (a larger
        penalty can stabilise a distorted cell, with a much shorter stable
        step: see the notes on the liftings). Validated on every law.
    shock_capturing : ArtificialViscosity, optional
        Shock capturing by artificial viscosity (keyword-only); default
        ``None``.
    **kwargs
        Passed to :meth:`__post_init__`.

    Attributes
    ----------
    space : FunctionSpace
    components : int
        ``C``, from :meth:`n_components`.
    viscous_penalty : float
        ``η``; assignable (validated).
    shock_capturing : ArtificialViscosity or None
        A submodule; assignable (another instance or ``None``, validated:
        a failed assignment leaves it unchanged).
    has_viscous : bool
        Whether the law has viscous terms (physical or artificial).
    n_dofs, degree : int
        ``space.n_dofs`` and the degree ``p`` of the space.
    quadrature_order, facet_quadrature_order, mass_order : int
        The cell and facet rules of the residual, and the cell rule of the
        mass matrix, :meth:`integral` and the mass side of :meth:`project`,
        ``P(max(quadrature_order, 2p + D (m - 1)))`` (exact on valid straight
        and curved cells).
    dtype, device
        Those of the points.
    mesh : tensormesh.Mesh
        The mesh of the space; not a submodule, never modified.
    evaluator : SpaceEvaluator
        The cell evaluator of the residual.
    interior : TraceEvaluator
        The trace of all interior facets, ascending.
    boundary : Mapping[str, TraceEvaluator]
        Read-only: the trace of every boundary group, in the order given.
    h : torch.Tensor
        ``[E]``, ``h_K = 2 D |K| / |∂K|`` (the diameter of the inscribed ball
        of a straight simplex), ``|K|`` at ``mass_order`` and ``|∂K|`` from
        the weights of the residual's facet rule.

    Notes
    -----
    ``P(q)`` is the smallest order ``>= q`` whose rule (``get_quadrature`` of
    the cell or of the facet element) has only positive weights; ``p`` is the
    degree of the space, ``D`` the dimension and ``m`` the order of the mesh
    geometry. A given order is used as it is.

    *Missing methods* are detected on the class, not from the data (instance
    attributes are ignored), also on a mesh without cells:
    :meth:`volume_residual` needs ``flux``; :meth:`facet_residual` needs
    ``numerical_flux`` or ``flux`` and ``max_speed``, and with a boundary
    group (also an empty one) ``boundary_flux`` or ``boundary_state``;
    :meth:`time_step` needs ``max_speed`` or ``cell_speed``. Otherwise they
    raise :class:`NotImplementedError`. The user functions are not called for
    a group without facets. A law with a physical viscous flux and without
    inviscid terms needs none of these (pure diffusion); one with them keeps
    them all, and so does a law whose only viscous terms are those of shock
    capturing. In addition, with a physical viscous flux and a boundary group
    (also an empty one), every method that evaluates the viscous terms or
    their boundary state (:meth:`viscous_volume_residual`,
    :meth:`viscous_facet_residual`, :meth:`volume_residual`,
    :meth:`facet_residual`, :meth:`residual`, :meth:`rhs`,
    :meth:`lifted_gradient`, :meth:`time_step`) needs
    ``viscous_boundary_state`` or ``boundary_state``, and :meth:`time_step`
    needs ``diffusivity`` (:meth:`volume_residual`, :meth:`facet_residual` and
    :meth:`residual` check only for the methods that run: an override of
    :meth:`viscous_volume_residual` or :meth:`viscous_facet_residual` takes
    the check of the method it replaces); with shock capturing,
    :meth:`viscosity`, the residual methods and :meth:`time_step` need
    ``max_speed`` or ``cell_speed`` (the wave speed of the scaling).
    :meth:`viscous_volume_residual` and :meth:`viscous_facet_residual` raise
    on a law without viscous terms; :meth:`lifted_gradient` works on any law
    whose boundary groups have a viscous boundary state.

    *Liftings (BR2).* For a facet ``f`` with the jump ``j = u⁻ − u⁺``
    (interior) or ``j = u⁻ − u_b`` (boundary), the local lifting ``r_f`` is
    the function of ``[V_h]^{C × D}`` on the cells of ``f`` with ``∫_K r_f :
    τ = −α ∫_f (j ⊗ n) : τ`` on each of them, ``α = ½`` on an interior facet
    and ``1`` on the boundary; the global lifting is ``L = Σ_f r_f``, and
    ``∇_h u_h + L`` (:meth:`lifted_gradient`) is the gradient of the first
    scheme of Bassi and Rebay. The local liftings at the facet points are
    applied right to left, ``r_f = −α Φ (M_K^{-1} (Φ^T W))`` with ``Φ`` the
    reference table of the trace (facets grouped by table code), ``M_K``
    the law's mass matrix and ``W = (j ⊗ n) FxW``; on meshes of order 1 the
    normal is constant per facet and taken last, ``M_K^{-1} = M̂^{-1} /
    |det J_K|``. No ``[F, Qf, nb]`` or ``[F, Qf, Qf]`` tensor is formed. For a
    viscous flux linear in the gradient with constant coefficients the
    viscous operator is symmetric on straight cells (with the default rules)
    and negative semi-definite for ``η > D + 1``. On curved cells the
    physical gradient of a mapped polynomial is not in the lifting space, so
    the volume term of the lifting no longer equals the facet term it stands
    for: the operator is not symmetric, and no penalty independent of the
    geometry is known to make it semi-definite. On a single quadratic
    triangle with :attr:`scaled_jacobian` 0.005 (``x = r − 0.99 r (1 − r)``)
    the operator of the heat equation has eigenvalues with a positive real
    part for ``p = 1`` to 4 at the default penalty, for ``p = 1`` and 3 at
    twice the penalty, and for ``p = 1`` to 4 with both quadrature orders
    raised by 6 (``examples/fluid/dg_navier_stokes/curved_cells.py``). A
    larger penalty does stabilise that cell, at a price: its eigenvalues
    lie in the left half-plane from ``η = 12`` (``p = 1, 3``) or 8
    (``p = 2, 4``), three or two times the default, and the operator
    dissipates the ``L²`` energy from ``η = 12, 16, 32, 24`` (``p = 1`` to
    4); the largest stable step of :class:`~tensormesh.ode.SSPRK3` is then
    7 % (``p = 1``) down to 1.1 % (``p = 4``) of the step on the
    undistorted cell at the default penalty, and for ``p >= 2`` shorter
    than the step of :meth:`time_step` (0.64, 0.30 and 0.17 of it;
    ``curved_cells.py --penalties``). A law with viscous terms warns on
    such cells (:attr:`distortion_warning`).

    *Developer notes (private hooks).* Every evaluation of the viscous flux
    and of the diffusivity inside the law goes through
    ``_viscous_flux_at(u, grad_u, x, t, cells, context)``,
    ``_boundary_viscous_flux_at(name, u, ub, grad_u, n, x, t, cells,
    context)`` and ``_diffusivity_at(u, x, t, cells, context)``: ``cells`` is
    ``None`` at the cell quadrature points (all cells, in order) and the
    ``[F]`` cells of the side being evaluated at facet points (the minus cell
    on boundary facets). ``context = _viscous_context(u, t, uq=None)`` is
    computed once at the entry of every method that evaluates viscous terms
    (the fused :meth:`residual`, :meth:`volume_residual`,
    :meth:`facet_residual`, :meth:`viscous_volume_residual`,
    :meth:`viscous_facet_residual`, :meth:`time_step`; not
    :meth:`lifted_gradient`, which does not use it), with the state at the
    cell quadrature points ``uq`` when the law has shock capturing and the
    caller has it (else it is evaluated once per call; without shock
    capturing ``uq`` is never passed, so overrides with two arguments keep
    working); a split method called from another one with the same state and
    time, in the same grad and inference mode, receives the context of the
    outer call (a call in another mode computes its own: no detached or
    inference values reach a grad-enabled call). ``_viscous_context`` may
    call :meth:`lifted_gradient` but not the residual methods or
    :meth:`time_step`. The base context is ``None`` without shock capturing
    and the artificial viscosity ``ε`` ``[*batch, E]`` with it (a subclass
    that overrides ``_viscous_context`` and keeps shock capturing returns
    ``ε`` or an object whose attribute ``epsilon`` is ``ε``). The artificial
    term is added in the volume and interior-facet paths of the law, not
    through the hooks, so it never reaches boundary facets. The base hooks
    call ``viscous_flux``, ``diffusivity`` and, when the class overrides it,
    ``boundary_viscous_flux`` (otherwise ``_viscous_flux_at(ub, grad_u, …) ·
    n``); :meth:`time_step` accepts an override of ``_diffusivity_at`` in
    place of ``diffusivity``. The wave speed of the artificial viscosity is
    ``_av_wave_speed(u, x, t)`` (default ``cell_speed``; the ready-made laws
    override it with smooth versions), broadcast to ``u.shape[:-1]``.
    :attr:`has_viscous` is ``_has_physical_viscous() or shock_capturing is
    not None`` (``_has_physical_viscous``: the class overrides
    ``viscous_flux``): the requirements of the physical terms (``p >= 1``,
    the viscous boundary states, ``diffusivity``, the allowance to omit the
    inviscid terms) and the evaluations of ``viscous_flux``, of the boundary
    liftings and of the boundary viscous flux key on the private method, the
    BR2 machinery on the property. The global lifting is kept in two parts,
    ``L = L_int + L_bnd`` (``_global_lifting``): the interior facets' part on
    every cell and the boundary facets' part on the cells with a boundary
    facet only; the physical terms use the sum (formed out of place when
    both terms are active), the artificial term ``L_int`` alone.

    *Evaluation.* :meth:`residual` of a viscous law computes the traces, the
    jumps, the boundary states and the liftings once (a fused path) when the
    class overrides none of :meth:`volume_residual`,
    :meth:`facet_residual`, :meth:`viscous_volume_residual` and
    :meth:`viscous_facet_residual`; otherwise it is their sum, and
    :meth:`volume_residual` and :meth:`facet_residual` call
    :meth:`viscous_volume_residual` and :meth:`viscous_facet_residual`. The
    inviscid boundary state and the viscous one are one call when the class
    overrides neither ``viscous_boundary_state`` nor ``boundary_flux``. A law
    without viscous terms takes the code paths of the inviscid residual.

    *Periodic meshes.* On a mesh made periodic (``Mesh.make_periodic``) a
    glued facet is an interior facet: :attr:`interior` holds it, and its
    numerical flux receives the point ``x`` of the minus side. ``boundary =
    None`` covers the facets left on the boundary, a fully periodic mesh has
    no boundary group, and ``h`` and :meth:`time_step` are unchanged (the
    two copies of a glued facet have the same measure).

    *State.* The law is an :class:`torch.nn.Module` whose evaluators are
    submodules sharing one points tensor, also after casts, moves, ``type``
    (index tensors keep their dtype) and ``load_state_dict`` (which writes
    into points of the law's own, never into ``mesh.points``, and keeps the
    kind of every constant). The mass factors and ``h`` are cached with the
    points tensor they belong to and follow the rules of the evaluators
    (dropped with new points, an in-place change of the points, a cast, a
    move or a load, never served stale; not written while the points require
    grad nor under inference mode); they are never part of the
    ``state_dict``, nor are the evaluators of other rules, which are made at
    the law's current points, device and precision: ``project`` and
    ``error`` release theirs when they return, and the mass rule, when it
    differs from the residual's, keeps no geometry between calls (on meshes
    of order 1 the residual's evaluator serves it). Calling a method never
    changes ``state_dict().keys()``.

    *Checkpoints.* The constants of a boundary group (the constant exterior
    states and wall data of the ready-made laws) are stored under the
    position of the group, ``_condition_0``, ``_wall_temperature_1``, …, and
    the ``state_dict`` describes the groups in its entry ``_extra_state``
    (:meth:`get_extra_state`): their names in order, the kinds of their
    conditions, their facets (identified by their corner points) and the
    keys of their constants. ``load_state_dict`` gives every constant of a
    group of the checkpoint to the group of the same name, so that a law
    built with its groups in another order restores the same conditions,
    with ``assign`` false or true; a constant of a group that the law keeps
    outside its ``state_dict`` (a tensor used as it is, a callable) is an
    unexpected key, never a value for another group. Whatever ``strict``,
    it raises :class:`RuntimeError`, before anything of the law changes, if
    the groups differ (a name in one but not in the other, another kind of
    condition, other facets) or if they are in another order and the law
    has state of its own that may belong to a group by position (the
    buffers, parameters and submodules a subclass adds; the ready-made laws
    have none). A checkpoint without the description, saved by an earlier
    version, holds the constants of each group under its position only, so
    its groups cannot be matched: if it has entries under the keys of the
    law's constants of the groups or of such state of its own, it loads
    only when it and the law have one boundary group each (with a
    :class:`UserWarning` when it loads constants of that group), and raises
    otherwise; without such entries it loads as before. When such a
    checkpoint is known to have the law's groups in the law's order,
    ``state[prefix + "_extra_state"] = law.get_extra_state()`` lets it load.

    Chunking is not provided: the residual forms the flux at every quadrature
    point of the mesh, ``[..., E, Q, C, D]``.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.space import FunctionSpace
        from tensormesh.dg import ConservationLaw

        class Burgers(ConservationLaw):
            components = 1

            def __post_init__(self, direction):
                self.register_buffer("direction", torch.as_tensor(direction, dtype=self.dtype,
                                                                  device=self.device))

            def flux(self, u, x, t):                 # [..., C] -> [..., C, D]
                return 0.5 * u[..., None] ** 2 * self.direction

            def max_speed(self, u, n, x, t):         # -> [...]
                return (u[..., 0] * (n * self.direction).sum(-1)).abs()

            def boundary_state(self, name, u, n, x, t):
                return torch.zeros_like(u)

        V = FunctionSpace(mesh, "DG", 2)
        law = Burgers.from_space(V, direction=[1.0, 0.0])
        u = law.project(lambda x: torch.sin(x[..., :1]))     # [n_dofs, 1]
        dudt = law.rhs(u, t=0.0)
    """

    #: the number of components ``C`` (a class attribute), read by :meth:`n_components`
    components: Optional[int] = None
    #: ``c_v``, the constant of the diffusive term of :meth:`time_step` (see its notes for the measurements)
    viscous_step_factor: float = 1.25
    #: a law with viscous terms on a curved mesh warns when a cell has a :attr:`scaled_jacobian` below this value
    #: (calibrated in the notes of :meth:`time_step`; ``0`` never warns)
    distortion_warning: float = 0.3
    #: attributes that follow the parameter rule of the ready-made laws (see :meth:`_store_constant`)
    _CONSTANTS: Tuple[str, ...] = ()
    #: the named sensors of shock capturing the law evaluates (:meth:`_named_indicator`)
    _NAMED_SENSORS: Tuple[str, ...] = ()
    #: the sensor of shock capturing when :attr:`ArtificialViscosity.sensor` is ``None``
    _DEFAULT_SENSOR = 0

    def __init__(self, space, *args, boundary=None, quadrature_order: Optional[int] = None,
                 facet_quadrature_order: Optional[int] = None, viscous_penalty: Optional[float] = None,
                 shock_capturing: Optional[ArtificialViscosity] = None, **kwargs):
        super().__init__()
        self._modules["shock_capturing"] = None           # assigned (validated) after __post_init__
        self._check_space(space)
        components = type(self).n_components(space)
        if isinstance(components, bool) or not isinstance(components, numbers.Integral) or components < 1:
            raise ValueError(f"{type(self).__name__}: the number of components must be a positive int "
                             f"(class attribute 'components' or the class method n_components(space)), got "
                             f"{components!r}")
        self.space = space
        self.components = int(components)
        self.viscous_penalty = space.dim + 2 if viscous_penalty is None else viscous_penalty
        p, dim, m = space.degree, space.dim, space.mesh_order
        cell = space.cell
        if quadrature_order is None:
            quadrature_order = _positive_order(cell, max(1, 2 * p, p - 1 + (dim - 1) * (m - 1)))
        if facet_quadrature_order is None:
            facet_quadrature_order = _positive_order(cell.get_facet_type(), max(2 * p + 1, p + (dim - 1) * (m - 1)))
        self.quadrature_order = _check_order(quadrature_order, "quadrature_order")
        self.facet_quadrature_order = _check_order(facet_quadrature_order, "facet_quadrature_order")
        self.mass_order = _positive_order(cell, max(self.quadrature_order, 2 * p + dim * (m - 1)))
        mesh = space.mesh
        with torch.inference_mode(False):                # index tensors that autograd can use later
            names, groups = self._boundary_groups(mesh, boundary)
            self.evaluator = SpaceEvaluator(space, self.quadrature_order)
            self.interior = space.trace(mesh.entities.interior_facets, self.facet_quadrature_order)
            self._boundary_traces = nn.ModuleList([space.trace(ids, self.facet_quadrature_order)
                                                   for ids in groups])
        self._boundary_names: Tuple[str, ...] = tuple(names)
        # for the description of the boundary groups in the state_dict: the facets of every group (their number and
        # the digest of their corner points), and the constants of the groups, {name: (group, field)}
        self._boundary_facets: Tuple[Tuple[int, str], ...] = tuple(_facet_fingerprint(mesh, ids) for ids in groups)
        self._group_constants: Dict[str, Tuple[int, str]] = {}
        self._n_cells = int(space.cell_dofs.shape[0])
        self._affine = m == 1
        # derived state, never part of the module tree: the evaluator of the mass rule on curved meshes
        # (index buffers only between calls), the reference mass tables per (dtype, device), and the mass
        # factors and h tied to the points tensor they were computed from (see _derived_get)
        self._aux: Dict[int, SpaceEvaluator] = {}
        self._reference: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._derived: Dict[str, tuple] = {}
        # tables that depend on the space and the rules, not on the points (the modal projection of shock capturing
        # per dtype and device; per device the neighbour table, the layout of the boundary liftings and the table
        # plan of their cells), built once with any host synchronisation they need: derived state, dropped by
        # casts, moves and copies
        self._space_tables: Dict[tuple, object] = {}
        self._share_points()                             # one points tensor, also for non-contiguous mesh points
        self._register_load_state_dict_pre_hook(_own_loaded_points, with_module=True)
        self.register_load_state_dict_post_hook(_share_loaded_points)
        self.__post_init__(*args, **kwargs)
        if p == 0 and self.has_viscous and self._has_physical_viscous():
            raise NotImplementedError(f"{type(self).__name__}: viscous terms need a space of degree p >= 1 (BR2 on "
                                      f"piecewise constants is not a consistent diffusion scheme); the space has "
                                      f"degree 0")
        if shock_capturing is not None:
            self.shock_capturing = shock_capturing       # validated by __setattr__
        self._warn_distortion()

    @classmethod
    def from_space(cls, space, *args, boundary=None, quadrature_order: Optional[int] = None,
                   facet_quadrature_order: Optional[int] = None, viscous_penalty: Optional[float] = None,
                   shock_capturing: Optional[ArtificialViscosity] = None, **kwargs):
        r"""Build the law on a function space.

        Parameters
        ----------
        space : FunctionSpace
            Scalar, identity-mapped and discontinuous (see the class
            docstring).
        *args
            Passed to :meth:`__post_init__`.
        boundary : Mapping[str, selector], optional
            The boundary groups (see the class docstring); keyword-only.
        quadrature_order, facet_quadrature_order : int, optional
            The cell and facet rules of the residual; keyword-only.
        viscous_penalty : float, optional
            The BR2 penalty ``η > 0`` (keyword-only), default ``D + 2``.
        shock_capturing : ArtificialViscosity, optional
            Shock capturing by artificial viscosity (keyword-only), checked
            after :meth:`__post_init__` as an assignment to
            :attr:`shock_capturing` is.
        **kwargs
            Passed to :meth:`__post_init__`, where parameters and buffers
            belong; the evaluators, :attr:`dtype`, :attr:`device`,
            :attr:`components` and :attr:`viscous_penalty` exist by then.

        Raises
        ------
        ValueError
            For a space that is not scalar, identity-mapped and
            discontinuous, an invalid number of components or quadrature
            order, a mask of the wrong length, an interior facet, a facet
            listed twice in a selector, a boundary facet in no group or in
            two, a penalty that is not finite and positive, and a sensor of
            ``shock_capturing`` that the law does not have (a named sensor on
            a law that is not a :class:`~tensormesh.dg.CompressibleEuler`, a
            component index ``>= C``).
        TypeError
            If ``boundary`` is not a mapping, a group name not a string, a
            selector floating, the penalty not a real number (a ``bool``
            included), or ``shock_capturing`` neither an
            :class:`~tensormesh.dg.ArtificialViscosity` nor ``None``.
        KeyError
            For an unknown side set.
        IndexError
            For a facet id out of range.
        NotImplementedError
            For a law with viscous terms or shock capturing on a space of
            degree 0 (checked after :meth:`__post_init__`).
        """
        return cls(space, *args, boundary=boundary, quadrature_order=quadrature_order,
                   facet_quadrature_order=facet_quadrature_order, viscous_penalty=viscous_penalty,
                   shock_capturing=shock_capturing, **kwargs)

    def __post_init__(self):
        r"""Override to store parameters and buffers; receives the extra arguments of :meth:`from_space`."""

    @classmethod
    def n_components(cls, space) -> int:
        r"""The number of components ``C`` on ``space``: ``cls.components`` unless overridden.

        A law whose size depends on the dimension overrides it (the
        compressible Euler equations have ``D + 2``); an override wins over
        ``components``. The result must be a positive ``int``.
        """
        return cls.components

    # ------------------------------------------------------------------ #
    # construction helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_space(space) -> None:
        if not isinstance(space, FunctionSpace):
            raise ValueError(f"space must be a tensormesh.space.FunctionSpace, got {type(space).__name__}")
        name = getattr(space.family, "name", space.family)
        if (space.mapping != "identity" or tuple(space.value_shape) != ()
                or any(k != 0 for k in space.dofs_per_entity[:-1]) or space.nb <= 0):
            raise ValueError(
                f"a conservation law needs a space of scalar, identity-mapped, discontinuous functions (every "
                f"DOF in a cell, such as 'DG'); the {name!r} space of degree {space.degree} has mapping "
                f"{space.mapping!r}, value_shape {tuple(space.value_shape)}, dofs_per_entity "
                f"{tuple(space.dofs_per_entity)}"
            )
        n_cell = int(space.cell_dofs.shape[0])
        layout = (space.cell_dofs.dim() == 2 and tuple(space.cell_dofs.shape) == (n_cell, space.nb)
                  and space.n_dofs == n_cell * space.nb)
        if layout:
            expected = torch.arange(n_cell * space.nb, dtype=torch.long).reshape(n_cell, space.nb)
            layout = torch.equal(space.cell_dofs.detach().cpu().long(), expected)
        if not layout:
            raise ValueError(f"the {name!r} space does not number the DOFs of cell e as e * nb + i (n_dofs = "
                             f"{space.n_dofs}, {n_cell} cells of nb = {space.nb}), which the block-diagonal mass "
                             f"matrix relies on")

    @staticmethod
    def _boundary_groups(mesh, boundary) -> Tuple[List[str], List[torch.Tensor]]:
        """The names and facet ids of the boundary groups, checked (see :meth:`from_space`)."""
        ent = mesh.entities
        if boundary is None:
            ids = _select_facets(mesh, None, "boundary")
            return ([], []) if ids.numel() == 0 else (["boundary"], [ids])
        if not isinstance(boundary, Mapping):
            raise TypeError(f"boundary must be a mapping from group names to facet selectors or None, got "
                            f"{type(boundary).__name__}")
        names, groups = [], []
        for name, selector in boundary.items():
            if not isinstance(name, str):
                raise TypeError(f"boundary group names must be strings, got {name!r}")
            names.append(name)
            groups.append(_select_facets(mesh, selector, "boundary"))
        count = torch.zeros(ent.n_facet, dtype=torch.long)
        for ids in groups:
            count.index_add_(0, ids, torch.ones_like(ids))
        facets = ent.boundary_facets.detach().cpu()
        wrong = facets[count[facets] != 1]
        if wrong.numel():
            first = int(wrong.min())
            if int(count[first]) == 0:
                raise ValueError(f"boundary facet {first} is in no boundary group; every boundary facet must be "
                                 f"in exactly one group (groups: {names})")
            holders = [name for name, ids in zip(names, groups) if bool((ids == first).any())]
            raise ValueError(f"boundary facet {first} is in more than one boundary group: {holders}")
        return names, groups

    # ------------------------------------------------------------------ #
    # attributes
    # ------------------------------------------------------------------ #
    @property
    def dtype(self) -> torch.dtype:
        """The precision of the law, the dtype of its points."""
        return self.evaluator.points.dtype

    @property
    def device(self) -> torch.device:
        """The device of the points and of every index tensor."""
        return self.evaluator.points.device

    @property
    def mesh(self):
        """The mesh of the space (not a submodule)."""
        return self.space.mesh

    @property
    def n_dofs(self) -> int:
        """``space.n_dofs``."""
        return self.space.n_dofs

    @property
    def degree(self) -> int:
        """The degree ``p`` of the space."""
        return self.space.degree

    @property
    def boundary(self) -> Mapping:
        """Read-only mapping from the boundary group names to their :class:`TraceEvaluator`, in the order given."""
        return MappingProxyType(dict(zip(self._boundary_names, self._boundary_traces)))

    @property
    def h(self) -> torch.Tensor:
        """``[E]``: ``2 D |K| / |∂K|``, the diameter of the inscribed ball of a straight simplex."""
        return self._cell_size()

    @property
    def scaled_jacobian(self) -> torch.Tensor:
        r"""``[E]``: ``min det J / max det J`` of every cell, a measure of its distortion; 1 on straight cells.

        Sampled at the equispaced lattice of degree ``2 D (m − 1)`` of the
        reference cell (its vertices included; ``m`` the order of the mesh),
        ``det J`` signed by the orientation of the cell, so that a folded cell
        has a value ``<= 0`` and a collapsed one (``det J = 0`` at every
        point) the value 0; NaN where the points are not finite; without
        gradients, cached for the current points. On curved cells the BR2
        viscous terms lose the symmetry and the definiteness they have on
        straight cells, and the step of :meth:`time_step` can be unstable on
        strongly distorted cells: a law with viscous terms warns when a cell
        is below :attr:`distortion_warning` (0.3, calibrated in the notes of
        :meth:`time_step`) or its value is not finite. The measure does not
        see every distortion: a shear such as ``x = r + d s²`` keeps
        ``det J = 1``.
        """
        return self._scaled_jacobian()

    def _scaled_jacobian(self) -> torch.Tensor:
        value = self._derived_get("scaled_jacobian")
        if value is not None:
            return value
        ev = self.evaluator
        points = ev.points
        with torch.no_grad():
            if self._affine or self._n_cells == 0:
                value = torch.ones(self._n_cells, dtype=points.dtype, device=points.device)
            else:
                dim, m = self.space.dim, self.space.mesh_order
                ref = _lattice(dim, 2 * dim * (m - 1))
                _, dN = _geometry_tables(self.space.cell, m, ref)
                coords = points.detach()[ev.elements]                                   # [E, n_geom, D]
                _, det = _adjugate(_jacobian(coords, dN.to(dtype=points.dtype, device=points.device)))   # [E, P]
                det = torch.where(det.sum(-1, keepdim=True) < 0, -det, det)
                low, high = det.amin(-1), det.amax(-1)                    # high >= 0 (or NaN) after the flip
                value = torch.where(high == 0, torch.zeros_like(high), low / high)   # collapsed: 0, not 0 / 0
        self._derived_put("scaled_jacobian", value)
        return value

    def _warn_distortion(self) -> None:
        """Warn once per law when it has viscous terms on cells below :attr:`distortion_warning` (or with a scaled
        Jacobian that is not finite), at the line of the user that built or changed the law."""
        self._distortion_checked = True
        if self._affine or self._n_cells == 0 or not self.has_viscous or self.__dict__.get("_distortion_warned"):
            return
        threshold = float(self.distortion_warning)
        if not threshold > 0:
            return
        sj = self._scaled_jacobian()
        bad = ~(sj >= threshold)                                                    # NaN warns too
        count = int(bad.sum())
        if count:
            self._distortion_warned = True
            worst = int(sj.argmin())                                                # a NaN first
            warnings.warn(f"{type(self).__name__}: {count} of {self._n_cells} curved cells have a scaled Jacobian "
                          f"(min det J / max det J) below {threshold:g} or not finite, the smallest "
                          f"{float(sj[worst]):.3g} (cell {worst}); on cells this distorted the default time step "
                          f"was unstable for the heat equation in measured cases, and no BR2 penalty independent of "
                          f"the geometry is known to keep the viscous terms stable (a larger viscous_penalty can, "
                          f"with a much shorter stable step; see the notes of ConservationLaw.time_step)",
                          RuntimeWarning, stacklevel=_outside_stacklevel())

    @property
    def has_viscous(self) -> bool:
        r"""Whether the law has viscous terms: a physical viscous flux or shock capturing.

        The BR2 machinery (liftings, the viscous parts of the residual, the
        diffusive term of :meth:`time_step`) runs when it is true; when it is
        false the law takes the code paths of a law without viscous terms
        (also on a space of degree 0). By default it is true when the class
        overrides ``viscous_flux`` (:class:`~tensormesh.dg.LinearAdvection`:
        when ``diffusion`` is not ``None``) or :attr:`shock_capturing` is
        set. Overridable as a property by a law whose viscous terms depend on
        its data; such a property must also be true with shock capturing, or
        the artificial viscosity does not run.
        """
        return self._has_physical_viscous() or self.shock_capturing is not None

    def _has_physical_viscous(self) -> bool:
        r"""Whether the law has a physical viscous flux: by default, whether the class overrides ``viscous_flux``.

        Private and overridable. The requirements of the physical viscous
        terms key on it (``p >= 1``, a viscous boundary state on every
        boundary group, ``diffusivity`` in :meth:`time_step`, the allowance to
        omit the inviscid terms), and so do the evaluations of
        ``viscous_flux``, of the boundary liftings and of the boundary viscous
        flux; :attr:`has_viscous` decides whether the BR2 machinery runs at
        all.
        """
        return self._overrides("viscous_flux")

    @property
    def viscous_penalty(self) -> float:
        r"""The BR2 penalty ``η`` (a ``float``), default ``D + 2``; assignable, validated as in :meth:`from_space`."""
        return self.__dict__["_viscous_penalty"]

    @viscous_penalty.setter
    def viscous_penalty(self, value) -> None:
        self.__dict__["_viscous_penalty"] = _check_penalty(value)

    def _all_evaluators(self) -> list:
        return [self.evaluator, self.interior, *self._boundary_traces]

    # ------------------------------------------------------------------ #
    # points, casts, moves, loads
    # ------------------------------------------------------------------ #
    def update_points(self, points: torch.Tensor) -> None:
        r"""New geometry, same topology, for every evaluator of the law (one shared tensor).

        The cached mass factors and ``h`` follow. Points that require grad
        are used as they are. A law with viscous terms checks the distortion
        of the new cells (:attr:`scaled_jacobian`) and warns, once per law,
        as when it was built.

        Raises
        ------
        TypeError
            If ``points`` is not a real floating-point tensor.
        ValueError
            If its shape is not ``[n_points, D]``.
        """
        evaluators = self._all_evaluators()
        evaluators[0].update_points(points)
        shared = evaluators[0].points
        for evaluator in evaluators[1:]:
            evaluator.update_points(shared)
        if "_distortion_checked" in self.__dict__:                                  # built: check the new cells
            self._warn_distortion()

    def _own_points(self) -> None:
        """Every evaluator at one detached clone of the points (before a load that copies in place)."""
        with torch.inference_mode(False):
            own = self.evaluator.points.detach().clone()
        self.update_points(own)

    def _share_points(self) -> None:
        """Every evaluator at the points of the residual's evaluator, cached geometry dropped."""
        evaluators = self._all_evaluators()
        for evaluator in evaluators:
            evaluator._drop_geometry()
        first = evaluators[0]
        first.update_points(first.points)
        for evaluator in evaluators[1:]:
            evaluator.update_points(first.points)

    def _apply(self, fn, recurse: bool = True):
        # Derived state (the evaluator of the mass rule, the mass factors, h, the reference mass, the tables of the
        # space) is dropped, never converted. A converted tensor keeps the kind of its source and stays real.
        self._aux = {}
        self._reference = {}
        self._derived = {}
        self._space_tables = {}

        def keep_kind(t):
            with torch.inference_mode(t.is_inference()):
                out = fn(t)
                if out.is_complex() and not t.is_complex():
                    out = out.real.clone(memory_format=torch.contiguous_format)
            return out

        module = super()._apply(keep_kind, recurse=recurse)
        if "evaluator" in self._modules:
            self._share_points()                         # casts and moves gave every evaluator its own copy
        return module

    def type(self, dst_type):
        r"""Cast the floating-point state (points, constants) to ``dst_type``; index tensors are kept.

        :meth:`torch.nn.Module.type` would cast the integer index tensors of
        the evaluators too. The geometry stays real for a complex
        ``dst_type``, as for :meth:`~torch.nn.Module.to`.

        Raises
        ------
        ValueError
            If ``dst_type`` is not a floating-point or complex
            :class:`torch.dtype`.
        """
        if not isinstance(dst_type, torch.dtype) or not (dst_type.is_floating_point or dst_type.is_complex):
            raise ValueError(f"the dtype {dst_type} is not supported (a floating-point or complex torch.dtype)")
        return self.to(dst_type)

    def __getstate__(self):
        state = super().__getstate__()
        state["_aux"] = {}                               # derived; rebuilt at the copy's points
        state["_reference"] = {}
        state["_space_tables"] = {}
        state["_derived"] = {}                           # (holds weak references, which do not pickle)
        state.pop("_loading_state", None)
        return state

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # The boundary groups first, before anything of the law changes: the constants of the checkpoint's groups
        # are matched to the law's groups by name, or the load raises (see _match_groups).
        state_dict = self._match_groups(state_dict, prefix, unexpected_keys)
        # With assign=True a load assigns the loaded tensors through setattr: while it does, a constant keeps
        # its kind (a buffer stays a buffer, a parameter a parameter), whatever the dtype of the loaded tensor,
        # so the state_dict keys are unchanged by a load and later casts still move the constant.
        self.__dict__["_loading_state"] = True
        try:
            super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                          unexpected_keys, error_msgs)
        finally:
            self.__dict__.pop("_loading_state", None)

    # ------------------------------------------------------------------ #
    # the boundary groups in the state_dict
    # ------------------------------------------------------------------ #
    def get_extra_state(self) -> torch.Tensor:
        r"""The description of the boundary groups, saved in the ``state_dict`` as ``_extra_state``.

        A ``uint8`` tensor on the CPU, the UTF-8 JSON of ``{"format":
        "tensormesh.dg.boundary_groups", "version": 1, "groups": [...]}`` with,
        for every boundary group in order, its ``name``, the ``kind`` of its
        condition (``None`` for a law without kinds of conditions), the number
        of its ``facets``, the SHA-256 of their corner point ids
        (``sha256``) and the keys of its constants in the ``state_dict``
        (``state``, by field). :meth:`~torch.nn.Module.load_state_dict` reads it to restore the
        constants of the groups by name (see the class notes on checkpoints).
        """
        return _encode_groups(self._groups_description())

    def set_extra_state(self, state) -> None:
        r"""Accept the description of the law's own boundary groups.

        :meth:`~torch.nn.Module.load_state_dict` checks the description of a checkpoint and
        matches its groups to the law's before it loads anything, then passes
        the law's own description here.

        Raises
        ------
        RuntimeError
            For a description of other boundary groups or of the groups in
            another order, and for anything that is not such a description.
        """
        try:
            theirs = _decode_groups(state)
        except ValueError as error:
            raise RuntimeError(f"{type(self).__name__}.set_extra_state: not a description of boundary groups: "
                               f"{error}") from None
        def strip(groups):                                 # the groups without the keys of their constants
            return [{k: v for k, v in g.items() if k != "state"} for g in groups]

        if strip(theirs["groups"]) != strip(self._groups_description()["groups"]):
            raise RuntimeError(f"{type(self).__name__}.set_extra_state: the description is not that of the law's "
                               f"boundary groups {list(self._boundary_names)}; load a checkpoint with "
                               f"load_state_dict, which matches the groups by name")

    def _boundary_kinds(self) -> Tuple[Optional[str], ...]:
        r"""The kind of condition of every boundary group, in order; ``None`` for a law without kinds.

        Part of the description of the boundary groups in the ``state_dict``,
        checked group by group by a load. The ready-made laws return the kinds
        of their ``conditions``.
        """
        return (None,) * len(self._boundary_names)

    def _store_group_constant(self, group: int, field: str, value) -> None:
        r"""Store ``value``, the constant ``field`` of the boundary group ``group``, as ``_{field}_{group}``.

        By the parameter rule (:meth:`_store_constant`), and recorded as
        state of that group: a load gives it the value of the constant
        ``field`` of the checkpoint's group of the same name.
        """
        name = f"_{field}_{group}"
        self._store_constant(name, value)
        self._group_constants[name] = (group, field)

    def _persistent(self) -> set:
        """The names of the law's own parameters and persistent buffers: its own entries of the ``state_dict``."""
        return ({name for name, p in self._parameters.items() if p is not None}
                | {name for name, b in self._buffers.items()
                   if b is not None and name not in self._non_persistent_buffers_set})

    def _unattributed_state(self) -> List[str]:
        r"""State of the law that may belong to a boundary group by position: its keys, ``"name."`` for modules.

        The law's own parameters and persistent buffers other than the
        constants of the class (``_CONSTANTS``) and of the boundary groups
        (:meth:`_store_group_constant`), and the submodules with state other
        than the evaluators and the shock capturing: what a subclass stores,
        which a load cannot attribute (a buffer or a network per group, kept
        by position, say).
        """
        known = set(type(self)._CONSTANTS) | set(self._group_constants)
        own = sorted(name for name in self._persistent() if name not in known)
        modules = [f"{name}." for name, module in self._modules.items()
                   if module is not None and name not in _GLOBAL_MODULES
                   and next(iter(module.state_dict()), None) is not None]
        return own + modules

    def _groups_description(self) -> dict:
        """The description of the boundary groups (see :meth:`get_extra_state`)."""
        persistent = self._persistent()
        state = [{} for _ in self._boundary_names]
        for name, (group, field) in self._group_constants.items():
            if name in persistent:
                state[group][field] = name
        groups = [{"name": name, "kind": kind, "facets": count, "sha256": digest, "state": entries}
                  for name, kind, (count, digest), entries in zip(self._boundary_names, self._boundary_kinds(),
                                                                  self._boundary_facets, state)]
        return {"format": _GROUPS_FORMAT, "version": _GROUPS_VERSION, "groups": groups}

    def _load_error(self, prefix: str, problems: List[str]) -> RuntimeError:
        where = f" (the entries {prefix}*)" if prefix else ""
        return RuntimeError(f"Error(s) in loading state_dict for {type(self).__name__}{where}; the law is unchanged:"
                            + "".join(f"\n\t{problem}" for problem in problems))

    def _match_groups(self, state_dict, prefix: str, unexpected_keys: list):
        r"""The entries to load, with the constants of the checkpoint's boundary groups under the keys of the law's.

        The groups of the checkpoint (its ``_extra_state``) must be those of
        the law, by name, kind and facets, in any order; every constant of a
        group is loaded into the constant of the same field of the law's group
        of the same name (none by position), and a constant of a group that the
        law does not keep in its ``state_dict`` is an unexpected key. Raises
        :class:`RuntimeError`, before anything is loaded, for groups that do
        not match, for groups in another order when the law has state it
        cannot attribute (:meth:`_unattributed_state`) and for a description
        that is not readable. A checkpoint without the description goes to
        :meth:`_match_unnamed_groups`.
        """
        key = prefix + _EXTRA_STATE
        if key not in state_dict:
            return self._match_unnamed_groups(state_dict, prefix)
        try:
            theirs = _decode_groups(state_dict[key])["groups"]
        except ValueError as error:
            raise self._load_error(prefix, [f"the description of the boundary groups, {key!r}, is not readable: "
                                            f"{error}"]) from None
        names = list(self._boundary_names)
        their_names = [g["name"] for g in theirs]
        mine = {name: (kind, count, digest)
                for name, kind, (count, digest) in zip(names, self._boundary_kinds(), self._boundary_facets)}
        problems = []
        extra = [name for name in their_names if name not in mine]
        missing = [name for name in names if name not in their_names]
        if extra:
            problems.append(f"the checkpoint has the boundary groups {extra}, which the law does not have")
        if missing:
            problems.append(f"the law has the boundary groups {missing}, which the checkpoint does not have")
        for g in theirs:
            if g["name"] not in mine:
                continue
            kind, count, digest = mine[g["name"]]
            if g["kind"] != kind:
                problems.append(f"the group {g['name']!r} has the condition {g['kind']!r} in the checkpoint and "
                                f"{kind!r} in the law")
            if (g["facets"], g["sha256"]) != (count, digest):
                problems.append(f"the group {g['name']!r} has other facets in the checkpoint than in the law "
                                f"({g['facets']} and {count} facets)")
        if problems:
            raise self._load_error(prefix, problems + [
                f"the boundary groups of the checkpoint are {their_names}, those of the law {names}; a checkpoint "
                f"loads into a law with the same groups (names, kinds of conditions and facets), in any order"])
        if their_names != names:
            unattributed = self._unattributed_state()
            if unattributed:
                raise self._load_error(prefix, [
                    f"the checkpoint has the boundary groups in another order, {their_names}, than the law, {names}, "
                    f"and the law has state that may belong to a group by position: {unattributed}; build the law "
                    f"with its boundary groups in the order of the checkpoint"])
        out = dict(state_dict)
        taken = {}                                         # (group name, field) -> (key, value), from the checkpoint
        for g in theirs:
            for field, entry in g["state"].items():
                if prefix + entry in out:
                    taken[(g["name"], field)] = (prefix + entry, out.pop(prefix + entry))
        for entry in self._group_constants:                # never loaded by position
            if prefix + entry in out:
                unexpected_keys.append(prefix + entry)
                del out[prefix + entry]
        persistent = self._persistent()
        for entry, (group, field) in self._group_constants.items():
            if entry in persistent and (names[group], field) in taken:
                out[prefix + entry] = taken.pop((names[group], field))[1]
        unexpected_keys.extend(k for k, _ in taken.values())
        out[key] = self.get_extra_state()
        return out

    def _match_unnamed_groups(self, state_dict, prefix: str):
        r"""The entries of a checkpoint without the description of its boundary groups (saved before it existed).

        Its constants of the groups carry the position of their group only.
        If it holds entries under the keys of the law's constants of the
        groups or of its unattributed state (:meth:`_unattributed_state`), it
        loads only when it and the law have one boundary group each (the
        groups of the checkpoint counted by the entries of their traces), with
        a :class:`UserWarning` if constants of the group are loaded, and
        raises :class:`RuntimeError` otherwise, before anything is loaded.
        Without such entries it loads as before. A checkpoint without any
        entry of the law is returned as it is.
        """
        persistent = self._persistent()
        modules = tuple(prefix + name + "." for name, module in self._modules.items() if module is not None)
        if not any(k.startswith(modules) or k[len(prefix):] in persistent for k in state_dict if k.startswith(prefix)):
            return state_dict
        positional = sorted(prefix + entry for entry in self._group_constants
                            if entry in persistent and prefix + entry in state_dict)
        unattributed = [prefix + entry for entry in self._unattributed_state()
                        if (prefix + entry in state_dict if not entry.endswith(".")
                            else any(k.startswith(prefix + entry) for k in state_dict))]
        names = list(self._boundary_names)
        if positional or unattributed:
            traces = prefix + "_boundary_traces."
            theirs = {k[len(traces):].split(".", 1)[0] for k in state_dict if k.startswith(traces)}
            if len(names) != 1 or theirs != {"0"}:
                count = (f"{len(theirs)} boundary group{'s' if len(theirs) > 1 else ''}"
                         if theirs and all(i.isdigit() for i in theirs) else "an unknown number of boundary groups")
                raise self._load_error(prefix, [
                    f"the checkpoint has no description of its boundary groups (it was saved by an earlier version "
                    f"of TensorMesh), so its groups cannot be matched to those of the law, {names}, and it holds "
                    f"entries that may belong to a group by position: {positional + unattributed}; such a checkpoint "
                    f"loads only when it and the law have one boundary group each, and it has {count}",
                    f"if the checkpoint is known to have the law's groups in the law's order, add their description "
                    f"before loading it: state_dict[{prefix + _EXTRA_STATE!r}] = law.get_extra_state(); then save "
                    f"it again"])
            if positional:
                warnings.warn(f"{type(self).__name__}.load_state_dict: the checkpoint has no description of its "
                              f"boundary groups (it was saved by an earlier version of TensorMesh); the constants "
                              f"{positional} of its only group are loaded into the law's only group, {names[0]!r}. "
                              f"Save the law again to add the description.", UserWarning, stacklevel=2)
        out = dict(state_dict)
        out[prefix + _EXTRA_STATE] = self.get_extra_state()
        return out

    # ------------------------------------------------------------------ #
    # constants of the ready-made laws
    # ------------------------------------------------------------------ #
    def __setattr__(self, name, value):
        if name == "shock_capturing" and "_modules" in self.__dict__:
            self._set_shock_capturing(value)             # nn.Module would register a module without the checks
        elif name in type(self)._CONSTANTS and "_parameters" in self.__dict__:
            if self.__dict__.get("_loading_state") and (name in self._buffers or name in self._parameters):
                super().__setattr__(name, value)         # the assignment of a load keeps the kind
                return
            _reject_bool(f"{type(self).__name__}.{name}", value)
            _reject_complex(f"{type(self).__name__}.{name}", value)
            self._store_constant(name, self._check_constant(name, value))
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name == "shock_capturing" and "_modules" in self.__dict__:
            self._modules["shock_capturing"] = None      # deleting the shock capturing switches it off
        else:
            super().__delattr__(name)

    def _set_shock_capturing(self, value) -> None:
        r"""Validate and set :attr:`shock_capturing`; a failed assignment changes nothing.

        Raises
        ------
        TypeError
            For a value that is neither an :class:`~tensormesh.dg.ArtificialViscosity`
            nor ``None``.
        NotImplementedError
            On a space of degree 0.
        ValueError
            For a sensor the law does not have (a named sensor on a law
            without named sensors, a component index ``>= C``).

        Warns
        -----
        UserWarning
            When the cell rule of the residual, which the sensor uses, is
            not exact for degree ``2p`` (``quadrature_order < 2p``): the
            modal coefficients of an indicator in ``P_p`` are then not exact
            in general. Those of an indicator of higher degree (a callable
            or a nonlinear named indicator) are not exact at ``2p`` either.
        """
        if value is not None:
            if not isinstance(value, ArtificialViscosity):
                raise TypeError(f"{type(self).__name__}.shock_capturing must be an ArtificialViscosity or None, got "
                                f"{type(value).__name__}")
            if self.degree == 0:
                raise NotImplementedError(f"{type(self).__name__}: shock capturing needs a space of degree p >= 1 (the "
                                          f"artificial viscosity is discretised by BR2); the space has degree 0")
            sensor = value.sensor
            if isinstance(sensor, str) and sensor not in self._NAMED_SENSORS:
                raise ValueError(f"{type(self).__name__}: the named sensor {sensor!r} needs a law with named sensors "
                                 f"(CompressibleEuler and its subclasses); give a component index or a callable")
            if isinstance(sensor, int) and not 0 <= sensor < self.components:
                raise ValueError(f"{type(self).__name__}: the sensor component {sensor} is out of range for "
                                 f"{self.components} components")
            if self.quadrature_order < 2 * self.degree:
                warnings.warn(f"{type(self).__name__}: the sensor of shock capturing needs a cell rule exact for "
                              f"degree 2p = {2 * self.degree} (quadrature_order >= {2 * self.degree}, which makes "
                              f"the modal coefficients of an indicator in P_p exact), got quadrature_order = "
                              f"{self.quadrature_order}: the sensor can miss jumps or switch the viscosity on in "
                              f"smooth cells", UserWarning, stacklevel=_outside_stacklevel())
        self._modules["shock_capturing"] = value
        if value is not None and "_distortion_checked" in self.__dict__:
            self._warn_distortion()

    def _check_constant(self, name: str, value):
        """Validate the new value of a constant; override in laws with constants. Returns the value to store."""
        return value

    def _store_constant(self, name: str, value) -> None:
        r"""Store ``value`` under ``name`` by the parameter rule of the ready-made laws.

        A number, sequence or NumPy array becomes a buffer in the law's
        precision on its device (moved by casts, in the ``state_dict``); an
        :class:`~torch.nn.Parameter` is registered as a parameter; any other
        tensor is kept as it is in a plain attribute (not a buffer, not in the
        ``state_dict``, untouched by casts and moves), so that it receives
        gradients, and must be in the law's precision on its device
        (``ValueError`` otherwise); ``None`` and callables are plain
        attributes. Complex values raise :class:`TypeError`.
        """
        _reject_complex(f"{type(self).__name__}.{name}", value)
        if isinstance(value, nn.Parameter):
            kind, stored = "parameter", value
        elif isinstance(value, torch.Tensor):
            if value.dtype != self.dtype or value.device != self.device:
                raise ValueError(
                    f"{type(self).__name__}.{name}: a tensor is used as it is and must be in the law's precision "
                    f"on its device ({self.dtype}, {self.device}), got {value.dtype} on {value.device}; pass a "
                    f"number, a sequence or an nn.Parameter instead to have it converted or registered"
                )
            kind, stored = "plain", value
        elif value is None or callable(value):
            kind, stored = "plain", value
        else:
            try:
                with torch.inference_mode(False):
                    stored = torch.as_tensor(value, dtype=self.dtype, device=self.device).clone()
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"{type(self).__name__}.{name}: cannot convert {value!r} to a tensor: "
                                 f"{error}") from None
            kind = "buffer"
        for store in (self._parameters, self._buffers):
            store.pop(name, None)
        self._non_persistent_buffers_set.discard(name)
        self.__dict__.pop(name, None)
        if kind == "parameter":
            self.register_parameter(name, stored)
        elif kind == "buffer":
            self.register_buffer(name, stored)
        else:
            object.__setattr__(self, name, stored)

    # ------------------------------------------------------------------ #
    # the user functions (override in subclasses)
    # ------------------------------------------------------------------ #
    @_default
    def flux(self, u, x, t):
        r"""The physical flux ``F(u)``: ``u [..., C]``, ``x [..., D]`` → ``[..., C, D]`` (full leading shape).

        Required; override in subclasses.
        """
        raise NotImplementedError(f"{type(self).__name__}.flux is not implemented")

    @_default
    def max_speed(self, u, n, x, t):
        r"""A non-negative bound of the wave speeds in direction ``n``: ``[...]``.

        Required by the default :meth:`numerical_flux` and, unless
        :meth:`cell_speed` is overridden, by :meth:`time_step`.
        """
        raise NotImplementedError(f"{type(self).__name__}.max_speed is not implemented")

    @_default
    def numerical_flux(self, um, up, n, x, t):
        r"""The flux through a facet in the direction ``n`` (minus → plus): ``[..., C]``, full leading shape.

        Default: Rusanov (local Lax–Friedrichs), ``½ (F(um) + F(up)) · n − ½ λ
        (up − um)`` with ``λ = max(max_speed(um, n, x, t), max_speed(up, n,
        x, t))``.
        """
        fm = self._call_flux(um, x, t)
        fp = self._call_flux(up, x, t)
        lam = torch.maximum(self._call_max_speed(um, n, x, t), self._call_max_speed(up, n, x, t))
        return 0.5 * ((fm + fp) * n[..., None, :]).sum(-1) - 0.5 * lam[..., None] * (up - um)

    @_default
    def source(self, u, x, t):
        r"""The source ``S(u)``: ``[..., C]`` (may omit the batch dimensions), or ``None`` (default, no source)."""
        return None

    @_default
    def boundary_state(self, name, u, n, x, t):
        r"""The exterior state on the boundary group ``name``: ``[..., C]`` (may omit the batch dimensions).

        Required by the default :meth:`boundary_flux`.
        """
        raise NotImplementedError(f"{type(self).__name__}.boundary_state is not implemented")

    @_default
    def boundary_flux(self, name, u, n, x, t):
        r"""The flux out of the domain on the group ``name``: ``[..., C]``.

        Default: ``numerical_flux(u, ub, n, x, t)`` with ``ub`` the
        :meth:`boundary_state`, broadcast to the shape of ``u``.
        """
        exterior = self._call_boundary_state(name, u, n, x, t)
        return self._call_numerical_flux(u, exterior, n, x, t)

    @_default
    def cell_speed(self, u, x, t):
        r"""A bound of the wave speed in any direction: ``[...]``.

        Default: ``sqrt(D)`` times the largest ``max_speed(u, e_d, x, t)``
        over the coordinate directions ``e_d`` (passed as ``[*points, D]``,
        broadcast views of one small tensor).

        With shock capturing the law differentiates the wave speed at the cell
        points (twice in a double backward), through ``cell_speed`` unless the
        class overrides the private ``_av_wave_speed``: a law should then
        not use a norm that is not differentiable at zero (``|v|`` at ``v =
        0`` gives NaN gradients), see
        :class:`~tensormesh.dg.ArtificialViscosity`.
        """
        dim = x.shape[-1]
        eye = torch.eye(dim, dtype=x.dtype, device=x.device)
        speeds = [self._call_max_speed(u, eye[d].expand(x.shape), x, t) for d in range(dim)]
        return math.sqrt(dim) * torch.stack(speeds).amax(0)

    @_default
    def viscous_flux(self, u, grad_u, x, t):
        r"""The viscous flux ``G(u, ∇u)``: ``u [..., C]``, ``grad_u [..., C, D]`` → ``[..., C, D]`` (full shape).

        Overriding it gives the law viscous terms (:attr:`has_viscous`); the
        default raises :class:`NotImplementedError`.
        """
        raise NotImplementedError(f"{type(self).__name__}.viscous_flux is not implemented")

    @_default
    def viscous_boundary_state(self, name, u, n, x, t):
        r"""The state ``u_b`` the viscous terms see on the boundary group ``name``: ``[..., C]``.

        It enters the jump ``u − u_b`` of the liftings and the boundary
        viscous flux, broadcast to the shape of ``u``. Default:
        :meth:`boundary_state` (a Dirichlet condition with the exterior
        state). Return ``u`` itself for a Neumann or Robin condition.
        """
        return self.boundary_state(name, u, n, x, t)

    @_default
    def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
        r"""The viscous flux ``G · n`` into the boundary facet on the group ``name``: ``[..., C]``.

        ``u`` is the interior state, ``ub`` the viscous boundary state
        (broadcast to the shape of ``u``) and ``grad_u`` the lifted interior
        gradient ``∇u⁻ + η r_f``. Default: ``viscous_flux(ub, grad_u, x, t) ·
        n``; a flux condition (Neumann, Robin) returns the prescribed flux.
        """
        return _dot_normal(self.viscous_flux(ub, grad_u, x, t), n)

    @_default
    def diffusivity(self, u, x, t):
        r"""A non-negative bound of the spectral radius of the diffusion matrix of ``G``: ``[...]``.

        The largest ``ν`` such that ``G`` acts like ``ν ∇u`` on some
        component. Required by :meth:`time_step` of a law with viscous terms.
        """
        raise NotImplementedError(f"{type(self).__name__}.diffusivity is not implemented")

    @_default
    def admissibility(self, u, x, t):
        r"""The quantities that must stay positive for ``u`` to be admissible: ``{name: [...]}``, or ``None``.

        A mapping from names (strings, in the order the check reports them) to
        tensors that broadcast to ``u.shape[:-1]``: the state ``u`` is
        admissible at a point when it is finite and every quantity is ``> 0``
        there (a density, a pressure, a water depth). Default ``None``: every
        finite state is admissible. :meth:`check_admissible` evaluates it once
        on the states of every point set the residual uses, concatenated
        (``u [..., N, C]`` at ``x [N, D]``: write it point by point);
        :meth:`time_step` checks its state with it first when the class
        overrides it.
        """
        return None

    # ------------------------------------------------------------------ #
    # private hooks of the viscous terms (for subclasses of the library)
    # ------------------------------------------------------------------ #
    def _viscous_context(self, u: torch.Tensor, t: torch.Tensor, uq: Optional[torch.Tensor] = None):
        r"""Data computed once per call from the state ``u [..., n_dofs, C]`` and the time.

        ``None`` without shock capturing; with it, the artificial viscosity
        ``ε`` ``[*batch, E]`` (after the sweeps, in the graph), from the state
        at the cell quadrature points ``uq [*batch, E, Q, C]`` when the caller
        has it (else evaluated once per call; ``uq`` is passed only to a law
        with shock capturing). Passed as ``context`` to the hooks below (see
        the developer notes of the class). It may use
        :meth:`lifted_gradient`, which does not compute a context, but must
        not call the residual methods or :meth:`time_step`, which would call
        it again.
        """
        if self.shock_capturing is None:
            return None
        return self._artificial_viscosity(self._cell_state(u) if uq is None else uq, t)

    def _context_epsilon(self, context) -> Optional[torch.Tensor]:
        """``ε [*batch, E]`` of a context of ``_viscous_context`` (``None`` without shock capturing)."""
        if self.shock_capturing is None:
            return None
        epsilon = context if isinstance(context, torch.Tensor) else getattr(context, "epsilon", None)
        if not isinstance(epsilon, torch.Tensor):
            raise TypeError(f"{type(self).__name__}._viscous_context of a law with shock capturing must return the "
                            f"artificial viscosity [*batch, E] (or an object whose attribute 'epsilon' it is), got "
                            f"{type(context).__name__}")
        return epsilon

    @_default
    def _av_wave_speed(self, u, x, t):
        r"""The wave speed of the scaling of the artificial viscosity at the cell points: ``cell_speed`` here.

        ``[...]``, broadcast to ``u.shape[:-1]``. Differentiated (twice in a
        double backward): the ready-made laws override it with versions that
        are smooth where ``cell_speed`` is not.
        """
        return self.cell_speed(u, x, t)

    def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
        r"""Every evaluation of the viscous flux inside the law: ``viscous_flux(u, grad_u, x, t)`` here.

        ``cells`` is ``None`` at the cell quadrature points and the ``[F]``
        cells of the side being evaluated at facet points (the minus cell on
        boundary facets); ``context`` is that of ``_viscous_context``.
        """
        return self.viscous_flux(u, grad_u, x, t)

    def _boundary_viscous_flux_at(self, name, u, ub, grad_u, n, x, t, cells, context):
        r"""Every evaluation of the boundary viscous flux: ``[..., C]``.

        ``boundary_viscous_flux(name, u, ub, grad_u, n, x, t)`` when the
        class overrides it, otherwise ``_viscous_flux_at(ub, grad_u, x, t,
        cells, context) · n``.
        """
        if self._overrides("boundary_viscous_flux"):
            return self.boundary_viscous_flux(name, u, ub, grad_u, n, x, t)
        return _dot_normal(self._call_viscous_flux(ub, grad_u, x, t, cells, context), n)

    @_default
    def _diffusivity_at(self, u, x, t, cells, context):
        r"""Every evaluation of the diffusivity inside the law: ``diffusivity(u, x, t)`` here.

        :meth:`time_step` accepts an override of this hook in place of
        ``diffusivity``.
        """
        return self.diffusivity(u, x, t)

    # ------------------------------------------------------------------ #
    # calling the user functions
    # ------------------------------------------------------------------ #
    def _overrides(self, name: str) -> bool:
        """Whether the class (not the instance) overrides the user function ``name``."""
        return not getattr(getattr(type(self), name, None), "_dg_default", False)

    def _real_result(self, method: str, result: torch.Tensor) -> None:
        if result.dtype == torch.bool or result.is_complex():
            raise TypeError(f"{type(self).__name__}.{method} must return a real numeric tensor, got {result.dtype}")

    def _full(self, method: str, result, target) -> torch.Tensor:
        target = tuple(target)
        if not isinstance(result, torch.Tensor) or tuple(result.shape) != target:
            got = list(result.shape) if isinstance(result, torch.Tensor) else type(result).__name__
            raise ValueError(f"{type(self).__name__}.{method} must return a tensor of shape {list(target)}, "
                             f"got {got}")
        self._real_result(method, result)
        return result if result.dtype == self.dtype else result.to(self.dtype)

    def _broadcast(self, method: str, result, target) -> torch.Tensor:
        target = torch.Size(target)
        if not isinstance(result, torch.Tensor):
            if isinstance(result, bool):
                raise TypeError(f"{type(self).__name__}.{method} must return a real numeric tensor, got a bool")
            if isinstance(result, numbers.Real):
                result = torch.as_tensor(result, dtype=self.dtype, device=self.device)
            else:
                raise ValueError(f"{type(self).__name__}.{method} must return a tensor that broadcasts to "
                                 f"{list(target)}, got {type(result).__name__}")
        self._real_result(method, result)
        try:
            fits = torch.broadcast_shapes(result.shape, target) == target
        except RuntimeError:
            fits = False
        if not fits:
            raise ValueError(f"{type(self).__name__}.{method} returned the shape {list(result.shape)}, which "
                             f"does not broadcast to {list(target)}")
        if result.dtype != self.dtype:
            result = result.to(self.dtype)
        return result.expand(target)

    def _call_flux(self, u, x, t):
        return self._full("flux", self.flux(u, x, t), tuple(u.shape) + (self.space.dim,))

    def _call_max_speed(self, u, n, x, t):
        return self._broadcast("max_speed", self.max_speed(u, n, x, t), u.shape[:-1])

    def _call_cell_speed(self, u, x, t):
        return self._broadcast("cell_speed", self.cell_speed(u, x, t), u.shape[:-1])

    def _call_numerical_flux(self, um, up, n, x, t):
        return self._full("numerical_flux", self.numerical_flux(um, up, n, x, t), um.shape)

    def _call_source(self, u, x, t):
        result = self.source(u, x, t)
        return None if result is None else self._broadcast("source", result, u.shape)

    def _call_boundary_state(self, name, u, n, x, t):
        return self._broadcast("boundary_state", self.boundary_state(name, u, n, x, t), u.shape)

    def _call_boundary_flux(self, name, u, n, x, t):
        return self._broadcast("boundary_flux", self.boundary_flux(name, u, n, x, t), u.shape)

    def _call_viscous_flux(self, u, grad_u, x, t, cells, context):
        return self._full("viscous_flux", self._viscous_flux_at(u, grad_u, x, t, cells, context), grad_u.shape)

    def _call_viscous_boundary_state(self, name, u, n, x, t):
        return self._broadcast("viscous_boundary_state", self.viscous_boundary_state(name, u, n, x, t), u.shape)

    def _call_boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t, cells, context):
        result = self._boundary_viscous_flux_at(name, u, ub, grad_u, n, x, t, cells, context)
        return self._broadcast("boundary_viscous_flux", result, u.shape)

    def _call_diffusivity(self, u, x, t, cells, context):
        return self._broadcast("diffusivity", self._diffusivity_at(u, x, t, cells, context), u.shape[:-1])

    def _call_av_wave_speed(self, u, x, t):
        return self._broadcast("_av_wave_speed", self._av_wave_speed(u, x, t), u.shape[:-1])

    def _call_admissibility(self, u, x, t) -> Dict[str, torch.Tensor]:
        """``admissibility(u, x, t)`` checked: ``{name: [*batch, *points]}`` (empty for ``None``)."""
        result = self.admissibility(u, x, t)
        if result is None:
            return {}
        if not isinstance(result, Mapping) or not all(isinstance(k, str) for k in result):
            raise TypeError(f"{type(self).__name__}.admissibility must return None or a mapping from names (str) to "
                            f"tensors, got {type(result).__name__}")
        return {name: self._broadcast(f"admissibility()[{name!r}]", value, u.shape[:-1])
                for name, value in result.items()}

    def _require_viscous(self, method: str) -> None:
        if not self.has_viscous:
            raise NotImplementedError(f"{type(self).__name__}.{method}: the law has no viscous terms (has_viscous is "
                                      f"False; override viscous_flux or give shock_capturing)")

    def _require_wave_speed(self) -> None:
        """With shock capturing: a wave speed for the scaling (``max_speed``, ``cell_speed`` or ``_av_wave_speed``)."""
        if self.shock_capturing is not None and not (self._overrides("_av_wave_speed")
                                                     or self._overrides("cell_speed")
                                                     or self._overrides("max_speed")):
            raise NotImplementedError(f"{type(self).__name__}: shock capturing scales the artificial viscosity with a "
                                      f"wave speed and needs max_speed or cell_speed")

    def _require_viscous_state(self) -> None:
        if self._boundary_names and not (self._overrides("viscous_boundary_state")
                                         or self._overrides("boundary_state")):
            raise NotImplementedError(f"{type(self).__name__}: the viscous terms (liftings, boundary viscous flux) of "
                                      f"the boundary groups {list(self._boundary_names)} need viscous_boundary_state "
                                      f"or boundary_state")

    def _require_diffusivity(self) -> None:
        if not (self._overrides("diffusivity") or self._overrides("_diffusivity_at")):
            raise NotImplementedError(f"{type(self).__name__}: time_step of a law with viscous terms needs "
                                      f"diffusivity")

    def _require_volume(self) -> None:
        if not self._overrides("flux"):
            raise NotImplementedError(f"{type(self).__name__}.flux is not implemented; the volume residual needs "
                                      f"the physical flux")

    def _require_facet(self) -> None:
        if not (self._overrides("numerical_flux") or (self._overrides("flux") and self._overrides("max_speed"))):
            raise NotImplementedError(f"{type(self).__name__}: the facet residual needs numerical_flux, or flux and "
                                      f"max_speed for the default Rusanov flux")
        if self._boundary_names and not (self._overrides("boundary_flux") or self._overrides("boundary_state")):
            raise NotImplementedError(f"{type(self).__name__}: the boundary groups {list(self._boundary_names)} need "
                                      f"boundary_flux or boundary_state")

    def _require_time_step(self) -> None:
        if not (self._overrides("max_speed") or self._overrides("cell_speed")):
            raise NotImplementedError(f"{type(self).__name__}: time_step needs max_speed or cell_speed")

    # ------------------------------------------------------------------ #
    # states and times
    # ------------------------------------------------------------------ #
    def _check_state(self, u, what: str = "u") -> torch.Tensor:
        shape = (self.n_dofs, self.components)
        if not isinstance(u, torch.Tensor):
            raise ValueError(f"{what} must be a tensor [..., n_dofs, C] = [..., {shape[0]}, {shape[1]}], got "
                             f"{type(u).__name__}")
        if u.dim() < 2 or tuple(u.shape[-2:]) != shape:
            raise ValueError(f"{what} must have the shape [..., n_dofs, C] = [..., {shape[0]}, {shape[1]}], got "
                             f"{list(u.shape)}")
        if not u.is_floating_point() or u.dtype != self.dtype:
            raise ValueError(f"{what} must be a real tensor in the law's precision {self.dtype}, got {u.dtype}")
        if u.device != self.device:
            raise ValueError(f"{what} is on {u.device}, the law on {self.device}")
        return u

    def _time(self, t) -> torch.Tensor:
        r"""``t`` as a 0-d tensor in the law's precision on its device, not detached."""
        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bool or t.is_complex():
                raise TypeError(f"t must be a real number or a real 0-d tensor, got a {t.dtype} tensor")
            if t.dim() != 0:
                raise ValueError(f"t must be a 0-d tensor, got the shape {list(t.shape)}")
            return t.to(dtype=self.dtype, device=self.device)
        if isinstance(t, bool) or not isinstance(t, numbers.Real):
            raise TypeError(f"t must be a real number or a real 0-d tensor, got {type(t).__name__}")
        return torch.tensor(float(t), dtype=self.dtype, device=self.device)

    def _call_fn(self, fn, x: torch.Tensor) -> torch.Tensor:
        """``fn(x)`` checked as ``[E, Q, C]`` (``[E, Q]`` for ``C = 1``), in the law's precision on its device."""
        out = fn(x)
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out)
        C = self.components
        head = tuple(x.shape[:-1])
        if C == 1 and tuple(out.shape) == head:
            out = out[..., None]
        if tuple(out.shape) != head + (C,) or out.is_complex():
            raise ValueError(f"fn must return a real tensor [E, Q, C] = {list(head + (C,))}"
                             f"{' (or [E, Q])' if C == 1 else ''}, got {list(out.shape)} ({out.dtype})")
        return out.to(dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ #
    # the residual
    # ------------------------------------------------------------------ #
    def _at_cells(self, u: torch.Tensor) -> torch.Tensor:
        """``[*batch, E, Q, C]``: the state at the quadrature points of the residual's cell rule."""
        return self.evaluator.value(u.movedim(-1, -2)).movedim(-3, -1)

    def _cell_state(self, u: torch.Tensor) -> torch.Tensor:
        r"""``_at_cells(u)``, evaluated once per viscous call (:meth:`_viscous_scope`) of a law with shock capturing.

        Inside such a call the values are kept in the entry of the call
        (``_Call.cells``, not in the memo, which the entries of other states
        share) until the call returns, so the artificial viscosity, the
        inviscid and the viscous cell terms and the time step share one
        evaluation; otherwise (no call in progress with the state ``u``, a
        call in progress in another grad or inference mode, such as a context
        that computes under :func:`torch.no_grad`, or no shock capturing) they
        are evaluated and not kept.
        """
        if self.shock_capturing is None:
            return self._at_cells(u)
        active = _VISCOUS_CALLS.get().get(id(self))
        if active is None or active.law is not self or active.u is not u or active.mode != _autograd_mode():
            return self._at_cells(u)
        if active.cells is None:
            active.cells = self._at_cells(u)
        return active.cells

    @staticmethod
    def _on_side(tr, ut: torch.Tensor, side: str) -> torch.Tensor:
        """``[*batch, F, Qf, C]`` from ``ut [*batch, C, n_dofs]``."""
        return tr.value(ut, side).movedim(-3, -1)

    def _with_flux(self) -> bool:
        """Whether a viscous law has the inviscid cell flux: it overrides ``flux``, or has no physical viscous flux."""
        return self._overrides("flux") or not self._has_physical_viscous()

    def _with_facet_flux(self) -> bool:
        """Whether a viscous law has the inviscid facet terms: it overrides ``flux`` or ``numerical_flux``, or has no
        physical viscous flux (shock capturing alone keeps the inviscid terms)."""
        return self._overrides("flux") or self._overrides("numerical_flux") or not self._has_physical_viscous()

    def volume_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The cell terms ``Σ_K ∫_K (F_c(u_h) · ∇φ_i + S_c(u_h) φ_i)``: ``[..., n_dofs, C]``.

        For a law with viscous terms, plus :meth:`viscous_volume_residual`
        (with shock capturing, the artificial term too); with a physical
        viscous flux its ``flux`` may be missing (the term is skipped),
        ``source`` is always included.

        Raises
        ------
        NotImplementedError
            If the class does not override ``flux`` (a law without a physical
            viscous flux), for a law with a physical viscous flux whose
            boundary groups have no viscous boundary state (see the class
            notes; unless the class overrides ``viscous_volume_residual``),
            and with shock capturing for a law without a wave speed.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        if not self.has_viscous:
            self._require_volume()
            u = self._check_state(u)
            t = self._time(t)
            if self._n_cells == 0:
                return u * 0
            return self._inviscid_cells(u, t, with_flux=True)
        if not self._has_physical_viscous():
            self._require_volume()                       # shock capturing alone: the inviscid terms stay required
        elif type(self).viscous_volume_residual is ConservationLaw.viscous_volume_residual:
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        with self._viscous_scope(u, t):
            r = self.viscous_volume_residual(u, t)
            if self._n_cells:
                inviscid = self._inviscid_cells(u, t, with_flux=self._with_flux())
                if inviscid is not None:
                    r = inviscid + r
            return r

    def _inviscid_cells(self, u: torch.Tensor, t: torch.Tensor, with_flux: bool) -> Optional[torch.Tensor]:
        """``∫ (F · ∇φ_i + S φ_i)`` (``F`` only ``with_flux``), ``[*batch, n_dofs, C]``; ``None`` without terms."""
        ev = self.evaluator
        uq = self._cell_state(u)                                          # [*batch, E, Q, C]
        x = ev.x
        flux = self._call_flux(uq, x, t) if with_flux else None           # [*batch, E, Q, C, D]
        source = self._call_source(uq, x, t)                              # [*batch, E, Q, C] or None
        del uq
        if flux is None and source is None:
            return None
        jxw = ev.JxW
        derivative = None if flux is None else (flux * jxw[..., None, None]).movedim(-2, -4)   # [*batch, C, E, Q, D]
        del flux
        value = None if source is None else (source * jxw[..., None]).movedim(-1, -3)
        del source
        return ev.load(value=value, derivative=derivative).movedim(-2, -1)

    def facet_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The facet terms, interior and boundary: ``[..., n_dofs, C]``.

        ``− Σ_f ∫_f F̂_c (φ_i⁻ − φ_i⁺) − Σ_groups Σ_f ∫_f B_c φ_i⁻``, plus
        :meth:`viscous_facet_residual` for a law with viscous terms (whose
        inviscid facet terms are skipped when it has a physical viscous flux
        and overrides neither ``flux`` nor ``numerical_flux``).

        Raises
        ------
        NotImplementedError
            If the class overrides neither ``numerical_flux`` nor ``flux`` and
            ``max_speed``, or has a boundary group but neither
            ``boundary_flux`` nor ``boundary_state`` (a law with a physical
            viscous flux that overrides neither ``flux`` nor
            ``numerical_flux`` needs neither), for a law with a physical
            viscous flux whose boundary groups have no viscous boundary state
            (unless the class overrides ``viscous_facet_residual``), and with
            shock capturing for a law without a wave speed.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        if not self.has_viscous:
            self._require_facet()
            u = self._check_state(u)
            t = self._time(t)
            return self._inviscid_facets(u, t)
        inviscid = self._with_facet_flux()
        if inviscid:
            self._require_facet()
        if self._has_physical_viscous() and type(self).viscous_facet_residual is ConservationLaw.viscous_facet_residual:
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        with self._viscous_scope(u, t):
            r = self.viscous_facet_residual(u, t)
            if inviscid:
                r = self._inviscid_facets(u, t) + r
            return r

    def _inviscid_facets(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The inviscid facet terms ``[*batch, n_dofs, C]`` (numerical and boundary fluxes)."""
        ut = u.movedim(-1, -2)                                            # [*batch, C, n_dofs]
        r = None
        tr = self.interior
        if tr.facets.shape[0]:
            um, up = self._on_side(tr, ut, "minus"), self._on_side(tr, ut, "plus")
            fxw, n, x = tr.FxW, tr.normal, tr.x
            flux = self._call_numerical_flux(um, up, n, x, t)             # [*batch, F, Qf, C]
            del um, up
            w = (flux * fxw[..., None]).movedim(-1, -3)                   # [*batch, C, F, Qf]
            del flux
            r = tr.load("plus", value=w) - tr.load("minus", value=w)
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue                                                  # no call for an empty group
            um = self._on_side(trb, ut, "minus")
            fxw, n, x = trb.FxW, trb.normal, trb.x
            flux = self._call_boundary_flux(name, um, n, x, t)
            del um
            part = trb.load("minus", value=(flux * fxw[..., None]).movedim(-1, -3))
            r = -part if r is None else r - part
        if r is None:                                                     # no facet at all
            return u * 0
        return r.movedim(-2, -1)

    def residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""``volume_residual(u, t) + facet_residual(u, t)``: ``R(u, t)``, ``[..., n_dofs, C]``.

        For a law with viscous terms whose class overrides none of
        :meth:`volume_residual`, :meth:`facet_residual`,
        :meth:`viscous_volume_residual` and :meth:`viscous_facet_residual`,
        a fused path computes the traces, the jumps, the boundary states and
        the liftings once, the cell terms through one ``load`` and the facet
        terms through one ``load`` per side; it agrees with the sum to
        round-off.

        Raises
        ------
        NotImplementedError
            As :meth:`volume_residual` and :meth:`facet_residual` (checked on
            the class before anything is computed, for the methods the class
            does not replace).
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        if not self.has_viscous:
            if type(self).volume_residual is ConservationLaw.volume_residual:
                self._require_volume()
            if type(self).facet_residual is ConservationLaw.facet_residual:
                self._require_facet()
            return self.volume_residual(u, t) + self.facet_residual(u, t)
        cls = type(self)
        fused = all(getattr(cls, name) is getattr(ConservationLaw, name)
                    for name in ("volume_residual", "facet_residual", "viscous_volume_residual",
                                 "viscous_facet_residual"))
        base = ConservationLaw
        physical = self._has_physical_viscous()
        if not physical and cls.volume_residual is base.volume_residual:
            self._require_volume()                       # shock capturing alone: the inviscid terms stay required
        if cls.facet_residual is base.facet_residual and self._with_facet_flux():
            self._require_facet()
        runs_viscous = ((cls.volume_residual is base.volume_residual
                         and cls.viscous_volume_residual is base.viscous_volume_residual)
                        or (cls.facet_residual is base.facet_residual
                            and cls.viscous_facet_residual is base.viscous_facet_residual))
        if physical and runs_viscous:
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        # with shock capturing the fused path evaluates the state at the cell points first: the artificial
        # viscosity of the context and the cell terms share it
        uq = self._at_cells(u) if fused and self.shock_capturing is not None else None
        with self._viscous_scope(u, t, uq) as context:
            if fused:
                return self._fused_residual(u, t, context)
            return self.volume_residual(u, t) + self.facet_residual(u, t)

    def rhs(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""``mass_inverse(residual(u, t))``, the time derivative of the state: ``[..., n_dofs, C]``.

        Examples
        --------
        .. code-block:: python

            from tensormesh.ode import SSPRK3

            stepper = SSPRK3(lambda t, u: law.rhs(u, t))
            u = stepper.step(t, u, law.time_step(u, t))
        """
        if not self.has_viscous:
            return self.mass_inverse(self.residual(u, t))
        with self._viscous_scope(u, t, context=False):                     # one inverse mass factor per call
            return self.mass_inverse(self.residual(u, t))

    # ------------------------------------------------------------------ #
    # the convective and the diffusive part (implicit-explicit schemes)
    # ------------------------------------------------------------------ #
    def convective_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The convective terms and the source, ``R_c(u, t)``: ``[..., n_dofs, C]``.

        The cell terms ``Σ_K ∫_K (F_c(u_h) · ∇φ_i + S_c(u_h) φ_i)`` and the
        facet terms ``− Σ_f ∫_f F̂_c (φ_i⁻ − φ_i⁺) − Σ_groups Σ_f ∫_f B_c
        φ_i⁻``: :meth:`residual` without the viscous terms, so that
        ``residual = convective_residual + diffusive_residual`` to round-off
        (for a law without viscous terms it is :meth:`residual`, bitwise).
        The source is here, with the explicit part of an implicit-explicit
        scheme; the flux and the facet fluxes are skipped as in
        :meth:`residual` (a law with a physical viscous flux that overrides
        neither ``flux`` nor ``numerical_flux`` has only its source here).

        Raises
        ------
        NotImplementedError
            For a class that overrides :meth:`residual`,
            :meth:`volume_residual` or :meth:`facet_residual` (the split
            does not know its terms), and as :meth:`volume_residual` and
            :meth:`facet_residual` for the convective terms.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_split("convective_residual")
        viscous = self.has_viscous
        with_flux = not viscous or self._with_flux()
        facet = not viscous or self._with_facet_flux()
        if with_flux:
            self._require_volume()
        if facet:
            self._require_facet()
        u = self._check_state(u)
        t = self._time(t)
        r = self._inviscid_cells(u, t, with_flux=with_flux) if self._n_cells else None
        if facet:
            f = self._inviscid_facets(u, t)
            r = f if r is None else r + f
        return u * 0 if r is None else r

    def diffusive_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The viscous terms, ``R_d(u, t)``: ``[..., n_dofs, C]``, zero for a law without viscous terms.

        :meth:`viscous_volume_residual` plus :meth:`viscous_facet_residual`
        (BR2; with shock capturing the artificial viscosity too), with the
        traces, the jumps, the boundary states and the liftings computed
        once when the class overrides neither; ``residual =
        convective_residual + diffusive_residual`` to round-off. For
        :class:`~tensormesh.dg.LinearAdvection` it is affine in ``u``,
        ``R_d(u, t) = A u + g(t)``, with the Dirichlet data in ``g``
        (see :class:`~tensormesh.dg.ImplicitDiffusion`).

        Raises
        ------
        NotImplementedError
            For a class that overrides :meth:`residual`,
            :meth:`volume_residual` or :meth:`facet_residual`, and as
            :meth:`viscous_volume_residual` and
            :meth:`viscous_facet_residual` for a law with viscous terms.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_split("diffusive_residual")
        if not self.has_viscous:
            u = self._check_state(u)
            self._time(t)
            return u * 0
        cls, base = type(self), ConservationLaw
        fused = (cls.viscous_volume_residual is base.viscous_volume_residual
                 and cls.viscous_facet_residual is base.viscous_facet_residual)
        if fused and self._has_physical_viscous():
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        uq = self._at_cells(u) if fused and self.shock_capturing is not None else None
        with self._viscous_scope(u, t, uq) as context:
            if not fused:
                return self.viscous_volume_residual(u, t) + self.viscous_facet_residual(u, t)
            if self._n_cells == 0:
                return u * 0
            ut = u.movedim(-1, -2)                                         # [*batch, C, n_dofs]
            interior, groups = self._viscous_facets(u, t, ut, inviscid=False, boundary=self._has_physical_viscous())
            lifting = self._global_lifting(interior, groups, tuple(u.shape[:-2]))
            r = self._facet_terms(ut, t, context, interior, groups, inviscid=False)
            del interior, groups                                           # before the cell terms
            cells = self._cell_terms(u, t, ut, lifting, context, inviscid=False, source=False)
            del lifting
            if cells is None or r is None:
                r = cells if r is None else r
                return u * 0 if r is None else r.movedim(-2, -1)
            return (cells + r).movedim(-2, -1)

    def convective_rhs(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""``mass_inverse(convective_residual(u, t))``: the explicit part of an implicit-explicit scheme.

        Examples
        --------
        .. code-block:: python

            import tensormesh.dg
            from tensormesh.ode import ARS222

            stepper = ARS222(lambda t, u: law.convective_rhs(u, t), tensormesh.dg.ImplicitDiffusion(law))
        """
        return self.mass_inverse(self.convective_residual(u, t))

    def diffusive_rhs(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""``mass_inverse(diffusive_residual(u, t))``: ``rhs(u, t) - convective_rhs(u, t)`` to round-off."""
        if not self.has_viscous:
            return self.mass_inverse(self.diffusive_residual(u, t))
        with self._viscous_scope(u, t, context=False):                     # one inverse mass factor per call
            return self.mass_inverse(self.diffusive_residual(u, t))

    def _require_split(self, method: str) -> None:
        cls, base = type(self), ConservationLaw
        names = [name for name in ("residual", "volume_residual", "facet_residual")
                 if getattr(cls, name) is not getattr(base, name)]
        if names:
            raise NotImplementedError(f"{cls.__name__}.{method}: the class overrides {', '.join(names)}, so the split "
                                      f"into convective and diffusive terms does not know its terms")

    # ------------------------------------------------------------------ #
    # viscous terms (BR2)
    # ------------------------------------------------------------------ #
    def viscous_volume_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The viscous cell terms ``− Σ_K ∫_K G_c(u_h, ∇_h u_h + L) · ∇φ_i``: ``[..., n_dofs, C]``.

        ``L`` is the global lifting of the jumps (:meth:`lifted_gradient`).
        With shock capturing, plus the artificial term ``− Σ_K ε_K ∫_K
        (∇_h u_h + L_int)_c · ∇φ_i`` with the lifting of the interior facets
        only.

        Raises
        ------
        NotImplementedError
            For a law without viscous terms, for a boundary group without a
            viscous boundary state (a law with a physical viscous flux, see
            the class notes), and with shock capturing for a law without a
            wave speed.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_viscous("viscous_volume_residual")
        physical = self._has_physical_viscous()
        if physical:
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        with self._viscous_scope(u, t) as context:
            if self._n_cells == 0:
                return u * 0
            ut = u.movedim(-1, -2)
            interior, groups = self._viscous_facets(u, t, ut, inviscid=False, boundary=physical)
            lifting = self._global_lifting(interior, groups, tuple(u.shape[:-2]))
            del interior, groups
            r = self._cell_terms(u, t, ut, lifting, context, inviscid=False, source=False)
            return u * 0 if r is None else r.movedim(-2, -1)

    def viscous_facet_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The viscous facet terms, interior and boundary: ``[..., n_dofs, C]``.

        ``Σ_f ∫_f Ĝ_c (φ_i⁻ − φ_i⁺) + Σ_groups Σ_f ∫_f B^v_c φ_i⁻`` with ``Ĝ =
        ½ [G(u⁻, ∇u⁻ + η r_f⁻) + G(u⁺, ∇u⁺ + η r_f⁺)] · n`` (the gradients and
        local liftings of each side at the facet points) and ``B^v =
        boundary_viscous_flux(name, u⁻, u_b, ∇u⁻ + η r_f, n, x, t)``. With
        shock capturing, plus ``½ (ε⁻ (∇u⁻ + η r_f⁻) + ε⁺ (∇u⁺ + η r_f⁺)) · n``
        on the interior facets (each side with its own ``ε``) and nothing on
        the boundary.

        Raises
        ------
        NotImplementedError
            For a law without viscous terms, for a boundary group without a
            viscous boundary state (a law with a physical viscous flux, see
            the class notes), and with shock capturing for a law without a
            wave speed.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_viscous("viscous_facet_residual")
        physical = self._has_physical_viscous()
        if physical:
            self._require_viscous_state()
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        with self._viscous_scope(u, t) as context:
            ut = u.movedim(-1, -2)
            interior, groups = self._viscous_facets(u, t, ut, inviscid=False, boundary=physical)
            r = self._facet_terms(ut, t, context, interior, groups, inviscid=False)
            return u * 0 if r is None else r.movedim(-2, -1)

    def lifted_gradient(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""``∇_h u_h + L`` at the cell quadrature points of the residual: ``[..., E, Q, C, D]``.

        The gradient of the first scheme of Bassi and Rebay (the broken
        gradient plus the global lifting of the jumps, with the viscous
        boundary state on the boundary): what the volume term of the viscous
        residual sees, and the gradient for diagnostics such as dissipation
        rates and enstrophy, which are biased when computed from ``∇_h u_h``
        alone. Available on any law (any degree, viscous or not) whose
        boundary groups have a viscous boundary state; ``t`` reaches the
        boundary states. It does not evaluate the artificial viscosity of
        shock capturing (nor ``_viscous_context``).

        Raises
        ------
        NotImplementedError
            For a boundary group whose class overrides neither
            ``viscous_boundary_state`` nor ``boundary_state``.
        ValueError
            For a state of the wrong shape, dtype or device.

        Examples
        --------
        .. code-block:: python

            g = law.lifted_gradient(u)                                  # [E, Q, C, D]
            dissipation = law.diffusion * (g ** 2).sum((-2, -1)).mul(law.evaluator.JxW).sum()   # ν ∫ |∇u|²
        """
        self._require_viscous_state()
        u = self._check_state(u)
        t = self._time(t)
        with self._viscous_scope(u, t, context=False):                     # no _viscous_context: not used here
            ut = u.movedim(-1, -2)
            if self._n_cells == 0:
                return self.evaluator.grad(ut).movedim(-4, -2)            # [*batch, 0, Q, C, D]
            interior, groups = self._viscous_facets(u, t, ut, inviscid=False, boundary=True)
            lifting = self._global_lifting(interior, groups, tuple(u.shape[:-2]))
            del interior, groups
            return self._lifted_cell_gradient(ut, lifting)

    @contextlib.contextmanager
    def _viscous_scope(self, u: torch.Tensor, t: torch.Tensor, uq: Optional[torch.Tensor] = None,
                       context: bool = True):
        r"""The call in progress: its context (``_viscous_context``, computed once) and its memo.

        A method called from another one with the same state and time tensors
        (the objects the outer call checked and converted) in the same grad
        and inference mode joins the call of the outer method: it receives the
        context of the outer call instead of a second evaluation, and shares
        one inverse mass factor (:meth:`_inverse_mass_factor`). A method with
        another state or time, or in another mode (:meth:`time_step`, which
        runs under :func:`torch.no_grad`, inside a grad-enabled call), makes its
        own entry, which shares the memo (keyed by mode), until it returns.
        With ``context=False`` (:meth:`lifted_gradient`, :meth:`rhs`) the entry
        is joined or made without computing the context; a method of the call
        that needs it computes it later. ``uq`` (the state at the cell points
        of a law with shock capturing, when the caller has it) is kept in the
        entry for :meth:`_cell_state` and passed on to
        ``_viscous_context``. The calls in progress are kept per thread
        (and per :mod:`contextvars` context), keyed by the law, never on the
        law itself; an entry holds its law and is closed, its fields released,
        when the method that made it returns, so a context copied during a
        call holds a dead entry afterwards.
        """
        calls = _VISCOUS_CALLS.get()
        active = calls.get(id(self))
        if active is not None and active.law is not self:
            active = None                                              # dead (from a context copied earlier)
        mode = _autograd_mode()
        if active is not None and active.u is u and active.t is t and active.mode == mode:
            if uq is not None and active.cells is None:
                active.cells = uq
            if context and active.context is _PENDING:
                active.context = self._entry_context(active)
            yield active.context if context else None
            return
        entry = _Call(self, u, t, {} if active is None else active.memo, uq, mode)
        token = _VISCOUS_CALLS.set({**calls, id(self): entry})
        try:
            if context:
                entry.context = self._entry_context(entry)
            yield entry.context if context else None
        finally:
            _VISCOUS_CALLS.reset(token)
            entry.close()

    def _entry_context(self, entry: "_Call"):
        """``_viscous_context`` of a call entry, given its cell values ``uq`` when it has them (shock capturing)."""
        if entry.cells is None:
            return self._viscous_context(entry.u, entry.t)
        return self._viscous_context(entry.u, entry.t, uq=entry.cells)

    def _inverse_mass_factor(self):
        r"""``_mass_factor(inverse=True)``, computed once per viscous call and mode.

        Inside a call (:meth:`_viscous_scope`) the factor is kept until the
        call returns, so the liftings of all sides and the inverse mass of
        :meth:`rhs` use one factor also when the law caches nothing between
        calls (points that require grad, inference points). It is kept per
        grad mode, inference mode and ``points.requires_grad``, and served
        only for the points tensor (and its version) it was computed from, so
        a nested call under :func:`torch.no_grad` or
        :func:`torch.inference_mode`, points that start to require grad, or
        new points never receive a detached or stale factor.
        """
        active = _VISCOUS_CALLS.get().get(id(self))
        memo = active.memo if active is not None and active.law is self else None
        if memo is None:
            return self._mass_factor(inverse=True)
        points = self.evaluator.points
        key = (torch.is_grad_enabled(), torch.is_inference_mode_enabled(), points.requires_grad)
        version = _version_counter(points)                                 # None for inference points: identity
        entry = memo.get(key)
        if entry is None or entry[0] is not points or entry[1] != version:
            entry = memo[key] = (points, version, self._mass_factor(inverse=True))
        return entry[2]

    def _fused_residual(self, u: torch.Tensor, t: torch.Tensor, context) -> torch.Tensor:
        """``R(u, t)`` of a viscous law with the traces, jumps, boundary states and liftings computed once."""
        if self._n_cells == 0:
            return u * 0
        inviscid = self._with_flux()                                       # the cell flux
        numerical = self._with_facet_flux()                                # the facet fluxes
        ut = u.movedim(-1, -2)                                             # [*batch, C, n_dofs]
        interior, groups = self._viscous_facets(u, t, ut, inviscid=numerical, boundary=self._has_physical_viscous())
        lifting = self._global_lifting(interior, groups, tuple(u.shape[:-2]))
        r = self._facet_terms(ut, t, context, interior, groups, inviscid=numerical)
        del interior, groups                                               # before the cell terms
        cells = self._cell_terms(u, t, ut, lifting, context, inviscid=inviscid, source=True)
        del lifting
        if cells is None or r is None:
            r = cells if r is None else r
            return u * 0 if r is None else r.movedim(-2, -1)
        return (cells + r).movedim(-2, -1)

    def _viscous_facets(self, u: torch.Tensor, t: torch.Tensor, ut: torch.Tensor, inviscid: bool, boundary: bool):
        r"""Traces, jumps, boundary states and projected jumps of every facet, once per call.

        Returns ``(interior, groups)``: ``interior`` is ``None`` without
        interior facets, else ``(um, up, a_minus, a_plus)`` with the traces
        ``[*batch, F, Qf, C]`` and the projected jumps ``a^s = (Φ^s)^T W``
        (:meth:`_weighted_jump`) of each side, ``[*batch, F, nb, X]``;
        ``groups`` lists ``(name, trace, um, ub, exterior, a)`` for every
        boundary group with facets. With ``boundary`` (the boundary liftings
        and the boundary viscous flux are wanted), ``ub`` is the viscous
        boundary state (broadcast to the shape of ``um``), ``a`` the projected
        jump ``u − u_b`` and ``exterior`` the inviscid exterior state when it
        is the same call (``inviscid`` terms, and the class overrides neither
        ``viscous_boundary_state`` nor ``boundary_flux``), else ``None``;
        without ``boundary`` all three are ``None`` and no boundary state is
        evaluated.
        """
        interior = None
        tr = self.interior
        if tr.facets.shape[0]:
            um, up = self._on_side(tr, ut, "minus"), self._on_side(tr, ut, "plus")
            jump = self._weighted_jump(tr, um - up)
            interior = (um, up, self._facet_product(tr, "minus", jump, transpose=True),
                        self._facet_product(tr, "plus", jump, transpose=True))
            del jump
        share = (boundary and inviscid
                 and not (self._overrides("viscous_boundary_state") or self._overrides("boundary_flux")))
        groups = []
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue                                                   # no call for an empty group
            um = self._on_side(trb, ut, "minus")
            exterior = ub = a = None
            if boundary:
                n, x = trb.normal, trb.x
                if share:
                    exterior = ub = self._call_boundary_state(name, um, n, x, t)
                else:
                    ub = self._call_viscous_boundary_state(name, um, n, x, t)
                a = self._facet_product(trb, "minus", self._weighted_jump(trb, um - ub), transpose=True)
            groups.append((name, trb, um, ub, exterior, a))
        return interior, groups

    def _weighted_jump(self, tr, jump: torch.Tensor) -> torch.Tensor:
        r"""The data of the liftings of a jump ``[*batch, F, Qf, C]``.

        ``j FxW`` ``[*batch, F, Qf, C]`` on meshes of order 1 (the normal,
        constant per facet, is applied later), ``(j ⊗ n) FxW`` flattened to
        ``[*batch, F, Qf, C D]`` on curved meshes.
        """
        fxw = tr.FxW
        if self._affine:
            return jump * fxw[..., None]
        return (jump[..., None] * (tr.normal * fxw[..., None])[..., None, :]).flatten(-2)

    @staticmethod
    def _facet_product(tr, side: str, data: torch.Tensor, transpose: bool) -> torch.Tensor:
        r"""Per facet ``f``, ``Φ_f^T data_f`` (``transpose``) or ``Φ_f data_f``, ``Φ_f`` its table row on ``side``.

        ``Φ_f [Qf, nb]`` is the reference value table of the trace at the
        facet's code (embedding or rank of the opposite vertex); ``data`` is
        ``[*batch, F, Qf, X]`` (``transpose``) or ``[*batch, F, nb, X]``. The
        facets are grouped by code with the trace's plan of ``side``, as in
        its contractions, so no per-facet table is formed.
        """
        table = tr._working()["value"]                                     # [G, Qf, nb]
        if transpose:
            table = table.transpose(-1, -2)
        _, groups, reorder = tr._plans[f"dofs_{side}"]
        if len(groups) <= 1:
            return _left_multiply(table[groups[0][0] if groups else 0], data)
        axis = data.dim() - 3
        if reorder:
            data = data.index_select(axis, tr._buffers[f"_dofs_{side}_order"])
        out = torch.cat([_left_multiply(table[code], data.narrow(axis, start, stop - start))
                         for code, start, stop in groups], dim=axis)
        if reorder:
            out = out.index_select(axis, tr._buffers[f"_dofs_{side}_inverse"])
        return out

    def _cells_value(self, coefficients: torch.Tensor, cells: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""Values ``[*batch, E', Q, C, D]`` at the cell points of the coefficients ``[*batch, E', nb, C, D]``.

        ``E' = E`` (all cells, in order; grouped by table row with the plan
        of the residual's evaluator) or the cells listed in ``cells``
        (grouped by table row here).
        """
        data = coefficients.flatten(-2)                                     # [*batch, E', nb, C D]
        ev = self.evaluator
        table = ev._working()["value"]                                     # [G, Q, nb]
        axis = data.dim() - 3
        if table.shape[0] == 1:
            out = _left_multiply(table[0], data)
        elif cells is None:
            _, groups, reorder = ev._plans["cells"]
            if len(groups) <= 1:
                out = _left_multiply(table[groups[0][0] if groups else 0], data)
            else:
                if reorder:
                    data = data.index_select(axis, ev._buffers["_cells_order"])
                out = torch.cat([_left_multiply(table[code], data.narrow(axis, start, stop - start))
                                 for code, start, stop in groups], dim=axis)
                if reorder:
                    out = out.index_select(axis, ev._buffers["_cells_inverse"])
        else:                                                              # a subset in a sorted frame
            order, counts, inverse = self._subset_plan(cells, table.shape[0])
            data = data.index_select(axis, order)
            pieces, start = [], 0
            for code, count in enumerate(counts):
                if count:
                    pieces.append(_left_multiply(table[code], data.narrow(axis, start, count)))
                    start += count
            out = torch.cat(pieces, dim=axis) if pieces else _left_multiply(table[0], data)
            out = out.index_select(axis, inverse)
        return out.unflatten(-1, tuple(coefficients.shape[-2:]))

    def _subset_plan(self, cells: torch.Tensor, rows: int):
        r"""``(order, counts, inverse)``: the cells ``cells`` grouped by table row (``rows`` rows), and back.

        Built on the CPU, as :meth:`_neighbour_table` is (``bincount`` and
        ``index_put`` need no deterministic CUDA kernels then), and moved to
        the law's device; ``counts`` is a list (the sizes of the groups), so
        building the plan synchronises with the host once. It is kept for the
        last ``cells`` tensor seen (the boundary-lifting cells of
        :meth:`_boundary_layout`, one cached tensor), so the residual does not
        synchronise per call.
        """
        key = ("subset plan", self.device)
        entry = self._space_tables.get(key)
        if entry is not None and entry[0] is cells:
            return entry[1:]
        with torch.inference_mode(False):                                  # indices autograd may save later
            codes = self.evaluator.cell_perm[cells].detach().cpu()
            order = torch.argsort(codes, stable=True)
            counts = torch.bincount(codes, minlength=rows).tolist()
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.shape[0])
            order, inverse = order.to(self.device), inverse.to(self.device)
        self._space_tables[key] = (cells, order, counts, inverse)
        return order, counts, inverse

    def _global_lifting(self, interior, groups, lead: Tuple[int, ...]):
        r"""The global lifting ``L = L_int + L_bnd`` in two parts: ``(L_int, L_bnd, cells)``.

        ``L_int`` ``[*batch, E, nb, C, D]`` holds the coefficients of the
        liftings of the interior facets (zero without them); ``L_bnd``
        ``[*batch, E_b, nb, C, D]`` those of the boundary facets (jump ``u −
        u_b`` with the viscous boundary state), for the ``E_b`` cells with a
        boundary facet listed (ascending) in ``cells`` ``[E_b]``, or ``None``
        when no boundary lifting was formed (no boundary facet, or the
        boundary states were not evaluated). The projected jumps of each side
        are multiplied by ``−α n_f`` (``α = ½`` interior, ``1`` boundary) per
        facet before they are scattered into the cells, then the mass inverse
        is applied per component. ``L_int.index_add(-4, cells, L_bnd)`` is
        ``L``.
        """
        E, nb, C, D = self._n_cells, self.space.nb, self.components, self.space.dim
        lead = tuple(lead)
        axis = len(lead)

        def projected(tr, side, a, alpha):                                 # [*batch, F, nb, C, D]
            if self._affine:
                return a[..., None] * (tr.normal[:, 0] * -alpha)[:, None, None, :]
            return (a * -alpha).unflatten(-1, (C, D))

        if interior is None:
            L_int = torch.zeros(lead + (E, nb, C, D), dtype=self.dtype, device=self.device)
        else:
            tr = self.interior
            rhs = None
            for side, a in (("minus", interior[2]), ("plus", interior[3])):
                source = projected(tr, side, a, 0.5)
                rhs = (source.new_zeros(lead + (E, nb, C, D)) if rhs is None else rhs).index_add(
                    axis, tr.cells(side), source)
                del source
            factor, scale = self._inverse_mass_factor()
            blocks = rhs.reshape(lead + (E, nb, C * D))
            del rhs
            L_int = _left_multiply(factor, blocks) if scale is not None else torch.matmul(factor, blocks)
            del blocks
            if scale is not None:
                L_int = L_int * scale[:, None, None]
            L_int = L_int.reshape(lead + (E, nb, C, D))
        parts = [(name, trb, a) for name, trb, _, _, _, a in groups if a is not None]
        if not parts:
            return L_int, None, None
        cells, slot = self._boundary_layout(tuple((name, trb) for name, trb, _ in parts))
        rhs, start = None, 0
        for _, trb, a in parts:
            count = trb.facets.shape[0]
            source = projected(trb, "minus", a, 1.0)
            rhs = (source.new_zeros(lead + (cells.shape[0], nb, C, D)) if rhs is None else rhs).index_add(
                axis, slot[start:start + count], source)
            start += count
            del source
        factor, scale = self._inverse_mass_factor()
        blocks = rhs.reshape(lead + (cells.shape[0], nb, C * D))
        if self._affine:
            L_bnd = _left_multiply(factor, blocks) * scale[cells][:, None, None]
        else:
            L_bnd = torch.matmul(factor[cells], blocks)
        return L_int, L_bnd.reshape(lead + (cells.shape[0], nb, C, D)), cells

    def _boundary_layout(self, groups) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""``(cells, slot)`` of the boundary liftings of ``groups`` (``(name, trace)`` pairs, in this order).

        ``cells`` are the cells with a facet in these groups, ascending, and
        ``slot`` the position in ``cells`` of the minus cell of every facet
        (the groups' facets concatenated). They depend on the topology only:
        built once per device and set of groups, on the CPU as
        :meth:`_subset_plan` (one host synchronisation), and dropped by casts,
        moves and copies.
        """
        key = ("boundary layout", tuple(name for name, _ in groups), self.device)
        entry = self._space_tables.get(key)
        if entry is None:
            with torch.inference_mode(False):                              # indices autograd may save later
                minus = torch.cat([trb.cells("minus").detach().cpu() for _, trb in groups])
                cells, slot = torch.unique(minus, return_inverse=True)
                entry = (cells.to(self.device), slot.to(self.device))
            self._space_tables[key] = entry
        return entry

    def _lifted_cell_gradient(self, ut: torch.Tensor, lifting, boundary: bool = True) -> torch.Tensor:
        r"""``∇_h u + L_int`` (``+ L_bnd`` with ``boundary``) at the cell quadrature points: ``[*batch, E, Q, C, D]``.

        ``lifting`` is the result of :meth:`_global_lifting`; the boundary
        part is added to the coefficients of the cells that have a boundary
        facet before the values are taken.
        """
        L_int, L_bnd, cells = lifting
        L = L_int if not boundary or L_bnd is None else L_int.index_add(L_int.dim() - 4, cells, L_bnd)
        return self.evaluator.grad(ut).movedim(-4, -2) + self._cells_value(L)     # out of place (torch.func.vmap)

    def _add_boundary_lifting(self, grad: torch.Tensor, lifting) -> torch.Tensor:
        r"""``grad + L_bnd`` at the cell points of the cells with a boundary facet, out of place.

        ``grad`` is ``∇_h u + L_int`` ``[*batch, E, Q, C, D]``, which the
        artificial term keeps for its backward.
        """
        _, L_bnd, cells = lifting
        if L_bnd is None:
            return grad
        return grad.index_add(grad.dim() - 4, cells, self._cells_value(L_bnd, cells))

    def _local_lifting(self, tr, side: str, a: torch.Tensor, alpha: float, weight: float = 1.0) -> torch.Tensor:
        r"""``weight · r_f^s`` at the facet points of ``side``: ``[*batch, F, Qf, C, D]``.

        Right to left, ``−α Φ^s (M_{K^s}^{-1} a^s)`` from the projected jump
        ``a^s``: with ``M̂^{-1} / |det J|`` and the normal of the facet taken
        last on meshes of order 1, with the cached inverse mass matrix of each
        cell on curved meshes. ``weight`` (the penalty) multiplies the small
        coefficients, before the values are formed.
        """
        cells = tr.cells(side)
        factor, scale = self._inverse_mass_factor()
        if self._affine:
            b = _left_multiply(factor, a) * (scale[cells] * (-alpha * weight))[:, None, None]  # [*batch, F, nb, C]
            r = self._facet_product(tr, side, b, transpose=False)                     # [*batch, F, Qf, C]
            return r[..., None] * tr.normal[..., None, :]
        b = torch.matmul(factor[cells], a) * (-alpha * weight)                        # [*batch, F, nb, C D]
        r = self._facet_product(tr, side, b, transpose=False)
        return r.unflatten(-1, (self.components, self.space.dim))

    def _side_gradient(self, tr, side: str, ut: torch.Tensor, a: torch.Tensor, alpha: float) -> torch.Tensor:
        r"""``∇u^s + η r_f^s`` at the facet points of ``side``: ``[*batch, F, Qf, C, D]``."""
        lifting = self._local_lifting(tr, side, a, alpha, self.viscous_penalty)
        return tr.grad(ut, side).movedim(-4, -2) + lifting

    def _side_normal_gradient(self, tr, side: str, ut: torch.Tensor, a: torch.Tensor, alpha: float) -> torch.Tensor:
        r"""``(∇u^s + η r_f^s) · n`` at the facet points of ``side``: ``[*batch, F, Qf, C]``.

        On meshes of order 1 the local lifting is ``r ⊗ n`` with the unit
        normal of the facet, so its normal part is ``r`` itself and no ``[F,
        Qf, C, D]`` lifting is formed.
        """
        normal = _dot_normal(tr.grad(ut, side).movedim(-4, -2), tr.normal)            # [*batch, F, Qf, C]
        eta = self.viscous_penalty
        if self._affine:
            cells = tr.cells(side)
            factor, scale = self._inverse_mass_factor()
            b = _left_multiply(factor, a) * (scale[cells] * (-alpha * eta))[:, None, None]    # [*batch, F, nb, C]
            return normal + self._facet_product(tr, side, b, transpose=False)          # out of place (torch.func)
        return normal + _dot_normal(self._local_lifting(tr, side, a, alpha, eta), tr.normal)

    def _side_viscous_terms(self, tr, side: str, ut, us, a, alpha: float, t, context, epsilon, physical: bool):
        r"""On one side of the interior facets: ``(G(u^s, ∇u^s + η r_f^s) + ε^s (∇u^s + η r_f^s)) · n``.

        ``[*batch, F, Qf, C]``: the physical viscous flux when ``physical``,
        and the artificial one with the ``ε`` of the cells of ``side``.
        """
        cells = tr.cells(side)
        eps = epsilon.index_select(-1, cells)[..., None, None]                          # [*batch, F, 1, 1]
        if not physical:
            return eps * self._side_normal_gradient(tr, side, ut, a, alpha)
        grad = self._side_gradient(tr, side, ut, a, alpha)
        n = tr.normal
        flux = _dot_normal(self._call_viscous_flux(us, grad, tr.x, t, cells, context), n)
        return flux + eps * _dot_normal(grad, n)

    def _side_viscous_flux(self, tr, side: str, ut, us, a, alpha: float, t, context, name=None, ub=None):
        r"""On one side of the facets of ``tr``: ``G(u^s, ∇u^s + η r_f^s) · n`` (interior, no ``name``) or ``B^v``.

        ``[*batch, F, Qf, C]``; the viscous flux sees the cells of ``side``.
        """
        grad = self._side_gradient(tr, side, ut, a, alpha)
        n, x, cells = tr.normal, tr.x, tr.cells(side)
        if name is None:
            return _dot_normal(self._call_viscous_flux(us, grad, x, t, cells, context), n)
        return self._call_boundary_viscous_flux(name, us, ub, grad, n, x, t, cells, context)

    def _facet_terms(self, ut, t, context, interior, groups, inviscid: bool) -> Optional[torch.Tensor]:
        r"""``[*batch, C, n_dofs]``: the facet terms, ``F̂ − Ĝ`` on interior facets and ``−(B − B^v)`` on the boundary.

        Without ``inviscid`` terms only the viscous ones, which need the
        physical viscous flux (:meth:`_has_physical_viscous`; ``B^v`` also
        the boundary states, see :meth:`_viscous_facets`) or shock capturing
        (whose term ``½ (ε⁻ (∇u⁻ + η r_f⁻) + ε⁺ (∇u⁺ + η r_f⁺)) · n`` joins
        ``Ĝ`` on the interior facets; nothing on the boundary). The minus and
        plus sides of the interior facets are processed one after the other,
        and each side's terms go through one ``load``. ``None`` without terms.
        """
        physical = self._has_physical_viscous()
        epsilon = self._context_epsilon(context)
        r = None
        if interior is not None:
            tr = self.interior
            um, up, a_minus, a_plus = interior
            w = None
            if epsilon is not None:
                g = self._side_viscous_terms(tr, "minus", ut, um, a_minus, 0.5, t, context, epsilon, physical)
                g = g + self._side_viscous_terms(tr, "plus", ut, up, a_plus, 0.5, t, context, epsilon, physical)
                w = -0.5 * g                                               # −Ĝ − Ĝ_av, [*batch, F, Qf, C]
                del g
            elif physical:
                g = self._side_viscous_flux(tr, "minus", ut, um, a_minus, 0.5, t, context)
                g = g + self._side_viscous_flux(tr, "plus", ut, up, a_plus, 0.5, t, context)
                w = -0.5 * g                                               # −Ĝ, [*batch, F, Qf, C]
                del g
            if inviscid:
                flux = self._call_numerical_flux(um, up, tr.normal, tr.x, t)
                w = flux if w is None else flux + w
                del flux
            if w is not None:
                w = (w * tr.FxW[..., None]).movedim(-1, -3)                # [*batch, C, F, Qf]
                r = tr.load("plus", value=w) - tr.load("minus", value=w)
                del w
        for name, trb, um, ub, exterior, a in groups:
            w = None
            if physical and a is not None:
                w = -self._side_viscous_flux(trb, "minus", ut, um, a, 1.0, t, context, name=name, ub=ub)
            if inviscid:
                n, x = trb.normal, trb.x
                if exterior is not None:                                   # the default boundary_flux, state shared
                    flux = self._call_numerical_flux(um, exterior, n, x, t)
                else:
                    flux = self._call_boundary_flux(name, um, n, x, t)
                w = flux if w is None else flux + w
                del flux
            if w is None:
                continue
            part = trb.load("minus", value=(w * trb.FxW[..., None]).movedim(-1, -3))
            del w
            r = -part if r is None else r - part
        return r

    def _cell_terms(self, u, t, ut, lifting, context, inviscid: bool, source: bool) -> Optional[torch.Tensor]:
        r"""``[*batch, C, n_dofs]``: ``∫_K ((F − G) · ∇φ_i + S φ_i)``, ``G`` at the lifted gradient.

        ``G(u_h, ∇_h u_h + L_int + L_bnd)`` with the physical viscous flux
        (:meth:`_has_physical_viscous`), plus ``ε_K (∇_h u_h + L_int)`` with
        shock capturing, ``F`` only with ``inviscid``, ``S`` only with
        ``source``; one ``load``, ``None`` without terms.
        """
        ev = self.evaluator
        uq = self._cell_state(u)                                           # [*batch, E, Q, C]
        x = ev.x
        viscous = None
        physical = self._has_physical_viscous()
        epsilon = self._context_epsilon(context)
        if epsilon is not None:
            grad = self._lifted_cell_gradient(ut, lifting, boundary=False)  # ∇_h u + L_int, [*batch, E, Q, C, D]
            viscous = epsilon[..., :, None, None, None] * grad             # G_av
            if physical:                                                   # L_bnd out of place: grad stays saved
                full = self._add_boundary_lifting(grad, lifting)
                viscous = self._call_viscous_flux(uq, full, x, t, None, context) + viscous
                del full
            del grad
        elif physical:
            grad = self._lifted_cell_gradient(ut, lifting)                 # [*batch, E, Q, C, D]
            viscous = self._call_viscous_flux(uq, grad, x, t, None, context)
            del grad
        if inviscid:
            flux = self._call_flux(uq, x, t)
            if viscous is not None:
                flux = flux - viscous
        else:
            flux = None if viscous is None else -viscous
        del viscous
        S = self._call_source(uq, x, t) if source else None
        del uq
        if flux is None and S is None:
            return None
        jxw = ev.JxW
        derivative = None if flux is None else (flux * jxw[..., None, None]).movedim(-2, -4)   # [*batch, C, E, Q, D]
        del flux
        value = None if S is None else (S * jxw[..., None]).movedim(-1, -3)
        del S
        return ev.load(value=value, derivative=derivative)

    # ------------------------------------------------------------------ #
    # shock capturing
    # ------------------------------------------------------------------ #
    def sensor(self, u: torch.Tensor) -> torch.Tensor:
        r"""The smoothness sensor of shock capturing per cell: ``s_K``, ``[..., E]``, differentiable.

        ``s_K = log10(clamp(E_top / (E_all + δ), min=r_min))``, the share of
        the top-degree modes in the modal energy of the indicator (see
        :class:`~tensormesh.dg.ArtificialViscosity`). Needs no wave speed.

        Raises
        ------
        ValueError
            Without shock capturing, and for a state of the wrong shape,
            dtype or device (or a callable sensor whose result does not
            fit).

        Examples
        --------
        .. code-block:: python

            s = law.sensor(u)                    # [E]: about -16 in constant cells, near 0 across a jump
            rough = s > -2.0                     # the cells where the top modes hold more than 1 % of the energy
        """
        if self.shock_capturing is None:
            raise ValueError(f"{type(self).__name__}.sensor: the law has no shock capturing (shock_capturing is None)")
        u = self._check_state(u)
        return self._sensor_values(self._at_cells(u))

    def viscosity(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The artificial viscosity of shock capturing per cell: ``ε_K`` after the sweeps, ``[..., E]``.

        ``ε_K = c_ε θ_K h_K λ_K / p`` with the ramp ``θ_K`` of the sensor,
        the cell size :attr:`h` and the largest wave speed ``λ_K`` at the cell
        quadrature points (the smooth one of the ready-made laws, see
        :class:`~tensormesh.dg.ArtificialViscosity`), then the neighbour
        sweeps: what the residual uses, differentiable.

        Raises
        ------
        ValueError
            Without shock capturing, and for a state of the wrong shape,
            dtype or device.
        NotImplementedError
            For a law without a wave speed (neither ``max_speed`` nor
            ``cell_speed``), also on a mesh without cells.

        Examples
        --------
        .. code-block:: python

            eps = law.viscosity(u, t)                                   # [E], zero where the flow is smooth
            fraction = (eps > 0).float().mean()                         # the share of cells with viscosity
        """
        if self.shock_capturing is None:
            raise ValueError(f"{type(self).__name__}.viscosity: the law has no shock capturing (shock_capturing is "
                             f"None)")
        self._require_wave_speed()
        u = self._check_state(u)
        t = self._time(t)
        return self._artificial_viscosity(self._at_cells(u), t)

    def _artificial_viscosity(self, uq: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r"""``ε [*batch, E]`` from the state at the cell quadrature points ``uq [*batch, E, Q, C]``.

        The sensor, the ramp and the scale ``c_ε θ h λ / p`` (``λ`` the largest
        ``_av_wave_speed`` at the cell points), then ``sweeps`` times ``ε ←
        max(ε, ½ max_{neighbours} ε)``. The sweeps run on ``θ h λ / p`` and
        ``c_ε`` multiplies last (the same values for ``c_ε >= 0``, and no ties
        of zeros in the derivative at ``c_ε = 0``). Pure tensor operations: no
        branch on values, no host synchronisation.
        """
        av = self.shock_capturing
        s = self._sensor_values(uq)
        lam = self._call_av_wave_speed(uq, self.evaluator.x, t).amax(-1)              # [*batch, E]
        unit = av._unit_viscosity(s, self._cell_size(), lam, self.degree)            # θ h λ / p
        sweeps = av.sweeps
        if sweeps:
            table = self._neighbour_table()
            for _ in range(sweeps):
                unit = torch.maximum(unit, 0.5 * _neighbour_max(unit, table))
        return av._read("strength", unit.dtype, unit.device) * unit

    def _sensor_values(self, uq: torch.Tensor) -> torch.Tensor:
        """``s_K`` ``[*batch, E]`` of the indicator at the cell points (see :meth:`sensor`)."""
        table, n_low = self._modal_table()
        return modal_sensor(self._indicator(uq), table, n_low)

    def _indicator(self, uq: torch.Tensor) -> torch.Tensor:
        r"""The indicator ``g(u)`` of the sensor at the cell points: ``[*batch, E, Q]`` from ``uq [*batch, E, Q, C]``.

        In the law's precision: the results of named sensors (which use the
        law's ``gamma``, possibly in another precision) and of callables are
        cast to it, as the modal table is.

        Raises
        ------
        ValueError
            For a callable sensor whose result is not a real tensor of
            exactly the leading shape of its argument.
        """
        sensor = self.shock_capturing.sensor
        if sensor is None:
            sensor = self._DEFAULT_SENSOR
        if isinstance(sensor, str):
            g = self._named_indicator(sensor, uq)
            return g if g.dtype == self.dtype else g.to(self.dtype)
        if isinstance(sensor, int):
            return uq[..., sensor]
        g = sensor(uq)
        target = tuple(uq.shape[:-1])
        if not isinstance(g, torch.Tensor) or tuple(g.shape) != target or g.dtype == torch.bool or g.is_complex():
            got = (f"a {g.dtype} tensor of shape {list(g.shape)}" if isinstance(g, torch.Tensor)
                   else type(g).__name__)
            raise ValueError(f"{type(self).__name__}: the sensor of shock capturing must return a real tensor of the "
                             f"leading shape of its argument, {list(target)}, got {got}")
        return g if g.dtype == self.dtype else g.to(self.dtype)

    def _named_indicator(self, name: str, u: torch.Tensor) -> torch.Tensor:
        """A named indicator (``_NAMED_SENSORS``) ``[...]`` from states ``u [..., C]``; none in this class."""
        raise ValueError(f"{type(self).__name__} has no named sensor {name!r}")

    def _modal_table(self) -> Tuple[torch.Tensor, int]:
        r"""``(T [Q, n], n_low)`` of the residual's cell rule in the law's precision on its device (cached).

        ``T[q, α] = D! w_q ψ_α(ξ_q)`` (see
        :func:`~tensormesh.dg.shock.modal_table`); derived state, dropped by
        casts, moves and copies, never in the ``state_dict``.
        """
        key = ("modes", self.dtype, self.device)
        entry = self._space_tables.get(key)
        if entry is None:
            with torch.inference_mode(False):
                canonical = self.evaluator._canonical                          # float64 CPU: weights, points
                table, n_low = modal_table(self.space.dim, self.degree, canonical["w"], canonical["xi"])
                entry = (table.to(dtype=self.dtype, device=self.device, copy=True), n_low)
            self._space_tables[key] = entry
        return entry

    def _neighbour_table(self) -> torch.Tensor:
        r"""``[E, D + 1]`` long: the cells across the facets of every cell, the cell itself in the boundary slots.

        Built once per device from the interior facets of the law (periodic
        ones included), on the CPU; derived state as :meth:`_modal_table`.
        """
        key = ("neighbours", self.device)
        table = self._space_tables.get(key)
        if table is None:
            with torch.inference_mode(False):
                E, D = self._n_cells, self.space.dim
                table = torch.arange(E, dtype=torch.long)[:, None].repeat(1, D + 1)
                tr = self.interior
                if tr.facets.shape[0]:
                    minus, plus = tr.cells("minus").detach().cpu(), tr.cells("plus").detach().cpu()
                    cells, other = torch.cat([minus, plus]), torch.cat([plus, minus])
                    order = torch.argsort(cells, stable=True)
                    cells, other = cells[order], other[order]
                    counts = torch.bincount(cells, minlength=E)
                    rank = torch.arange(cells.shape[0]) - (torch.cumsum(counts, 0) - counts)[cells]
                    if int(rank.max()) > D:
                        raise RuntimeError(f"{type(self).__name__}: a cell has more than {D + 1} interior facets")
                    table[cells, rank] = other
                table = table.to(self.device)
            self._space_tables[key] = table
        return table

    # ------------------------------------------------------------------ #
    # derived state and the evaluators of other rules
    # ------------------------------------------------------------------ #
    def _derived_get(self, name: str):
        r"""A cached mass factor or ``h`` if it belongs to the current points, else ``None``.

        An entry records the points tensor it was computed from (by weak
        reference) and that tensor's version counter. Other points
        (``update_points``, a load, a cast or a move) or an in-place change
        make every entry stale; stale entries are dropped, never served.
        Nothing is served while the points require grad with grad mode on
        (every call then builds its own graph), the rule of
        :class:`~tensormesh.space.evaluate.EvaluatorBase`.
        """
        entry = self._derived.get(name)
        if entry is None:
            return None
        points = self.evaluator.points
        if torch.is_grad_enabled() and points.requires_grad:
            return None
        ref, version, value = entry
        if ref() is not points or version is None or _version_counter(points) != version:
            self._derived = {}
            return None
        return value

    def _derived_put(self, name: str, value: torch.Tensor) -> None:
        """Cache ``value`` for the current points: not while they require grad with grad mode on, not for
        inference points (no version counter), not under inference mode."""
        points = self.evaluator.points
        version = _version_counter(points)
        if version is None or torch.is_inference_mode_enabled() or (torch.is_grad_enabled() and
                                                                     points.requires_grad):
            return
        stale = [key for key, (ref, ver, _) in self._derived.items() if ref() is not points or ver != version]
        for key in stale:
            del self._derived[key]
        self._derived[name] = (weakref.ref(points), version, value)

    @contextlib.contextmanager
    def _evaluator_at(self, order: int, keep: bool = False):
        r"""The cell evaluator of the rule ``order`` at the law's current points, device and precision.

        The residual's own evaluator for its order. Otherwise an evaluator
        whose cached geometry is dropped when the block exits: kept between
        calls for the mass rule (``keep``; its index buffers only), released
        otherwise (``project``, ``error``), so that no geometry of these rules
        stays resident.
        """
        if order == self.quadrature_order:
            yield self.evaluator
            return
        points = self.evaluator.points
        ev = self._aux.get(order) if keep else None
        if ev is None:
            ev = SpaceEvaluator(self.space, order)
            if keep:
                self._aux[order] = ev
        if ev.device != points.device:
            ev.to(points.device)
        ev.update_points(points)
        try:
            yield ev
        finally:
            ev._drop_geometry()

    # ------------------------------------------------------------------ #
    # mass matrix
    # ------------------------------------------------------------------ #
    def _reference_tables(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """At ``mass_order``: the reference mass matrix and its inverse ``[nb, nb]``, ``∫ φ̂_i`` ``[nb]``.

        In the working dtype on the working device, derived from the float64
        tables of the space (one table row: the rows of a sorted-frame family
        give the same exact integrals).
        """
        key = (self.dtype, self.device)
        entry = self._reference.get(key)
        if entry is None:
            with torch.inference_mode(False):
                tables = self.space._cell_tables(self.mass_order)              # float64, CPU
                w, N = tables["w"], tables["value"][0]                         # [Q], [Q, nb]
                M = (N * w[:, None]).transpose(0, 1) @ N
                M = 0.5 * (M + M.transpose(0, 1))
                entry = tuple(t.to(dtype=key[0], device=key[1], copy=True)
                              for t in (M, torch.linalg.inv(M), w @ N))
            self._reference = {key: entry}
        return entry

    def _abs_det(self) -> torch.Tensor:
        """``[E]``: ``|det J_K|`` on a mesh of order 1 (constant per cell), from the residual's evaluator."""
        return self.evaluator._geometry().det.abs().reshape(-1)

    def _cell_masses(self, ev: SpaceEvaluator) -> torch.Tensor:
        """``[E, nb, nb]``: ``Σ_q w_q |det J(ξ_q)| φ_i φ_j`` per cell with the rule of ``ev``."""
        nb = self.space.nb
        jxw = ev.JxW                                                           # [E, Q]
        table = ev._working()["value"]                                         # [G, Q, nb]
        if table.shape[0] == 1:
            N = table[0]
            pairs = (N[:, :, None] * N[:, None, :]).reshape(N.shape[0], nb * nb)
            M = jxw @ pairs
        else:                                                                  # sorted frame: per-cell rows
            B = ev.basis(derivative=False)["value"]                            # [E, Q, nb]
            M = torch.einsum("eq,eqi,eqj->eij", jxw, B, B)
        return M.reshape(self._n_cells, nb, nb)

    def _mass_factor(self, inverse: bool):
        """``(matrix, scale)``: ``[nb, nb]`` and ``[E]`` on meshes of order 1, ``[E, nb, nb]`` and ``None`` else.

        On a mesh of order 1 the reference matrix (or its inverse) and
        ``|det J|`` per cell, read from the residual's evaluator (the same for
        every rule); on curved meshes a matrix (or its inverse) per cell,
        computed with the evaluator of ``mass_order`` whose geometry is
        dropped afterwards. Cached under the rules of :meth:`_derived_get`.
        """
        if self._affine:
            scale = self._derived_get("abs_det")
            if scale is None:
                scale = self._abs_det()
                self._derived_put("abs_det", scale)
            mass, mass_inverse, _ = self._reference_tables()
            return (mass_inverse, 1 / scale) if inverse else (mass, scale)
        name = "mass_inverse" if inverse else "mass"
        factor = self._derived_get(name)
        if factor is None:
            with self._evaluator_at(self.mass_order, keep=True) as ev:
                M = self._cell_masses(ev)
            factor = torch.linalg.inv(M) if inverse else M
            self._derived_put(name, factor)
        return factor, None

    def _apply_mass(self, u: torch.Tensor, inverse: bool) -> torch.Tensor:
        if self._n_cells == 0:
            return u * 1
        nb, C = self.space.nb, self.components
        lead = tuple(u.shape[:-2])
        blocks = u.reshape(lead + (self._n_cells, nb, C))
        factor, scale = self._inverse_mass_factor() if inverse else self._mass_factor(False)   # (a call's memo)
        out = torch.matmul(factor, blocks)
        if scale is not None:
            out = out * scale[:, None, None]
        return out.reshape(u.shape)

    def mass(self, u: torch.Tensor) -> torch.Tensor:
        r"""The block-diagonal mass matrix applied per component: ``(M u)_i = Σ_j ∫ φ_i φ_j u_j``, ``[..., n_dofs, C]``.

        With ``|det J|`` and the rule of ``mass_order`` (exact on valid
        straight and curved cells). Cached: on a mesh of order 1 one
        reference matrix and ``|det J|`` per cell, on curved meshes a matrix
        per cell.
        """
        return self._apply_mass(self._check_state(u), inverse=False)

    def mass_inverse(self, r: torch.Tensor) -> torch.Tensor:
        r"""The inverse of :meth:`mass`: ``[..., n_dofs, C]``.

        Cached: on a mesh of order 1 the inverse of the reference matrix and
        ``|det J|`` per cell, on curved meshes the inverse of every cell's
        matrix.
        """
        return self._apply_mass(self._check_state(r, "r"), inverse=True)

    # ------------------------------------------------------------------ #
    # admissible states
    # ------------------------------------------------------------------ #
    def check_admissible(self, u: torch.Tensor, t=0.0, stage=None) -> Dict[str, float]:
        r"""Check that ``u`` is admissible at every point the residual evaluates it; the smallest values.

        The point sets are those of the residual: the cell quadrature points,
        both sides of every interior facet, the interior side of every
        boundary facet, the exterior state ``boundary_state`` of a law whose
        boundary flux is the default one, and the viscous exterior state of a
        law with a physical viscous flux (``viscous_boundary_state``, by
        default ``boundary_state``, also for a law that overrides the
        boundary flux; checked once when it is the exterior state). There the state must be finite and every
        quantity of :meth:`admissibility` positive. Without gradients (the
        state and its graph are untouched); the values are read to the host
        once.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs, C]``.
        t : float or torch.Tensor, optional
            The time (of the exterior states, and of the report).
        stage : tensormesh.ode.Stage, optional
            The stage of a time step, for the report.

        Returns
        -------
        dict
            ``{name: smallest value over every point and batch entry}`` for
            the quantities of :meth:`admissibility` (empty without them).

        Raises
        ------
        InadmissibleStateError
            If the state is not finite at a point, or a quantity is not
            positive: its ``report`` (:class:`AdmissibilityReport`) has the
            time, the stage, the place (cell, or facet and side, or exterior
            state of a boundary group), the quadrature point, its coordinates,
            the batch index and the offending value. A state that is not
            finite is reported first; otherwise the first quantity (in the
            order of :meth:`admissibility`) that is not positive, where it is
            smallest (of point sets within round-off of each other, the first
            in the order above: the interior side of a wall rather than its
            mirror state).
        RuntimeError
            Inside a :mod:`torch.func` transform, whose values cannot be
            read.
        ValueError
            For a state of the wrong shape, dtype or device.

        Examples
        --------
        .. code-block:: python

            u = law.project(initial)
            law.check_admissible(u)          # {"density": 0.125, "pressure": 0.1}, or InadmissibleStateError
        """
        u = self._check_state(u)
        if _is_functorch(u):
            raise RuntimeError(f"{type(self).__name__}.check_admissible reads the values of the state and cannot run "
                               f"inside a torch.func transform (vmap, grad, jacrev, ...); check outside the "
                               f"transform")
        with torch.no_grad():
            t = self._time(t)
            return self._admissibility_check(self._point_states(u, t), t, stage)

    def _point_states(self, u: torch.Tensor, t: torch.Tensor) -> list:
        r"""The state at every point set the residual evaluates: ``[(where, side, group, states, x, ids, cells)]``.

        ``states [*batch, P, Q, C]`` at the points ``x [P, Q, D]`` of ``P``
        cells or facets, in this order: the cell quadrature points (``ids``,
        ``cells`` ``None``: all cells in order; from :meth:`_cell_state`),
        both sides of the interior facets, and per boundary group with facets
        its interior side, the exterior state of the default boundary flux
        and the viscous exterior state (as :meth:`check_admissible` lists
        them; ``ids`` the facets, ``cells`` the cells of the side).
        """
        out = []
        if self._n_cells:
            out.append(("cell", None, None, self._cell_state(u), self.evaluator.x, None, None))
        ut = u.movedim(-1, -2)
        tr = self.interior
        if tr.facets.shape[0]:
            for side in ("minus", "plus"):
                out.append(("interior facet", side, None, self._on_side(tr, ut, side), tr.x, tr.facets,
                            tr.cells(side)))
        exterior = self._overrides("boundary_state") and not self._overrides("boundary_flux")
        # the viscous terms see viscous_boundary_state, by default boundary_state: listed unless it is the exterior
        # state above (a law that overrides boundary_flux still gives its viscous terms the default)
        viscous = self._has_physical_viscous() and (self._overrides("viscous_boundary_state")
                                                    or (not exterior and self._overrides("boundary_state")))
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue
            um = self._on_side(trb, ut, "minus")
            n, x, facets, cells = trb.normal, trb.x, trb.facets, trb.cells("minus")
            out.append(("boundary facet", None, name, um, x, facets, cells))
            if exterior:
                ub = self._call_boundary_state(name, um, n, x, t)
                out.append(("exterior state", None, name, ub, x, facets, cells))
            if viscous:
                ub = self._call_viscous_boundary_state(name, um, n, x, t)
                out.append(("viscous exterior state", None, name, ub, x, facets, cells))
        return out

    def _admissibility_check(self, sets: list, t: torch.Tensor, stage) -> Dict[str, float]:
        """:meth:`check_admissible` on the point sets of :meth:`_point_states`.

        The sets are concatenated, so that the quantities are evaluated once
        on all points (``u [*batch, N, C]`` at ``x [N, D]``) and reduced to
        one row, read to the host once; the place of a failure is found on
        that row's tensors afterwards.
        """
        if not sets:
            return {}
        sizes = [entry[3].shape[-3] * entry[3].shape[-2] for entry in sets]
        states = torch.cat([entry[3].reshape(tuple(entry[3].shape[:-3]) + (n, entry[3].shape[-1]))
                            for entry, n in zip(sets, sizes)], -2)                     # [*batch, N, C]
        x = torch.cat([entry[4].reshape(n, entry[4].shape[-1]) for entry, n in zip(sets, sizes)], 0)   # [N, D]
        q = self._call_admissibility(states, x, t)                                   # {name: [*batch, N]}
        names = list(q)
        row = torch.stack([torch.isfinite(states).all().to(states.dtype)] + [_minimum(q[name]) for name in names])
        table = row.tolist()                                                # the one host synchronisation
        minima = {name: table[1 + j] for j, name in enumerate(names)}
        if table[0] == 1.0 and all(value > 0 for value in minima.values()):
            return minima
        N = states.shape[-2]
        batch_shape = tuple(states.shape[:-2])
        offsets = [0]
        for n in sizes:
            offsets.append(offsets[-1] + n)
        if table[0] != 1.0:                       # not finite: the first point, in the order of the sets, then batch
            bad = (~torch.isfinite(states)).any(-1).reshape(-1, N)                   # [B, N]
            column = int(bad.any(0).nonzero()[0, 0])
            entry = int(bad[:, column].nonzero()[0, 0])
            batch = _location(entry, batch_shape)
            state = states.reshape(-1, N, states.shape[-1])[entry, column]
            quantity, value = "finite", float(state[int((~torch.isfinite(state)).nonzero()[0, 0])])
        else:                                     # the first quantity that is not positive, where it is smallest
            quantity = next(name for name in names if not minima[name] > 0)
            values = q[quantity].reshape(-1, N)                                       # [B, N]
            per_set = torch.stack([_minimum(values[:, a:b]) for a, b in zip(offsets[:-1], offsets[1:])]).tolist()
            per_set = [-math.inf if math.isnan(v) else v for v in per_set]
            best = min(per_set)
            slack = 4 * torch.finfo(states.dtype).eps * abs(best)
            # the first point set within round-off of the worst value (a wall's mirror state: its interior trace)
            k = next(k for k, v in enumerate(per_set) if v == best or v <= best + slack)
            block = values[:, offsets[k]:offsets[k + 1]]
            nan = torch.isnan(block).reshape(-1)
            flat = int(nan.nonzero()[0, 0]) if bool(nan.any()) else int(block.reshape(-1).argmin())
            entry, local = divmod(flat, block.shape[-1])
            batch, column = _location(entry, batch_shape), offsets[k] + local
            value = float(values[entry, column])
        k = next(k for k in range(len(sets)) if offsets[k] <= column < offsets[k + 1])
        where, side, group, states, x, ids, cells = sets[k]
        p, point = divmod(column - offsets[k], states.shape[-2])
        index = p if ids is None else int(ids[p])
        cell = p if cells is None else int(cells[p])
        report = AdmissibilityReport(quantity=quantity, value=value, where=where, index=index, cell=cell, side=side,
                                     group=group, point=point, x=tuple(float(c) for c in x[p, point]), batch=batch,
                                     time=float(t), stage=stage, minima=minima)
        raise InadmissibleStateError(report)

    # ------------------------------------------------------------------ #
    # projection, integrals, errors, h, time step
    # ------------------------------------------------------------------ #
    def project(self, fn, quadrature_order: Optional[int] = None) -> torch.Tensor:
        r"""The ``L2`` projection of ``fn`` onto the space: ``[n_dofs, C]``.

        Parameters
        ----------
        fn : collections.abc.Callable
            ``fn(x [E, Q, D]) → [E, Q, C]`` (``[E, Q]`` is accepted for ``C =
            1``), converted to the law's precision and device.
        quadrature_order : int, optional
            The cell rule of the right-hand side ``∫ fn φ_i``, used as it is;
            default ``P(max(mass_order, 2p + 2))``. The mass matrix uses
            ``mass_order``. A function of the space is reproduced to
            round-off when the order is at least ``mass_order``.

        Returns
        -------
        torch.Tensor
            ``[n_dofs, C]``; ``[0, C]`` on a mesh without cells (``fn`` is not
            called then).

        Raises
        ------
        ValueError
            For a result of ``fn`` of the wrong shape, or an invalid order.
        """
        if quadrature_order is None:
            quadrature_order = _positive_order(self.space.cell, max(self.mass_order, 2 * self.degree + 2))
        order = _check_order(quadrature_order, "quadrature_order")
        C = self.components
        if self._n_cells == 0:
            return torch.zeros(0, C, dtype=self.dtype, device=self.device)
        with self._evaluator_at(order) as ev:                                 # released after the call
            f = self._call_fn(fn, ev.x)                                       # [E, Q, C]
            b = ev.load(value=(f * ev.JxW[..., None]).movedim(-1, -3)).movedim(-2, -1)   # [n_dofs, C]
            del f
        return self._apply_mass(b, inverse=True)

    def integral(self, u: torch.Tensor) -> torch.Tensor:
        r"""``∫_Ω u_h`` per component, ``[..., C]``, with the rule of ``mass_order`` (exact)."""
        u = self._check_state(u)
        lead = tuple(u.shape[:-2])
        if self._n_cells == 0:
            return u.new_zeros(lead + (self.components,))
        if self._affine:                         # |det J_K| ∫ φ̂_i on the reference cell, exact at mass_order
            _, _, basis_integrals = self._reference_tables()
            blocks = u.reshape(lead + (self._n_cells, self.space.nb, self.components))
            return ((blocks * basis_integrals[:, None]).sum(-2) * self._abs_det()[:, None]).sum(-2)
        with self._evaluator_at(self.mass_order, keep=True) as ev:
            return (ev.value(u.movedim(-1, -2)) * ev.JxW).sum((-2, -1))

    def error(self, u: torch.Tensor, fn, quadrature_order: Optional[int] = None) -> torch.Tensor:
        r"""The ``L2`` norm of ``u_h − fn`` per component: ``[..., C]``.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs, C]``.
        fn : collections.abc.Callable
            As in :meth:`project`; its result is broadcast over the batch
            dimensions of ``u``.
        quadrature_order : int, optional
            Used as it is; default ``P(max(mass_order, 2p + 4))``.
        """
        u = self._check_state(u)
        if quadrature_order is None:
            quadrature_order = _positive_order(self.space.cell, max(self.mass_order, 2 * self.degree + 4))
        order = _check_order(quadrature_order, "quadrature_order")
        lead = tuple(u.shape[:-2])
        if self._n_cells == 0:
            return u.new_zeros(lead + (self.components,))
        with self._evaluator_at(order) as ev:                                 # released after the call
            uq = ev.value(u.movedim(-1, -2)).movedim(-3, -1)                   # [*batch, E, Q, C]
            f = self._call_fn(fn, ev.x)
            return (((uq - f) ** 2) * ev.JxW[..., None]).sum((-3, -2)).sqrt()

    def _cell_size(self) -> torch.Tensor:
        h = self._derived_get("h")
        if h is not None:
            return h
        if self._affine:                                                       # |K| = |det J_K| / D!, exact
            volume = self._abs_det() / math.factorial(self.space.dim)
        else:
            with self._evaluator_at(self.mass_order, keep=True) as ev:
                volume = ev.JxW.sum(-1)                                        # |K| at mass_order
        area = torch.zeros_like(volume)
        tr = self.interior
        if tr.facets.shape[0]:
            measure = tr.FxW.sum(-1)
            area = area.index_add(0, tr.cells("minus"), measure).index_add(0, tr.cells("plus"), measure)
        for trb in self._boundary_traces:
            if trb.facets.shape[0]:
                area = area.index_add(0, trb.cells("minus"), trb.FxW.sum(-1))
        h = 2 * self.space.dim * volume / area
        self._derived_put("h", h)
        return h

    def time_step(self, u: torch.Tensor, t=0.0, cfl: float = 0.5, *, check: bool = True) -> torch.Tensor:
        r"""A stable explicit time step, ``cfl · min_K h_K / ((p + 1)(p + D) λ_K)``, without gradients.

        ``λ_K`` is the largest of: at the facet quadrature points of the cell,
        ``max_speed(u, n, x, t)`` with the facet normal (``cell_speed(u, x,
        t)`` if the class does not override ``max_speed``) for the state of
        the cell and for the state on the other side (the neighbour's; on a
        boundary facet the exterior state when the class overrides
        ``boundary_state`` and not ``boundary_flux``, else none), and
        ``cell_speed`` at the cell quadrature points. The minimum runs over
        the batch too.

        For a law with viscous terms the step is ``cfl · min_K 1 / (λ_K s_K +
        c_v max(1, η / (D + 1)) ν_K s_K²)`` with ``s_K = (p + 1)(p + D) /
        h_K``, ``λ_K`` as above (zero for a law with a physical viscous flux
        that overrides none of ``flux``, ``numerical_flux``, ``max_speed`` and
        ``cell_speed``), ``η`` the :attr:`viscous_penalty`, ``c_v`` the class
        attribute :attr:`viscous_step_factor` and ``ν_K`` the largest
        ``diffusivity`` at the cell quadrature points and at the facet points
        of the cell (both
        sides of an interior facet, whose value counts for both cells, and
        the viscous boundary state on boundary facets). With shock capturing
        ``ν_K + ε̃_K`` takes the place of ``ν_K`` (``ν_K = 0`` without a
        physical viscous flux), ``ε̃_K = max(ε_K, max_{K' ~ K} ε_{K'})`` the
        largest artificial viscosity of the cell and of its facet neighbours,
        which bounds the stiffness across a facet where ``ε`` jumps.

        A law that overrides :meth:`admissibility` (the compressible laws)
        first checks ``u`` with :meth:`check_admissible` at the same points
        (``check``, default ``True``): a wave speed of a state that is not
        admissible (``sqrt(γ p / ρ)`` with a negative pressure) has no
        meaning, and the step of such a state was NaN, or finite and
        arbitrary when both the density and the pressure were negative.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs, C]``.
        t : float or torch.Tensor, optional
            The time.
        cfl : float, optional
            Positive, default 0.5.
        check : bool, optional
            Keyword-only: whether a law that overrides :meth:`admissibility`
            checks ``u`` first (default ``True``; one host synchronisation,
            on the states the step evaluates anyway).

        Returns
        -------
        torch.Tensor
            0-d, in the law's precision on its device; ``inf`` for zero speed
            (and zero diffusivity), a mesh without cells or a batch of size
            zero.

        Raises
        ------
        InadmissibleStateError
            With ``check``, for a state that is not admissible (see
            :meth:`check_admissible`).
        NotImplementedError
            If the class overrides neither ``max_speed`` nor ``cell_speed``
            (not required of a law with a physical viscous flux that overrides
            none of ``flux``, ``numerical_flux``, ``max_speed`` and
            ``cell_speed``), for a law with a physical viscous flux without
            ``diffusivity`` or without a viscous boundary state on a boundary
            group, and with shock capturing for a law without a wave speed.
        TypeError
            For a ``cfl`` that is not a real number or a real 0-d tensor (a
            boolean or complex one included).
        ValueError
            For ``cfl <= 0`` (or a tensor ``cfl`` that is not 0-d) and a state
            of the wrong shape, dtype or device.

        Notes
        -----
        The scaling ``h / ((p + 1)(p + D))`` follows the growth of the
        spectral radius of the DG operator with the degree; the stable
        ``cfl`` depends on the mesh, the degree, the numerical flux and the
        integrator. With :class:`~tensormesh.ode.SSPRK3`, a gas at rest in a
        walled box of structured triangles and tetrahedra stayed bounded up to
        ``cfl`` between about 1.3 (``p = 0``) and 3 (``p = 3``), higher with
        HLLC than with Rusanov; the default 0.5 leaves a margin for other
        meshes and flows.

        The diffusive term grows like ``ν s_K²``; the factor ``max(1, η / (D +
        1))`` follows the facet stiffness of large penalties, while the
        stiffness of the cells does not vanish for small ones.
        ``viscous_step_factor = 1.25`` was calibrated at the default penalty:
        for the heat equation with homogeneous Dirichlet data on structured
        meshes of the unit square and cube, the largest stable ``cfl`` of
        :class:`~tensormesh.ode.SSPRK3` (from the spectrum of the operator,
        confirmed by 400 steps) was 1.31, 1.47, 1.60 on triangles and 1.50,
        1.67, 1.88 on tetrahedra for ``p = 1, 2, 3`` (1.27 to 1.83 with the
        penalty ``2 (D + 2)``; up to 4 % less on sheared, shuffled triangles;
        1.32 to 3.9 with an advection at cell Péclet numbers ``|a| h / ν``
        from about 0.5 to 50), so the default ``cfl = 0.5`` is stable with a
        margin of at least 2.4 in all these cases.

        The step is a heuristic, calibrated on straight and mildly sheared
        cells. On curved cells the stable step falls with the distortion: for
        the heat equation on quadratic triangles (single cells and patches of
        16 cells mapped by four families of maps, and a unit square of 32
        cells with edge nodes moved at random; ``p = 1`` to 4;
        ``examples/fluid/dg_navier_stokes/curved_cells.py``) the largest
        stable ``cfl`` of :class:`~tensormesh.ode.SSPRK3` was at least 0.6
        on every mesh whose smallest :attr:`scaled_jacobian` was at least
        0.3, and fell below the default 0.5 from 0.26 down (``p = 4``: 0.48
        at 0.26, 0.29 at 0.15, 0.05 at 0.02; lower degrees less); a law with
        viscous terms warns below :attr:`distortion_warning` ``= 0.3``. On
        the most distorted cells the operator had eigenvalues with a
        positive real part, so that no step was stable: on the single cell of
        0.005 for ``p = 1`` to 4, on the patch of 0.02 for ``p = 1`` and 2
        (see the notes on the liftings). Twice the penalty lowered the
        stable ``cfl`` by up to 14 % and both quadrature orders raised by 6
        changed it by −2 % to +6 %: neither brought any of the 45 unstable
        default steps (of 332 cases) back to stability, and on the most
        distorted cells they gave a stable step in some cases only (``cfl``
        0.085 to 0.345). Penalties two or three times the default make the
        single cell of 0.005 stable, with a stable step 1 % to 7 % of that on
        the undistorted cell (see the notes on the liftings).
        """
        viscous = self.has_viscous
        speeds = (not viscous or not self._has_physical_viscous()                # (shock capturing alone: inviscid)
                  or any(self._overrides(name) for name in ("flux", "numerical_flux", "max_speed", "cell_speed")))
        if not viscous:
            self._require_time_step()
        else:
            if speeds:
                self._require_time_step()
            if self._has_physical_viscous():
                self._require_diffusivity()
                self._require_viscous_state()
            self._require_wave_speed()
        cfl = _checked_cfl(cfl)
        u = self._check_state(u)
        checking = bool(check) and self._overrides("admissibility")
        if checking and _is_functorch(u):
            raise RuntimeError(f"{type(self).__name__}.time_step checks the state and cannot run inside a torch.func "
                               f"transform; pass check=False")
        with torch.no_grad():
            t = self._time(t)
            if self._n_cells == 0 or u.numel() == 0:
                return torch.full((), math.inf, dtype=self.dtype, device=self.device)
            states = None
            if checking:                          # before any speed of the state: the points are shared with them
                states = self._point_states(u, t)
                self._admissibility_check(states, t, None)
            if not viscous:
                lam = self._cell_speeds(u, t, states)                         # [*batch, E]
                p, dim = self.degree, self.space.dim
                dt = self._cell_size() / ((p + 1) * (p + dim) * lam)
                return float(cfl) * dt.min()
            uq = _pick(states, "cell") if states is not None and self.shock_capturing is not None else None
            with self._viscous_scope(u, t, uq) as context:
                nu = self._cell_diffusivities(u, t, context, states)          # [*batch, E]
                epsilon = self._context_epsilon(context)
                if epsilon is not None:                                       # ν_K + ε̃_K
                    nu = nu + torch.maximum(epsilon, _neighbour_max(epsilon, self._neighbour_table()))
                lam = self._cell_speeds(u, t, states) if speeds else None
            p, dim = self.degree, self.space.dim
            s = (p + 1) * (p + dim) / self._cell_size()                       # [E]
            factor = float(self.viscous_step_factor) * max(1.0, self.viscous_penalty / (dim + 1))
            rate = factor * nu * (s * s)
            if lam is not None:
                rate = lam * s + rate
            return float(cfl) * (1 / rate).min()

    def convective_time_step(self, u: torch.Tensor, t=0.0, cfl: float = 0.5, *, check: bool = True) -> torch.Tensor:
        r"""The convective bound of :meth:`time_step` alone: ``cfl · min_K h_K / ((p + 1)(p + D) λ_K)``, no gradients.

        For an integrator that treats the viscous terms implicitly, such as
        :class:`~tensormesh.ode.ARS222` or :class:`~tensormesh.ode.ARK324L2SA`
        with :class:`~tensormesh.dg.ImplicitDiffusion`: ``λ_K`` as in
        :meth:`time_step`, and nothing of the diffusivities nor of the
        artificial viscosity of shock capturing (which the bound of
        :meth:`time_step` includes). For a law without viscous terms it is
        :meth:`time_step`; for a law with a physical viscous flux that
        overrides none of ``flux``, ``numerical_flux``, ``max_speed`` and
        ``cell_speed`` (no convection) it is ``inf``. :meth:`time_step` is
        unchanged: it remains the bound of an explicit treatment of every
        term.

        Parameters
        ----------
        u, t, cfl, check
            As in :meth:`time_step`. The stable ``cfl`` depends on the
            explicit part of the integrator: measured on advection in the
            notes of :class:`~tensormesh.ode.ARS222`,
            :class:`~tensormesh.ode.ARS232` and
            :class:`~tensormesh.ode.ARK324L2SA`.

        Returns
        -------
        torch.Tensor
            0-d, in the law's precision on its device.

        Raises
        ------
        InadmissibleStateError, NotImplementedError, TypeError, ValueError
            As :meth:`time_step` (without the requirements of the viscous
            bound: ``diffusivity`` and the viscous boundary states).
        """
        if not self.has_viscous:
            return self.time_step(u, t, cfl, check=check)
        speeds = (not self._has_physical_viscous()
                  or any(self._overrides(name) for name in ("flux", "numerical_flux", "max_speed", "cell_speed")))
        if speeds:
            self._require_time_step()
        cfl = _checked_cfl(cfl)
        u = self._check_state(u)
        checking = bool(check) and self._overrides("admissibility")
        if checking and _is_functorch(u):
            raise RuntimeError(f"{type(self).__name__}.convective_time_step checks the state and cannot run inside a "
                               f"torch.func transform; pass check=False")
        with torch.no_grad():
            t = self._time(t)
            if self._n_cells == 0 or u.numel() == 0:
                return torch.full((), math.inf, dtype=self.dtype, device=self.device)
            states = None
            if checking:
                states = self._point_states(u, t)
                self._admissibility_check(states, t, None)
            if not speeds:
                return torch.full((), math.inf, dtype=self.dtype, device=self.device)
            lam = self._cell_speeds(u, t, states)                             # [*batch, E]
            p, dim = self.degree, self.space.dim
            dt = self._cell_size() / ((p + 1) * (p + dim) * lam)
            return float(cfl) * dt.min()

    def _cell_diffusivities(self, u: torch.Tensor, t: torch.Tensor, context, states=None) -> torch.Tensor:
        """``ν_K`` of :meth:`time_step`, ``[*batch, E]``: the largest diffusivity at the points of each cell.

        Zero without a physical viscous flux (:meth:`_has_physical_viscous`).
        ``states``: the point sets of :meth:`_point_states` when the caller
        has them (else evaluated here).
        """
        if not self._has_physical_viscous():
            return u.new_zeros(tuple(u.shape[:-2]) + (self._n_cells,))
        ev = self.evaluator
        given = states is not None

        def state(where, side=None, group=None):
            return _pick(states, where, side, group) if given else None

        uq = state("cell")
        uq = self._cell_state(u) if uq is None else uq
        nu = self._call_diffusivity(uq, ev.x, t, None, context).amax(-1)  # [*batch, E]

        def into_cells(nu, cells, s):
            return nu.scatter_reduce(-1, cells.expand(s.shape), s, reduce="amax", include_self=True)

        ut = u.movedim(-1, -2)
        tr = self.interior
        if tr.facets.shape[0]:
            x = tr.x
            minus, plus = tr.cells("minus"), tr.cells("plus")
            um, up = state("interior facet", "minus"), state("interior facet", "plus")
            um = self._on_side(tr, ut, "minus") if um is None else um
            up = self._on_side(tr, ut, "plus") if up is None else up
            s = torch.maximum(self._call_diffusivity(um, x, t, minus, context),
                              self._call_diffusivity(up, x, t, plus, context))
            s = s.amax(-1)                                                    # [*batch, F]
            nu = into_cells(into_cells(nu, minus, s), plus, s)
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue
            n, x, cells = trb.normal, trb.x, trb.cells("minus")
            um = state("boundary facet", None, name)
            um = self._on_side(trb, ut, "minus") if um is None else um
            ub = state("viscous exterior state", None, name)
            ub = self._call_viscous_boundary_state(name, um, n, x, t) if ub is None else ub
            s = torch.maximum(self._call_diffusivity(um, x, t, cells, context),
                              self._call_diffusivity(ub, x, t, cells, context))
            nu = into_cells(nu, cells, s.amax(-1))
        return nu

    def _cell_speeds(self, u: torch.Tensor, t: torch.Tensor, states=None) -> torch.Tensor:
        """``λ_K`` of :meth:`time_step`, ``[*batch, E]``; ``states`` as in :meth:`_cell_diffusivities`."""
        ev = self.evaluator
        given = states is not None

        def state(where, side=None, group=None):
            return _pick(states, where, side, group) if given else None

        uq = state("cell")
        uq = self._cell_state(u) if uq is None else uq
        lam = self._call_cell_speed(uq, ev.x, t).amax(-1)                    # [*batch, E]
        by_direction = self._overrides("max_speed")

        def speed(v, n, x):
            if by_direction:
                return self._call_max_speed(v, n, x, t)
            return self._call_cell_speed(v, x, t)

        def into_cells(lam, cells, s):
            return lam.scatter_reduce(-1, cells.expand(s.shape), s, reduce="amax", include_self=True)

        ut = u.movedim(-1, -2)
        tr = self.interior
        if tr.facets.shape[0]:
            n, x = tr.normal, tr.x
            um, up = state("interior facet", "minus"), state("interior facet", "plus")
            um = self._on_side(tr, ut, "minus") if um is None else um
            up = self._on_side(tr, ut, "plus") if up is None else up
            s = torch.maximum(speed(um, n, x), speed(up, n, x)).amax(-1)                 # [*batch, F]
            lam = into_cells(into_cells(lam, tr.cells("minus"), s), tr.cells("plus"), s)
        exterior = self._overrides("boundary_state") and not self._overrides("boundary_flux")
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue
            n, x = trb.normal, trb.x
            um = state("boundary facet", None, name)
            um = self._on_side(trb, ut, "minus") if um is None else um
            s = speed(um, n, x)
            if exterior:
                ub = state("exterior state", None, name)
                ub = self._call_boundary_state(name, um, n, x, t) if ub is None else ub
                s = torch.maximum(s, speed(ub, n, x))
            lam = into_cells(lam, trb.cells("minus"), s.amax(-1))
        return lam

    def extra_repr(self) -> str:
        space = self.space
        viscous = f", viscous_penalty={self.viscous_penalty:g}" if self.has_viscous else ""
        return (f"{getattr(space.family, 'name', space.family)!r}, degree={space.degree}, "
                f"components={self.components}, quadrature_order={self.quadrature_order}, "
                f"facet_quadrature_order={self.facet_quadrature_order}, mass_order={self.mass_order}, "
                f"n_cell={self._n_cells}, boundary={list(self._boundary_names)}{viscous}")
