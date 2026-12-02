r"""Discontinuous Galerkin residuals of systems of conservation laws (experimental).

:class:`ConservationLaw` turns a system ``∂_t u + ∇·F(u) = S(u)``, written as
plain batched tensor functions, into its DG spatial residual on a
``"DG"`` :class:`~tensormesh.space.FunctionSpace` over triangles or
tetrahedra, straight or curved:

.. math::

    R_{ic} = \sum_K \int_K \big(F_c(u_h)\cdot\nabla\varphi_i + S_c(u_h)\,\varphi_i\big)
    - \sum_{f\ \mathrm{interior}} \int_f \hat F_c(u^-, u^+, n)\,(\varphi_i^- - \varphi_i^+)
    - \sum_{f\ \mathrm{boundary}} \int_f B_c(u^-, n)\,\varphi_i^-,

with ``n`` the unit normal from the minus to the plus cell of an interior
facet (outward on the boundary), ``F̂`` the numerical flux and ``B`` the
boundary flux. The semi-discrete problem is ``M ∂_t u = R(u, t)``;
:meth:`ConservationLaw.rhs` is ``M⁻¹ R``. Everything is batched over leading
dimensions of the state and differentiable in the state, in the parameters
of the fluxes and in the mesh points; no matrix is assembled.

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
import contextlib
import math
import numbers
import weakref
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..space.evaluate import SpaceEvaluator, _version_counter
from ..space.facet_assembler import _select_facets
from ..space.space import FunctionSpace

__all__ = ["ConservationLaw"]


# ---------------------------------------------------------------------------
# quadrature orders
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _positive_rule(element, order: int) -> bool:
    """Whether ``element.get_quadrature(order)`` has only positive weights."""
    with torch.inference_mode(False):
        weights, _ = element.get_quadrature(order, torch.float64, torch.device("cpu"))
        return bool((weights > 0).all())


def _positive_order(element, q: int) -> int:
    r"""``P(q)``: the smallest order ``>= max(1, q)`` whose rule of ``element`` has only positive weights.

    Computed from the rules themselves (``element.get_quadrature``), not
    from a table.
    """
    order = max(1, int(q))
    while not _positive_rule(element, order):
        order += 1
    return order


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
    # tensor given to update_points: the copy lands in a tensor of the law's own instead.
    if not local_metadata.get("assign_to_params_buffers", False):
        module._own_points()


def _share_loaded_points(module, incompatible_keys):
    # one points tensor for every evaluator again, whether copied in place or assigned
    module._share_points()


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
        :meth:`FunctionSpace.boundary_dofs` (``None`` for every boundary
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
    **kwargs
        Passed to :meth:`__post_init__`.

    Attributes
    ----------
    space : FunctionSpace
    components : int
        ``C``, from :meth:`n_components`.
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
    a group without facets.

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
    #: attributes that follow the parameter rule of the ready-made laws (see :meth:`_store_constant`)
    _CONSTANTS: Tuple[str, ...] = ()

    def __init__(self, space, *args, boundary=None, quadrature_order: Optional[int] = None,
                 facet_quadrature_order: Optional[int] = None, **kwargs):
        super().__init__()
        self._check_space(space)
        components = type(self).n_components(space)
        if isinstance(components, bool) or not isinstance(components, numbers.Integral) or components < 1:
            raise ValueError(f"{type(self).__name__}: the number of components must be a positive int "
                             f"(class attribute 'components' or the class method n_components(space)), got "
                             f"{components!r}")
        self.space = space
        self.components = int(components)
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
        self._n_cells = int(space.cell_dofs.shape[0])
        self._affine = m == 1
        # derived state, never part of the module tree: the evaluator of the mass rule on curved meshes
        # (index buffers only between calls), the reference mass tables per (dtype, device), and the mass
        # factors and h tied to the points tensor they were computed from (see _derived_get)
        self._aux: Dict[int, SpaceEvaluator] = {}
        self._reference: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._derived: Dict[str, tuple] = {}
        self._share_points()                             # one points tensor, also for non-contiguous mesh points
        self._register_load_state_dict_pre_hook(_own_loaded_points, with_module=True)
        self.register_load_state_dict_post_hook(_share_loaded_points)
        self.__post_init__(*args, **kwargs)

    @classmethod
    def from_space(cls, space, *args, boundary=None, quadrature_order: Optional[int] = None,
                   facet_quadrature_order: Optional[int] = None, **kwargs):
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
        **kwargs
            Passed to :meth:`__post_init__`, where parameters and buffers
            belong; the evaluators, :attr:`dtype`, :attr:`device` and
            :attr:`components` exist by then.

        Raises
        ------
        ValueError
            For a space that is not scalar, identity-mapped and
            discontinuous, an invalid number of components or quadrature
            order, a mask of the wrong length, an interior facet, a facet
            listed twice in a selector, and a boundary facet in no group or
            in two.
        TypeError
            If ``boundary`` is not a mapping, a group name not a string, or a
            selector floating.
        KeyError
            For an unknown side set.
        IndexError
            For a facet id out of range.
        """
        return cls(space, *args, boundary=boundary, quadrature_order=quadrature_order,
                   facet_quadrature_order=facet_quadrature_order, **kwargs)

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
        """The precision of the law: the dtype of its points."""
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

    def _all_evaluators(self) -> list:
        return [self.evaluator, self.interior, *self._boundary_traces]

    # ------------------------------------------------------------------ #
    # points, casts, moves, loads
    # ------------------------------------------------------------------ #
    def update_points(self, points: torch.Tensor) -> None:
        r"""New geometry, same topology, for every evaluator of the law (one shared tensor).

        The cached mass factors and ``h`` follow. Points that require grad
        are used as they are.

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
        # Derived state (the evaluator of the mass rule, the mass factors, h, the reference mass) is
        # dropped, never converted. A converted tensor keeps the kind of its source and stays real.
        self._aux = {}
        self._reference = {}
        self._derived = {}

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
        ``dst_type``, as for :meth:`to`.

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
        state["_derived"] = {}                           # (holds weak references, which do not pickle)
        state.pop("_loading_state", None)
        return state

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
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
    # constants of the ready-made laws
    # ------------------------------------------------------------------ #
    def __setattr__(self, name, value):
        if name in type(self)._CONSTANTS and "_parameters" in self.__dict__:
            if self.__dict__.get("_loading_state") and (name in self._buffers or name in self._parameters):
                super().__setattr__(name, value)         # the assignment of a load keeps the kind
                return
            _reject_bool(f"{type(self).__name__}.{name}", value)
            self._store_constant(name, self._check_constant(name, value))
        else:
            super().__setattr__(name, value)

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
        attributes.
        """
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
        over the coordinate directions ``e_d`` (passed as ``[*points, D]``).
        """
        dim = x.shape[-1]
        speeds = []
        for d in range(dim):
            direction = torch.zeros_like(x)
            direction[..., d] = 1
            speeds.append(self._call_max_speed(u, direction, x, t))
        return math.sqrt(dim) * torch.stack(speeds).amax(0)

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

    @staticmethod
    def _on_side(tr, ut: torch.Tensor, side: str) -> torch.Tensor:
        """``[*batch, F, Qf, C]`` from ``ut [*batch, C, n_dofs]``."""
        return tr.value(ut, side).movedim(-3, -1)

    def volume_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The cell terms ``Σ_K ∫_K (F_c(u_h) · ∇φ_i + S_c(u_h) φ_i)``: ``[..., n_dofs, C]``.

        Raises
        ------
        NotImplementedError
            If the class does not override ``flux``.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_volume()
        u = self._check_state(u)
        t = self._time(t)
        if self._n_cells == 0:
            return u * 0
        ev = self.evaluator
        uq = self._at_cells(u)                                            # [*batch, E, Q, C]
        x = ev.x
        flux = self._call_flux(uq, x, t)                                  # [*batch, E, Q, C, D]
        source = self._call_source(uq, x, t)                              # [*batch, E, Q, C] or None
        del uq
        jxw = ev.JxW
        derivative = (flux * jxw[..., None, None]).movedim(-2, -4)       # [*batch, C, E, Q, D]
        del flux
        value = None if source is None else (source * jxw[..., None]).movedim(-1, -3)
        del source
        return ev.load(value=value, derivative=derivative).movedim(-2, -1)

    def facet_residual(self, u: torch.Tensor, t=0.0) -> torch.Tensor:
        r"""The facet terms, interior and boundary: ``[..., n_dofs, C]``.

        ``− Σ_f ∫_f F̂_c (φ_i⁻ − φ_i⁺) − Σ_groups Σ_f ∫_f B_c φ_i⁻``.

        Raises
        ------
        NotImplementedError
            If the class overrides neither ``numerical_flux`` nor ``flux`` and
            ``max_speed``, or has a boundary group but neither
            ``boundary_flux`` nor ``boundary_state``.
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        self._require_facet()
        u = self._check_state(u)
        t = self._time(t)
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

        Raises
        ------
        NotImplementedError
            As :meth:`volume_residual` and :meth:`facet_residual` (checked on
            the class before anything is computed, for the methods the class
            does not replace).
        ValueError
            For a state of the wrong shape, dtype or device.
        """
        if type(self).volume_residual is ConservationLaw.volume_residual:
            self._require_volume()
        if type(self).facet_residual is ConservationLaw.facet_residual:
            self._require_facet()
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
        return self.mass_inverse(self.residual(u, t))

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
        factor, scale = self._mass_factor(inverse)
        out = torch.matmul(factor, blocks)
        if scale is not None:
            out = out * scale[:, None, None]
        return out.reshape(u.shape)

    def mass(self, u: torch.Tensor) -> torch.Tensor:
        r"""The block-diagonal mass matrix applied per component: ``(M u)_i = Σ_j ∫ φ_i φ_j u_j``, ``[..., n_dofs, C]``.

        With ``|det J|`` and the rule of :attr:`mass_order` (exact on valid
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
    # projection, integrals, errors, h, time step
    # ------------------------------------------------------------------ #
    def project(self, fn, quadrature_order: Optional[int] = None) -> torch.Tensor:
        r"""The ``L2`` projection of ``fn`` onto the space: ``[n_dofs, C]``.

        Parameters
        ----------
        fn : callable
            ``fn(x [E, Q, D]) → [E, Q, C]`` (``[E, Q]`` is accepted for ``C =
            1``), converted to the law's precision and device.
        quadrature_order : int, optional
            The cell rule of the right-hand side ``∫ fn φ_i``, used as it is;
            default ``P(max(mass_order, 2p + 2))``. The mass matrix uses
            :attr:`mass_order`. A function of the space is reproduced to
            round-off when the order is at least :attr:`mass_order`.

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
        r"""``∫_Ω u_h`` per component, ``[..., C]``, with the rule of :attr:`mass_order` (exact)."""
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
        fn : callable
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

    def time_step(self, u: torch.Tensor, t=0.0, cfl: float = 0.5) -> torch.Tensor:
        r"""A stable explicit time step, ``cfl · min_K h_K / ((p + 1)(p + D) λ_K)``, without gradients.

        ``λ_K`` is the largest of: at the facet quadrature points of the cell,
        ``max_speed(u, n, x, t)`` with the facet normal (``cell_speed(u, x,
        t)`` if the class does not override ``max_speed``) for the state of
        the cell and for the state on the other side (the neighbour's; on a
        boundary facet the exterior state when the class overrides
        ``boundary_state`` and not ``boundary_flux``, else none), and
        ``cell_speed`` at the cell quadrature points. The minimum runs over
        the batch too.

        Returns
        -------
        torch.Tensor
            0-d, in the law's precision on its device; ``inf`` for zero speed,
            a mesh without cells or a batch of size zero.

        Raises
        ------
        NotImplementedError
            If the class overrides neither ``max_speed`` nor ``cell_speed``.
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
        """
        self._require_time_step()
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
        u = self._check_state(u)
        with torch.no_grad():
            t = self._time(t)
            if self._n_cells == 0 or u.numel() == 0:
                return torch.full((), math.inf, dtype=self.dtype, device=self.device)
            lam = self._cell_speeds(u, t)                                     # [*batch, E]
            p, dim = self.degree, self.space.dim
            dt = self._cell_size() / ((p + 1) * (p + dim) * lam)
            return float(cfl) * dt.min()

    def _cell_speeds(self, u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``λ_K`` of :meth:`time_step`, ``[*batch, E]``."""
        ev = self.evaluator
        lam = self._call_cell_speed(self._at_cells(u), ev.x, t).amax(-1)       # [*batch, E]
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
            s = torch.maximum(speed(self._on_side(tr, ut, "minus"), n, x),
                              speed(self._on_side(tr, ut, "plus"), n, x)).amax(-1)      # [*batch, F]
            lam = into_cells(into_cells(lam, tr.cells("minus"), s), tr.cells("plus"), s)
        exterior = self._overrides("boundary_state") and not self._overrides("boundary_flux")
        for name, trb in zip(self._boundary_names, self._boundary_traces):
            if not trb.facets.shape[0]:
                continue
            n, x = trb.normal, trb.x
            um = self._on_side(trb, ut, "minus")
            s = speed(um, n, x)
            if exterior:
                s = torch.maximum(s, speed(self._call_boundary_state(name, um, n, x, t), n, x))
            lam = into_cells(lam, trb.cells("minus"), s.amax(-1))
        return lam

    def extra_repr(self) -> str:
        space = self.space
        return (f"{getattr(space.family, 'name', space.family)!r}, degree={space.degree}, "
                f"components={self.components}, quadrature_order={self.quadrature_order}, "
                f"facet_quadrature_order={self.facet_quadrature_order}, mass_order={self.mass_order}, "
                f"n_cell={self._n_cells}, boundary={list(self._boundary_names)}")
