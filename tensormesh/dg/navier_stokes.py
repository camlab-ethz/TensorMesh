r"""The compressible Navier–Stokes equations of an ideal gas (experimental)."""
import math
import warnings
from collections.abc import Mapping

import torch

from .advection import _is_function, _shape_of
from .euler import RIEMANN_SOLVERS, CompressibleEuler
from .law import _default, _dot_normal, _outside_stacklevel, _reject_bool, _reject_complex, _scalar_constant

__all__ = ["CompressibleNavierStokes"]

_WALLS = ("adiabatic", "isothermal")


def _wall_value(name: str, value, positive: bool):
    """A value of a wall condition, checked when the condition is made: ``None``, a callable, a tensor, or numbers.

    Numbers (a number, a sequence, an array) are returned as a float or a
    tuple of floats and must be finite (and ``> 0`` if ``positive``); tensors
    are kept as they are (their values are not checked); booleans and
    complex values raise ``TypeError``; shapes are checked
    by the law.
    """
    if value is None or _is_function(value):
        return value
    _reject_bool(f"the wall {name}", value)
    _reject_complex(f"the wall {name}", value)
    if isinstance(value, torch.Tensor):
        return value
    try:
        numbers = torch.as_tensor(value, dtype=torch.float64)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"the wall {name} must be numbers, a tensor or a callable (x, t), got {value!r}") from None
    if not bool(torch.isfinite(numbers).all()) or (positive and not bool((numbers > 0).all())):
        raise ValueError(f"the wall {name} must be finite{' and positive' if positive else ''}, got {value!r}")

    def frozen(item):                                              # nested lists -> nested tuples (immutable)
        return tuple(frozen(i) for i in item) if isinstance(item, list) else item
    return frozen(numbers.tolist())


class _NoSlipWall:
    r"""A no-slip wall condition of :class:`CompressibleNavierStokes`, made by :meth:`CompressibleNavierStokes.wall`.

    Immutable, so one condition may serve several groups and laws.
    """
    __slots__ = ("velocity", "temperature")

    def __init__(self, velocity=None, temperature=None):
        object.__setattr__(self, "velocity", _wall_value("velocity", velocity, positive=False))
        object.__setattr__(self, "temperature", _wall_value("temperature", temperature, positive=True))

    def __setattr__(self, name, value):
        raise AttributeError("a wall condition is immutable; make another with CompressibleNavierStokes.wall()")

    def __delattr__(self, name):
        raise AttributeError("a wall condition is immutable")

    def __reduce__(self):
        return (_NoSlipWall, (self.velocity, self.temperature))

    @property
    def isothermal(self) -> bool:
        """Whether the wall temperature is given (else the wall is adiabatic)."""
        return self.temperature is not None

    def __repr__(self) -> str:
        return f"CompressibleNavierStokes.wall(velocity={self.velocity!r}, temperature={self.temperature!r})"


def _as_tensors(*args):
    """Tensors of the arguments; non-tensors converted to the dtype and device of the tensor arguments."""
    given = [a for a in args if isinstance(a, torch.Tensor)]
    if given:
        dtype, device = given[0].dtype, given[0].device
        for a in given[1:]:
            dtype = torch.promote_types(dtype, a.dtype)
        if not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.float64
    else:
        dtype, device = torch.float64, torch.device("cpu")
    return tuple(a if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=dtype, device=device) for a in args)


def _velocity_gradient(u: torch.Tensor, grad_u: torch.Tensor):
    r"""``(rho [...], v [..., D], grad_rho [..., D], grad_v [..., D, D])``, ``grad_v[..., i, d] = ∂_d v_i``.

    ``∇v_i = (∇(ρ v_i) − v_i ∇ρ) / ρ`` from conservative states ``u [...,
    D + 2]`` and their gradients ``grad_u [..., D + 2, D]``.
    """
    rho = u[..., 0]
    v = u[..., 1:-1] / rho[..., None]
    grad_rho = grad_u[..., 0, :]
    grad_v = (grad_u[..., 1:-1, :] - v[..., :, None] * grad_rho[..., None, :]) / rho[..., None, None]
    return rho, v, grad_rho, grad_v


def _deviatoric_stress(grad_v: torch.Tensor, mu) -> torch.Tensor:
    r"""``τ = μ (∇v + ∇v^T − (2/3)(∇·v) I)``, ``[..., D, D]``."""
    dim = grad_v.shape[-1]
    divergence = grad_v.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(dim, dtype=grad_v.dtype, device=grad_v.device)
    return mu * (grad_v + grad_v.transpose(-1, -2)) - (2.0 / 3.0) * mu * divergence[..., None, None] * eye


class CompressibleNavierStokes(CompressibleEuler):
    r"""The compressible Navier–Stokes equations of an ideal gas (experimental).

    State ``(ρ, ρ v_1, …, ρ v_D, E)``, ``C = D + 2`` components, the inviscid
    part of :class:`~tensormesh.dg.CompressibleEuler`, and the viscous flux
    (constant viscosity, zero bulk viscosity, also in 2-D, Fourier heat
    conduction)

    .. math::

        G_{0d} = 0, \qquad G_{1+i,d} = \tau_{id}, \qquad
        G_{D+1,d} = \sum_i \tau_{id} v_i + \kappa\,\partial_d T, \qquad
        \tau = \mu \big(\nabla v + \nabla v^T - \tfrac23 (\nabla\cdot v) I\big),

    with ``T = p / (ρ R)``, ``c_p = γ R / (γ − 1)`` and ``κ = μ c_p / Pr``;
    ``∇v`` and ``∇T`` come from the state and its gradient, ``∇v_i = (∇(ρ
    v_i) − v_i ∇ρ) / ρ``, ``∇p = (γ − 1)(∇E − ½ |v|² ∇ρ − ρ Σ_i v_i ∇v_i)``,
    ``∇T = (∇p − R T ∇ρ) / (ρ R)``. ``diffusivity = max(4/3, γ / Pr) μ / ρ``.
    Discretised by BR2 (see :class:`~tensormesh.dg.ConservationLaw`), with
    the Riemann solver of the inviscid part.

    Build with ``CompressibleNavierStokes.from_space(V, *, mu, gamma=1.4,
    prandtl=0.72, gas_constant=1.0, riemann="hllc", conditions=None,
    boundary=None, quadrature_order=None, facet_quadrature_order=None,
    viscous_penalty=None)``; the degree of ``V`` must be at least 1.

    Parameters
    ----------
    mu : number, torch.Tensor or nn.Parameter
        The dynamic viscosity ``μ > 0`` (required, keyword-only).
    gamma : number, torch.Tensor or nn.Parameter, optional
        The ratio of specific heats ``γ > 1``, default 1.4.
    prandtl : number, torch.Tensor or nn.Parameter, optional
        The Prandtl number ``Pr > 0``, default 0.72.
    gas_constant : number, torch.Tensor or nn.Parameter, optional
        The gas constant ``R > 0``, default 1. In conservative variables it
        enters only the state of an isothermal wall (``p``, the heat flux and
        the adiabatic wall do not depend on it) and :meth:`temperature`.
    riemann : str, optional
        The numerical flux of the inviscid part, ``"hllc"`` (default) or
        ``"rusanov"``.
    conditions : Mapping[str, condition], optional
        One condition per boundary group: a no-slip wall
        :meth:`CompressibleNavierStokes.wall`, or an exterior state (a
        sequence, array or tensor ``[C]``, or a callable ``(x, t) → [...,
        C]``), used by the Riemann solver and as the viscous boundary state
        (a far field, or the exact solution of a convergence study). The
        slip wall ``"wall"`` of :class:`~tensormesh.dg.CompressibleEuler` is
        not available. A law without boundary groups needs none.

    Notes
    -----
    *Constants.* ``gamma``, ``mu``, ``prandtl`` and ``gas_constant`` follow
    the parameter rule of :class:`~tensormesh.dg.LinearAdvection` (a number
    becomes a buffer, an :class:`~torch.nn.Parameter` a parameter, another
    tensor is used as it is) and are readable and assignable as ``law.mu``
    and so on. Numbers must be finite, ``γ > 1`` and the others ``> 0``
    (:class:`ValueError`); booleans, complex values and callables raise
    :class:`TypeError`; tensors must be 0-d (:class:`ValueError`), their
    values are not checked.

    *Walls.* :meth:`wall` gives a no-slip wall with the wall velocity ``v_w``
    (zero by default, a constant ``[D]`` or a callable ``(x, t) → [..., D]``,
    tangential to the wall, see below) and, for an isothermal
    wall, the temperature ``T_w``; without a temperature the wall is
    adiabatic. The inviscid part sees the exterior state ``(ρ, ρ (2 v_w −
    v), E')``, ``E' = E − ½ ρ |v|² + ½ ρ |2 v_w − v|²`` (the interior density
    and pressure, the velocity mirrored about the wall velocity). The viscous
    terms see the wall state ``(ρ, ρ v_w, E_w)`` with ``E_w = ρ R T_w / (γ −
    1) + ½ ρ |v_w|²`` (isothermal) or ``E_w = E − ½ ρ |v|² + ½ ρ |v_w|²``
    (adiabatic: the interior temperature), and the boundary viscous flux is
    ``G(u_b, ∇u⁻ + η r_f) · n``, whose energy component is ``(τ(u_b, ∇u⁻ + η
    r_f) n) · v_w`` on an adiabatic wall (no heat flux; zero for a wall at
    rest). With the mirror state, HLLC passes exactly no mass, tangential
    momentum and energy through a wall, also a moving one; Rusanov adds a
    tangential drag ``(q + λ) ρ (v_t − v_w)`` and a dissipative energy flux
    ``(q + λ) ρ (v − v_w) · v_w`` wherever ``v ≠ v_w`` (``q = v · n``, ``λ``
    the Rusanov speed; consistent, vanishing at convergence), hence the
    default ``"hllc"``. In a closed box of walls at rest that are adiabatic,
    the integrals of mass and total energy of :meth:`~tensormesh.dg.ConservationLaw.rhs` vanish to
    round-off with either solver. A wall velocity with a component normal to
    the wall makes both solvers pass mass and energy through it (the mirror
    state is then that of a wall moving along its normal): a constant given
    as numbers with ``|v_w · n| > sqrt(ε) |v_w|`` at a facet point of its
    group (``ε`` the machine epsilon of the law's precision; compared on
    ``v_w`` divided by its largest component, so at any scale representable
    in the law's dtype: a component beyond its range becomes infinite, and
    the velocity is not checked) warns (:class:`UserWarning`) when the law
    is built; tensors and callables are not checked.

    The public :meth:`boundary_viscous_flux` of this class returns the flux
    the law uses (with the wall treatment); a subclass that overrides it
    replaces the wall treatment.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.dg import CompressibleNavierStokes

        NS = CompressibleNavierStokes
        law = NS.from_space(V, mu=1e-2, boundary={"lid": "top", "walls": "sides"},
                            conditions={"lid": NS.wall(velocity=[1.0, 0.0], temperature=1.0),
                                        "walls": NS.wall()})                 # adiabatic, at rest
        u = law.project(lambda x: NS.conservative(torch.ones(x.shape[:-1]), torch.zeros_like(x),
                                                  torch.full(x.shape[:-1], 10.0)))
        dudt = law.rhs(u)
        dt = law.time_step(u)
    """

    _CONSTANTS = ("gamma", "mu", "prandtl", "gas_constant")

    def __post_init__(self, *, mu, gamma=1.4, prandtl=0.72, gas_constant=1.0, riemann="hllc", conditions=None):
        if not isinstance(riemann, str) or riemann not in RIEMANN_SOLVERS:
            raise ValueError(f"riemann must be one of {RIEMANN_SOLVERS}, got {riemann!r}")
        self.riemann = riemann
        self.gamma = gamma
        self.mu = mu
        self.prandtl = prandtl
        self.gas_constant = gas_constant
        self._set_conditions(conditions)

    @staticmethod
    def wall(velocity=None, temperature=None):
        r"""A no-slip wall condition for ``conditions``: immutable, reusable for several groups and laws.

        Values follow the parameter rule when a law stores them (per group,
        as ``_wall_velocity_i`` and ``_wall_temperature_i``, ``i`` the
        position of the group; ``load_state_dict`` restores them by the name
        of the group).

        Parameters
        ----------
        velocity : array_like, torch.Tensor, nn.Parameter or collections.abc.Callable, optional
            The wall velocity ``v_w``: a constant ``[D]`` or ``(x, t) → [...,
            D]``; ``None`` (default) for a wall at rest. It must be tangential
            to the wall: numbers that are not warn when a law is built with
            the condition (tensors and callables are not checked).
        temperature : number, torch.Tensor, nn.Parameter or collections.abc.Callable, optional
            The wall temperature ``T_w`` of an isothermal wall: a positive
            number, a tensor of shape ``()`` or ``[1]``, or ``(x, t) → [...]``
            or ``[..., 1]``; ``None`` (default) for an adiabatic wall.

        Raises
        ------
        ValueError
            For numbers that are not finite, or a temperature that is not
            positive (checked here); shapes and dimensions are checked by
            :meth:`~tensormesh.dg.ConservationLaw.from_space`.
        TypeError
            For boolean or complex values.
        """
        return _NoSlipWall(velocity, temperature)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def temperature(u, gamma=1.4, gas_constant=1.0) -> torch.Tensor:
        r"""``T = p / (ρ R)`` ``[...]`` from conservative states ``u [..., D + 2]``.

        A ``u`` that is not a tensor is converted to ``float64`` on the CPU.
        """
        rho, _, p = CompressibleEuler.primitive(u, gamma)
        return p / (rho * gas_constant)

    @staticmethod
    def stress(u, grad_u, mu) -> torch.Tensor:
        r"""The viscous stress ``τ = μ (∇v + ∇v^T − (2/3)(∇·v) I)``: ``[..., D, D]``.

        From conservative states ``u [..., D + 2]`` and their gradients
        ``grad_u [..., D + 2, D]`` (the derivative axis last), batched.
        Arguments that are not tensors are converted to the dtype and device
        of the tensor arguments (``float64`` on the CPU when none is a
        tensor).
        """
        u, grad_u, mu = _as_tensors(u, grad_u, mu)
        _, _, _, grad_v = _velocity_gradient(u, grad_u)
        return _deviatoric_stress(grad_v, mu)

    # ------------------------------------------------------------------ #
    # constants and conditions
    # ------------------------------------------------------------------ #
    def _check_constant(self, name, value):
        if name == "gamma":
            return _scalar_constant(f"{type(self).__name__}.gamma", value, 1.0)
        if name in ("mu", "prandtl", "gas_constant"):
            return _scalar_constant(f"{type(self).__name__}.{name}", value, 0.0)
        return super()._check_constant(name, value)

    def _set_conditions(self, conditions) -> None:
        names = self._boundary_names
        if conditions is None:
            conditions = {}
        elif not isinstance(conditions, Mapping):
            raise TypeError(f"conditions must be a mapping from boundary group names to conditions, got "
                            f"{type(conditions).__name__}")
        unknown = [name for name in conditions if name not in names]
        if unknown:
            raise ValueError(f"conditions for unknown boundary groups {unknown}; the groups are {list(names)}")
        missing = [name for name in names if name not in conditions]
        if missing:
            raise ValueError(f"the boundary groups {missing} have no condition; give CompressibleNavierStokes.wall(), "
                             f"a constant state [C] or a callable (x, t) -> [..., C] for every group")
        kinds, functions = [], {}
        C, D = self.components, self.space.dim
        for i, name in enumerate(names):
            condition = conditions[name]
            if isinstance(condition, _NoSlipWall):
                velocity, temperature = condition.velocity, condition.temperature
                if velocity is not None and not _is_function(velocity):
                    shape = _shape_of(velocity, f"the wall velocity of the group {name!r}")
                    if shape != (D,):
                        raise ValueError(f"a constant wall velocity must have the shape [D] = [{D}], got "
                                         f"{list(shape)} for the group {name!r}")
                    if not isinstance(velocity, torch.Tensor):
                        self._warn_normal_wall_velocity(i, name, velocity)
                if temperature is not None and not _is_function(temperature):
                    shape = _shape_of(temperature, f"the wall temperature of the group {name!r}")
                    if shape not in ((), (1,)):
                        raise ValueError(f"a constant wall temperature must be a number or a tensor of shape () or "
                                         f"[1], got {list(shape)} for the group {name!r}")
                kinds.append("isothermal" if temperature is not None else "adiabatic")
                self._store_group_constant(i, "wall_velocity", velocity)
                self._store_group_constant(i, "wall_temperature", temperature)
            elif isinstance(condition, str):
                if condition == "wall":
                    raise ValueError(f"the slip wall 'wall' of CompressibleEuler is not a condition of "
                                     f"{type(self).__name__} (group {name!r}); use CompressibleNavierStokes.wall() "
                                     f"for a no-slip wall")
                raise ValueError(f"unknown condition {condition!r} for the group {name!r}; give "
                                 f"CompressibleNavierStokes.wall(), a constant state [C] or a callable")
            elif _is_function(condition):
                kinds.append("function")
                functions[i] = condition
            else:
                _reject_bool(f"the condition of the group {name!r}", condition)
                _reject_complex(f"the condition of the group {name!r}", condition)
                shape = _shape_of(condition, f"the condition of the group {name!r}")
                if shape != (C,):
                    raise ValueError(f"a constant exterior state must have the shape [C] = [{C}], got {list(shape)} "
                                     f"for the group {name!r}")
                kinds.append("state")
                self._store_group_constant(i, "condition", condition)
        self._condition_kinds = tuple(kinds)
        self._condition_functions = functions

    def _warn_normal_wall_velocity(self, i: int, name: str, velocity) -> None:
        """Warn when the constant wall velocity of group ``i`` (numbers) has a component normal to its facets.

        The normals are those of the trace of the group, from an evaluator of the check's own on its facets, rule
        and points: the evaluators of the law keep nothing of the check (cached geometry would be served for
        other points given through ``torch.func.functional_call``, which have the same version counter).
        """
        trace = self._boundary_traces[i]
        if trace.facets.numel() == 0:
            return
        with torch.no_grad():
            v = torch.tensor(velocity, dtype=trace.dtype, device=trace.device)
            largest = v.abs().max()
            # at rest, or a component beyond the range of the dtype (inf here): nothing can warn, no normal is read
            if not bool(largest > 0) or not bool(torch.isfinite(largest)):
                return
            # divided by its largest component, so that neither the norm nor v · n overflows or underflows
            v = v / largest
            own = self.space.trace(trace.facets, trace.quadrature_order)
            own.update_points(trace.points)
            n = own.normal                                                         # [F, Qf, D], outward
            normal, size, largest = float((n * v).sum(-1).abs().max()), float(v.norm()), float(largest)
        if normal > math.sqrt(torch.finfo(n.dtype).eps) * size:
            warnings.warn(f"{type(self).__name__}: the wall velocity {list(velocity)} of the group {name!r} is not "
                          f"tangential to the wall (|v_w · n| up to {normal * largest:.3g} at its facet points, "
                          f"|v_w| = {size * largest:.3g}): mass and energy flow through such a wall", UserWarning,
                          stacklevel=_outside_stacklevel())

    def _wall_velocity(self, i: int, x, t):
        """The wall velocity of group ``i``: ``None`` (at rest), ``[D]`` or ``[*points, D]``."""
        velocity = getattr(self, f"_wall_velocity_{i}")
        if _is_function(velocity):
            return self._broadcast(f"the wall velocity of the group {self._boundary_names[i]!r}",
                                   velocity(x, t), x.shape)
        return velocity

    def _wall_temperature(self, i: int, x, t):
        """The wall temperature of group ``i``: ``[]`` or ``[*points]``."""
        temperature = getattr(self, f"_wall_temperature_{i}")
        if not _is_function(temperature):
            return temperature.reshape(())
        name = f"the wall temperature of the group {self._boundary_names[i]!r}"
        r = temperature(x, t)
        if not isinstance(r, torch.Tensor):
            _reject_bool(name, r)
            _reject_complex(name, r)
            r = torch.as_tensor(r, dtype=self.dtype, device=self.device)
        points = tuple(x.shape[:-1])
        if r.dim() == len(points) + 1 and r.shape[-1] == 1:
            r = r[..., 0]                                          # [..., 1] -> [...]
        return self._broadcast(name, r, points)

    # ------------------------------------------------------------------ #
    # the user functions of ConservationLaw
    # ------------------------------------------------------------------ #
    def boundary_state(self, name, u, n, x, t):
        r"""The exterior state of the Riemann solver: the mirror state on walls, else the given state."""
        i = self._boundary_names.index(name)
        if self._condition_kinds[i] not in _WALLS:
            return super().boundary_state(name, u, n, x, t)
        rho, momentum, energy = u[..., :1], u[..., 1:-1], u[..., -1:]
        wall = self._wall_velocity(i, x, t)
        if wall is None:
            return torch.cat([rho, -momentum, energy], dim=-1)
        v = momentum / rho
        mirrored = 2 * wall - v
        energy = energy - 0.5 * (momentum * v).sum(-1, keepdim=True) + 0.5 * rho * (mirrored * mirrored).sum(
            -1, keepdim=True)
        return torch.cat([rho, rho * mirrored, energy], dim=-1)

    def viscous_boundary_state(self, name, u, n, x, t):
        r"""The state of the viscous terms: ``(ρ, ρ v_w, E_w)`` on walls, else the given state."""
        i = self._boundary_names.index(name)
        kind = self._condition_kinds[i]
        if kind not in _WALLS:
            return self.boundary_state(name, u, n, x, t)
        rho = u[..., :1]
        if kind == "isothermal":
            T = self._wall_temperature(i, x, t)
            internal = rho * (self.gas_constant * T)[..., None] / (self.gamma - 1)
        else:
            momentum = u[..., 1:-1]
            internal = u[..., -1:] - 0.5 * (momentum * momentum).sum(-1, keepdim=True) / rho
        wall = self._wall_velocity(i, x, t)
        if wall is None:
            return torch.cat([rho, torch.zeros_like(u[..., 1:-1]), internal], dim=-1)
        return torch.cat([rho, rho * wall, internal + 0.5 * rho * (wall * wall).sum(-1, keepdim=True)], dim=-1)

    def viscous_flux(self, u, grad_u, x, t):
        r"""``G(u, ∇u)``: ``[..., D + 2, D]``, see the class docstring."""
        gamma, mu, R = self.gamma, self.mu, self.gas_constant
        rho, v, grad_rho, grad_v = _velocity_gradient(u, grad_u)
        tau = _deviatoric_stress(grad_v, mu)                                       # [..., D, D]
        p = (gamma - 1) * (u[..., -1] - 0.5 * rho * (v * v).sum(-1))
        grad_p = (gamma - 1) * (grad_u[..., -1, :] - 0.5 * (v * v).sum(-1, keepdim=True) * grad_rho
                                - rho[..., None] * (v[..., :, None] * grad_v).sum(-2))
        T = p / (rho * R)
        grad_T = (grad_p - (R * T)[..., None] * grad_rho) / (rho * R)[..., None]
        kappa = mu * gamma * R / ((gamma - 1) * self.prandtl)                       # μ c_p / Pr
        energy = (v[..., :, None] * tau).sum(-2) + kappa * grad_T                  # Σ_i τ_id v_i + κ ∂_d T
        return torch.cat([torch.zeros_like(grad_rho)[..., None, :], tau, energy[..., None, :]], dim=-2)

    def diffusivity(self, u, x, t):
        r"""``max(4/3, γ / Pr) μ / ρ``."""
        return torch.clamp(self.gamma / self.prandtl, min=4.0 / 3.0) * self.mu / u[..., 0]

    @_default
    def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
        r"""The viscous flux into the boundary facet: ``G(u_b, grad_u) · n``, without heat flux on adiabatic walls."""
        return self._navier_stokes_boundary_flux(name, ub, grad_u, n, x, t, None, None)

    # ------------------------------------------------------------------ #
    # private hooks
    # ------------------------------------------------------------------ #
    def _boundary_viscous_flux_at(self, name, u, ub, grad_u, n, x, t, cells, context):
        if self._overrides("boundary_viscous_flux"):                   # a subclass replaced the wall treatment
            return super()._boundary_viscous_flux_at(name, u, ub, grad_u, n, x, t, cells, context)
        return self._navier_stokes_boundary_flux(name, ub, grad_u, n, x, t, cells, context)

    def _navier_stokes_boundary_flux(self, name, ub, grad_u, n, x, t, cells, context):
        r"""``G(u_b, grad_u) · n`` through :meth:`_viscous_flux_at`; on adiabatic walls the energy component is
        ``(τ(u_b, grad_u) n) · v_w`` (the momentum components dotted with the wall velocity)."""
        flux = _dot_normal(self._call_viscous_flux(ub, grad_u, x, t, cells, context), n)    # [..., C]
        i = self._boundary_names.index(name)
        if self._condition_kinds[i] != "adiabatic":
            return flux
        wall = self._wall_velocity(i, x, t)
        if wall is None:
            work = torch.zeros_like(flux[..., -1:])
        else:
            work = (flux[..., 1:-1] * wall).sum(-1, keepdim=True)
        return torch.cat([flux[..., :-1], work], dim=-1)
