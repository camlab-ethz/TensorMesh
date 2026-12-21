r"""The compressible Euler equations of an ideal gas (experimental)."""
from collections.abc import Mapping

import torch

from .advection import _is_function, _shape_of
from .law import ConservationLaw, _reject_bool, _reject_complex

__all__ = ["CompressibleEuler"]

RIEMANN_SOLVERS = ("rusanov", "hllc")


class CompressibleEuler(ConservationLaw):
    r"""The compressible Euler equations of an ideal gas (experimental).

    State ``(ρ, ρ v_1, …, ρ v_D, E)``, ``C = D + 2`` components
    (:meth:`n_components`). With ``p = (γ − 1)(E − ½ ρ |v|²)`` and ``c =
    sqrt(γ p / ρ)``: ``F[0, d] = ρ v_d``, ``F[1 + i, d] = ρ v_i v_d + p δ_id``,
    ``F[D + 1, d] = (E + p) v_d``, ``max_speed = |v · n| + c``,
    ``cell_speed = |v| + c``.

    Build with ``CompressibleEuler.from_space(V, gamma=1.4,
    riemann="rusanov", conditions=None, boundary=None, quadrature_order=None,
    facet_quadrature_order=None)``.

    Parameters
    ----------
    gamma : number, torch.Tensor or nn.Parameter, optional
        The ratio of specific heats, default 1.4. A number must be a scalar
        ``> 1``, a tensor 0-d (its value is not checked). Follows the rule of
        :class:`~tensormesh.dg.LinearAdvection` for constants (buffer,
        parameter, or a tensor kept as it is).
    riemann : str, optional
        The numerical flux: ``"rusanov"`` (default) or ``"hllc"``.
    conditions : Mapping[str, condition], optional
        One condition per boundary group: ``"wall"`` (the exterior state with
        the normal momentum reflected, ``(ρ, ρv − 2 (ρv · n) n, E)``), a
        constant exterior state (a sequence, array or tensor ``[C]``, stored
        under the rule for constants as ``_condition_i``, ``i`` the position
        of the group; ``load_state_dict`` restores it by the name of the
        group, see the notes on checkpoints of
        :class:`~tensormesh.dg.ConservationLaw`), or a callable ``(x, t) →
        [..., C]`` (a far field, an exact solution). A law without boundary
        groups needs none.

    Raises
    ------
    ValueError
        For an unknown Riemann solver, a numeric ``gamma`` that is not a
        scalar ``> 1``, a tensor ``gamma`` that is not 0-d, a group without a
        condition, a condition for an unknown group, another string than
        ``"wall"`` or a constant state of another shape than ``[C]``.
    TypeError
        If ``conditions`` is neither a mapping nor ``None``, and for a
        boolean or complex ``gamma`` or constant state.

    Notes
    -----
    HLLC (Toro) with the wave-speed estimates ``S_L = min(q_L − c_L, q_R −
    c_R)``, ``S_R = max(q_L + c_L, q_R + c_R)`` (``q = v · n``, ``L`` the minus
    state), the contact speed ``S* = [p_R − p_L + ρ_L q_L (S_L − q_L) − ρ_R
    q_R (S_R − q_R)] / [ρ_L (S_L − q_L) − ρ_R (S_R − q_R)]``, the star states
    ``U*_K = ρ_K (S_K − q_K) / (S_K − S*) (1, v_K + (S* − q_K) n, E_K / ρ_K +
    (S* − q_K)(S* + p_K / (ρ_K (S_K − q_K))))`` and the flux ``F_L · n`` if
    ``S_L ≥ 0``, ``F_L · n + S_L (U*_L − U_L)`` if ``S_L < 0 ≤ S*``, ``F_R · n +
    S_R (U*_R − U_R)`` if ``S* < 0 ≤ S_R``, ``F_R · n`` if ``S_R < 0``. For
    admissible states (``ρ, p > 0``) no denominator vanishes and ``S_L < S* <
    S_R``; the flux is continuous where the branches meet. With these
    estimates the scheme is **not** provably positivity preserving, and
    without shock capturing only smooth flows are computable.

    *Shock capturing* (``shock_capturing=``
    :class:`~tensormesh.dg.ArtificialViscosity`): the named sensors
    ``"density"`` (the default), ``"pressure"`` and ``"density_pressure"``
    (``ρ p``) use the law's own ``gamma`` (:meth:`primitive`), and the wave
    speed of the scaling is ``sqrt(|v|² + 1e-12 c²) + c``, smooth at ``v =
    0`` (a gas at rest, the initial state of a shock tube), where
    ``cell_speed`` is not differentiable. The artificial viscosity passes no
    flux through boundary facets, so in a closed box of slip walls the
    integrals of mass and total energy of :meth:`~tensormesh.dg.ConservationLaw.rhs` vanish with shock
    capturing as without it.

    Examples
    --------
    .. code-block:: python

        import torch
        from tensormesh.dg import CompressibleEuler

        far = CompressibleEuler.conservative(1.0, [0.5, 0.0], 1.0)          # float64 on the CPU, as V's points
        law = CompressibleEuler.from_space(V, riemann="hllc",
                                           boundary={"wall": "obstacle", "far": "outer"},
                                           conditions={"wall": "wall", "far": far})
        u = law.project(lambda x: far.expand(*x.shape[:-1], 4))

    With shock capturing (a pressure sensor, the default strength and
    threshold):

    .. code-block:: python

        from tensormesh.dg import ArtificialViscosity

        law = CompressibleEuler.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                                           shock_capturing=ArtificialViscosity(sensor="pressure"))
    """

    _CONSTANTS = ("gamma",)
    _NAMED_SENSORS = ("density", "pressure", "density_pressure")
    _DEFAULT_SENSOR = "density"

    @classmethod
    def n_components(cls, space) -> int:
        """``D + 2``."""
        return space.dim + 2

    def __post_init__(self, gamma=1.4, riemann="rusanov", conditions=None):
        if not isinstance(riemann, str) or riemann not in RIEMANN_SOLVERS:
            raise ValueError(f"riemann must be one of {RIEMANN_SOLVERS}, got {riemann!r}")
        self.riemann = riemann
        self.gamma = gamma
        self._set_conditions(conditions)

    def _check_constant(self, name, value):
        if name == "gamma":
            if isinstance(value, torch.Tensor):                  # a tensor or a parameter: 0-d, values unchecked
                if value.dim() != 0:
                    raise ValueError(f"a tensor gamma must be 0-d, got the shape {list(value.shape)}")
                return value
            try:
                g = torch.as_tensor(value, dtype=torch.float64)
            except (TypeError, ValueError, RuntimeError):
                raise ValueError(f"gamma must be a number > 1 or a 0-d tensor, got {value!r}") from None
            if g.dim() != 0 or not bool(g > 1):
                raise ValueError(f"gamma must be a scalar > 1, got {value!r}")
        return value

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
            raise ValueError(f"the boundary groups {missing} have no condition; give 'wall', a constant state "
                             f"[C] or a callable (x, t) -> [..., C] for every group")
        kinds, functions = [], {}
        C = self.components
        for i, name in enumerate(names):
            condition = conditions[name]
            if isinstance(condition, str):
                if condition != "wall":
                    raise ValueError(f"unknown condition {condition!r} for the group {name!r}; strings: 'wall'")
                kinds.append("wall")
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

    def _boundary_kinds(self):
        """The kinds of the conditions of the boundary groups, in order (checked by ``load_state_dict``)."""
        return tuple(self._condition_kinds)

    # ------------------------------------------------------------------ #
    # conversions
    # ------------------------------------------------------------------ #
    @staticmethod
    def primitive(u: torch.Tensor, gamma=1.4):
        r"""``(rho [...], v [..., D], p [...])`` from conservative states ``u [..., D + 2]``.

        A ``u`` that is not a tensor (a sequence, an array) is converted to
        ``float64`` on the CPU.
        """
        if not isinstance(u, torch.Tensor):
            u = torch.as_tensor(u, dtype=torch.float64)
        rho = u[..., 0]
        momentum = u[..., 1:-1]
        v = momentum / rho[..., None]
        p = (gamma - 1) * (u[..., -1] - 0.5 * (momentum * v).sum(-1))
        return rho, v, p

    @staticmethod
    def conservative(rho, v, p, gamma=1.4) -> torch.Tensor:
        r"""``[..., D + 2]`` from ``rho [...]``, ``v [..., D]``, ``p [...]`` (broadcast together).

        Arguments that are not tensors (numbers, sequences, arrays) are
        converted to the dtype and device of the tensor arguments (the
        promotion of their dtypes; ``float64`` on the CPU when none is a
        tensor).
        """
        given = [a for a in (rho, v, p) if isinstance(a, torch.Tensor)]
        if given:
            dtype, device = given[0].dtype, given[0].device
            for a in given[1:]:
                dtype = torch.promote_types(dtype, a.dtype)
            if not (dtype.is_floating_point or dtype.is_complex):
                dtype = torch.float64
        else:
            dtype, device = torch.float64, torch.device("cpu")
        rho, v, p = (a if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=dtype, device=device)
                     for a in (rho, v, p))
        momentum = rho[..., None] * v
        energy = p / (gamma - 1) + 0.5 * rho * (v * v).sum(-1)
        lead = torch.broadcast_shapes(momentum.shape[:-1], energy.shape)
        momentum = momentum.expand(lead + momentum.shape[-1:])
        return torch.cat([rho.expand(lead)[..., None], momentum, energy.expand(lead)[..., None]], dim=-1)

    def _primitive(self, u):
        rho, v, p = self.primitive(u, self.gamma)
        return rho, v, p, torch.sqrt(self.gamma * p / rho)

    # ------------------------------------------------------------------ #
    # the user functions of ConservationLaw
    # ------------------------------------------------------------------ #
    def flux(self, u, x, t):
        rho, v, p = self.primitive(u, self.gamma)
        dim = v.shape[-1]
        momentum = u[..., 1:-1]
        eye = torch.eye(dim, dtype=u.dtype, device=u.device)
        inner = momentum[..., :, None] * v[..., None, :] + p[..., None, None] * eye       # [..., D, D]
        energy = (u[..., -1] + p)[..., None] * v                                            # [..., D]
        return torch.cat([momentum[..., None, :], inner, energy[..., None, :]], dim=-2)    # [..., C, D]

    def max_speed(self, u, n, x, t):
        rho, v, p, c = self._primitive(u)
        return (v * n).sum(-1).abs() + c

    def cell_speed(self, u, x, t):
        rho, v, p, c = self._primitive(u)
        return torch.linalg.vector_norm(v, dim=-1) + c

    def _av_wave_speed(self, u, x, t):
        r"""``sqrt(|v|² + 1e-12 c²) + c``: the wave speed of shock capturing, smooth at ``v = 0``."""
        rho, v, p = self.primitive(u, self.gamma)
        c2 = self.gamma * p / rho
        return torch.sqrt((v * v).sum(-1) + 1e-12 * c2) + torch.sqrt(c2)

    def admissibility(self, u, x, t):
        r"""``{"density": ρ, "pressure": p}``: an admissible state has both positive (and is finite).

        Checked at every point the residual evaluates by
        :meth:`~tensormesh.dg.ConservationLaw.check_admissible`,
        :class:`~tensormesh.dg.AdmissibilityCheck` and
        :meth:`~tensormesh.dg.ConservationLaw.time_step`.
        """
        rho, v, p = self.primitive(u, self.gamma)
        return {"density": rho, "pressure": p}

    def _named_indicator(self, name, u):
        r"""The named sensors of shock capturing: ``"density"``, ``"pressure"``, ``"density_pressure"`` (``ρ p``)."""
        if name == "density":
            return u[..., 0]
        rho, v, p = self.primitive(u, self.gamma)
        if name == "pressure":
            return p
        if name == "density_pressure":
            return rho * p
        return super()._named_indicator(name, u)

    def boundary_state(self, name, u, n, x, t):
        i = self._boundary_names.index(name)
        kind = self._condition_kinds[i]
        if kind == "wall":
            momentum = u[..., 1:-1]
            normal = (momentum * n).sum(-1, keepdim=True)
            return torch.cat([u[..., :1], momentum - 2 * normal * n, u[..., -1:]], dim=-1)
        if kind == "function":
            return self._broadcast(f"conditions[{name!r}]", self._condition_functions[i](x, t),
                                   tuple(x.shape[:-1]) + (self.components,))
        return getattr(self, f"_condition_{i}")

    def numerical_flux(self, um, up, n, x, t):
        r"""HLLC or Rusanov (``riemann``), see the class notes."""
        if self.riemann == "hllc":
            return self._hllc(um, up, n)
        return self._rusanov(um, up, n)

    # ------------------------------------------------------------------ #
    # Riemann solvers
    # ------------------------------------------------------------------ #
    def _normal_flux(self, u, n):
        """``(F(u) · n, rho, v, p, q, c)``."""
        rho, v, p, c = self._primitive(u)
        q = (v * n).sum(-1)
        f = torch.cat([(rho * q)[..., None], u[..., 1:-1] * q[..., None] + p[..., None] * n,
                       ((u[..., -1] + p) * q)[..., None]], dim=-1)
        return f, rho, v, p, q, c

    def _rusanov(self, um, up, n):
        fl, _, _, _, ql, cl = self._normal_flux(um, n)
        fr, _, _, _, qr, cr = self._normal_flux(up, n)
        lam = torch.maximum(ql.abs() + cl, qr.abs() + cr)
        return 0.5 * (fl + fr) - 0.5 * lam[..., None] * (up - um)

    def _hllc(self, um, up, n):
        fl, rl, vl, pl, ql, cl = self._normal_flux(um, n)
        fr, rr, vr, pr, qr, cr = self._normal_flux(up, n)
        sl = torch.minimum(ql - cl, qr - cr)
        sr = torch.maximum(ql + cl, qr + cr)
        dl = rl * (sl - ql)
        dr = rr * (sr - qr)
        star = (pr - pl + dl * ql - dr * qr) / (dl - dr)

        def star_state(u, rho, v, p, q, s, d):
            scale = d / (s - star)                                    # ρ_K (S_K − q_K) / (S_K − S*)
            momentum = scale[..., None] * (v + (star - q)[..., None] * n)
            energy = scale * (u[..., -1] / rho + (star - q) * (star + p / d))
            return torch.cat([scale[..., None], momentum, energy[..., None]], dim=-1)

        fsl = fl + sl[..., None] * (star_state(um, rl, vl, pl, ql, sl, dl) - um)
        fsr = fr + sr[..., None] * (star_state(up, rr, vr, pr, qr, sr, dr) - up)
        return torch.where((sl >= 0)[..., None], fl,
                           torch.where((star >= 0)[..., None], fsl,
                                       torch.where((sr >= 0)[..., None], fsr, fr)))
