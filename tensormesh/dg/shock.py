r"""Shock capturing by a cell-wise artificial viscosity (experimental).

:class:`ArtificialViscosity` adds a Laplacian viscosity ``∇·(ε_K ∇u)`` to every
component of a :class:`~tensormesh.dg.ConservationLaw` of degree ``p >= 1``,
with ``ε_K`` constant per cell, switched on by a smoothness sensor (the decay
of the modal coefficients of an indicator variable, after Persson and
Peraire), scaled with the local wave speed and ``h / p``, and discretised by
the BR2 machinery of the viscous terms. No limiter is involved, so the
residual stays differentiable almost everywhere (in the state, the
parameters of the law and of the viscosity, and the mesh points).

**Experimental:** the interface may still change.
"""
import math
import numbers
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..space._moments import monomial_values, monomials, orthonormal_basis

__all__ = ["ArtificialViscosity"]

#: the named indicators of laws derived from :class:`~tensormesh.dg.CompressibleEuler`
NAMED_SENSORS = ("density", "pressure", "density_pressure")
#: the numeric parameters (buffers, parameters or plain tensors)
_NUMBERS = ("strength", "threshold", "width", "threshold_offset")


def sensor_constants(dtype: torch.dtype) -> Tuple[float, float]:
    r"""``(δ, r_min)`` of the energy ratio ``r_K = clamp(E_top / (E_all + δ), min=r_min)`` for ``dtype``.

    ``(1e-30, 1e-16)`` in ``float64``, ``(1e-8, 1e-12)`` otherwise (``float32``:
    ``δ⁴ = 1e-32`` stays a normal number, so second derivatives are finite).
    """
    return (1e-30, 1e-16) if dtype == torch.float64 else (1e-8, 1e-12)


@lru_cache(maxsize=None)
def _modes(dim: int, degree: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exponents, orthonormal coefficients (float64) of ``P_p`` and ``dim P_{p-1}``."""
    with torch.inference_mode(False):
        exponents = torch.tensor(monomials(dim, degree), dtype=torch.long).reshape(-1, dim)
        coefficients = orthonormal_basis(dim, degree)
    return exponents, coefficients, len(monomials(dim, degree - 1))


def modal_table(dim: int, degree: int, weights: torch.Tensor, points: torch.Tensor) -> Tuple[torch.Tensor, int]:
    r"""``(T [Q, n], n_low)``: ``T[q, α] = D! w_q ψ_α(ξ_q)`` and ``n_low = dim P_{p−1}``.

    ``ψ_α`` is the orthonormal basis of ``P_p`` on the reference simplex
    (:func:`~tensormesh.space._moments.orthonormal_basis`, orthonormal for
    ``D! ∫``, ordered by total degree), ``(w_q, ξ_q)`` the reference rule;
    the modal coefficients of values ``g [..., Q]`` are ``g @ T``, the last
    ``n − n_low`` of them span the orthogonal complement of ``P_{p−1}``.
    Float64 on the CPU.
    """
    exponents, coefficients, n_low = _modes(dim, degree)
    points = points.to(dtype=torch.float64, device="cpu")
    psi = monomial_values(points, exponents) @ coefficients.transpose(0, 1)            # [Q, n]
    table = (math.factorial(dim) * weights.to(dtype=torch.float64, device="cpu"))[:, None] * psi
    return table, n_low


def modal_sensor(g: torch.Tensor, table: torch.Tensor, n_low: int) -> torch.Tensor:
    r"""``s_K = log10(clamp(E_top / (E_all + δ), min=r_min))`` from indicator values ``g [..., E, Q]``: ``[..., E]``."""
    c = g @ table                                                                     # [..., E, n]
    energy = c * c
    total = energy.sum(-1)
    top = energy[..., n_low:].sum(-1)
    delta, r_min = sensor_constants(g.dtype)
    return torch.log10(torch.clamp(top / (total + delta), min=r_min))


def _check_sensor(sensor):
    """The sensor as given, validated independently of a law (see :class:`ArtificialViscosity`)."""
    if sensor is None:
        return None
    if isinstance(sensor, bool):
        raise TypeError(f"sensor must be None, a component index (int), a name or a callable, got the bool "
                        f"{sensor!r}")
    if isinstance(sensor, str):
        if sensor not in NAMED_SENSORS:
            raise ValueError(f"unknown sensor {sensor!r}; the named sensors are {NAMED_SENSORS}")
        return sensor
    if isinstance(sensor, numbers.Integral):
        if sensor < 0:
            raise ValueError(f"a sensor component index must be non-negative, got {sensor}")
        return int(sensor)
    if callable(sensor) and not isinstance(sensor, torch.Tensor):
        return sensor
    raise TypeError(f"sensor must be None, a component index (int), one of {NAMED_SENSORS} or a callable "
                    f"g(u [..., C]) -> [...], got {type(sensor).__name__}")


def _check_number(name: str, value):
    """A numeric parameter validated: a float for numbers, the tensor itself, or ``None`` (``threshold*``)."""
    optional = name in ("threshold", "threshold_offset")
    if value is None:
        if optional:
            return None
        raise TypeError(f"ArtificialViscosity.{name} must be a real number or a 0-d real floating tensor, got None")
    if isinstance(value, torch.Tensor):                    # a tensor or a parameter: 0-d real floating, unchecked
        if value.dtype == torch.bool or value.is_complex() or not value.is_floating_point():
            raise TypeError(f"a tensor ArtificialViscosity.{name} must be real floating, got {value.dtype}")
        if value.dim() != 0:
            raise ValueError(f"a tensor ArtificialViscosity.{name} must be 0-d, got the shape {list(value.shape)}")
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"ArtificialViscosity.{name} must be a real number or a 0-d real floating tensor, got "
                        f"{type(value).__name__}")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"ArtificialViscosity.{name} must be finite, got {value!r}")
    if name == "strength" and x < 0:
        raise ValueError(f"ArtificialViscosity.strength must be >= 0, got {value!r}")
    if name == "width" and x <= 0:
        raise ValueError(f"ArtificialViscosity.width must be > 0, got {value!r}")
    return x


def _check_sweeps(value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"ArtificialViscosity.sweeps must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"ArtificialViscosity.sweeps must be a non-negative int, got {value}")
    return int(value)


class ArtificialViscosity(nn.Module):
    r"""Shock capturing by a cell-wise artificial viscosity for :class:`~tensormesh.dg.ConservationLaw` (experimental).

    Give it to a law, ``Law.from_space(V, ..., shock_capturing=av)`` (or
    assign ``law.shock_capturing = av``): the law adds the viscous flux
    ``G_av = ε_K ∇u`` on every component, with ``ε_K`` constant per cell,

    .. math::

        \varepsilon_K = c_\varepsilon\, \theta_K\, h_K \lambda_K / p, \qquad
        \theta_K = \sin^2\!\Big(\frac\pi2\,
        \mathrm{clamp}\big(\tfrac{s_K - s_0}{2\kappa} + \tfrac12, 0, 1\big)\Big),

    ``h_K`` the cell size of the law (:attr:`ConservationLaw.h`), ``λ_K`` the
    largest wave speed at the cell quadrature points (``cell_speed`` of the
    law, smoothed where it is not differentiable) and ``s_K`` the
    smoothness sensor below. ``θ_K`` is exactly zero for ``s_K <= s_0 − κ``
    (so smooth solutions are untouched and keep the order ``p + 1``), one
    for ``s_K >= s_0 + κ``, and continuously differentiable. Then ``sweeps``
    times ``ε_K ← max(ε_K, ½ max_{K' ~ K} ε_{K'})`` over the facet neighbours
    (interior facets, periodic ones included), so that the viscosity does
    not end abruptly next to a shock (computed on ``θ h λ / p`` with ``c_ε``
    applied last: the same values for ``c_ε >= 0``, and the derivative with
    respect to ``c_ε`` at ``c_ε = 0`` is the one from above).

    *Sensor.* An indicator ``g(u)`` at the cell quadrature points (a
    component, a named quantity or a callable) is projected on the
    orthonormal basis ``ψ_α`` of ``P_p`` on the reference simplex ordered by
    total degree, ``ĉ_α = Σ_q D! w_q ψ_α(ξ_q) g(u_h(x_q))`` with the reference
    rule of the residual (``ĉ_0`` is the cell mean), and

    .. math::

        s_K = \log_{10} \max\Big(\frac{E_\mathrm{top}}{E_\mathrm{all} + \delta},\, r_\mathrm{min}\Big),
        \qquad E_\mathrm{top} = \sum_{|\alpha| = p} \hat c_\alpha^2, \quad
        E_\mathrm{all} = \sum_\alpha \hat c_\alpha^2,

    with ``δ = 1e-30``, ``r_min = 1e-16`` in ``float64`` and ``δ = 1e-8``,
    ``r_min = 1e-12`` in ``float32``: zero, constant and low-degree states
    give ``s_K = log10(r_min)``, far below any threshold, with finite first
    and second derivatives. The ratio is exact and independent of the vertex
    order of a cell (and of sorted-frame families) for indicators in
    ``P_p`` with the default ``quadrature_order >= 2p``; for nonlinear
    indicators (``"pressure"``, ``"density_pressure"``, callables) it is
    independent of the vertex order on symmetric rules (all default rules
    for ``p <= 3``), not necessarily for ``p >= 4``. Setting shock capturing
    on a law with ``quadrature_order < 2p`` warns (:class:`UserWarning`):
    the modal coefficients of an indicator in ``P_p`` are then not exact in
    general (those of an indicator of higher degree are in general not
    exact at ``2p`` either), and the sensor can miss jumps (at ``p = 1`` with
    ``quadrature_order = 1`` it is ``log10(r_min)`` for every state) or
    switch the viscosity on in smooth cells. On curved cells the
    sensor works in reference coordinates (a physical polynomial of degree
    ``< p`` has a top mode of the size of the curvature).

    *Threshold.* ``s_0`` is ``threshold`` when given, otherwise ``s_0 =
    −c_s − 4 log10(p)`` with ``c_s`` the ``threshold_offset`` (default
    :attr:`default_threshold_offset`).

    Parameters
    ----------
    sensor : int, str or collections.abc.Callable, optional
        The indicator ``g``: a component index ``0 <= c < C``; for laws
        derived from :class:`~tensormesh.dg.CompressibleEuler` one of
        ``"density"``, ``"pressure"``, ``"density_pressure"`` (``ρ p``, with
        the law's own ``gamma``); or a batched callable ``g(u [..., C]) →
        [...]`` (pure tensor code, returning exactly the leading shape of its
        argument). Default ``None``: ``"density"`` for ``CompressibleEuler``
        and its subclasses, component 0 for other laws. Read-only. The
        indicator should not sit at zero (see the notes).
    strength : float, torch.Tensor or nn.Parameter, optional
        ``c_ε >= 0`` (zero allowed, so that a derivative at zero can be
        taken). Default 0.25 (see the notes).
    threshold : float, torch.Tensor or nn.Parameter, optional
        ``s_0``; overrides ``threshold_offset``. Default ``None``.
    width : float, torch.Tensor or nn.Parameter, optional
        ``κ > 0``, the half width of the ramp in decades. Default 0.5.
    sweeps : int, optional
        The number of neighbour sweeps, a non-negative ``int`` (not a
        parameter). Default 1.
    threshold_offset : float, torch.Tensor or nn.Parameter, optional
        ``c_s`` of ``s_0 = −c_s − 4 log10(p)`` for every ``p`` (keyword-only).
        Default ``None``: :attr:`default_threshold_offset`.

    Attributes
    ----------
    sensor
        As given (read-only: build a new instance to change it).
    strength, threshold, width, threshold_offset
        The current values (a buffer, a parameter, a plain tensor or
        ``None``); assignable with the rules of the parameters.
    sweeps : int
        Assignable.
    default_threshold_offset : float
        The class default of ``c_s`` (see the notes for the measurements).

    Raises
    ------
    TypeError
        For a ``bool`` or unsupported ``sensor``, a ``bool`` or non-real
        number, a boolean, complex or integer tensor, and a ``sweeps`` that
        is not an ``int`` (a ``bool``, a float or a tensor).
    ValueError
        For an unknown sensor name, a negative component index, numbers out
        of range (``strength < 0``, ``width <= 0``) or not finite, a tensor
        that is not 0-d, and a negative ``sweeps``.

    Notes
    -----
    *Parameters.* Numbers are stored as ``float64`` CPU buffers (moved and
    cast with the module, part of the ``state_dict``) and converted out of
    place to the law's precision and device when the law reads them; an
    :class:`~torch.nn.Parameter` is registered as a parameter (it moves with
    the modules that hold it); any other tensor is kept as it is in a plain
    attribute (not in the ``state_dict``, untouched by casts and moves, so it
    receives gradients) and must be in the law's precision on its device
    when a law uses it (:class:`ValueError` otherwise). Values of tensors are
    not checked. ``load_state_dict(..., assign=True)`` keeps the kind of every
    value. One instance may serve several laws: they share its buffers and
    parameters as :class:`~torch.nn.Module` s do (casting one law casts
    them); the tables that depend on the space (the modal projection, the
    neighbour table) live on each law.

    *The law.* The artificial term is discretised by BR2 with the law's
    ``viscous_penalty`` ``η``: in the volume ``ε_K (∇_h u + L_int)`` with
    the lifting of the interior facets only, on interior facets ``½ (ε⁻
    (∇u⁻ + η r_f⁻) + ε⁺ (∇u⁺ + η r_f⁺)) · n`` (each side with its own ``ε``),
    and **nothing on boundary facets**: no flux and no boundary lifting, a
    homogeneous Neumann condition for the artificial viscosity. So mass,
    momentum and energy are not leaked through walls, the integral of
    ``rhs`` is the same as without shock capturing, and with ``ε`` frozen
    the artificial operator is symmetric and negative semi-definite on
    straight cells for ``η >= D + 1``, with any boundaries and any jumps of
    ``ε``. The physical viscous terms of a law that has them are unchanged;
    a law without them needs no viscous boundary state (laws that override
    only ``boundary_flux`` work). With shock capturing the law is viscous
    (:attr:`ConservationLaw.has_viscous`), needs ``p >= 1``
    (:class:`NotImplementedError` otherwise) and a wave speed
    (``max_speed``, ``cell_speed``; :class:`NotImplementedError` otherwise),
    and :meth:`~ConservationLaw.time_step` uses the diffusive bound of the
    viscous terms with ``ν_K + ε̃_K``, ``ε̃_K`` the largest ``ε`` of the cell
    and of its facet neighbours. ``law.sensor(u)`` and ``law.viscosity(u,
    t)`` return ``s_K`` and ``ε_K`` (after the sweeps), ``[..., E]``.

    *Differentiability.* ``ε`` stays in the graph: the residual is
    differentiable, also twice, in the state, the points and the parameters
    above, except where the ramp, the clamps and the maxima switch (a set of
    measure zero). The wave speed is differentiated too (twice in a double
    backward): :class:`~tensormesh.dg.CompressibleEuler` uses ``sqrt(|v|² +
    1e-12 c²) + c`` and :class:`~tensormesh.dg.LinearAdvection` ``sqrt(|a|² +
    τ²)`` (``τ = 1e-12`` in ``float64``, ``1e-6`` in ``float32``), smooth at
    ``v = 0``; a user law whose ``cell_speed`` uses a norm that is not
    differentiable at zero gets NaN gradients there.

    *Zero background.* The sensor is relative: around an indicator that sits
    at zero (a 0/1 square wave, a perturbation field) round-off noise has as
    large a share of top-degree energy as a shock, so the viscosity switches
    on where the solution should be zero (measured: a 0/1 square wave of
    :class:`~tensormesh.dg.LinearAdvection` with the default sensor spread
    viscosity ahead of the wave and let ``2.2e-8`` of the mass leave
    through the outflow early). The indicator should not sit at zero: use
    the density, or offset the field, e.g.
    ``sensor=lambda u: u[..., 0] + 1``.

    *Blind spots* of the modal sensor, measured: a step at particular
    positions in a cell has almost no top-degree content, ``E_top / E_all =
    1e-30`` at ``p = 2`` for a step at ``ξ_1 = 0.4`` on the reference
    triangle and ``9e-7`` at ``p = 3`` near ``ξ_1 ≈ 0.227``; the neighbour
    sweep mitigates them. Conversely, at ``p = 1`` the sensor is a relative
    first-derivative indicator: a linear indicator with zero mean in a cell
    gives ``s_K = 0`` (full viscosity), and a smooth indicator that crosses
    zero in a cell switches the viscosity on (see the zero background
    above). Positivity is not enforced: strong problems (Sedov, Leblanc) can
    still produce negative density or pressure. Measured on the Mach 3
    forward-facing step: it breaks down within ``t = 0.05`` at ``p = 1`` and
    ``2``, with the pressure negative at facet points of compressed cells at
    the stagnation corner. Halving the time step does not help, and without
    shock capturing it fails at nearly the same time; such problems need a
    positivity limiter. Such a failure is reported where it happens:
    :meth:`ConservationLaw.time_step` of a compressible law checks its state
    at every point the residual evaluates (by default), and
    :class:`~tensormesh.dg.AdmissibilityCheck` checks every stage value of
    a step.

    *Discontinuous initial data.* The sensor works inside cells: a jump that
    lies on facets (cells constant at ``t = 0``) is invisible to it until the
    solution has moved into the cells, and at a jump of the strength of
    Sod's problem the first step of an unlimited DG scheme drives the
    pressure on the facets next to the jump negative at ``p = 1`` before
    any viscosity can act, while it stays positive at the cell quadrature
    points (measured on 16 cells per unit length: ``-0.035`` on the walls,
    ``-0.028`` on interior facets; the time step of the next step was NaN,
    with and without shock capturing, also with twenty steps at ``cfl =
    0.05`` first; the admissibility check now stops the first step there).
    Start such problems from data smoothed over about a cell (the examples
    of ``examples/fluid/dg_euler/`` use the cell means of a ``tanh``
    profile, or of the Riemann data where they cut cells).

    *Calibration* (all with :class:`~tensormesh.ode.SSPRK3`, HLLC and the
    density sensor). The threshold offset ``c_s = 1.4``
    (:attr:`default_threshold_offset`, the same for every ``p``, so
    ``s_0 = −1.40, −2.60, −3.31`` for ``p = 1, 2, 3``) keeps ``ε = 0``
    exactly on smooth flows at the meshes the tests resolve: the largest
    ``s_K`` over all stages was ``−3.27, −3.96, −6.39`` for the isentropic
    vortex on ``[−3, 3]²`` (``k = 48`` squares per side at ``p = 1``,
    ``k = 16`` at ``p = 2, 3``, ``t = 0.5``), ``−3.28, −5.60, −8.57`` for the
    density wave ``ρ = 1 + 0.2 sin(2π k · (x − v t))`` on ``16²`` sheared
    squares and ``−2.19, −3.31, −5.04`` on ``6³`` sheared cubes, against
    ``s_0 − κ = −1.90, −3.10, −3.81``; the last case bounds ``c_s`` (below
    1.69, 1.60, 2.63), so ``1.4`` leaves at least 0.2 decades. Coarser
    meshes (the vortex at ``k = 8``, ``p = 1``: ``s_K`` up to ``−1.80``; the
    density wave on ``3³`` cubes) switch the viscosity on. A larger ``c_s``
    would capture shocks with smaller oscillations (Sod at ``p = 2``: the
    velocity's total variation in excess of the exact one halves from
    ``c_s = 1.3`` to ``1.6``). The strength ``c_ε = 0.25``:
    :meth:`~ConservationLaw.time_step` sizes a step with the ``ε`` of the
    state at its start, and where ``ε`` switches on within a step (a forming
    shock, the first steps from discontinuous data) the diffusive part must
    stay stable with a step sized without it, which for
    :class:`~tensormesh.ode.SSPRK3` at the default ``cfl = 0.5`` and the
    default penalty needs ``c_ε θ <= 1.31 · 2p / (c_v' (p + 1)(p + D))``
    (``c_v'`` the factor of :meth:`~ConservationLaw.time_step`), about
    0.26 to 0.30 in 2-D; on the Sod strips of the calibration (rotated,
    and aligned at ``p = 2``) runs failed at the second step, the viscosity
    having switched on during the first, in 7 of 18 with ``c_ε = 1``, 2 of
    18 with ``0.5`` and none of 90 with ``c_ε <= 0.35``.
    The time step is then at most ``1 + c_v' c_ε (p + 1)(p + D) / p`` (about
    3.5 at ``p = 1, 2`` in 2-D) times smaller than without shock capturing
    where ``θ = 1``.

    Examples
    --------
    .. code-block:: python

        from tensormesh.dg import ArtificialViscosity, CompressibleEuler
        from tensormesh.ode import SSPRK3

        av = ArtificialViscosity()                                  # density sensor, default threshold
        law = CompressibleEuler.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                                           shock_capturing=av)
        stepper = SSPRK3(lambda t, u: law.rhs(u, t))
        u = stepper.step(0.0, u, law.time_step(u))
        eps = law.viscosity(u)                                      # [E], the artificial viscosity per cell
    """

    #: ``c_s`` of the default threshold ``s_0 = −c_s − 4 log10(p)``, the same for every ``p`` (see the class notes)
    default_threshold_offset: float = 1.4

    def __init__(self, sensor=None, strength=0.25, threshold=None, width=0.5, sweeps=1, *, threshold_offset=None):
        super().__init__()
        sensor = _check_sensor(sensor)
        if isinstance(sensor, nn.Module):
            self.add_module("_sensor", sensor)
        else:
            object.__setattr__(self, "_sensor", sensor)
        self.strength = strength
        self.threshold = threshold
        self.width = width
        self.threshold_offset = threshold_offset
        self.sweeps = sweeps

    @property
    def sensor(self):
        """The indicator as given: ``None``, a component index, a name or a callable (read-only)."""
        return self._sensor

    def __setattr__(self, name, value):
        if name == "sensor":
            raise AttributeError("ArtificialViscosity.sensor is read-only; build a new ArtificialViscosity to change "
                                 "the sensor")
        if "_parameters" not in self.__dict__:
            super().__setattr__(name, value)
        elif name in _NUMBERS:
            if self.__dict__.get("_loading_state") and (name in self._buffers or name in self._parameters):
                super().__setattr__(name, value)             # the assignment of a load keeps the kind
                return
            self._store(name, _check_number(name, value))
        elif name == "sweeps":
            object.__setattr__(self, "sweeps", _check_sweeps(value))
        else:
            super().__setattr__(name, value)

    def _store(self, name: str, value) -> None:
        """A number as a float64 CPU buffer, a parameter as a parameter, a tensor or ``None`` as a plain attribute."""
        for store in (self._parameters, self._buffers):
            store.pop(name, None)
        self._non_persistent_buffers_set.discard(name)
        self.__dict__.pop(name, None)
        if isinstance(value, nn.Parameter):
            self.register_parameter(name, value)
        elif value is None or isinstance(value, torch.Tensor):
            object.__setattr__(self, name, value)
        else:
            with torch.inference_mode(False):
                buffer = torch.tensor(float(value), dtype=torch.float64)
            self.register_buffer(name, buffer)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # with assign=True a load assigns through setattr: a buffer stays a buffer, a parameter a parameter
        self.__dict__["_loading_state"] = True
        try:
            super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                          unexpected_keys, error_msgs)
        finally:
            self.__dict__.pop("_loading_state", None)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_loading_state", None)
        return state

    # ------------------------------------------------------------------ #
    # values for a law
    # ------------------------------------------------------------------ #
    def _read(self, name: str, dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
        r"""The value of ``name`` for a law in ``dtype`` on ``device`` (``None`` if not set).

        A buffer is converted out of place (a 0-d CPU buffer only to the
        dtype: it enters operations on another device as a number, without
        a copy); a parameter is converted differentiably; a plain tensor
        must already be in ``dtype`` on ``device``.

        Raises
        ------
        ValueError
            For a plain tensor in another precision or on another device.
        """
        value = getattr(self, name)
        if value is None:
            return None
        if name in self._buffers:
            if value.device == device or (value.dim() == 0 and value.device.type == "cpu"):
                return value.to(dtype=dtype)
            return value.to(dtype=dtype, device=device)
        if isinstance(value, nn.Parameter):
            return value.to(dtype=dtype, device=device)
        if value.dtype != dtype or value.device != device:
            raise ValueError(f"ArtificialViscosity.{name}: a tensor is used as it is and must be in the law's "
                             f"precision on its device ({dtype}, {device}), got {value.dtype} on {value.device}; "
                             f"pass a number or an nn.Parameter instead to have it converted or registered")
        return value

    def _default_offset(self, degree: int) -> float:
        """``c_s`` of the default threshold at degree ``p``."""
        return float(type(self).default_threshold_offset)

    def _threshold(self, degree: int, dtype: torch.dtype, device: torch.device):
        r"""``s_0`` at degree ``p``: ``threshold``, else ``−c_s − 4 log10(p)`` (a float or a 0-d tensor)."""
        s0 = self._read("threshold", dtype, device)
        if s0 is not None:
            return s0
        shift = 4.0 * math.log10(degree)
        offset = self._read("threshold_offset", dtype, device)
        if offset is None:
            return -self._default_offset(degree) - shift
        return -offset - shift

    def _ramp(self, s: torch.Tensor, degree: int) -> torch.Tensor:
        r"""``θ = sin²(π/2 · clamp((s − s_0)/(2κ) + ½, 0, 1))`` of the sensor values ``s``."""
        s0 = self._threshold(degree, s.dtype, s.device)
        width = self._read("width", s.dtype, s.device)
        xi = torch.clamp((s - s0) / (2 * width) + 0.5, 0.0, 1.0)
        return torch.sin((0.5 * math.pi) * xi) ** 2

    def _unit_viscosity(self, s: torch.Tensor, h: torch.Tensor, lam: torch.Tensor, degree: int) -> torch.Tensor:
        r"""``θ h λ / p``, the viscosity per unit strength before the sweeps: ``s``, ``λ`` ``[..., E]``, ``h`` ``[E]``.

        The law applies the sweeps to it and multiplies by ``c_ε`` last:
        ``max(c a, ½ c b) = c max(a, ½ b)`` for ``c >= 0``, and the derivative
        with respect to ``c_ε`` at ``c_ε = 0`` is then the one from above (a
        sweep after the strength would meet ties of zeros there).
        """
        return self._ramp(s, degree) * (h * lam) / degree

    def extra_repr(self) -> str:
        def show(name):
            value = getattr(self, name)
            if isinstance(value, torch.Tensor) and value.dim() == 0 and not value.requires_grad:
                return f"{float(value):g}"
            return "None" if value is None else type(value).__name__
        sensor = self.sensor
        sensor = sensor if sensor is None or isinstance(sensor, (int, str)) else getattr(sensor, "__name__", "callable")
        return (f"sensor={sensor!r}, strength={show('strength')}, threshold={show('threshold')}, "
                f"width={show('width')}, sweeps={self.sweeps}, threshold_offset={show('threshold_offset')}")
