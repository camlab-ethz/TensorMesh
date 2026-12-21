r"""A positivity-preserving limiter for the compressible Euler equations on triangles (experimental).

:class:`PositivityLimiter` is the mean-preserving scaling limiter of X. Zhang,
Y. Xia and C.-W. Shu, *Maximum-principle-satisfying and
positivity-preserving high order discontinuous Galerkin schemes for
conservation laws on triangular meshes*, J. Sci. Comput. 50 (2012) 29–62
(cited below as [ZXS12]), as a stage hook of the time integrators of
:mod:`tensormesh.ode`: on every cell it scales the polynomial towards its
cell mean until the density and the pressure are positive at the points that
decide the next cell means, and it rejects a stage value whose cell mean has
already left the admissible set with an
:class:`~tensormesh.dg.InadmissibleStateError`.

**Experimental:** not part of the API reference yet; the interface may still
change.
"""
import math
import numbers
import weakref
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..element.element import Triangle
from ..space.evaluate import _version_counter
from ..space.tables import cell_tables, geometry_tables, reference_vertices
from .admissibility import (AdmissibilityCheck, AdmissibilityReport, InadmissibleStateError, _location,
                            _minimum)
from .euler import CompressibleEuler
from .law import _is_functorch, _neighbour_max

__all__ = ["PositivityLimiter"]

#: ``κ = _ROUNDOFF · nb``: the factor of the unit round-off in the floors (an evaluation sums ``nb`` terms)
_ROUNDOFF = 16


def _lobatto_size(degree: int) -> int:
    """``N``: the fewest Gauss–Lobatto points (at least two) with ``2N − 3 >= degree`` ([ZXS12], Section 3)."""
    return max(2, math.ceil((degree + 3) / 2))


def _gauss_lobatto(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """The ``n``-point Gauss–Lobatto rule on ``[−1/2, 1/2]``, ``n >= 2``: ascending nodes, weights summing to one."""
    from numpy.polynomial import legendre
    inner = np.sort(legendre.Legendre.basis(n - 1).deriv().roots().real) if n > 2 else np.zeros(0)
    nodes = np.concatenate([[-1.0], inner, [1.0]])
    weights = 2.0 / (n * (n - 1) * legendre.legval(nodes, [0.0] * (n - 1) + [1.0]) ** 2)
    return nodes / 2, weights / 2


def _zhang_shu_rule(degree: int, r: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    r"""The special quadrature of [ZXS12], (3.3)–(3.5), on a triangle: barycentric points ``[P, 3]``, weights ``[P]``.

    The union of the three maps ``g_i(u, v)`` that collapse the square
    ``[−½, ½]²`` onto the triangle, vertex ``i`` at ``v = ½``: barycentric
    coordinates ``λ_i = ½ + v``, ``λ_{i+1} = (½ + u)(½ − v)``,
    ``λ_{i+2} = (½ − u)(½ − v)``, ``|det ∂g_i/∂(u, v)| = 2 |K| (½ − v)``,
    each with the tensor rule of the ``N``-point Gauss–Lobatto rule in ``u``
    (``2N − 3 >= degree``) and the facet rule ``(r, w)`` (on ``[0, 1]``,
    weights summing to one, symmetric) in ``v = r − ½``; the weights
    (relative to ``|K|``, summing to one) averaged over the three maps. Exact
    for polynomials of ``degree`` when the facet rule is exact for
    ``degree + 1``. The points at ``u = ±½`` are the facet rule's points on
    the edges (each reached by two maps, merged), with the weight
    ``(2/3) ŵ_1 w_β``; the others lie inside the cell.
    """
    n = _lobatto_size(degree)
    u, wu = _gauss_lobatto(n)
    v = np.asarray(r, dtype=np.float64) - 0.5
    w = np.asarray(w, dtype=np.float64)
    if not (np.allclose(v, -v[::-1], rtol=0, atol=1e-13) and np.allclose(w, w[::-1], rtol=0, atol=1e-13)):
        raise ValueError("the special quadrature of Zhang, Xia and Shu needs a symmetric facet rule")
    merged: Dict[Tuple[float, ...], int] = {}
    points, weights = [], []
    for shift in range(3):
        for a, wa in zip(u, wu):
            for b, wb in zip(v, w):
                lam = [0.5 + b, (0.5 + a) * (0.5 - b), (0.5 - a) * (0.5 - b)]
                lam = lam[3 - shift:] + lam[:3 - shift]
                key = tuple(round(c, 12) for c in lam)
                weight = wa * wb * 2 * (0.5 - b) / 3
                if key in merged:
                    weights[merged[key]] += weight
                else:
                    merged[key] = len(points)
                    points.append(lam)
                    weights.append(weight)
    return np.array(points), np.array(weights)


def _check_orders(law) -> None:
    """Refuse a law whose facet rule is not exact for degree ``p + 1``: the special quadrature is then not exact for
    degree ``p``, and the cell mean no convex combination of the values at ``S_K``."""
    if law.facet_quadrature_order < law.degree + 1:
        raise ValueError(f"PositivityLimiter needs a facet rule exact for degree p + 1 = {law.degree + 1} "
                         f"(facet_quadrature_order >= {law.degree + 1}; the special quadrature of Zhang, Xia and Shu "
                         f"is then exact for degree p), got facet_quadrature_order = {law.facet_quadrature_order}")


def _entry(tensor):
    """A tensor in a memo, ``(weak reference, in-place version)``; ``None`` for an inference tensor (no version
    counter) or a tensor that takes no weak reference."""
    version = _version_counter(tensor)
    if version is None:
        return None
    try:
        return weakref.ref(tensor), version
    except TypeError:
        return None


def _same_entry(a, b) -> bool:
    """Whether two entries of :func:`_entry` are of the same tensor, unchanged (the first one possibly dead)."""
    tensor = a[0]()
    return tensor is not None and tensor is b[0]() and a[1] == b[1]


def _unique_rows(points: torch.Tensor) -> torch.Tensor:
    """The rows of ``points [P, D]`` (float64) without repeats, in the order of their first occurrence."""
    seen, keep = set(), []
    for i, row in enumerate(points.tolist()):
        key = tuple(round(c, 12) for c in row)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return points[keep]


class PositivityLimiter:
    r"""The positivity-preserving scaling limiter of Zhang, Xia and Shu, as a stage hook (experimental).

    ``PositivityLimiter(law)`` is a callable ``limiter(t, u, stage)`` for the
    ``stage_hook`` of the integrators of :mod:`tensormesh.ode`, for a
    :class:`~tensormesh.dg.CompressibleEuler` law (or a subclass) on a mesh of
    triangles. On every cell ``K`` it scales the polynomials towards the cell
    mean ``w̄ = (ρ̄, m̄, Ē)``, which it leaves unchanged, in two steps
    ([ZXS12], (5.10)–(5.14)):

    .. math::

        \hat\rho = \theta_1 (\rho - \bar\rho) + \bar\rho, \qquad
        \tilde q = \theta_2 (\hat q - \bar w) + \bar w, \qquad
        \hat q = (\hat\rho, m, E),

    with ``θ_1 = min(1, (ρ̄ − ε_ρ) / (ρ̄ − min_S ρ))`` and ``θ_2 = min_S t_x``,
    where ``t_x = 1`` if ``p(q̂(x)) ≥ ε_p(x)`` and otherwise the root in
    ``(0, 1)`` of ``p(q) = ε_p`` along the segment ``q = (1 − t) w̄ + t
    q̂(x)`` (a quadratic equation; ``p − ε_p`` is concave along the segment),
    the minima over a set ``S_K`` of points of the cell. Afterwards the
    density is at least ``ε_ρ`` and the pressure at least ``ε_p`` at every
    point of ``S_K``. A cell already admissible at ``S_K`` is returned
    bitwise unchanged.

    The floors are those of [ZXS12], ``ε ρ̄`` and ``ε p(w̄)``, raised above
    the round-off of the values they guard: ``ε_ρ = min(max(ε ρ̄, κ u max_S
    |ρ|), ρ̄ / 2)`` and ``ε_p = ε p(w̄) + (γ − 1) δ_x / ρ``, with ``ρ`` the
    density on the segment, ``δ_x = κ u S_x`` (at most half of ``(1 − ε) ρ̄
    p(w̄) / (γ − 1)``, so that ``θ = 0``, the mean, satisfies both), ``u``
    the unit round-off of the precision, ``κ = 16 nb`` (``nb`` the basis
    functions of a cell) and ``S_x`` the size of the terms of ``ρ E − |m|² /
    2`` between ``w̄`` and ``q̂(x)``. ``δ_x`` bounds the round-off of ``ρ p /
    (γ − 1) = ρ E − |m|² / 2`` (of the root ``t_x`` and of evaluating the
    limited polynomials), so the round-off of the pressure, ``(γ − 1) δ_x /
    ρ``, grows where the density is low: in a cell of the low-density vortex
    (mean density 3.2e-3, a point at 4.4e-5) the floor ``ε p(w̄) = 3.7e-17``
    alone left the limited pressure at −1.1e-17 there, as computed.

    ``S_K`` holds every point at which the residual evaluates the state of
    the cell (its quadrature points and the facet quadrature points of its
    three edges, the traces from its side) and the interior points of the
    special quadrature of [ZXS12], (3.3): the union of the three maps that
    collapse the square ``[−½, ½]²`` onto the triangle, with the
    ``N``-point Gauss–Lobatto rule in one direction (``N`` the smallest
    with ``2N − 3 ≥ p``, at least 2) and the facet rule of the law in the
    other. That rule is exact for polynomials of degree ``p``, has positive
    weights and holds the facet points with the weight ``(2/3) ŵ_1 w_β``
    (``w_β`` the facet weights, ``ŵ_1 = 1 / (N (N − 1))`` the first weight
    of the Gauss–Lobatto rule on ``[−½, ½]``), so the cell mean is a convex
    combination of values at ``S_K``.

    A cell whose mean is not admissible (density or pressure of the mean not
    positive, or not finite) cannot be limited: the limiter raises
    :class:`~tensormesh.dg.InadmissibleStateError` with ``where = "cell
    mean"`` (the time and the stage of the hook in the report), and the step
    should be repeated with a smaller time step.

    **The positivity property** ([ZXS12], Theorem 5.1). For the Euler
    equations on straight triangles with the Rusanov flux
    (``riemann="rusanov"``: a local Lax–Friedrichs flux, whose dissipation
    coefficient bounds the normal wave speeds of both states), the facet
    integrals by the facet rule of the law (``p + 1`` Gauss points by
    default) and a state positive at the points ``S_K``, the cell means after
    one forward Euler step are admissible if

    .. math::

        \Delta t \, a_K \, \frac{|\partial K|}{|K|} \le \frac{2}{3} \hat w_1
        \quad \text{on every cell } K,

    where ``a_K`` bounds ``|v| + c`` at the points of the cell and across
    its facets (with ``ŵ_1 = 1/2`` for ``p = 1``, ``1/6`` for ``p = 2, 3``,
    ``1/12`` for ``p = 4, 5``; for ``p = 0``, the first-order scheme,
    ``Δt a_K |∂K| / |K| ≤ 1``, [ZXS12] (5.5)). :meth:`time_step` returns
    this step for a state. With the limiter as their stage hook,
    :class:`~tensormesh.ode.ExplicitEuler` and
    :class:`~tensormesh.ode.SSPRK3` (in the Shu–Osher form the hook follows)
    are convex combinations of such forward Euler steps from limited stage
    values, so every stage value keeps admissible cell means: the time step
    of the state at the start of the step guarantees them when the stage
    values do not propagate faster (as in [ZXS12], the bound is evaluated at
    the start of the step).

    **Not covered.** In the following cases the limiter still makes the
    density and the pressure positive at ``S_K`` for every admissible mean,
    but nothing guarantees that the means stay admissible; a stage value
    whose mean is not is rejected as above:

    * the HLLC flux (``riemann="hllc"``) with the wave speed estimates used
      here (Davis); positivity of HLLC is known for the estimates of Einfeldt
      (P. Batten et al., SIAM J. Sci. Comput. 18 (1997) 1553–1570),
    * viscous terms: :class:`~tensormesh.dg.CompressibleNavierStokes` and
      artificial viscosity (``shock_capturing``) add terms the theorem does
      not include,
    * curved cells (the decomposition of the mean needs an affine map) and
      cells other than triangles (not supported: ``NotImplementedError``),
    * :class:`~tensormesh.ode.RK4` and other schemes that are not convex
      combinations of forward Euler steps (not strong-stability-preserving),
    * time steps longer than :meth:`time_step`.

    The limiter does not control oscillations: it keeps a solution
    admissible, it does not make shocks non-oscillatory ([ZXS12] combine it
    with a TVB limiter). Artificial viscosity (``shock_capturing``) damps
    them, outside the positivity property (see above).

    Parameters
    ----------
    law : CompressibleEuler
        The law, on a mesh of triangles (straight or curved), with a
        ``"DG"`` space.
    epsilon : float, optional
        The relative floor ``ε`` (keyword-only): the limited density is at
        least ``ε ρ̄`` and the limited pressure at least ``ε p(w̄)`` at
        ``S_K``, more where the round-off requires it (see above).
        Default ``max(1e-13, 64 eps)`` of the state's precision: ``1e-13``
        in float64 (the value of [ZXS12]), about ``8e-6`` in float32.
    check : bool, optional
        Keyword-only: also run :class:`~tensormesh.dg.AdmissibilityCheck` on
        every limited state (every point the residual evaluates, the exterior
        states of the boundary conditions included; one more host
        synchronisation). Default ``False``.

    Attributes
    ----------
    law : CompressibleEuler
    epsilon : float or None
        As given (``None``: the default of the state's precision).
    check : AdmissibilityCheck or None
        The check of ``check=True`` (its ``minima`` and ``checks``).
    calls : int
        The number of states limited so far.
    limited_cells : int
        The number of cells (summed over the batch and the calls) that the
        limiter changed (reading it synchronises with the device).

    Raises
    ------
    TypeError
        If ``law`` is not a :class:`~tensormesh.dg.CompressibleEuler`, or
        ``epsilon`` is not a real number.
    ValueError
        If ``epsilon`` is not in ``(0, 1)``.
    NotImplementedError
        For cells other than triangles, and for spaces other than ``"DG"``
        (a mesh-frame family).

    Notes
    -----
    A call evaluates the state at the points ``S_K`` (one product with a
    table ``[P, nb]``) and reads one flag to the host (the admissibility of
    the cell means: one synchronisation on a GPU); it cannot run inside
    :func:`torch.func.vmap` (:class:`RuntimeError`). It is differentiable
    almost everywhere: the derivatives of ``θ_1`` and ``θ_2`` exist away
    from the states where a minimum over ``S_K`` changes its point or a
    ``θ`` reaches 1. A call with the tensor the previous call returned (the
    same object and in-place version: the new state of the step before, at
    the first stage of the next step) returns it without limiting it again,
    unless the points of the law (:meth:`~tensormesh.dg.ConservationLaw.update_points`:
    the means of curved cells) or ``epsilon`` changed since; with
    ``check=True`` the check runs all the same, and skips by its own memo a
    state it checked already at the same time on the same points.

    Examples
    --------
    .. code-block:: python

        from tensormesh.dg import CompressibleEuler, PositivityLimiter
        from tensormesh.ode import SSPRK3

        law = CompressibleEuler.from_space(V, riemann="rusanov", conditions={"boundary": "wall"})
        limiter = PositivityLimiter(law)
        stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=limiter)
        u = limiter(0.0, law.project(initial))       # the initial state, limited
        while t < t_end:
            dt = min(float(law.time_step(u, t)), float(limiter.time_step(u, t)), t_end - t)
            u, t = stepper.step(t, u, dt), t + dt
    """

    def __init__(self, law, *, epsilon: Optional[float] = None, check: bool = False):
        if not isinstance(law, CompressibleEuler):
            raise TypeError(f"PositivityLimiter needs a CompressibleEuler law, got {type(law).__name__}")
        space = law.space
        cell = space.cell
        if space.dim != 2 or not (isinstance(cell, type) and issubclass(cell, Triangle)):
            name = getattr(cell, "__name__", type(cell).__name__)
            raise NotImplementedError(f"PositivityLimiter supports meshes of triangles, got {name} cells")
        if space.frame != "mesh":
            raise NotImplementedError(f"PositivityLimiter supports 'DG' spaces (a mesh-frame family), got the "
                                      f"{space.family.name!r} family")
        _check_orders(law)
        if epsilon is not None:
            if isinstance(epsilon, bool) or not isinstance(epsilon, numbers.Real):
                raise TypeError(f"epsilon must be a real number, got {type(epsilon).__name__}")
            epsilon = float(epsilon)
            if not 0.0 < epsilon < 1.0:
                raise ValueError(f"epsilon must lie in (0, 1), got {epsilon}")
        self.law = law
        self.epsilon = epsilon
        self.check = AdmissibilityCheck(law) if check else None
        self.calls = 0
        self._limited = None                          # a 0-d tensor on the device: no synchronisation per call
        self._reference = None                        # (orders, float64 CPU points, Gauss–Lobatto size)
        self._working: Dict[tuple, Dict[str, torch.Tensor]] = {}
        self._last = None                             # what the last state returned depends on (see _memo)

    # ------------------------------------------------------------------ #
    # the point set and its tables
    # ------------------------------------------------------------------ #
    def _points(self) -> Tuple[torch.Tensor, int]:
        """``(ξ [P, D] float64 CPU, n_cell)``: the reference points of ``S_K``, the cell quadrature points first."""
        law = self.law
        key = (law.quadrature_order, law.facet_quadrature_order, law.degree)
        if self._reference is not None and self._reference[0] == key:
            return self._reference[1], self._reference[2]
        _check_orders(law)
        space = law.space
        cell = space._cell_tables(law.quadrature_order)["xi"]                         # [Q, D]
        facet = space._facet_tables(law.facet_quadrature_order)
        on_edges = facet["xi"].reshape(-1, space.dim)                                 # every embedding
        bary, weights = _zhang_shu_rule(law.degree, facet["r"][:, 0].numpy(), facet["w"].numpy())
        inside = torch.from_numpy(bary[(bary > 1e-12).all(1)]) @ reference_vertices(space.cell)
        points = _unique_rows(torch.cat([cell, on_edges, inside]))
        self._reference = (key, points, cell.shape[0])
        return points, cell.shape[0]

    def _tables(self, dtype: torch.dtype, device: torch.device) -> Dict[str, torch.Tensor]:
        """The working tables: ``value [P, nb]``, ``geometry [P, n_geom]``, ``one [nb]``, ``mean [nb]``."""
        points, _ = self._points()
        key = (dtype, device, points.shape[0], self.law.mass_order)
        tables = self._working.get(key)
        if tables is None:
            law, space = self.law, self.law.space
            with torch.inference_mode(False):
                value = cell_tables(space, points)[0][0]                              # [P, nb]
                geometry = geometry_tables(space.cell, space.mesh_order, points)[0]   # [P, n_geom]
                centroid = geometry_tables(space.cell, space.mesh_order,
                                           reference_vertices(space.cell).mean(0, keepdim=True))[0][0]
                mass = space._cell_tables(law.mass_order)
                w, N = mass["w"], mass["value"][0]                                    # [Q], [Q, nb]
                M = (N * w[:, None]).transpose(0, 1) @ N
                b = w @ N                                                             # ∫ φ̂_i
                one = torch.linalg.solve(0.5 * (M + M.transpose(0, 1)), b)            # the constant 1
                tables = {name: t.to(dtype=dtype, device=device, copy=True) for name, t in
                          (("value", value), ("geometry", geometry), ("centroid", centroid), ("one", one),
                           ("mean", b / (b @ one)))}
            self._working = {key: tables}
            self._last = None
        return tables

    def _mean_weights(self, tables) -> torch.Tensor:
        """``[nb]`` on straight cells, ``[E, nb]`` on curved ones: ``ū = Σ_i ω_i c_i``, the mean of the mass rule.

        The mean the scheme conserves, ``1ᵀ M c / 1ᵀ M 1`` with the law's
        mass matrix ``M`` (exact on straight and curved cells).
        """
        law = self.law
        if law._affine:
            return tables["mean"]
        M, _ = law._mass_factor(False)                                                # [E, nb, nb]
        moments = M @ tables["one"]                                                   # [E, nb]
        return moments / (moments @ tables["one"])[:, None]

    def _x(self, tables) -> torch.Tensor:
        """``[E, P, D]``: the physical points of ``S_K``."""
        ev = self.law.evaluator
        return torch.einsum("pg,egd->epd", tables["geometry"], ev.points[ev.elements])

    # ------------------------------------------------------------------ #
    # the limiter
    # ------------------------------------------------------------------ #
    def __call__(self, t, u, stage=None):
        memo, last = self._memo(u), self._last
        if memo is not None and last is not None and _same_entry(last[0], memo[0]) \
                and _same_entry(last[1], memo[1]) and last[2] == memo[2]:
            out = u                                       # limited already (the new state of the step before)
        else:
            self._last = None
            out = self.limit(u, t, stage)
            self._last = self._memo(out)
        if self.check is not None:
            self.check(t, out, stage)                     # skips by its own memo a state checked at this time
        return out

    def _memo(self, u):
        """What the limited state ``u`` depends on: ``(state, points of the law, epsilon)``, the tensors as
        :func:`_entry` (the means of curved cells follow the points); ``None`` for inference tensors. Not ``gamma``:
        the conditions on the pressure, its floors and the roots scale with ``γ − 1``."""
        state, points = _entry(u), _entry(self.law.evaluator.points)
        if state is None or points is None:
            return None
        return state, points, self.epsilon

    def limit(self, u: torch.Tensor, t=0.0, stage=None) -> torch.Tensor:
        r"""The limited state, ``[..., n_dofs, C]`` (the call of the hook, without its memo and its ``check``).

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs, C]``.
        t : float or torch.Tensor, optional
            The time (for a failure report).
        stage : tensormesh.ode.Stage, optional
            The stage (for a failure report).

        Raises
        ------
        InadmissibleStateError
            If the mean of a cell is not admissible (``where = "cell mean"``).
        RuntimeError
            Inside a :mod:`torch.func` transform.
        """
        law = self.law
        u = law._check_state(u)
        if _is_functorch(u):
            raise RuntimeError("PositivityLimiter checks the cell means on the host and cannot run inside a "
                               "torch.func transform")
        E, nb, C = law._n_cells, law.space.nb, law.components
        if E == 0 or u.numel() == 0:
            return u
        tables = self._tables(u.dtype, u.device)
        lead = tuple(u.shape[:-2])
        c = u.reshape(lead + (E, nb, C))
        omega = self._mean_weights(tables)
        mean = (torch.einsum("...ebc,b->...ec", c, omega) if omega.dim() == 1
                else torch.einsum("...ebc,eb->...ec", c, omega))                       # [*batch, E, C]
        gamma = torch.as_tensor(law.gamma, dtype=u.dtype, device=u.device)
        rho_bar, _, p_bar = CompressibleEuler.primitive(mean, gamma)
        ok = torch.isfinite(mean).all(-1) & (rho_bar > 0) & (p_bar > 0)
        if not bool(ok.all()):                                                        # the one synchronisation
            raise InadmissibleStateError(self._report(mean, rho_bar, p_bar, tables, t, stage))
        eps = self.epsilon if self.epsilon is not None else max(1e-13, 64 * torch.finfo(u.dtype).eps)
        unit = _ROUNDOFF * nb * torch.finfo(u.dtype).eps                              # κ u of the class notes
        values = torch.einsum("pb,...ebc->...epc", tables["value"], c)                # [*batch, E, P, C]
        # θ_1: the density at least ε_ρ at every point
        rho = values[..., 0]
        floor = torch.minimum(torch.maximum(eps * rho_bar, unit * rho.abs().amax(-1)), 0.5 * rho_bar)
        low = rho.amin(-1)
        density = low < floor
        theta1 = torch.where(density, (rho_bar - floor) / torch.where(density, rho_bar - low, 1), 1)
        rho_hat = theta1[..., None] * (rho - rho_bar[..., None]) + rho_bar[..., None]
        q_hat = torch.cat([rho_hat[..., None], values[..., 1:]], -1)                  # [*batch, E, P, C]
        # θ_2: the root of ρ (p − ε p̄) / (γ − 1) = δ_x on the segment from w̄ to q̂ where q̂ falls short
        floor = (eps * p_bar)[..., None]                                              # [*batch, E, 1]
        delta = self._roundoff(mean, rho_bar, p_bar, q_hat, eps, unit, gamma)         # [*batch, E, P]
        m_hat = q_hat[..., 1:-1]
        excess = rho_hat * (q_hat[..., -1] - floor / (gamma - 1)) - 0.5 * (m_hat * m_hat).sum(-1) - delta
        pressure = excess < 0                                                         # [*batch, E, P]
        theta2 = self._pressure_root(mean, rho_bar, p_bar, q_hat, floor, delta, gamma, pressure).amin(-1)
        limited = density | (theta2 < 1)                                              # [*batch, E]
        scale = torch.cat([(theta1 * theta2)[..., None], theta2[..., None].expand(lead + (E, C - 1))], -1)
        base = mean[..., None, :] * tables["one"][:, None]                            # [*batch, E, nb, C]
        new = scale[..., None, :] * (c - base) + base
        out = torch.where(limited[..., None, None], new, c)
        count = limited.detach().sum()
        self._limited = count if self._limited is None or self._limited.device != count.device \
            else self._limited + count
        self.calls += 1
        return out.reshape(u.shape)

    @staticmethod
    def _roundoff(mean, rho_bar, p_bar, q_hat, eps, unit, gamma) -> torch.Tensor:
        r"""``δ_x = min(κ u S_x, (1 − ε) ρ̄ p̄ / (2 (γ − 1)))`` at every point, ``[*batch, E, P]``.

        ``S_x = max(ρ̄, |ρ̂_x|) max(|Ē|, |Ê_x|) + max(|m̄|², |m̂_x|²) / 2``
        bounds the terms of ``ρ E − |m|² / 2`` along the segment from ``w̄``
        to ``q̂(x)``, and ``κ u S_x`` their round-off, of the root ``t_x`` and
        of evaluating the limited polynomials. No division: ``δ_x`` is
        well conditioned also where the density at the point is tiny.
        """
        m_bar = (mean[..., 1:-1] * mean[..., 1:-1]).sum(-1)[..., None]
        m_hat = (q_hat[..., 1:-1] * q_hat[..., 1:-1]).sum(-1)
        scale = (torch.maximum(rho_bar[..., None], q_hat[..., 0].abs())
                 * torch.maximum(mean[..., -1].abs()[..., None], q_hat[..., -1].abs())
                 + 0.5 * torch.maximum(m_bar, m_hat))
        cap = 0.5 * (1 - eps) * rho_bar * p_bar / (gamma - 1)
        return torch.minimum(unit * scale, cap[..., None])

    @staticmethod
    def _pressure_root(mean, rho_bar, p_bar, q_hat, floor, delta, gamma, mask) -> torch.Tensor:
        r"""``t_x``: 1 where ``mask`` is false, else the root in ``(0, 1)`` of ``ρ (p − floor) / (γ − 1) = δ``.

        With ``d = q̂ − w̄`` and ``ε' = floor / (γ − 1)``, ``ρ (p − floor) /
        (γ − 1) − δ = (E − ε') ρ − |m|² / 2 − δ = A t² + B t + C`` along the
        segment ``w̄ + t d``, ``C = ρ̄ (p̄ − floor) / (γ − 1) − δ > 0`` and
        the value at ``t = 1`` negative where ``mask`` holds; as ``p − floor
        − (γ − 1) δ / ρ`` is concave along the segment and has the sign of
        the quadratic, the quadratic has one root in ``(0, 1)``,
        ``(−B − √Δ) / (2A) = 2C / (−B + √Δ)``, evaluated in the form without
        cancellation. The masked-out entries are replaced before the square
        root and the divisions, so that their derivatives are not NaN.
        """
        d = q_hat - mean[..., None, :]
        dr, dm, de = d[..., 0], d[..., 1:-1], d[..., -1]
        m_bar = mean[..., None, 1:-1]
        shifted = mean[..., -1][..., None] - floor / (gamma - 1)                      # Ē − ε'
        a = de * dr - 0.5 * (dm * dm).sum(-1)
        b = shifted * dr + de * rho_bar[..., None] - (m_bar * dm).sum(-1)
        c = rho_bar[..., None] * (p_bar[..., None] - floor) / (gamma - 1) - delta
        a = torch.where(mask, a, -1)
        b = torch.where(mask, b, 0)
        c = torch.where(mask, c, 1)
        root = torch.sqrt(torch.clamp(b * b - 4 * a * c, min=0))
        negative = b <= 0
        t = torch.where(negative, 2 * c / torch.where(negative, root - b, 1),
                        (b + root) / torch.where(negative, -1, -2 * a))
        return torch.where(mask, torch.clamp(t, 0, 1), 1)

    def _report(self, mean, rho_bar, p_bar, tables, t, stage) -> AdmissibilityReport:
        """The report of the worst cell mean: not finite first (the first cell, then batch entry), else the smallest
        density, else the smallest pressure (read without gradients)."""
        with torch.no_grad():
            return self._worst_mean(mean, rho_bar, p_bar, tables, t, stage)

    def _worst_mean(self, mean, rho_bar, p_bar, tables, t, stage) -> AdmissibilityReport:
        E, C = mean.shape[-2], mean.shape[-1]
        batch_shape = tuple(mean.shape[:-2])
        minima = {"density": float(_minimum(rho_bar)), "pressure": float(_minimum(p_bar))}
        finite = torch.isfinite(mean).all(-1).reshape(-1, E)                          # [B, E]
        if not bool(finite.all()):
            column = int((~finite).any(0).nonzero()[0, 0])
            entry = int((~finite[:, column]).nonzero()[0, 0])
            state = mean.reshape(-1, E, C)[entry, column]
            quantity, value = "finite", float(state[int((~torch.isfinite(state)).nonzero()[0, 0])])
        else:
            quantity = "density" if not minima["density"] > 0 else "pressure"
            values = (rho_bar if quantity == "density" else p_bar).reshape(-1)
            nan = torch.isnan(values)
            flat = int(nan.nonzero()[0, 0]) if bool(nan.any()) else int(values.argmin())
            entry, column = divmod(flat, E)
            value = float(values[flat])
        ev = self.law.evaluator
        x = tables["centroid"] @ ev.points[ev.elements[column]]
        return AdmissibilityReport(quantity=quantity, value=value, where="cell mean", index=column, cell=column,
                                   side=None, group=None, point=None, x=tuple(float(v) for v in x),
                                   batch=_location(entry, batch_shape), time=float(t), stage=stage,
                                   minima=minima)

    # ------------------------------------------------------------------ #
    # the time step of the positivity property, statistics
    # ------------------------------------------------------------------ #
    def time_step(self, u: torch.Tensor, t=0.0, cfl: float = 1.0, *, check: bool = True) -> torch.Tensor:
        r"""The step of the positivity property, ``cfl · (2/3) ŵ_1 min_K |K| / (|∂K| a_K)``, without gradients.

        ``a_K`` is the largest ``cell_speed`` (``|v| + c``) at the points
        ``S_K`` of the cell and of its facet neighbours (whose points include
        the other side of every shared facet) and of the exterior states of
        the boundary conditions on its facets (when the law overrides
        ``boundary_state`` and not ``boundary_flux``), for the state ``u``
        (one the limiter returned: positive at these points); ``(2/3) ŵ_1``
        becomes 1 for ``p = 0``. See the class notes for the conditions
        under which the step keeps the cell means admissible.

        Parameters
        ----------
        u : torch.Tensor
            ``[..., n_dofs, C]``, limited.
        t : float or torch.Tensor, optional
            The time.
        cfl : float, optional
            A factor, default 1 (the bound itself).
        check : bool, optional
            Keyword-only: check first that the state is admissible at these
            points (default; one host synchronisation), where ``a_K`` is not
            defined otherwise. ``False``: no check, and a step that is NaN
            for such a state.

        Returns
        -------
        torch.Tensor
            0-d, the minimum over the cells and the batch (``inf`` without
            cells or for a batch of size zero).

        Raises
        ------
        InadmissibleStateError
            With ``check``, if the state is not finite or its density or
            pressure is not positive at a point of ``S_K`` (``where =
            "cell"`` at a cell quadrature point, otherwise ``"limiter
            point"``, ``point`` its index in ``S_K``: a point of a facet of
            the cell or inside it, which the residual need not evaluate) or
            at such an exterior state (``"exterior state"``).
        """
        law = self.law
        if isinstance(cfl, bool) or not isinstance(cfl, numbers.Real) or not cfl > 0:
            raise ValueError(f"cfl must be a positive real number, got {cfl!r}")
        u = law._check_state(u)
        with torch.no_grad():
            E, nb, C = law._n_cells, law.space.nb, law.components
            if E == 0 or u.numel() == 0:
                return torch.full((), math.inf, dtype=law.dtype, device=law.device)
            t = law._time(t)
            tables = self._tables(u.dtype, u.device)
            c = u.reshape(tuple(u.shape[:-2]) + (E, nb, C))
            values = torch.einsum("pb,...ebc->...epc", tables["value"], c)            # [*batch, E, P, C]
            x = self._x(tables)                                                       # [E, P, D]
            exterior = []                                                             # (trace, exterior state)
            if law._overrides("boundary_state") and not law._overrides("boundary_flux"):
                ut = u.movedim(-1, -2)
                for name, trb in zip(law._boundary_names, law._boundary_traces):
                    if trb.facets.shape[0]:
                        um = law._on_side(trb, ut, "minus")
                        exterior.append((name, trb, law._call_boundary_state(name, um, trb.normal, trb.x, t)))
            if check:
                if _is_functorch(u):
                    raise RuntimeError("PositivityLimiter.time_step checks the state on the host and cannot run "
                                       "inside a torch.func transform; pass check=False")
                n_cell = self._points()[1]
                # the cell quadrature points first, so that the worst of them is reported as a point of the cell
                sets = [("cell", None, None, values[..., :n_cell, :], x[:, :n_cell], None, None),
                        ("limiter point", None, None, values, x, None, None)]
                sets += [("exterior state", None, name, ub, trb.x, trb.facets, trb.cells("minus"))
                         for name, trb, ub in exterior]
                law._admissibility_check(sets, t, None)
            a = law._call_cell_speed(values, x, t).amax(-1)                           # [*batch, E]
            a = torch.maximum(a, _neighbour_max(a, law._neighbour_table()))
            for name, trb, ub in exterior:
                s = law._call_cell_speed(ub, trb.x, t).amax(-1)                       # [*batch, F]
                cells = trb.cells("minus")
                a = a.scatter_reduce(-1, cells.expand(s.shape), s, reduce="amax", include_self=True)
            n = _lobatto_size(law.degree)
            factor = 1.0 if law.degree == 0 else 2.0 / (3.0 * n * (n - 1))
            ratio = law._cell_size() / (2 * law.space.dim)                            # |K| / |∂K|
            return float(cfl) * factor * (ratio / a).min()

    @property
    def limited_cells(self) -> int:
        return 0 if self._limited is None else int(self._limited)

    def reset(self) -> None:
        """Forget the counts, the last state and the check's minima."""
        self.calls = 0
        self._limited = None
        self._last = None
        if self.check is not None:
            self.check.reset()

    def __repr__(self) -> str:
        return (f"PositivityLimiter({type(self.law).__name__}, epsilon={self.epsilon}, "
                f"check={self.check is not None}, calls={self.calls})")
