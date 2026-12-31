"""White-box tests of shock capturing (:mod:`tensormesh.dg.shock` and its glue in :mod:`tensormesh.dg.law`).

* The modal table: orthonormal for ``D! ∫`` on the reference simplex, ``ψ_0 = 1``, the top modes orthogonal to
  ``P_{p−1}``; the sensor against my own projections (normal equations of the monomials) for a component, the named
  Euler sensors (with ``γ ≠ 1.4``) and a callable, on straight and curved cells; independent of the vertex order of the
  cells and the same for a sorted-frame family; ``log10(r_min)`` for zero, constant and low-degree states, with finite
  first and second derivatives in float64 and float32.
* The ramp (exactly 0 below ``s_0 − κ``, ``½`` at ``s_0``, 1 above ``s_0 + κ``, ``C¹``) and the threshold rules
  (``threshold`` over ``threshold_offset`` over the class default, ``−4 log10(p)``).
* The neighbour table against ``mesh.entities.facet_cells`` (the cell itself in the boundary slots, glued facets of
  periodic meshes as interior ones) and the sweeps.
* The artificial terms are the BR2 terms for the viscous flux ``ε_K ∇u`` with a homogeneous Neumann
  condition (no boundary jump, no boundary flux), split and fused, on straight and curved cells, alone and added to
  the physical terms of Navier–Stokes; with a frozen, jumping ``ε`` and boundary data that differ from the state the
  artificial operator is linear, symmetric and negative semi-definite on straight meshes.
* Conservation: closed boxes of slip walls; the integral of ``rhs`` unchanged by shock capturing with exterior states.
* The call state: ``_viscous_context`` once per call with the cell values of the call, ``_at_cells`` once per call;
  ``lifted_gradient`` computes no context; ``time_step`` with ``ν + ε̃``. A call in another autograd mode (a context
  that computes under no_grad or inference_mode, ``time_step`` inside a residual) keeps the gradients of the call.
* ``ArtificialViscosity`` as a module (parameter rules, read-only sensor, sweeps, ``state_dict``, ``assign=True``,
  copies, sharing, casts, inference mode) and the law's attribute (validation, failed assignments, ``p = 0``, the
  warning for a cell rule below ``2p``, a law without a wave speed, an empty mesh).
* Derivatives against central differences (strength at zero, threshold offset, width, points) and finite second
  derivatives at a gas at rest and at a zero advection velocity.
* Precision: a float32 velocity parameter on a float64 law (``τ`` of float32); a named indicator that returns
  float64 on a float32 law (cast to the law's precision).
* CUDA (guarded): equality with the CPU and no host synchronisation in ``rhs`` with a tensor time, also with the
  physical terms of Navier–Stokes and advection–diffusion on a sorted-frame space with boundaries; the tables of the
  space built on the CPU (no bincount, index_put or unique flagged under deterministic algorithms).
"""
import copy
import inspect
import itertools
import math
import pickle
import warnings

import meshio
import numpy as np
import pytest
import torch
import torch.nn as nn

from tensormesh import Mesh
from tensormesh.dg import (ArtificialViscosity, CompressibleEuler, CompressibleNavierStokes, ConservationLaw,
                           LinearAdvection)
from tensormesh.dg import law as law_module
from tensormesh.dg import shock as shock_module
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.space import FunctionSpace
from tensormesh.space.families import DGFamily

from ..space import _reference as R

DT = torch.float64
E_ = CompressibleEuler
NS = CompressibleNavierStokes


def _close(a, b, tol=1e-12):
    a, b = (x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=DT) for x in (a, b))
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _grid(dim, n):
    ids, pts, cells = {}, [], []
    for v in itertools.product(range(n + 1), repeat=dim):
        ids[v] = len(pts)
        pts.append(tuple(c / n for c in v))
    for base in itertools.product(range(n), repeat=dim):
        if dim == 2:
            i, j = base
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
            continue
        for axes in itertools.permutations(range(3)):
            v = list(base)
            tet = [ids[tuple(v)]]
            for ax in axes:
                v[ax] += 1
                tet.append(ids[tuple(v)])
            cells.append(tet)
    A = np.eye(dim)
    A[0, 1] = 0.4
    A[-1, 0] = -0.2
    return np.array(pts, dtype=float) @ A.T, np.array(cells, dtype=np.int64)


def _make(points, cells, dim, order=1):
    etype = {(2, 1): "triangle", (3, 1): "tetra", (2, 2): "triangle6", (3, 2): "tetra10"}[dim, order]
    return Mesh(meshio.Mesh(points=np.asarray(points, dtype=np.float64), cells=[(etype, cells)]))


def _mesh(dim, order=1, n=2, seed=0, curved=0.0):
    """Shuffled cells of both orientations on a sheared grid; mid-edge nodes appended (displaced if curved)."""
    rng = np.random.default_rng(seed)
    pts, cells = _grid(dim, n)
    cells = cells[rng.permutation(len(cells))]
    cells = np.array([c[rng.permutation(dim + 1)] for c in cells])
    if order == 1:
        return _make(pts, cells, dim)
    element = Triangle if dim == 2 else Tetrahedron
    slots, _ = element.classify_nodes(2)
    edges = element.edge.tolist()
    coords, mid, conn = list(pts), {}, []
    for c in cells:
        row = []
        for kind, a, _ in slots:
            if kind == "vertex":
                row.append(int(c[a]))
                continue
            lo, hi = sorted((int(c[edges[a][0]]), int(c[edges[a][1]])))
            if (lo, hi) not in mid:
                mid[lo, hi] = len(coords)
                coords.append(0.5 * (pts[lo] + pts[hi]) + rng.normal(size=dim) * curved / n)
            row.append(mid[lo, hi])
        conn.append(row)
    return _make(np.array(coords), np.array(conn, dtype=np.int64), dim, order=2)


class _SortedDG(DGFamily):
    """The nodal DG basis on the sorted reference cell (several table rows); not registered."""
    name = "DG-sorted-shock-test"
    frame = "sorted"


def _euler_jump(law, x0=0.47, rho=(1.0, 1.3), v=0.1, pressure=(1.0, 1.2)):
    """A mild Euler state with jumps inside cells (its P2 projection stays admissible)."""
    def fn(x):
        right = (x[..., 0] > x0).to(x.dtype)
        r = rho[0] + (rho[1] - rho[0]) * right
        q = pressure[0] + (pressure[1] - pressure[0]) * right
        vel = torch.zeros_like(x)
        vel[..., 0] = v
        return E_.conservative(r, vel, q, law.gamma)
    return law.project(fn)


def _speeds(dim):
    return [0.6, -0.3, 0.2][:dim]


# ----------------------------------------------------------------------------
# the sensor
# ----------------------------------------------------------------------------
def _exponents(dim, degree):
    return [a for k in range(degree + 1) for a in itertools.product(range(k + 1), repeat=dim) if sum(a) == k]


def _monomials(xi, exps):
    return torch.stack([torch.prod(xi ** torch.tensor(a, dtype=xi.dtype), -1) for a in exps], -1)


def _energies(g, xi, w, dim, p):
    """``(E_all, E_top)`` ``[E]`` of ``g [E, Q]`` at the reference points: my own discrete ``L2`` projections onto
    ``P_p`` and ``P_{p−1}`` (normal equations of the monomials, the inner product ``D! Σ w_q``)."""
    W = math.factorial(dim) * w

    def energy(degree):
        V = _monomials(xi, _exponents(dim, degree))                                      # [Q, m]
        gram = V.transpose(0, 1) @ (W[:, None] * V)
        coef = torch.linalg.solve(gram, (W[:, None] * V).transpose(0, 1) @ g.transpose(0, 1))
        proj = V @ coef                                                                  # [Q, E]
        return (W[:, None] * proj * proj).sum(0)
    total = energy(p)
    return total, total - energy(p - 1)


def _my_sensor(law, g):
    canonical = law.evaluator._canonical
    total, top = _energies(g.to(DT), canonical["xi"], canonical["w"], law.space.dim, law.degree)
    delta, r_min = shock_module.sensor_constants(DT)
    return torch.log10(torch.clamp(top / (total + delta), min=r_min))


@pytest.mark.parametrize("dim,p", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_modal_table(dim, p):
    cell = Triangle if dim == 2 else Tetrahedron
    w, xi = cell.get_quadrature(2 * p + 2, DT, torch.device("cpu"))
    T, n_low = shock_module.modal_table(dim, p, w, xi)
    n = math.comb(p + dim, dim)
    assert tuple(T.shape) == (w.shape[0], n) and n_low == math.comb(p - 1 + dim, dim)
    psi = T / (math.factorial(dim) * w)[:, None]
    _close(T.transpose(0, 1) @ psi, torch.eye(n, dtype=DT), 1e-12)                     # orthonormal for D! ∫
    _close(psi[:, 0], torch.ones_like(w), 1e-13)                                        # ψ_0 = 1: ĉ_0 is the mean
    low = _monomials(xi, _exponents(dim, p - 1))
    _close(T[:, n_low:].transpose(0, 1) @ low, torch.zeros(n - n_low, low.shape[1], dtype=DT), 1e-12)


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: folded cells
@pytest.mark.parametrize("dim,order,p", [(2, 1, 1), (2, 1, 2), (2, 1, 3), (2, 2, 2), (3, 1, 1), (3, 1, 2)])
def test_sensor_against_my_projection(dim, order, p):
    mesh = _mesh(dim, order=order, n=2, seed=3 + p, curved=0.15 if order == 2 else 0.0)
    V = FunctionSpace(mesh, "DG", p)
    gen = torch.Generator().manual_seed(p)
    # a component (default for a law that is not Euler), batched
    law = LinearAdvection.from_space(V, _speeds(dim), shock_capturing=ArtificialViscosity())
    u = torch.randn(2, V.n_dofs, 1, generator=gen, dtype=DT)
    s = law.sensor(u)
    assert tuple(s.shape) == (2, V.cell_dofs.shape[0])
    for b in range(2):
        g = law.evaluator.value(u[b, :, 0])                                            # [E, Q]
        _close(s[b], _my_sensor(law, g), 1e-10)
    # the named Euler sensors with the law's own gamma, and a callable
    gamma = 1.3
    euler = E_.from_space(V, gamma=gamma, conditions={"boundary": "wall"})
    state = euler.project(lambda x: E_.conservative(1 + 0.3 * torch.sin(3 * x.sum(-1)) + 0.2 * (x[..., 0] > 0.4),
                                                    0.2 * torch.cos(2 * x), 1 + 0.25 * torch.cos(4 * x[..., -1]),
                                                    gamma))
    values = euler.evaluator.value(state.movedim(-1, -2)).movedim(-3, -1)               # [E, Q, C]
    rho = values[..., 0]
    pressure = (gamma - 1) * (values[..., -1] - 0.5 * (values[..., 1:-1] ** 2).sum(-1) / rho)
    for sensor, g in (("density", rho), ("pressure", pressure), ("density_pressure", rho * pressure),
                      (None, rho), (lambda w: w[..., -1] * w[..., 0], values[..., -1] * rho), (2, values[..., 2])):
        euler.shock_capturing = ArtificialViscosity(sensor=sensor)
        # log10 of a ratio that goes down to 1e-6.6 here: the round-off of the two top-mode
        # energies is divided by that ratio (1.3e-9 was observed, on values up to 6.6).
        _close(euler.sensor(state), _my_sensor(euler, g), 1e-9)


@pytest.mark.parametrize("dim,p", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_sensor_independent_of_the_vertex_order(dim, p):
    """The same physical polynomial (degree p, exactly represented) on a mesh, on the mesh with permuted local
    vertex orders and with a sorted-frame family: the same s_K per cell, also for the nonlinear pressure indicator
    (the default rules for p <= 3 are symmetric)."""
    pts, cells = _grid(dim, 2)
    rng = np.random.default_rng(5)
    permuted = np.array([c[rng.permutation(dim + 1)] for c in cells])
    coef = torch.tensor(rng.normal(size=(4, dim)), dtype=DT)

    def fn(x):                                                                           # degree p in x
        y = 0.3 * x                                                                      # |y . coef| < 1: rho, p > 0
        rho = 1.5 + 0.2 * (y @ coef[0]) ** p
        m = 0.1 * (y @ coef[1:3].T) ** p if dim == 2 else 0.1 * (y @ coef[1:4].T) ** p
        energy = 3.0 + 0.3 * (y @ coef[3]) ** p
        return torch.cat([rho[..., None], m[..., :dim], energy[..., None]], -1)
    results = []
    for c, family in ((cells, "DG"), (permuted, "DG"), (permuted, _SortedDG())):
        V = FunctionSpace(_make(pts, c, dim), family, p)
        law = E_.from_space(V, conditions={"boundary": "wall"})
        u = law.project(fn)
        row = []
        for sensor in ("density", "pressure"):
            law.shock_capturing = ArtificialViscosity(sensor=sensor)
            row.append(law.sensor(u))
        results.append(torch.stack(row))
    assert float(results[0].max()) > -12                                                # a real top mode
    _close(results[1], results[0], 1e-9)
    _close(results[2], results[0], 1e-9)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("dim,p", [(2, 2), (2, 3), (3, 2)])
def test_degenerate_states(dtype, dim, p):
    """Zero, constant and low-degree states: s_K = log10(r_min), ε = 0, finite first and second derivatives."""
    V = FunctionSpace(_mesh(dim, n=2, seed=6), "DG", p)
    law = LinearAdvection.from_space(V, _speeds(dim), inflow=0.1, shock_capturing=ArtificialViscosity()).to(dtype)
    floor = float(torch.log10(torch.tensor(shock_module.sensor_constants(dtype)[1], dtype=dtype)))
    zero = torch.zeros(V.n_dofs, 1, dtype=dtype)
    low = law.project(lambda x: 1 + x[..., 0] - 0.5 * x[..., -1] + 0.3 * x[..., 0] * x[..., -1] * (p > 2))
    for u in (zero, zero + 0.7, low):
        assert float((law.sensor(u) - floor).abs().max()) == 0.0
        assert float(law.viscosity(u).abs().max()) == 0.0
        w = u.clone().requires_grad_(True)
        g, = torch.autograd.grad(law.sensor(w).sum() + (law.rhs(w) ** 2).sum(), w, create_graph=True)
        gg, = torch.autograd.grad((g * g).sum(), w)
        assert bool(torch.isfinite(g).all()) and bool(torch.isfinite(gg).all())
    # an Euler gas at rest and the same with a mild jump: rhs and viscosity, first and second derivatives
    euler = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                          shock_capturing=ArtificialViscosity()).to(dtype)
    rest = euler.project(lambda x: E_.conservative(torch.ones(x.shape[:-1], dtype=x.dtype), torch.zeros_like(x),
                                                   torch.ones(x.shape[:-1], dtype=x.dtype)))
    for u in (rest, _euler_jump(euler, v=0.0)):
        w = u.clone().requires_grad_(True)
        g, = torch.autograd.grad((euler.rhs(w) ** 2).sum() + euler.viscosity(w).sum(), w, create_graph=True)
        gg, = torch.autograd.grad((g * g).sum(), w)
        assert bool(torch.isfinite(g).all()) and bool(torch.isfinite(gg).all())


def test_zero_advection_velocity_parameter():
    """sqrt(|a|² + τ²) at a = 0: first and second derivatives with respect to the velocity are finite."""
    V = FunctionSpace(_mesh(2, n=2, seed=7), "DG", 2)
    for dtype in (torch.float64, torch.float32):
        a = nn.Parameter(torch.zeros(2, dtype=dtype))
        law = LinearAdvection.from_space(V, a, inflow=0.0, shock_capturing=ArtificialViscosity()).to(dtype)
        u = law.project(lambda x: ((x[..., 0] > 0.3) & (x[..., 0] < 0.6)).to(x.dtype))
        g = torch.autograd.grad((law.rhs(u) ** 2).sum() + law.viscosity(u).sum(), a, create_graph=True)[0]
        gg = torch.autograd.grad((g * g).sum(), a)[0]
        assert bool(torch.isfinite(g).all()) and bool(torch.isfinite(gg).all())
        tau = 1e-12 if dtype == torch.float64 else 1e-6
        eps = law.viscosity(u)                                                           # at most h τ / p (θ <= 1)
        assert 0 < float(eps.max()) <= float((law.h * tau).max()) / 2 * (1 + 1e-5)


def test_single_precision_velocity_on_a_double_law():
    """τ follows the precision the wave speed is computed in: a float32 velocity parameter on a
    float64 law gives τ = 1e-6 (not 1e-12 in float32), and moderate, finite derivatives at a = 0."""
    V = FunctionSpace(_mesh(2, n=2, seed=34), "DG", 2)
    a = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    law = LinearAdvection.from_space(V, a, inflow=1.0, shock_capturing=ArtificialViscosity(threshold=-3.0))
    assert law.dtype == torch.float64
    u = law.project(lambda x: (x[..., 0] > 0.47).to(x.dtype) + 1.0)                     # offset from zero
    t = torch.tensor(0.0, dtype=DT)
    speed = law._call_av_wave_speed(law._at_cells(u), law.evaluator.x, t)
    assert abs(float(speed.max()) / 1e-6 - 1) < 1e-3 and abs(float(speed.min()) / 1e-6 - 1) < 1e-3
    eps = law.viscosity(u, t)
    assert bool((eps > 0).any())
    g, = torch.autograd.grad(eps.sum(), a, create_graph=True)
    gg, = torch.autograd.grad(g.sum(), a)
    assert bool(torch.isfinite(g).all()) and bool(torch.isfinite(gg).all())
    assert 0 < float(gg.abs().max()) < 1e9                       # Σ c θ h / (p τ): about 1e5 here, 1e11 with τ = 1e-12


def test_named_indicator_cast_to_the_law_precision():
    """The result of a named indicator is cast to the law's precision, as a callable's result is.
    A subclass whose "density" indicator returns float64 on a float32 law gives the float32 sensor and viscosity of
    the plain law; without the cast the modal projection mixes float64 and float32 and raises."""

    class Wide(CompressibleEuler):
        def _named_indicator(self, name, u):
            g = super()._named_indicator(name, u)
            return g.double() if name == "density" else g

    V = FunctionSpace(_mesh(2, n=2, seed=33), "DG", 2)
    kwargs = dict(riemann="hllc", conditions={"boundary": "wall"})
    law = Wide.from_space(V, shock_capturing=ArtificialViscosity(sensor="density", threshold=-3.0), **kwargs).float()
    ref = E_.from_space(V, shock_capturing=ArtificialViscosity(sensor="density", threshold=-3.0), **kwargs).float()
    assert law.dtype == torch.float32
    u = _euler_jump(law)
    assert u.dtype == torch.float32
    assert law._named_indicator("density", law._at_cells(u)).dtype == torch.float64       # the cast is needed
    s, eps = law.sensor(u), law.viscosity(u)
    assert s.dtype == torch.float32 and eps.dtype == torch.float32
    assert bool((eps > 0).any())
    _close(s, ref.sensor(u), 1e-6)
    _close(eps, ref.viscosity(u), 1e-6)
    assert law.rhs(u).dtype == torch.float32


# ----------------------------------------------------------------------------
# ramp, threshold, neighbours
# ----------------------------------------------------------------------------
def test_ramp_and_threshold_rules():
    av = ArtificialViscosity(width=0.25, threshold_offset=1.5)
    for p in (1, 2, 3):
        s0 = -1.5 - 4 * math.log10(p)
        s = torch.tensor([s0 - 1.0, s0 - 0.3, s0 - 0.25, s0, s0 + 0.25, s0 + 0.3, s0 + 1.0], dtype=DT,
                         requires_grad=True)
        theta = av._ramp(s, p)
        expected = torch.sin(0.5 * math.pi * torch.clamp((s.detach() - s0) / 0.5 + 0.5, 0, 1)) ** 2
        _close(theta.detach(), expected, 1e-14)
        assert float(theta[0]) == 0.0 and float(theta[1]) == 0.0 and float(theta[5]) == 1.0 and float(theta[6]) == 1.0
        _close(theta[[2, 3, 4]].detach(), torch.tensor([0.0, 0.5, 1.0], dtype=DT), 1e-14)   # s_0 - κ, s_0, s_0 + κ
        slope, = torch.autograd.grad(theta.sum(), s)
        _close(slope[[0, 1, 2, 4, 5, 6]], torch.zeros(6, dtype=DT), 1e-12)             # C¹ at both ends
        _close(slope[3], math.pi / (4 * 0.25), 1e-12)
    # threshold over threshold_offset over the class default; -4 log10(p)
    for p in (1, 2, 3, 4):
        shift = 4 * math.log10(p)
        assert ArtificialViscosity(threshold=-2.5, threshold_offset=7.0)._threshold(p, DT, torch.device("cpu")) == -2.5
        _close(ArtificialViscosity(threshold_offset=0.75)._threshold(p, DT, torch.device("cpu")), -0.75 - shift, 1e-15)
        default = ArtificialViscosity()
        _close(default._threshold(p, DT, torch.device("cpu")), -default._default_offset(p) - shift, 1e-15)
    assert isinstance(ArtificialViscosity.default_threshold_offset, float)


@pytest.mark.parametrize("dim", [2, 3])
def test_neighbour_table_and_sweeps(dim):
    mesh = _mesh(dim, n=2, seed=8)
    V = FunctionSpace(mesh, "DG", 1)
    law = E_.from_space(V, conditions={"boundary": "wall"},
                        shock_capturing=ArtificialViscosity(sweeps=0, threshold=-3.0))
    table = law._neighbour_table()
    E = V.cell_dofs.shape[0]
    neighbours = [[] for _ in range(E)]
    for a, b in mesh.entities.facet_cells.cpu().tolist():
        if b >= 0:
            neighbours[a].append(b)
            neighbours[b].append(a)
    assert tuple(table.shape) == (E, dim + 1) and table.dtype == torch.long
    for e in range(E):
        assert sorted(table[e].tolist()) == sorted(neighbours[e] + [e] * (dim + 1 - len(neighbours[e])))
    u = _euler_jump(law, x0=0.31, rho=(1.0, 1.6))
    eps = law.viscosity(u)
    assert float(eps.max()) > 0 and int((eps == 0).sum()) > 0
    for sweeps in (1, 2, 3):
        mine = eps.clone()
        for _ in range(sweeps):
            mine = torch.stack([torch.maximum(mine[e], 0.5 * mine[neighbours[e]].max()) if neighbours[e] else mine[e]
                                for e in range(E)])
        law.shock_capturing.sweeps = sweeps
        _close(law.viscosity(u), mine, 1e-15)


@pytest.mark.parametrize("dim", [2, 3])
def test_neighbour_table_periodic(dim):
    """Glued facets count as interior (``Mesh.make_periodic``): on a fully periodic mesh every cell has ``D + 1``
    neighbours, none of them itself, and the sweep spreads the viscosity across a glued facet."""
    pts, cells = _grid(dim, 3)
    mesh = _make(pts, cells, dim)
    shear = np.eye(dim)
    shear[0, 1], shear[-1, 0] = 0.4, -0.2                                       # the map of _grid
    mesh.make_periodic(*shear.T.tolist())                                       # its columns map sides onto sides
    facet_cells = mesh.entities.facet_cells.cpu()
    glued = mesh.entities.periodic_facets.cpu()
    assert int((facet_cells < 0).sum()) == 0 and glued.numel() > 0
    V = FunctionSpace(mesh, "DG", 1)
    law = LinearAdvection.from_space(V, [1.0, 0.5, -0.25][:dim],
                                     shock_capturing=ArtificialViscosity(sweeps=0, threshold=-3.0))
    E = V.cell_dofs.shape[0]
    table = law._neighbour_table()
    neighbours = [[] for _ in range(E)]
    for a, b in facet_cells.tolist():
        neighbours[a].append(b)
        neighbours[b].append(a)
    assert not bool((table == torch.arange(E)[:, None]).any())
    for e in range(E):
        assert sorted(table[e].tolist()) == sorted(neighbours[e])
    # one rough cell next to a glued facet, zero elsewhere: the sweep reaches the cell across the period
    a, b = facet_cells[int(glued[0])].tolist()
    u = torch.zeros(V.n_dofs, 1, dtype=DT)
    u[V.cell_dofs[a].cpu(), 0] = torch.tensor([1.0, -1.0, 0.5, 0.25][:dim + 1], dtype=DT)
    eps = law.viscosity(u)
    assert float(eps[a]) > 0 and float(eps[b]) == 0
    law.shock_capturing.sweeps = 1
    swept = law.viscosity(u)
    mine = torch.stack([torch.maximum(eps[e], 0.5 * eps[neighbours[e]].max()) for e in range(E)])
    _close(swept, mine, 1e-15)
    _close(swept[b], 0.5 * eps[a], 1e-15)


# ----------------------------------------------------------------------------
# the artificial terms: BR2 with a homogeneous Neumann condition
# ----------------------------------------------------------------------------
class _Neumann(ConservationLaw):
    """``∇·(ε_K ∇u)`` with a frozen cell-wise ``ε`` and a homogeneous Neumann condition, through BR2: the
    viscous boundary state is the interior state (no jump, no boundary lifting), the boundary viscous flux zero."""

    def __post_init__(self, eps):
        self.eps = eps

    def viscous_flux(self, u, grad_u, x, t):
        raise AssertionError("not reached: the hook below is overridden")

    def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
        eps = self.eps if cells is None else self.eps[cells]
        return eps[:, None, None, None] * grad_u

    def viscous_boundary_state(self, name, u, n, x, t):
        return u

    def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
        return torch.zeros_like(u)

    def diffusivity(self, u, x, t):
        return torch.zeros((), dtype=u.dtype)


def _neumann(C):
    return type(f"Neumann{C}", (_Neumann,), {"components": C})


def _frozen(law, holder, seed):
    """Fill ``holder["g"]`` (the indicator of a callable sensor that ignores the state) so that the sensor values of
    the cells spread over the ramp: some ε zero, some in the interior of the ramp, some at full strength."""
    table, n_low = law._modal_table()
    w = law.evaluator._canonical["w"]
    psi_top = table[:, n_low].to(DT) / (math.factorial(law.space.dim) * w)
    E = law.space.cell_dofs.shape[0]
    levels = torch.tensor([0.0, 0.01, 0.06, 0.08, 0.1, 0.12, 0.3, 1.0], dtype=DT)
    c = levels[torch.randperm(E, generator=torch.Generator().manual_seed(seed)) % levels.shape[0]]
    holder["g"] = 1 + c[:, None] * psi_top


@pytest.mark.filterwarnings("ignore:.*curved cells have a scaled Jacobian:RuntimeWarning")   # random edge nodes: distorted or folded cells
@pytest.mark.parametrize("dim,order,p", [(2, 1, 1), (2, 1, 2), (2, 2, 2), (3, 1, 1), (3, 1, 2), (3, 2, 1)])
def test_artificial_terms_are_br2_with_neumann(dim, order, p):
    mesh = _mesh(dim, order=order, n=2, seed=10 + p, curved=0.1 if order == 2 else 0.0)
    V = FunctionSpace(mesh, "DG", p)
    holder = {}
    av = ArtificialViscosity(sensor=lambda u: holder["g"], strength=0.8, threshold=-2.0, sweeps=0)
    law = LinearAdvection.from_space(V, _speeds(dim), inflow=0.3, shock_capturing=av)
    plain = LinearAdvection.from_space(V, _speeds(dim), inflow=0.3)
    _frozen(law, holder, seed=p)
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT)
    eps = law.viscosity(u)
    positive = eps > 0
    assert bool(positive.any()) and bool((~positive).any()) and bool((positive & (eps < 0.99 * eps.max())).any())
    ref = _neumann(1).from_space(V, eps.detach())
    volume, facets = law.viscous_volume_residual(u), law.viscous_facet_residual(u)
    _close(volume, ref.viscous_volume_residual(u), 1e-12)
    _close(facets, ref.viscous_facet_residual(u), 1e-12)
    _close(law.residual(u) - plain.residual(u), volume + facets, 1e-12)                # the fused path
    _close(law.volume_residual(u) + law.facet_residual(u), law.residual(u), 1e-12)     # the split path
    _close(law.integral(law.rhs(u)), plain.integral(plain.rhs(u)), 1e-12)              # no artificial boundary flux


@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_artificial_terms_add_to_navier_stokes():
    mesh = _mesh(2, n=2, seed=12)
    V = FunctionSpace(mesh, "DG", 2)
    b = mesh.entities.boundary_facets
    groups = {"walls": b[:4], "far": b[4:]}
    far = NS.conservative(torch.tensor(1.0, dtype=DT), torch.tensor([0.2, 0.0], dtype=DT), torch.tensor(1.0, dtype=DT))
    conditions = {"walls": NS.wall(velocity=[0.1, 0.0]), "far": far}
    law = NS.from_space(V, mu=0.05, boundary=groups, conditions=conditions,
                        shock_capturing=ArtificialViscosity(threshold=-3.0))
    plain = NS.from_space(V, mu=0.05, boundary=groups, conditions=conditions)
    u = _euler_jump(law, rho=(1.0, 1.4))
    eps = law.viscosity(u)
    assert bool((eps > 0).any())
    ref = _neumann(4).from_space(V, eps.detach(), boundary=groups)
    artificial = ref.viscous_volume_residual(u) + ref.viscous_facet_residual(u)
    _close(law.residual(u) - plain.residual(u), artificial, 1e-11)
    _close(law.volume_residual(u) + law.facet_residual(u), law.residual(u), 1e-12)
    _close(law.integral(law.rhs(u)), plain.integral(plain.rhs(u)), 1e-12)              # the walls pass no ε flux
    w = u.clone().requires_grad_(True)                                                  # L_bnd added out of place
    g, = torch.autograd.grad((law.rhs(w) ** 2).sum(), w, create_graph=True)
    gg, = torch.autograd.grad((g * g).sum(), w)
    assert bool(torch.isfinite(gg).all())
    assert float(law.time_step(u)) < float(plain.time_step(u))                          # ν_K + ε̃_K


def test_advection_diffusion_with_shock_capturing():
    """LinearAdvection(diffusion=ν) with shock capturing: the artificial terms add to the physical ones (which keep
    their boundary lifting and flux), and time_step uses ν_K + ε̃_K."""
    mesh = _mesh(2, n=2, seed=25)
    V = FunctionSpace(mesh, "DG", 2)
    nu, a = 0.03, [0.6, -0.3]
    holder = {}
    av = ArtificialViscosity(sensor=lambda u: holder["g"], threshold=-2.0, sweeps=0, strength=0.7)
    law = LinearAdvection.from_space(V, a, inflow=0.3, diffusion=nu, shock_capturing=av)
    plain = LinearAdvection.from_space(V, a, inflow=0.3, diffusion=nu)
    _frozen(law, holder, seed=5)
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(6), dtype=DT)
    eps = law.viscosity(u)
    assert bool((eps > 0).any()) and bool((eps == 0).any())
    ref = _neumann(1).from_space(V, eps.detach())
    artificial = ref.viscous_volume_residual(u) + ref.viscous_facet_residual(u)
    _close(law.residual(u) - plain.residual(u), artificial, 1e-12)
    _close(law.viscous_volume_residual(u) + law.viscous_facet_residual(u),
           plain.viscous_volume_residual(u) + plain.viscous_facet_residual(u) + artificial, 1e-12)
    E = V.cell_dofs.shape[0]
    neighbours = [[] for _ in range(E)]
    for m, k in mesh.entities.facet_cells.cpu().tolist():
        if k >= 0:
            neighbours[m].append(k)
            neighbours[k].append(m)
    tilde = torch.stack([torch.maximum(eps[e], eps[neighbours[e]].max()) for e in range(E)])
    lam = plain._cell_speeds(u, torch.tensor(0.0, dtype=DT))
    s = 3 * 4 / law.h
    factor = law.viscous_step_factor * max(1.0, law.viscous_penalty / 3)
    _close(law.time_step(u), 0.5 * (1 / (lam * s + factor * (nu + tilde) * s * s)).min(), 1e-13)


@pytest.mark.parametrize("dim,p", [(2, 1), (2, 2), (3, 1)])
def test_frozen_operator_symmetric_negative_semidefinite(dim, p):
    mesh = _mesh(dim, n=2 if dim == 2 else 1, seed=13)
    V = FunctionSpace(mesh, "DG", p)
    holder = {}
    law = LinearAdvection.from_space(V, _speeds(dim), inflow=0.3,
                                     shock_capturing=ArtificialViscosity(sensor=lambda u: holder["g"], threshold=-2.0,
                                                                         sweeps=0))
    _frozen(law, holder, seed=3)

    def artificial(flat):
        u = flat.reshape(V.n_dofs, 1)
        return (law.viscous_volume_residual(u) + law.viscous_facet_residual(u)).reshape(-1)
    zero = torch.zeros(V.n_dofs, dtype=DT)
    assert float(artificial(zero).abs().max()) == 0.0                                  # linear: no boundary data
    _close(artificial(torch.ones(V.n_dofs, dtype=DT)), zero, 1e-13)                    # constants in the kernel
    J = torch.autograd.functional.jacobian(artificial, zero)
    scale = float(J.abs().max())
    _close(J, J.transpose(0, 1), 1e-12)
    assert float(torch.linalg.eigvalsh(0.5 * (J + J.transpose(0, 1))).max()) <= 1e-11 * scale


# ----------------------------------------------------------------------------
# conservation, call state, time step
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dim,riemann", [(2, "hllc"), (2, "rusanov"), (3, "hllc")])
def test_conservation(dim, riemann):
    V = FunctionSpace(_mesh(dim, n=2, seed=14), "DG", 2 if dim == 2 else 1)
    av = ArtificialViscosity(threshold=-4.0)
    walls = E_.from_space(V, riemann=riemann, conditions={"boundary": "wall"}, shock_capturing=av)
    u = _euler_jump(walls, rho=(1.0, 1.5), v=0.2)
    assert bool((walls.viscosity(u) > 0).any())
    rate = walls.integral(walls.rhs(u))
    scale = float(walls.integral(u).abs().max())
    assert abs(float(rate[0])) <= 1e-13 * scale and abs(float(rate[-1])) <= 1e-13 * scale
    state = E_.conservative(torch.tensor(1.1, dtype=DT), torch.tensor([0.3, -0.1, 0.2][:dim], dtype=DT),
                            torch.tensor(0.9, dtype=DT))
    far = E_.from_space(V, riemann=riemann, conditions={"boundary": lambda x, t: state}, shock_capturing=av)
    plain = E_.from_space(V, riemann=riemann, conditions={"boundary": lambda x, t: state})
    _close(far.integral(far.rhs(u)), plain.integral(plain.rhs(u)), 1e-12)


def test_batched_states_equal_a_loop():
    V = FunctionSpace(_mesh(2, n=2, seed=23), "DG", 2)
    law = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                        shock_capturing=ArtificialViscosity(threshold=-3.0))
    states = [_euler_jump(law), _euler_jump(law, x0=0.61, rho=(1.2, 1.0)), _euler_jump(law, v=-0.1)]
    batch = torch.stack(states).reshape(3, 1, V.n_dofs, 4)
    rhs, eps, s, dt = law.rhs(batch), law.viscosity(batch), law.sensor(batch), law.time_step(batch)
    assert tuple(eps.shape) == (3, 1, V.cell_dofs.shape[0]) and float(eps.max()) > 0
    for i, u in enumerate(states):
        _close(rhs[i, 0], law.rhs(u), 1e-13)
        _close(eps[i, 0], law.viscosity(u), 1e-15)
        _close(s[i, 0], law.sensor(u), 1e-14)
    _close(dt, min(law.time_step(u) for u in states), 1e-14)


class _Spy(CompressibleEuler):
    def __post_init__(self, **kwargs):
        self.calls = {"context": [], "cells": 0}
        super().__post_init__(**kwargs)

    def _viscous_context(self, u, t, uq=None):
        self.calls["context"].append(uq is not None)
        return super()._viscous_context(u, t, uq=uq)

    def _at_cells(self, u):
        self.calls["cells"] += 1
        return super()._at_cells(u)


def test_call_state():
    V = FunctionSpace(_mesh(2, n=2, seed=15), "DG", 2)
    law = _Spy.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                          shock_capturing=ArtificialViscosity(threshold=-3.0))
    u = _euler_jump(law)
    # time_step checks the admissibility of the state first and hands the cell values of the check to the context
    expected = {"residual": [True], "rhs": [True], "volume_residual": [False], "facet_residual": [False],
                "viscous_volume_residual": [False], "viscous_facet_residual": [False], "time_step": [True],
                "lifted_gradient": [], "viscosity": [], "sensor": []}
    for name, context in expected.items():
        law.calls["context"], law.calls["cells"] = [], 0
        getattr(law, name)(u)
        assert law.calls["context"] == context, name
        assert law.calls["cells"] == (0 if name == "lifted_gradient" else 1), name      # the cell values once per call
        assert id(law) not in law_module._VISCOUS_CALLS.get()                            # nothing left after the call
    law.calls["context"], law.calls["cells"] = [], 0
    law.time_step(u, check=False)                                                       # no check: as before
    assert law.calls["context"] == [False] and law.calls["cells"] == 1
    # an error inside the context clears the call state
    law.shock_capturing = ArtificialViscosity(sensor=lambda w: w[..., 0, None])           # a wrong shape
    with pytest.raises(ValueError, match="leading shape"):
        law.rhs(u)
    assert id(law) not in law_module._VISCOUS_CALLS.get()                                # cleared after the error
    # a law without shock capturing keeps the behaviour of the viscous terms: no cell values kept between the terms
    plain = _Spy.from_space(V, riemann="hllc", conditions={"boundary": "wall"})
    plain.rhs(u), plain.time_step(u)
    assert plain.calls["context"] == [] and plain.calls["cells"] == 2                     # rhs: the volume; dt: 1
    assert not plain.has_viscous and law.has_viscous


@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_context_in_another_mode_keeps_the_gradients(mode):
    """A context that computes under no_grad or inference_mode (a frozen ε, FrozenAV below)
    leaves no detached or inference cell values in the call: the split residual has the gradient of the fused one,
    and at strength 0 the volume residual has the gradient of the law without shock capturing."""

    class Frozen(CompressibleEuler):
        def _viscous_context(self, u, t, uq=None):
            with torch.no_grad() if mode == "no_grad" else torch.inference_mode():
                eps = super()._viscous_context(u, t, uq=uq)
            return eps.clone()                                                          # (outside inference mode)

    V = FunctionSpace(_mesh(2, n=2, seed=31), "DG", 2)
    kwargs = dict(riemann="hllc", conditions={"boundary": "wall"})
    plain = E_.from_space(V, **kwargs)
    for strength in (0.25, 0.0):
        law = Frozen.from_space(V, shock_capturing=ArtificialViscosity(threshold=-3.0, strength=strength), **kwargs)
        u = _euler_jump(law).requires_grad_(True)
        w = torch.randn(u.shape, generator=torch.Generator().manual_seed(11), dtype=DT)
        fused = law.residual(u)
        split = law.volume_residual(u) + law.facet_residual(u)
        _close(split, fused, 1e-12)
        g_fused, = torch.autograd.grad((w * fused).sum(), u)
        g_split, = torch.autograd.grad((w * split).sum(), u)
        _close(g_split, g_fused, 1e-11)
        if strength == 0.0:                                                             # the example of the regression
            g_volume, = torch.autograd.grad((w * law.volume_residual(u)).sum(), u)
            g_plain, = torch.autograd.grad((w * plain.volume_residual(u)).sum(), u)
            assert float(g_plain.abs().max()) > 0
            _close(g_volume, g_plain, 1e-12)
        assert id(law) not in law_module._VISCOUS_CALLS.get()


def test_time_step_inside_a_residual_keeps_the_gradients():
    """time_step (under no_grad) called inside an overridden residual with the state and time of the
    enclosing rhs makes its own call instead of joining it: rhs keeps the gradient of the law without the override."""

    class Stepping(CompressibleEuler):
        def residual(self, u, t=0.0):
            self.time_step(u, t)
            return super().residual(u, t)

    V = FunctionSpace(_mesh(2, n=2, seed=32), "DG", 2)
    kwargs = dict(riemann="hllc", conditions={"boundary": "wall"})
    law = Stepping.from_space(V, shock_capturing=ArtificialViscosity(threshold=-3.0), **kwargs)
    plain = E_.from_space(V, shock_capturing=ArtificialViscosity(threshold=-3.0), **kwargs)
    u = _euler_jump(law).requires_grad_(True)
    t = torch.tensor(0.1, dtype=DT)                                                     # one tensor, as SSPRK3 passes
    assert bool((plain.viscosity(u, t) > 0).any())
    w = torch.randn(u.shape, generator=torch.Generator().manual_seed(12), dtype=DT)
    g, = torch.autograd.grad((w * law.rhs(u, t)).sum(), u)
    g_plain, = torch.autograd.grad((w * plain.rhs(u, t)).sum(), u)
    _close(g, g_plain, 1e-12)
    assert id(law) not in law_module._VISCOUS_CALLS.get()


def test_time_step_formula():
    mesh = _mesh(2, n=3, seed=16)
    V = FunctionSpace(mesh, "DG", 2)
    law = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                        shock_capturing=ArtificialViscosity(threshold=-3.0, sweeps=0))
    plain = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"})
    u = _euler_jump(law, rho=(1.0, 1.5))
    eps = law.viscosity(u)
    assert bool((eps > 0).any()) and bool((eps == 0).any())
    E = V.cell_dofs.shape[0]
    neighbours = [[] for _ in range(E)]
    for a, b in mesh.entities.facet_cells.cpu().tolist():
        if b >= 0:
            neighbours[a].append(b)
            neighbours[b].append(a)
    tilde = torch.stack([torch.maximum(eps[e], eps[neighbours[e]].max()) for e in range(E)])
    lam = plain._cell_speeds(u, torch.tensor(0.0, dtype=DT))
    p, D = 2, 2
    s = (p + 1) * (p + D) / law.h
    for eta in (law.viscous_penalty, 2.0, 9.0):
        law.viscous_penalty = eta
        factor = law.viscous_step_factor * max(1.0, eta / (D + 1))
        _close(law.time_step(u, cfl=0.4), 0.4 * (1 / (lam * s + factor * tilde * s * s)).min(), 1e-13)
    law.shock_capturing = None
    _close(law.time_step(u), plain.time_step(u), 0)


# ----------------------------------------------------------------------------
# ArtificialViscosity as a module, the attribute of the law
# ----------------------------------------------------------------------------
def test_parameter_rules():
    av = ArtificialViscosity()
    assert av.sensor is None and av.sweeps == 1 and av.threshold is None and av.threshold_offset is None
    assert set(dict(av.named_buffers())) == {"strength", "width"}
    for name, value in (("strength", 0.25), ("width", 0.5)):
        buffer = getattr(av, name)
        assert buffer.dtype == torch.float64 and buffer.device.type == "cpu" and float(buffer) == value
    k = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))
    plain = torch.tensor(-2.0, dtype=torch.float32)
    av = ArtificialViscosity(strength=k, threshold=plain, threshold_offset=1.0, sweeps=np.int64(2))
    assert av.strength is k and list(dict(av.named_parameters())) == ["strength"] and av.threshold is plain
    assert set(av.state_dict()) == {"strength", "width", "threshold_offset"} and "threshold" not in av.state_dict()
    assert av.sweeps == 2 and type(av.sweeps) is int
    V = FunctionSpace(_mesh(2, n=1, seed=17), "DG", 1)
    law = LinearAdvection.from_space(V, [1.0, 0.0], shock_capturing=av)
    u = torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(1), dtype=DT)
    with pytest.raises(ValueError, match="precision"):
        law.viscosity(u)                                                                 # a float32 plain tensor
    av.threshold = torch.tensor(-2.0, dtype=DT)
    g, = torch.autograd.grad(law.viscosity(u).sum(), k)                                  # converted differentiably
    assert g.dtype == torch.float32 and bool(torch.isfinite(g))
    with pytest.raises(AttributeError):
        av.sensor = 0
    for bad, error in ((True, TypeError), (1.0, TypeError), (torch.tensor(1), TypeError), (None, TypeError),
                       (-1, ValueError)):
        with pytest.raises(error):
            av.sweeps = bad
    for name, bad, error in (("strength", -0.1, ValueError), ("strength", True, TypeError), ("width", 0.0, ValueError),
                             ("width", math.inf, ValueError), ("threshold", math.nan, ValueError),
                             ("threshold_offset", "1", TypeError), ("strength", None, TypeError),
                             ("width", None, TypeError), ("strength", torch.ones(2), ValueError),
                             ("strength", torch.tensor(1), TypeError), ("strength", torch.tensor(True), TypeError),
                             ("strength", torch.tensor(1j), TypeError), ("threshold", 1j, TypeError),
                             ("threshold_offset", [1.0], TypeError)):
        with pytest.raises(error):
            setattr(av, name, bad)
    assert av.strength is k and av.sweeps == 2                                           # failures change nothing
    av.strength = 0.0                                                                    # zero is allowed
    assert "strength" in av._buffers and float(av.strength) == 0.0
    for bad, error in ((True, TypeError), (-1, ValueError), ("velocity", ValueError), (1.5, TypeError),
                       (torch.tensor(0), TypeError), ([0], TypeError)):
        with pytest.raises(error):
            ArtificialViscosity(sensor=bad)
    with torch.inference_mode():                                                         # buffers usable afterwards
        made = ArtificialViscosity(strength=0.5)
    assert not made.strength.is_inference()


def test_module_state_and_sharing():
    V = FunctionSpace(_mesh(2, n=2, seed=18), "DG", 2)
    av = ArtificialViscosity(threshold_offset=2.5, sensor="pressure")
    law = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"}, shock_capturing=av)
    keys = set(law.state_dict())
    assert {"shock_capturing.strength", "shock_capturing.width", "shock_capturing.threshold_offset"} <= keys
    u = _euler_jump(law)
    reference = law.rhs(u)
    assert float(law.viscosity(u).max()) > 0
    law.time_step(u), law.sensor(u), law.viscous_volume_residual(u), law.lifted_gradient(u)
    assert set(law.state_dict()) == keys
    for other in (copy.deepcopy(law), pickle.loads(pickle.dumps(law))):
        assert other.shock_capturing is not av and other.shock_capturing.sensor == "pressure"
        _close(other.rhs(u), reference, 1e-13)
    # one instance, two laws: casting one law casts the shared buffers, the other converts them when it reads them
    second = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"}, shock_capturing=av)
    assert second.shock_capturing is law.shock_capturing
    second.float()
    assert av.strength.dtype == torch.float32 and av.threshold_offset.dtype == torch.float32
    _close(law.rhs(u), reference, 1e-13)
    assert second.rhs(u.float()).dtype == torch.float32
    # load_state_dict(assign=True) keeps the kind of every value
    third = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"},
                          shock_capturing=ArtificialViscosity(strength=nn.Parameter(torch.tensor(1.0, dtype=DT)),
                                                              threshold_offset=2.5, sensor="pressure"))
    for assign in (False, True):
        third.load_state_dict(law.state_dict(), assign=assign)
        assert isinstance(third.shock_capturing.strength, nn.Parameter)
        assert "width" in third.shock_capturing._buffers and "threshold_offset" in third.shock_capturing._buffers
        _close(third.rhs(u), reference, 1e-13)
    # inference mode: nothing cached that autograd cannot use afterwards
    fresh = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"}, shock_capturing=ArtificialViscosity())
    with torch.inference_mode():
        fresh.rhs(u), fresh.time_step(u)
    assert all(not t.is_inference() for entry in fresh._space_tables.values()
               for t in (entry if isinstance(entry, tuple) else (entry,)) if isinstance(t, torch.Tensor))
    w = u.clone().requires_grad_(True)
    fresh.rhs(w).sum().backward()
    assert bool(torch.isfinite(w.grad).all())


def test_law_attribute():
    V = FunctionSpace(_mesh(2, n=2, seed=19), "DG", 1)
    av = ArtificialViscosity()
    law = E_.from_space(V, conditions={"boundary": "wall"}, shock_capturing=av)
    assert law.shock_capturing is av and law.has_viscous and "shock_capturing" in dict(law.named_children())
    for bad, error in (("density", TypeError), (nn.Linear(1, 1), TypeError)):
        with pytest.raises(error):
            law.shock_capturing = bad
        assert law.shock_capturing is av                                                # unchanged
    adv = LinearAdvection.from_space(V, [1.0, 0.0])
    for bad in (ArtificialViscosity(sensor="pressure"), ArtificialViscosity(sensor=1)):
        with pytest.raises(ValueError):
            adv.shock_capturing = bad
        assert adv.shock_capturing is None and not adv.has_viscous
        with pytest.raises(ValueError):
            LinearAdvection.from_space(V, [1.0, 0.0], shock_capturing=bad)
    adv.shock_capturing = ArtificialViscosity(sensor=0)
    assert adv.has_viscous
    V0 = FunctionSpace(V.mesh, "DG", 0)
    zero = LinearAdvection.from_space(V0, [1.0, 0.0])
    with pytest.raises(NotImplementedError):
        zero.shock_capturing = ArtificialViscosity()
    assert zero.shock_capturing is None
    with pytest.raises(NotImplementedError):
        E_.from_space(V0, conditions={"boundary": "wall"}, shock_capturing=ArtificialViscosity())
    with pytest.raises(TypeError):
        E_.from_space(V, conditions={"boundary": "wall"}, shock_capturing="density")
    u = _euler_jump(law)
    plain = E_.from_space(V, conditions={"boundary": "wall"})
    law.shock_capturing = None
    assert not law.has_viscous
    _close(law.rhs(u), plain.rhs(u), 0)
    law.shock_capturing = av
    del law.shock_capturing
    assert law.shock_capturing is None
    for method in ("sensor", "viscosity"):
        with pytest.raises(ValueError, match="no shock capturing"):
            getattr(law, method)(u)


def _shock_warnings(caught):
    return [w for w in caught if issubclass(w.category, UserWarning) and "sensor of shock capturing" in str(w.message)]


def _line_of(function, text):
    """The line of this file on which ``text`` first appears in the source of ``function``."""
    lines, start = inspect.getsourcelines(function)
    return start + next(i for i, line in enumerate(lines) if text in line)


# catches: shock capturing set without a warning on a law whose cell rule (the rule of the sensor) is not exact for
# degree 2p, so that the modal coefficients of an indicator in P_p are not exact: at p = 1 with quadrature_order = 1
# the top modes vanish at the centroid and the sensor does not see a jump in the cells; at p = 2 with
# quadrature_order = 1 a linear state, whose top modes are zero, gets viscosity in every cell. Built with such an
# order (also 2p - 1) and assigned to such a law, at the caller's line (the line of the call or of the assignment);
# the default and orders >= 2p do not warn
def test_a_cell_rule_below_2p_warns():
    V1 = FunctionSpace(_mesh(2, n=4, seed=23), "DG", 1)
    V2 = FunctionSpace(V1.mesh, "DG", 2)
    a = [0.6, -0.3]

    def advection(V, order, av=True):
        return LinearAdvection.from_space(V, a, inflow=1.0, quadrature_order=order,
                                          shock_capturing=ArtificialViscosity(sensor=0) if av else None)
    built = _line_of(advection, "LinearAdvection.from_space(")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exact = [advection(V1, None), advection(V1, 2), advection(V2, None), advection(V2, 4), advection(V2, 5)]
        plain = advection(V1, 1, av=False)                              # no shock capturing: nothing to warn about
    assert not _shock_warnings(caught), [str(w.message) for w in caught]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low1 = advection(V1, 1)
        assigned = inspect.currentframe().f_lineno + 1
        plain.shock_capturing = ArtificialViscosity(sensor=0)
        low2 = [advection(V2, order) for order in (1, 2, 3)]
    found = _shock_warnings(caught)
    assert len(found) == 5, [str(w.message) for w in caught]
    assert [(w.filename, w.lineno) for w in found] == [(__file__, line) for line in (built, assigned) + (built,) * 3]
    for w, p, order in zip(found, (1, 1, 2, 2, 2), (1, 1, 1, 2, 3)):
        assert "2p = %d" % (2 * p) in str(w.message) and "quadrature_order = %d" % order in str(w.message)
        assert "an indicator in P_p" in str(w.message)                    # exact only for indicators in P_p
    assert plain.shock_capturing is not None                                              # a warning, not a refusal
    # what the warning is about (controls)
    jump = exact[0].project(lambda x: (1.0 + (x[..., 0] > 0.47).to(x.dtype))[..., None])
    r_min = math.log10(shock_module.sensor_constants(DT)[1])
    assert float(exact[0].sensor(jump).max()) > -2.0, "control: the exact sensor sees the jump"
    _close(low1.sensor(jump), torch.full((V1.mesh.entities.n_cell,), r_min), 1e-12)        # blind to it
    assert float(low1.viscosity(jump).abs().max()) == 0.0 < float(exact[0].viscosity(jump).max())
    linear = exact[2].project(lambda x: (1.0 + 0.5 * x[..., 0] + 0.3 * x[..., 1])[..., None])
    _close(exact[2].sensor(linear), torch.full((V2.mesh.entities.n_cell,), r_min), 1e-12)   # no top modes
    assert float(exact[2].viscosity(linear).abs().max()) == 0.0
    assert bool((low2[0].viscosity(linear) > 0).all()), "control: the one-point rule puts viscosity everywhere"


class _NoSpeed(ConservationLaw):
    """A law without max_speed and cell_speed (its own numerical flux)."""
    components = 1

    def flux(self, u, x, t):
        return u[..., None] * x.new_tensor([1.0, 0.0])

    def numerical_flux(self, um, up, n, x, t):
        return 0.5 * (um + up) * n[..., :1] - 0.5 * (up - um)

    def boundary_state(self, name, u, n, x, t):
        return torch.zeros_like(u)


def test_default_cell_speed_uses_broadcast_directions():
    """The default cell_speed hands max_speed the coordinate directions as broadcast views of one small tensor
    (no D new tensors of the size of x), and the result is sqrt(D) times the largest directional speed."""
    seen = []

    class Directional(ConservationLaw):
        components = 1

        def flux(self, u, x, t):
            return u[..., None] * x.new_tensor([1.0, -0.5])

        def max_speed(self, u, n, x, t):
            seen.append(tuple(n.stride()))
            return (u[..., 0] * (n * x.new_tensor([1.0, -0.5])).sum(-1)).abs()

        def boundary_state(self, name, u, n, x, t):
            return torch.zeros_like(u)

    V = FunctionSpace(_mesh(2, n=1, seed=24), "DG", 1)
    law = Directional.from_space(V, shock_capturing=ArtificialViscosity())
    uq = law.evaluator.value(torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(1), dtype=DT))[..., None]
    x = law.evaluator.x
    speed = law.cell_speed(uq, x, torch.tensor(0.0, dtype=DT))
    assert len(seen) == 2 and all(stride[:-1] == (0,) * (len(stride) - 1) for stride in seen)
    _close(speed, math.sqrt(2) * torch.maximum((uq[..., 0] * 1.0).abs(), (uq[..., 0] * 0.5).abs()), 1e-15)
    eps = law.viscosity(torch.randn(V.n_dofs, 1, generator=torch.Generator().manual_seed(2), dtype=DT))
    assert bool(torch.isfinite(eps).all())                                              # the default wave speed


def test_a_wave_speed_is_required():
    for mesh in (_mesh(2, n=1, seed=20), R.empty_mesh(2)):
        V = FunctionSpace(mesh, "DG", 1)
        law = _NoSpeed.from_space(V, shock_capturing=ArtificialViscosity())
        u = torch.zeros(V.n_dofs, 1, dtype=DT)
        for method in ("residual", "rhs", "volume_residual", "facet_residual", "viscous_volume_residual",
                       "viscous_facet_residual", "viscosity", "time_step"):
            with pytest.raises(NotImplementedError):
                getattr(law, method)(u)
        assert tuple(law.sensor(u).shape) == (V.cell_dofs.shape[0],)                      # needs no wave speed
        law.shock_capturing = None
        law.residual(u)


def test_empty_mesh():
    V = FunctionSpace(R.empty_mesh(2), "DG", 2)
    law = E_.from_space(V, shock_capturing=ArtificialViscosity())
    u = torch.zeros(2, 0, 4, dtype=DT)
    assert tuple(law.rhs(u).shape) == (2, 0, 4) and tuple(law.viscosity(u).shape) == (2, 0)
    assert tuple(law.sensor(u).shape) == (2, 0) and math.isinf(float(law.time_step(u)))


# ----------------------------------------------------------------------------
# derivatives
# ----------------------------------------------------------------------------
def test_derivatives_against_differences():
    mesh = _mesh(2, n=3, seed=21)
    V = FunctionSpace(mesh, "DG", 2)
    strength = nn.Parameter(torch.tensor(0.0, dtype=DT))
    offset = nn.Parameter(torch.tensor(2.3, dtype=DT))
    width = nn.Parameter(torch.tensor(0.7, dtype=DT))
    av = ArtificialViscosity(strength=strength, width=width, threshold_offset=offset)
    law = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"}, shock_capturing=av)
    u = _euler_jump(law, rho=(1.0, 1.5), v=0.2)
    weight = torch.randn(V.n_dofs, 4, generator=torch.Generator().manual_seed(3), dtype=DT)

    def loss():
        return (law.rhs(u) * weight).sum()

    def difference(param, h):
        with torch.no_grad():
            param += h
            plus = loss()
            param -= 2 * h
            minus = loss()
            param += h
        return (plus - minus) / (2 * h)
    g, = torch.autograd.grad(loss(), strength)                                          # at zero strength
    _close(g, difference(strength, 1e-3), 1e-9)
    assert abs(float(g)) > 0
    with torch.no_grad():
        strength.fill_(0.9)
    s = law.sensor(u)
    s0 = -float(offset) - 4 * math.log10(2)
    inside = ((s > s0 - float(width)) & (s < s0 + float(width))).sum()
    assert int(inside) > 0                                                             # cells inside the ramp
    for param in (offset, width):
        g, = torch.autograd.grad(loss(), param)
        _close(g, difference(param, 1e-6), 1e-6)
        assert abs(float(g)) > 0
    # the points: a directional derivative of a scalar of rhs and of the viscosity
    direction = torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(4), dtype=DT) * 0.01
    base = mesh.points.detach().clone()
    for fn in (lambda: law.viscosity(u).sum(), loss):
        points = base.clone().requires_grad_(True)
        law.update_points(points)
        g, = torch.autograd.grad(fn(), points)
        values = []
        for h in (1e-6, -1e-6):
            law.update_points(base + h * direction)
            values.append(float(fn()))
        _close((g * direction).sum(), (values[0] - values[1]) / 2e-6, 1e-6)
        law.update_points(base)


# ----------------------------------------------------------------------------
# CUDA
# ----------------------------------------------------------------------------
def _cuda_case(kind, V):
    """A law with shock capturing and boundaries, and a batch of two states with jumps inside cells."""
    av = ArtificialViscosity(threshold=-3.0)
    if kind == "euler":
        law = E_.from_space(V, riemann="hllc", conditions={"boundary": "wall"}, shock_capturing=av)
    elif kind == "navier_stokes":                                     # physical terms: boundary liftings and fluxes
        b = V.mesh.entities.boundary_facets
        far = NS.conservative(torch.tensor(1.0, dtype=DT), torch.tensor([0.2, 0.0], dtype=DT),
                              torch.tensor(1.0, dtype=DT)).tolist()  # numbers: buffers, moved with the law
        law = NS.from_space(V, mu=0.05, boundary={"walls": b[:5], "far": b[5:]},
                            conditions={"walls": NS.wall(velocity=[0.1, 0.0]), "far": far}, shock_capturing=av)
    else:
        law = LinearAdvection.from_space(V, [0.6, -0.3], inflow=1.3, diffusion=0.05, shock_capturing=av)
        return law, torch.stack([law.project(lambda x: (x[..., 0] > x0).to(x.dtype) + 1.0) for x0 in (0.47, 0.61)])
    return law, torch.stack([_euler_jump(law), _euler_jump(law, x0=0.61)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("family", ["DG", "sorted"])
@pytest.mark.parametrize("kind", ["euler", "navier_stokes", "advection_diffusion"])
@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_cuda_matches_cpu_without_host_synchronisation(kind, family):
    """CUDA equals the CPU, and rhs with a tensor time synchronises with the host never after its first call (the
    tables of the space are built once): Euler, and Navier-Stokes and advection-diffusion, whose physical terms add
    the boundary liftings to the artificial ones, on the "DG" family and on a sorted-frame one
    (several table rows)."""
    V = FunctionSpace(_mesh(2, n=3, seed=22), _SortedDG() if family == "sorted" else "DG", 2)
    law, u = _cuda_case(kind, V)
    reference = (law.rhs(u, 0.1), law.time_step(u), law.viscosity(u), law.sensor(u))
    law.cuda()
    uc = u.cuda()
    got = (law.rhs(uc, 0.1), law.time_step(uc), law.viscosity(uc), law.sensor(uc))
    for g, r in zip(got, reference):
        assert g.device.type == "cuda"
        _close(g.cpu(), r, 1e-12)
    t = torch.tensor(0.1, dtype=DT, device="cuda")
    law.rhs(uc, t)                                                                       # tables built once
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = law.rhs(uc, t)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    _close(out.cpu(), reference[0], 1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kind", ["navier_stokes", "advection_diffusion"])
@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_cuda_tables_under_deterministic_algorithms(kind):
    """The tables of the space that need a bincount, an index_put or a unique (the layout of the
    boundary liftings, the table plan of their cells on a sorted-frame space) are built on the CPU, so a first call on
    CUDA with deterministic algorithms requested flags none of these operations, and it equals the CPU. (warn_only:
    the strict mode would also need CUBLAS_WORKSPACE_CONFIG for the matrix products.)"""
    V = FunctionSpace(_mesh(2, n=3, seed=22), _SortedDG(), 2)
    law, u = _cuda_case(kind, V)
    reference = law.rhs(u, 0.1)
    law.cuda()
    uc = u.cuda()
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            out = law.rhs(uc, 0.1)                                                       # builds the tables
        finally:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
    operations = ("bincount", "index_put", "unique")
    flagged = [str(w.message) for w in caught if any(op in str(w.message) for op in operations)]
    assert not flagged, flagged
    assert {key[0] for key in law._space_tables} >= {"subset plan", "boundary layout"}   # both built in this call
    assert all(t.device.type == "cuda" for entry in law._space_tables.values()
               for t in (entry if isinstance(entry, tuple) else (entry,)) if isinstance(t, torch.Tensor))
    _close(out.cpu(), reference, 1e-12)
