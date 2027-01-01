"""Tests of ``LinearAdvection(diffusion=...)`` and of convergence rates of the viscous terms.

Also has_viscous, diffusion=None against 0.0, p = 0, assignments, Neumann and Robin conditions through
viscous_boundary_state and boundary_viscous_flux, Neumann with a rate, pure diffusion with a source, diffusion=None at
p = 0 and the validation of diffusion.

References: my dense inviscid residual (``_reference_dg.py``), my dense BR2 terms and exact solutions
(``_viscous_reference.py``), errors with my own tables; time stepping with my own SSPRK3 (Shu-Osher form) and the
law's time_step. Rates are asserted in intervals around the values measured on an independent implementation (stated at
each test). Periodic versions skip while tensormesh.Mesh has no make_periodic.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _reference_dg as G
from . import _viscous_reference as V
from ._viscous_reference import DT, close, needs_periodic, needs_viscous

pytestmark = needs_viscous


def advection(W, velocity, inflow=None, diffusion=None, **kwargs):
    return V.dg("LinearAdvection").from_space(W, velocity, inflow=inflow, diffusion=diffusion, **kwargs)


def hand(D, curved=False):
    return V.hand_mesh(D, curved)


def inflow_fn(x, t):
    """A time-dependent exterior state [...] (also the viscous boundary state)."""
    return torch.sin(x[..., 0] + 0.5 * t) + 0.3 * x[..., -1]


def velocity_fn(x, t):
    """A rotating velocity field [..., D] (callable form of velocity)."""
    D = x.shape[-1]
    v = torch.stack([-x[..., 1] + 0.3, x[..., 0] - 0.1] + [0.2 * torch.ones_like(x[..., 0])] * (D - 2), -1)
    return v * (1 + 0.1 * t)


def unit5_reference(W, U, t, velocity, inflow, orders):
    """The inviscid residual of LinearAdvection: flux a u, upwind Rusanov, the exterior state inflow."""
    D = W.dim

    def a(x, t):
        if callable(velocity):
            return velocity(x, t)
        return torch.as_tensor(velocity, dtype=DT).expand(x.shape)

    def flux(u, x, t):
        return u[..., None] * a(x, t)[..., None, :]

    def speed(u, n, x, t):
        return (a(x, t) * n).sum(-1).abs()
    nf = G.rusanov(flux, speed)

    def exterior(u, n, x, t):
        if inflow is None:
            return torch.zeros_like(u)
        if callable(inflow):
            return inflow(x, t)[..., None]
        return torch.full_like(u, float(inflow))

    def bflux(u, n, x, t):
        return nf(u, G.broadcast(exterior(u, n, x, t), u.shape), n, x, t)
    groups = [(W.mesh.entities.boundary_facets.cpu(), bflux)]
    return G.dense_residual(W.mesh, W.degree, W.cell_dofs, U, t, flux, nf, groups=groups, orders=orders), exterior


def orders(law):
    return law.quadrature_order, law.facet_quadrature_order


# ======================================================================================
# the parameter diffusion
# ======================================================================================
# catches: diffusion=None not the inviscid law (p = 0 refused, results changed), diffusion=0.0
# not viscous, has_viscous not following assignments of diffusion
@pytest.mark.parametrize("p", [0, 1, 2])
def test_diffusion_none_is_the_inviscid_law(p):
    m = hand(2, curved=True)
    W = V.space(m, p)
    law = advection(W, [1.0, 0.4], inflow=inflow_fn)
    assert law.diffusion is None and law.has_viscous is False
    U = V.random_state(W, 1, seed=11 + p)
    (vol, fac), _ = unit5_reference(W, U, 0.3, [1.0, 0.4], inflow_fn, orders(law))
    close(law.residual(U, 0.3), vol + fac, what="diffusion=None: the inviscid residual")
    for method in ("viscous_volume_residual", "viscous_facet_residual"):
        with pytest.raises(NotImplementedError):
            getattr(law, method)(U)
    if p >= 1:
        zero = advection(W, [1.0, 0.4], inflow=inflow_fn, diffusion=0.0)
        assert zero.has_viscous is True
        close(zero.residual(U, 0.3), vol + fac, rtol=1e-12, atol=1e-12, what="diffusion=0.0: no viscous contribution")
        zero.diffusion = None
        assert zero.has_viscous is False
        with pytest.raises(NotImplementedError):
            zero.viscous_volume_residual(U)
        zero.diffusion = 0.25
        assert zero.has_viscous is True


# catches: a number not stored as a buffer, an nn.Parameter not registered, a tensor converted or copied
# (no gradient reaches it), law.diffusion not readable / assignable, casts not moving the buffer
def test_diffusion_parameter_rule():
    m = hand(2)
    W = V.space(m, 1)
    law = advection(W, [1.0, 0.0], diffusion=0.3)
    assert "diffusion" in dict(law.named_buffers()) and "diffusion" in law.state_dict()
    assert law.diffusion.dtype == DT and float(law.diffusion) == 0.3
    param = nn.Parameter(torch.tensor(0.2, dtype=DT))
    law_p = advection(W, [1.0, 0.0], diffusion=param)
    assert any(q is param for q in law_p.parameters()) and law_p.diffusion is param
    plain = torch.tensor(0.15, dtype=DT, requires_grad=True)
    law_t = advection(W, [1.0, 0.0], diffusion=plain)
    assert law_t.diffusion is plain and "diffusion" not in law_t.state_dict()
    U = V.random_state(W, 1, seed=21)
    law_t.rhs(U).pow(2).sum().backward()
    assert plain.grad is not None and float(plain.grad.abs()) > 0
    law.diffusion = 0.7
    assert float(law.diffusion) == 0.7 and "diffusion" in law.state_dict()
    f32 = advection(W, [1.0, 0.0], diffusion=0.3).float()
    assert f32.diffusion.dtype == torch.float32


# catches: negative, NaN or infinite numbers accepted, bools or callables accepted, tensors of another shape
# than () accepted, an assignment of a diffusion on a p = 0 space accepted (or performed before the error)
def test_diffusion_validation():
    m = hand(2)
    W = V.space(m, 1)
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            advection(W, [1.0, 0.0], diffusion=bad)
    for bad in (True, torch.tensor(True), lambda x, t: 0.1 * x[..., 0]):
        with pytest.raises(TypeError):
            advection(W, [1.0, 0.0], diffusion=bad)
    for bad in (torch.tensor([0.1], dtype=DT), nn.Parameter(torch.tensor([0.1], dtype=DT))):
        with pytest.raises(ValueError):
            advection(W, [1.0, 0.0], diffusion=bad)
    law = advection(W, [1.0, 0.0], diffusion=0.1)
    with pytest.raises(ValueError):
        law.diffusion = -1.0
    with pytest.raises(TypeError):
        law.diffusion = lambda x, t: 1.0
    assert float(law.diffusion) == 0.1
    W0 = V.space(m, 0)
    with pytest.raises(NotImplementedError):
        advection(W0, [1.0, 0.0], diffusion=0.1)
    law0 = advection(W0, [1.0, 0.0])
    with pytest.raises(NotImplementedError):
        law0.diffusion = 0.1
    assert law0.diffusion is None and law0.has_viscous is False
    law0.diffusion = None
    law0.rhs(V.random_state(W0, 1, seed=31))


# ======================================================================================
# the residual of advection-diffusion against my references
# ======================================================================================
# catches: G not nu grad u, the exterior state of inflow not the viscous boundary state, a callable velocity or
# a time-dependent inflow not reaching the viscous terms, the viscous terms of LinearAdvection not added to the
# inviscid residual; straight and curved, 2-D and 3-D
@pytest.mark.parametrize("D, curved, p", [(2, False, 1), (2, True, 2), (3, False, 1), (3, True, 1)])
@pytest.mark.parametrize("callable_velocity", [False, True])
def test_advection_diffusion_residual(D, curved, p, callable_velocity):
    m = hand(D, curved)
    W = V.space(m, p)
    velocity = velocity_fn if callable_velocity else [0.8, -0.3, 0.5][:D]
    nu = 0.37
    law = advection(W, velocity, inflow=inflow_fn, diffusion=nu)
    U = torch.stack([V.random_state(W, 1, seed=41 + p), V.random_state(W, 1, seed=51 + p)])
    t = 0.45
    (vol, fac), exterior = unit5_reference(W, U, t, velocity, inflow_fn, orders(law))
    groups = [(m.entities.boundary_facets.cpu(), exterior, None)]
    ref = V.dense_br2(W, U, t, V.scalar_diffusion(nu), groups, orders(law), law.viscous_penalty)
    close(law.residual(U, t), vol + fac + ref["volume"] + ref["facet"], what="advection-diffusion residual")
    close(law.viscous_volume_residual(U, t), ref["volume"], what="viscous volume")
    close(law.viscous_facet_residual(U, t), ref["facet"], what="viscous facets")
    close(law.lifted_gradient(U, t), ref["lifted"], what="lifted gradient")


# catches: the time step of advection-diffusion without the diffusive term (lambda s only) or without
# lambda (zero velocity: the heat equation gives a finite step from nu alone)
@pytest.mark.parametrize("velocity", [[0.8, -0.3], [0.0, 0.0]])
def test_advection_diffusion_time_step(velocity):
    m = hand(2, curved=True)
    W = V.space(m, 2)
    nu = 0.05
    law = advection(W, velocity, inflow=inflow_fn, diffusion=nu)
    U = V.random_state(W, 1, seed=61)
    a = torch.tensor(velocity, dtype=DT)
    lam = V.cell_lambdas(W, U, 0.2, orders(law), max_speed=lambda u, n, x, t: (a * n).sum(-1).abs(),
                         cell_speed=lambda u, x, t: torch.linalg.vector_norm(a).expand(u.shape[:-1]),
                         groups=[(m.entities.boundary_facets.cpu(), lambda u, n, x, t: inflow_fn(x, t)[..., None])])
    nu_K = V.cell_nus(W, U, 0.2, orders(law), lambda u, x, t, cells: torch.full(u.shape[:-1], nu, dtype=DT),
                      groups=[(m.entities.boundary_facets.cpu(), lambda u, n, x, t: inflow_fn(x, t)[..., None])])
    want = V.viscous_time_step(W, lam, nu_K, 0.5, law.viscous_penalty, float(type(law).viscous_step_factor),
                               law.mass_order, law.facet_quadrature_order)
    got = law.time_step(U, 0.2)
    close(got, want, rtol=1e-12, atol=0, what="time_step of advection-diffusion")
    assert math.isfinite(float(got))


# catches: the derivative of rhs with respect to diffusion wrong or missing (a detached constant), also at
# nu = 0, for a tensor that requires grad and for an nn.Parameter
@pytest.mark.parametrize("nu", [0.3, 0.0])
def test_gradient_with_respect_to_diffusion(nu):
    m = hand(2, curved=True)
    W = V.space(m, 1)
    U = V.random_state(W, 1, seed=71)
    weights = torch.randn(W.n_dofs, 1, generator=V.gen(72), dtype=DT)

    def loss(value):
        return (advection(W, [0.6, 0.2], inflow=inflow_fn, diffusion=value).rhs(U, 0.1) * weights).sum()
    eps = 1e-6
    # rhs is affine in nu: a one-sided difference is exact up to round-off (and nu - eps < 0 is not a valid value)
    fd = (loss(torch.tensor(nu + eps, dtype=DT)) - loss(torch.tensor(nu, dtype=DT))) / eps
    for make in (lambda: torch.tensor(nu, dtype=DT, requires_grad=True), lambda: nn.Parameter(torch.tensor(nu, dtype=DT))):
        value = make()
        g, = torch.autograd.grad(loss(value), value)
        close(g, fd, rtol=1e-6, atol=1e-8, what="d loss / d diffusion at nu = %g" % nu)
        assert float(g.abs()) > 1e-6


# ======================================================================================
# rates
# ======================================================================================
def run_to(law, U0, t_end, cfl=0.5):
    rhs = lambda t, u: law.rhs(u, t)
    return V.integrate(rhs, U0, 0.0, t_end, lambda t, u: law.time_step(u, t, cfl=cfl))


def box(D, n, lo=0.0, hi=1.0, seed=0):
    if D == 2:
        return V.structured_mesh((n, n), (lo, lo), (hi, hi), seed=seed)
    return V.structured_mesh((n,), (lo,) * 3, (hi,) * 3, seed=seed)


def own_error(W, U, fn, order):
    """sqrt(int |u_h - fn|^2) with my tables at the library rule ``order`` (fn(x [E, Q, D]) -> [E, Q])."""
    T = V.tables(W, order)
    cd = torch.as_tensor(W.cell_dofs).long()
    uh = torch.einsum("eqn,en->eq", T["value"], U.detach()[cd, 0])
    return float(torch.sqrt(((uh - fn(T["x"])) ** 2 * T["JxW"]).sum()))


def error_order(W):
    return G.positive_order(G.cell_element(W.dim), 2 * W.degree + 4)


#: Rates are asserted in [measured - RATE_BELOW, measured + RATE_ABOVE] around the rate measured on an independent
#: implementation for the same meshes, data and final time (the scheme is fully specified, so a correct implementation
#: reproduces the errors up to the time step, whose constant c_v the library chooses; the time error is far below the
#: spatial one). The meshes are coarse (seconds per test), so some measured rates sit a little below p + 1.
RATE_BELOW, RATE_ABOVE = 0.25, 0.35


def check_rate(r, measured, what):
    print("%s: rate %.3f (measured on an independent implementation: %.3f)" % (what, r, measured))
    assert measured - RATE_BELOW <= r <= measured + RATE_ABOVE, \
        "%s: rate %.3f, outside [%.2f, %.2f] around the rate %.3f measured on an independent implementation" \
        % (what, r, measured - RATE_BELOW, measured + RATE_ABOVE, measured)


PI = math.pi
#: (D, p, meshes n, nu * t_end, k, measured rate): the heat-equation runs with exterior states; nu t is small at high p
#: because the explicit diffusive step shrinks like h^2 / ((p + 1)^2 (p + D)^2)
HEAT_CASES = [(2, 1, (4, 8), 0.02, (1.5 * PI, PI), 1.909), (2, 2, (4, 8), 0.005, (1.5 * PI, PI), 2.790),
              (2, 3, (3, 6), 0.002, (1.5 * PI, PI), 4.139), (3, 1, (2, 4), 0.01, (0.5 * PI, 0.5 * PI, 0.5 * PI), 1.913),
              (3, 2, (2, 4), 0.002, (PI, 0.5 * PI, 0.5 * PI), 2.799)]


def heat_k(D):
    return [1.5 * math.pi, math.pi, 0.5 * math.pi][:D]


# catches: a viscous operator that does not converge at the optimal rate p + 1 (an inconsistent
# lifting factor, a wrong boundary lifting, eta on the wrong term, the boundary state not entering), odd and even p,
# 2-D and 3-D, with exact exterior states (the Dirichlet version that runs without periodic meshes)
@pytest.mark.parametrize("D, p, ns, nut, k, measured", HEAT_CASES)
def test_heat_rates_with_exterior_states(D, p, ns, nut, k, measured):
    nu = 0.1
    exact = V.heat_solution(list(k), nu)
    errors = []
    for n in ns:
        W = V.space(box(D, n, seed=n), p)
        law = advection(W, [0.0] * D, inflow=exact, diffusion=nu)
        U0 = law.project(lambda x: exact(x, 0.0))
        U, steps = run_to(law, U0, nut / nu)
        errors.append(own_error(W, U, lambda x: exact(x, nut / nu), error_order(W)))
    check_rate(V.rate(errors[0], errors[1], ns[1] / ns[0]), measured,
               "heat, exterior states, D = %d, p = %d, errors %s" % (D, p, errors))


#: the periodic runs: (D, p, meshes, nu t, measured rate), the solution varying along x only (k = (2 pi, 0 ...)):
#: in 2-D the unit square of n x 3 squares, in 3-D the box [0, 1] x [0, 1/2]^2 of n x 3 x 3 cubes (three cells across
#: the other directions, the minimum of the periodic meshes)
PERIODIC_HEAT_CASES = [(2, 1, (4, 8), 0.02, 2.129), (2, 2, (4, 8), 0.005, 2.945), (2, 3, (3, 6), 0.002, 3.907),
                       (3, 1, (4, 8), 0.01, 2.369), (3, 2, (4, 8), 0.002, 3.058)]


def periodic_box(D, n, seed):
    if D == 2:
        m = V.structured_mesh((n, 3), (0.0, 0.0), (1.0, 1.0), seed=seed)
        m.make_periodic([1.0, 0.0], [0.0, 1.0])
        return m
    m = V.structured_mesh((n, 3, 3), (0.0, 0.0, 0.0), (1.0, 0.5, 0.5), seed=seed)
    m.make_periodic([1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5])
    return m


# catches: the same on a fully periodic box, 2-D p = 1, 2, 3 and 3-D p = 1, 2
@needs_periodic
@pytest.mark.parametrize("D, p, ns, nut, measured", PERIODIC_HEAT_CASES)
def test_heat_rates_periodic(D, p, ns, nut, measured):
    nu = 0.1
    exact = V.heat_solution([2 * math.pi] + [0.0] * (D - 1), nu)
    errors = []
    for n in ns:
        m = periodic_box(D, n, seed=n)
        W = V.space(m, p)
        law = advection(W, [0.0] * D, diffusion=nu)
        assert len(law.boundary) == 0
        U0 = law.project(lambda x: exact(x, 0.0))
        U, _ = run_to(law, U0, nut / nu)
        errors.append(own_error(W, U, lambda x: exact(x, nut / nu), error_order(W)))
    check_rate(V.rate(*errors), measured, "heat, periodic, D = %d, p = %d, errors %s" % (D, p, errors))


# catches: the travelling decaying wave of advection-diffusion (upwind flux plus BR2) not converging at
# p + 1, with exact exterior states (inflow and the viscous boundary state at once)
@pytest.mark.parametrize("D, p, ns, measured", [(2, 1, (4, 8), 2.029), (2, 2, (4, 8), 2.923), (3, 1, (2, 4), 1.811)])
def test_travelling_wave_rates(D, p, ns, measured):
    nu = 0.05
    a = [1.0, 0.5, -0.4][:D]
    exact = V.heat_solution([math.pi, 0.5 * math.pi, 0.5 * math.pi][:D], nu, velocity=a)
    t_end = 0.1
    errors = []
    for n in ns:
        W = V.space(box(D, n, seed=n + 1), p)
        law = advection(W, a, inflow=exact, diffusion=nu)
        U0 = law.project(lambda x: exact(x, 0.0))
        U, _ = run_to(law, U0, t_end)
        errors.append(own_error(W, U, lambda x: exact(x, t_end), error_order(W)))
    check_rate(V.rate(*errors), measured, "travelling wave, D = %d, p = %d, errors %s" % (D, p, errors))


# catches: the travelling wave on a periodic box, n x 3 squares, the wave along x
@needs_periodic
@pytest.mark.parametrize("p, measured", [(1, 2.066), (2, 2.919)])
def test_travelling_wave_rates_periodic(p, measured):
    nu = 0.05
    a = [1.0, 0.5]
    exact = V.heat_solution([2 * math.pi, 0.0], nu, velocity=a)
    errors = []
    for n in (4, 8):
        W = V.space(periodic_box(2, n, seed=n), p)
        law = advection(W, a, diffusion=nu)
        assert len(law.boundary) == 0
        U0 = law.project(lambda x: exact(x, 0.0))
        U, _ = run_to(law, U0, 0.1)
        errors.append(own_error(W, U, lambda x: exact(x, 0.1), error_order(W)))
    check_rate(V.rate(*errors), measured, "travelling wave, periodic, p = %d, errors %s" % (p, errors))


@pytest.fixture(scope="module")
def imex_example():
    path = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "dg_imex" / "common.py"
    spec = importlib.util.spec_from_file_location("dg_imex_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


def test_periodic_wave_example(imex_example, capsys):
    assert imex_example.check()
    output = capsys.readouterr().out
    assert output.count("required >= 4") == 2
    assert "shock" in output

    # Integrate the returned states with independent basis tables and quadrature.
    nu = torch.tensor(0.02, dtype=DT, requires_grad=True)
    t_end = 0.01
    exact = V.heat_solution([2 * math.pi] * 2, nu.item(), phase=0, velocity=[1.0, 0.5], offset=1.0)
    decay = 16 * math.pi**2 * t_end
    derivative = -decay * math.exp(-decay * nu.item()) / 2
    rule = R.triangle_rule(6)
    errors, derivative_errors = [], []
    for n in (6, 12):
        energy, law, u0, u = imex_example.wave_energy(n, nu, t_end, 10)
        W = law.space
        assert W.degree == 2 and len(law.boundary) == 0
        mass = G.own_integral(W.mesh, 2, W.cell_dofs, torch.stack((u0, u)), rule)
        assert (mass - 1).abs().max().item() < 1e-11
        reference = G.own_error(W.mesh, 2, W.cell_dofs, u, lambda x: 1.0, rule).square()
        close(energy, reference[0], rtol=1e-12, atol=1e-12, what="wave energy")
        error = G.own_error(W.mesh, 2, W.cell_dofs, u, lambda x: exact(x, t_end), rule)
        errors.append(error.item())
        grad = torch.autograd.grad(energy, nu)[0].item()
        assert grad < 0
        derivative_errors.append(abs(grad - derivative))
    assert errors[1] <= errors[0] / 4
    assert derivative_errors[1] <= derivative_errors[0] / 4


def test_periodic_wave_rejects_zero_velocity(imex_example, monkeypatch, capsys):
    # Stop advection in the law but keep the exact wave travelling at its original speed.
    monkeypatch.setattr(imex_example, "VELOCITY", (0.0, 0.0))
    assert not imex_example.check()
    assert "FAIL L2 error" in capsys.readouterr().out


def test_periodic_wave_rejects_doubled_diffusion(imex_example, monkeypatch, capsys):
    # AD and finite differences both see the same wrong diffusivity.
    make_law = imex_example.make_law
    monkeypatch.setattr(imex_example, "make_law", lambda n, degree, nu: make_law(n, degree, 2 * nu))
    assert not imex_example.check()
    assert "FAIL dE/dnu error" in capsys.readouterr().out


def test_periodic_wave_rejects_zero_sensitivity(imex_example, monkeypatch, capsys):
    # If time stands still, AD and finite differences agree at zero. This must fail.
    monkeypatch.setattr(imex_example, "imex", lambda law, scheme, implicit, u0, t_end, steps: u0)
    assert not imex_example.check()
    assert "FAIL" in capsys.readouterr().out


def test_periodic_wave_reports_missing_gradient(imex_example, capsys):
    with torch.no_grad():
        assert not imex_example.check()
    output = capsys.readouterr().out
    assert "FAIL" in output and "missing dE/dnu" in output and "shock" in output


_PURE = {}


def pure_diffusion_class():
    """A law with a viscous flux and no flux: G = nu grad u, exterior states or Neumann data per group, an
    optional manufactured source."""
    if "cls" in _PURE:
        return _PURE["cls"]

    class PureDiffusion(V.law_base()):
        components = 1

        def __post_init__(self, nu, exact, neumann=(), source_fn=None):
            self.register_buffer("nu", torch.tensor(nu, dtype=self.dtype, device=self.device))
            self.exact = exact
            self.neumann = tuple(neumann)
            self.source_fn = source_fn

        def viscous_flux(self, u, grad_u, x, t):
            return self.nu * grad_u

        def viscous_boundary_state(self, name, u, n, x, t):
            if name in self.neumann:
                return u                                          # no jump, no boundary lifting
            return self.exact(x, t)[..., None]

        def boundary_viscous_flux(self, name, u, ub, grad_u, n, x, t):
            if name in self.neumann:                              # the prescribed flux nu grad u_exact . n
                return (self.nu * exact_gradient(self.exact, x, t) * n).sum(-1)[..., None]
            return (self.nu * grad_u * n[..., None, :]).sum(-1)   # the default G(u_b, q) . n

        def diffusivity(self, u, x, t):
            return self.nu

        def source(self, u, x, t):
            if self.source_fn is None:
                return None
            return self.source_fn(x, t)[..., None]
    _PURE["cls"] = PureDiffusion
    return PureDiffusion


def exact_gradient(fn, x, t):
    flat = x.reshape(-1, x.shape[-1]).detach().clone().requires_grad_(True)
    g, = torch.autograd.grad(fn(flat, t).sum(), flat)
    return g.reshape(x.shape)


def manufactured_source(fn, nu):
    """S(x, t) = d_t u - nu lap u of fn, by autograd at the points x [..., D] (fn(x, t) with a tensor t)."""
    def source(x, t):
        flat = x.reshape(-1, x.shape[-1]).detach()
        tt = torch.full((flat.shape[0],), float(t), dtype=x.dtype)
        return V.heat_pde_residual(lambda y, s: fn(y, s), nu, flat, tt).reshape(x.shape[:-1])
    return source


# catches: a law without flux refused, or with inviscid terms evaluated (numerical_flux / max_speed required),
# not converging at p + 1 (the same problems as the heat runs, which a correct scheme solves identically)
@pytest.mark.parametrize("D, p, ns, nut, k, measured", [HEAT_CASES[0], HEAT_CASES[1], HEAT_CASES[3]])
def test_pure_diffusion_law_rates(D, p, ns, nut, k, measured):
    nu = 0.1
    exact = V.heat_solution(list(k), nu, offset=0.2)
    errors = []
    for n in ns:
        W = V.space(box(D, n, seed=n + 2), p)
        law = pure_diffusion_class().from_space(W, nu, exact)
        U0 = law.project(lambda x: exact(x, 0.0))
        U, _ = run_to(law, U0, nut / nu)
        errors.append(own_error(W, U, lambda x: exact(x, nut / nu), error_order(W)))
    check_rate(V.rate(*errors), measured, "pure diffusion, D = %d, p = %d, errors %s" % (D, p, errors))


def mms_solution(x, t):
    """u = e^{-t / 2} (sin(pi x) cos(0.7 pi y) + x y^2) + 0.3 t: not a solution of the heat equation (a source)."""
    t = torch.as_tensor(t, dtype=x.dtype)
    return torch.exp(-0.5 * t) * (torch.sin(math.pi * x[..., 0]) * torch.cos(0.7 * math.pi * x[..., 1])
                                  + x[..., 0] * x[..., 1] ** 2) + 0.3 * t


# catches: pure diffusion with a source: the source missing from the residual of a law without flux, or
# not weighted, not converging
@pytest.mark.parametrize("p, measured", [(1, 1.884), (2, 2.728)])
def test_pure_diffusion_with_source_rates(p, measured):
    nu = 0.2
    source = manufactured_source(mms_solution, nu)
    t_end = 0.01 if p == 1 else 0.004
    errors = []
    for n in (4, 8):
        W = V.space(box(2, n, seed=n + 3), p)
        law = pure_diffusion_class().from_space(W, nu, mms_solution, source_fn=source)
        U0 = law.project(lambda x: mms_solution(x, 0.0))
        U, _ = run_to(law, U0, t_end)
        errors.append(own_error(W, U, lambda x: mms_solution(x, t_end), error_order(W)))
    check_rate(V.rate(*errors), measured, "pure diffusion with a source, p = %d, errors %s" % (p, errors))


# catches: a Neumann condition (viscous_boundary_state returning u, boundary_viscous_flux the prescribed
# flux) not converging: the jump of u against itself not zero, the overridden flux not used
@pytest.mark.parametrize("p, measured", [(1, 1.882), (2, 2.782)])
def test_neumann_rates(p, measured):
    nu = 0.1
    exact = V.heat_solution(heat_k(2), nu, offset=0.1)
    nut = 0.02 if p == 1 else 0.005
    errors = []
    for n in (4, 8):
        m = box(2, n, seed=n + 4)
        neumann = V.boundary_facets_where(m, lambda c: float(c[0]) > 0.999 or float(c[1]) > 0.999)
        dirichlet = V.boundary_facets_where(m, lambda c: not (float(c[0]) > 0.999 or float(c[1]) > 0.999))
        W = V.space(m, p)
        law = pure_diffusion_class().from_space(W, nu, exact, neumann=("neumann",),
                                                boundary={"dirichlet": dirichlet, "neumann": neumann})
        U0 = law.project(lambda x: exact(x, 0.0))
        U, _ = run_to(law, U0, nut / nu)
        errors.append(own_error(W, U, lambda x: exact(x, nut / nu), error_order(W)))
    check_rate(V.rate(*errors), measured, "Neumann, p = %d, errors %s" % (p, errors))


# catches: the Neumann data not entering (the residual with the prescribed flux equals my dense BR2 terms with
# u_b = u and that flux), on a curved mesh
def test_neumann_residual_against_dense():
    m = V.curved_box(2, 2, seed=5)
    W = V.space(m, 2)
    nu = 0.3
    exact = V.heat_solution(heat_k(2), nu, offset=0.1)
    neumann = V.boundary_facets_where(m, lambda c: float(c[0]) > 0.5)
    dirichlet = V.boundary_facets_where(m, lambda c: float(c[0]) <= 0.5)
    law = pure_diffusion_class().from_space(W, nu, exact, neumann=("neumann",),
                                            boundary={"dirichlet": dirichlet, "neumann": neumann})
    U = V.random_state(W, 1, seed=81)
    t = 0.2
    groups = [(dirichlet, lambda u, n, x, t: exact(x, t)[..., None], None),
              (neumann, lambda u, n, x, t: u,
               lambda u, ub, q, n, x, t, cells: (nu * exact_gradient(exact, x, t) * n).sum(-1)[..., None])]
    ref = V.dense_br2(W, U, t, V.scalar_diffusion(nu), groups, orders(law), law.viscous_penalty)
    close(law.residual(U, t), ref["volume"] + ref["facet"], what="Neumann residual")


# catches: an exact solution of the tests that is not one (checked by autograd)
def test_exact_solutions_are_exact():
    x = torch.rand(50, 2, generator=V.gen(91), dtype=DT)
    t = torch.rand(50, generator=V.gen(92), dtype=DT)
    for velocity in (None, [1.0, 0.5]):
        fn = V.heat_solution([1.3, 0.7], 0.2, velocity=velocity)
        res = V.heat_pde_residual(fn, 0.2, x, t, velocity)
        assert float(res.abs().max()) < 1e-12
