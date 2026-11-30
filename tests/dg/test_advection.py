"""Tests of ``LinearAdvection``: its user functions, parameters, inflow and convergence.

Specification: section 2.3 of the DG design (draft 3) with section 9, items 4 and 11, and tests 7 and 11
of section 5 and the parameter tests of section 9, item 13. ``LinearAdvection.from_space(V, velocity,
inflow=None, ...)``: ``flux = a u``, ``max_speed = |a . n|``, ``cell_speed = |a|``, the exterior state
``inflow`` on every boundary group (a number, a tensor of shape () or [1], or a callable g(x, t) -> [...]
or [..., 1]; zero by default), the default (Rusanov) numerical flux, which is the upwind flux here.

References: the formulas above, my dense residual with my own upwind flux, exact solutions (translated
and rotated profiles, checked to be solutions in test_reference_dg.py), my own L2 errors with my own
quadrature, my own SSPRK3 (Shu-Osher form) with a fixed step for the convergence studies.
"""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _laws as L
from . import _reference_dg as G
from ._reference_dg import DT, close, needs_dg

pytestmark = needs_dg


def gen(seed):
    return torch.Generator().manual_seed(seed)


def Advection():
    return G.dg("LinearAdvection")


def advection_reference(V, U, t, velocity, inflow, orders, points=None):
    """(volume, facet) of my dense residual of advection with velocity(x, t) [..., D] and inflow(x, t) [..., 1]
    on every boundary facet (the upwind flux written directly: a . n u^- where a . n > 0, else a . n u_b)."""
    def flux(u, x, t):
        return u[..., :, None] * velocity(x, t)[..., None, :]

    def upwind(um, up, n, x, t):
        an = (velocity(x, t) * n).sum(-1, keepdim=True)
        return torch.where(an > 0, an * um, an * up)

    def bflux(u, n, x, t):
        return upwind(u, G.broadcast(inflow(x, t), u.shape), n, x, t)
    return G.dense_residual(V.mesh, V.degree, V.cell_dofs, U, t, flux, upwind,
                            groups=[(V.mesh.entities.boundary_facets.cpu(), bflux)], orders=orders, points=points)


# ======================================================================================
# user functions and forms of the parameters
# ======================================================================================
# catches (2.3): a flux other than a u (or of the wrong shape), max_speed without the absolute value or
# with |a| instead of |a . n|, cell_speed not |a|, an exterior state other than the inflow, a default inflow
# other than zero, a numerical flux that is not the upwind flux
@pytest.mark.parametrize("D", [2, 3])
def test_user_functions(D):
    V = L.space("hand2" if D == 2 else "hand3", 1)
    a = torch.tensor([0.8, -0.5, 0.3][:D], dtype=DT)
    law = Advection().from_space(V, a)
    assert law.inflow is None, "section 10, item 6: law.inflow is None when no inflow was given"
    g = gen(1)
    u = torch.randn(2, 5, 3, 1, generator=g, dtype=DT)
    x = torch.randn(5, 3, D, generator=g, dtype=DT)
    n = G.random_unit_vectors((5, 3), D, g)
    t = torch.tensor(0.3, dtype=DT)
    F = law.flux(u, x, t)
    close(F, u[..., None] * a, what="flux = a u")
    close(G.broadcast(law.max_speed(u, n, x, t), (2, 5, 3)), (n @ a).abs().expand(2, 5, 3), what="max_speed = |a . n|")
    close(G.broadcast(law.cell_speed(u, x, t), (2, 5, 3)), torch.linalg.vector_norm(a).expand(2, 5, 3),
          what="cell_speed = |a|")
    close(G.broadcast(law.boundary_state("boundary", u, n, x, t), u.shape), torch.zeros_like(u),
          what="the default inflow is zero")
    up = torch.randn(2, 5, 3, 1, generator=g, dtype=DT)
    an = (n @ a)[..., None]
    close(law.numerical_flux(u, up, n, x, t), torch.where(an > 0, an * u, an * up), what="upwind flux")


# catches (2.3, 9 items 4 and 11): inflow forms not accepted or not broadcast (a number, a 0-d tensor, a
# tensor [1], a callable returning [...] or [..., 1] or a 0-d value of t only), a constant inflow of another
# shape or a constant velocity of a shape other than [D] accepted; a callable velocity not called with the
# quadrature points and t: the residuals equal my dense computation
def test_velocity_and_inflow_forms():
    V = L.space("hand2c", 2)
    U = L.random_state(V, 1, seed=2)
    a = torch.tensor([0.8, -0.5], dtype=DT)
    orders = None
    forms = {"number": (0.7, lambda x, t: torch.full(tuple(x.shape[:-1]) + (1,), 0.7, dtype=DT)),
             "0-d tensor": (torch.tensor(0.7, dtype=DT), lambda x, t: torch.full(tuple(x.shape[:-1]) + (1,), 0.7, dtype=DT)),
             "[1] tensor": (torch.tensor([0.7], dtype=DT), lambda x, t: torch.full(tuple(x.shape[:-1]) + (1,), 0.7, dtype=DT)),
             "callable [...]": (lambda x, t: torch.sin(x[..., 0] + t), lambda x, t: torch.sin(x[..., :1] + t)),
             "callable [..., 1]": (lambda x, t: torch.sin(x[..., :1] + t), lambda x, t: torch.sin(x[..., :1] + t)),
             "callable of t only": (lambda x, t: torch.sin(3 * t), lambda x, t: torch.sin(3 * t) + 0 * x[..., :1])}
    for name, (inflow, mine) in forms.items():
        law = Advection().from_space(V, a, inflow=inflow)
        orders = L.orders_of(law)
        vol, fac = advection_reference(V, U, 0.4, lambda x, t: a.expand(x.shape), mine, orders)
        close(law.residual(U, 0.4), vol + fac, what="inflow " + name)

    def rotating(x, t):
        return torch.stack([-(x[..., 1] - 1.0), x[..., 0] - 0.8], -1) * (1 + 0.2 * t)
    law = Advection().from_space(V, rotating, inflow=lambda x, t: torch.cos(x[..., :1]))
    vol, fac = advection_reference(V, U, 0.4, rotating, lambda x, t: torch.cos(x[..., :1]), L.orders_of(law))
    close(law.residual(U, 0.4), vol + fac, what="callable velocity")
    for bad in ([0.8, -0.5, 0.1], [[0.8, -0.5]], torch.zeros(3, dtype=DT), 0.5):
        with pytest.raises(ValueError):
            Advection().from_space(V, bad)
    for bad in ([0.1, 0.2], torch.zeros(2, dtype=DT), torch.zeros(1, 1, dtype=DT)):
        with pytest.raises(ValueError):
            Advection().from_space(V, a, inflow=bad)


# catches (2.3, 9 item 13): the parameter rule -- a velocity given as numbers not a buffer in the law's
# precision (not moved by casts, missing from the state_dict), an nn.Parameter not registered, a plain tensor
# copied into a buffer (then it does not receive gradients and casts touch it) or accepted in another
# precision, assignment through law.velocity / law.inflow not using the rule; gradients with respect to a
# constant inflow that requires grad
def test_parameter_rule():
    V = L.space("hand2", 1)
    U = L.random_state(V, 1, seed=3)
    buf = Advection().from_space(V, [0.8, -0.5])
    plain_a = torch.tensor([0.8, -0.5], dtype=DT)
    plain = Advection().from_space(V, plain_a)
    assert len(buf.state_dict()) == len(plain.state_dict()) + 1
    extra = set(buf.state_dict()) - set(plain.state_dict())
    (key,) = extra
    close(buf.state_dict()[key], plain_a, rtol=0, atol=0, what="the velocity buffer")
    assert plain.velocity is plain_a
    close(buf.residual(U), plain.residual(U), what="buffer and plain tensor")
    buf.float()
    assert buf.velocity.dtype == torch.float32 and buf.state_dict()[key].dtype == torch.float32
    plain.float()
    assert plain.velocity is plain_a and plain_a.dtype == DT, "a plain tensor is not touched by casts"
    param = nn.Parameter(torch.tensor([0.8, -0.5], dtype=DT))
    law = Advection().from_space(V, param)
    assert any(p is param for p in law.parameters()) and law.velocity is param
    with pytest.raises(ValueError):
        Advection().from_space(V, torch.tensor([0.8, -0.5], dtype=torch.float32))
    law = Advection().from_space(V, [0.8, -0.5])
    law.velocity = [0.1, 0.9]
    close(law.residual(U), Advection().from_space(V, [0.1, 0.9]).residual(U), what="assigned velocity")
    q = nn.Parameter(torch.tensor([0.3, 0.3], dtype=DT))
    law.velocity = q
    assert law.velocity is q and any(p is q for p in law.parameters())
    law.inflow = 0.25
    close(law.residual(U), Advection().from_space(V, [0.3, 0.3], inflow=0.25).residual(U), what="assigned inflow")
    g = torch.tensor(0.4, dtype=DT, requires_grad=True)
    law = Advection().from_space(V, [0.8, -0.5], inflow=g * 1.0)
    w = torch.randn(U.shape, generator=gen(4), dtype=DT)
    got = torch.autograd.grad((w * law.rhs(U)).sum(), g)[0]
    eps = 1e-6
    fd = (float((w * Advection().from_space(V, [0.8, -0.5], inflow=0.4 + eps).rhs(U)).sum())
          - float((w * Advection().from_space(V, [0.8, -0.5], inflow=0.4 - eps).rhs(U)).sum())) / (2 * eps)
    assert abs(float(got) - fd) < 1e-7 * max(1.0, abs(fd)) and abs(fd) > 1e-3, (float(got), fd)


# ======================================================================================
# convergence
# ======================================================================================
def _evolve(law, U, T, cfl, speed):
    """My own SSPRK3 (Shu-Osher) with a fixed step dt <= cfl h_min / ((p + 1)(p + D) speed) ending at T."""
    V = law.space
    h = G.cell_sizes(V.mesh, law.mass_order, law.facet_quadrature_order)
    dt = cfl * float(h.min()) / ((V.degree + 1) * (V.degree + V.dim) * speed)
    n = max(1, math.ceil(T / dt))
    dt, t = T / n, 0.0
    for _ in range(n):
        U = G.ssprk3_shu_osher(lambda s, u: law.rhs(u, s), t, U, dt)
        t += dt
    return U


def profile(x):
    return torch.sin(2 * math.pi * x[..., 0] + 0.4) * torch.cos(2 * math.pi * x[..., 1] - 0.3) + 0.2 * x[..., -1]


def _translation_error(D, k, p, T):
    mesh = R.unit_grid(D, k, seed=10 + k, kind="sheared")
    from tensormesh.space import FunctionSpace
    V = FunctionSpace(mesh, "DG", p)
    a = torch.tensor([0.8, 0.45, -0.3][:D], dtype=DT)

    def exact(x, t):
        return profile(x - t * a)
    law = Advection().from_space(V, a, inflow=lambda x, t: exact(x, t))
    U = law.project(lambda x: exact(x, 0.0)[..., None])
    U = _evolve(law, U, T, 0.25, float(a.norm()))
    rule = R.own_rule_for(D, 2 * p + 6)
    return float(G.own_error(mesh, p, V.cell_dofs, U, lambda x: exact(x, T)[..., None], rule)[0])


#: (D, p, levels k, T, rate interval): the asymptotic order p + 1 with margins; the levels are where the
#: verifier's mock showed the asymptotic range (measured rates 0.96, 1.98, 3.04, 3.95 and 1.81 in 3-D; see
#: the report)
TRANSLATION = [(2, 0, (16, 32), 0.15, (0.75, 1.3)), (2, 1, (8, 16), 0.15, (1.7, 2.5)),
               (2, 2, (8, 16), 0.15, (2.6, 3.6)), (2, 3, (4, 8), 0.15, (3.4, 4.8)), (3, 1, (4, 8), 0.1, (1.5, 2.5))]


# catches (test 7): a scheme of lower order -- a wrong facet term, an inexact mass or projection, the inflow
# not reaching the boundary (or frozen at t = 0) -- translation of a smooth profile with the exact solution
# as time-dependent inflow converges in L2 at the rate p + 1 (p = 0 to 3 in 2-D, p = 1 in 3-D)
@pytest.mark.parametrize("D, p, levels, T, interval", TRANSLATION)
def test_translation_convergence(D, p, levels, T, interval):
    e = [_translation_error(D, k, p, T) for k in levels]
    r = G.rate(e[0], e[1])
    print("translation D=%d p=%d: errors %s, rate %.3f" % (D, p, e, r))
    assert interval[0] < r < interval[1], (e, r)


# catches (test 7, 2.3): a callable velocity evaluated at the wrong points or without t, a rotating field
# whose inflow boundary changes along the boundary: a Gaussian bump rotated about a point of the domain, with
# the exact solution as inflow, converges at the rate p + 1
@pytest.mark.parametrize("p, interval", [(1, (1.6, 2.4)), (2, (2.5, 3.5))])
def test_rotating_velocity_convergence(p, interval):
    centre = torch.tensor([0.45, 0.5], dtype=DT)
    omega = 1.5

    def velocity(x, t):
        y = x - centre
        return omega * torch.stack([-y[..., 1], y[..., 0]], -1)

    def exact(x, t):
        y = x - centre
        t = torch.as_tensor(t, dtype=DT)
        c, s = torch.cos(omega * t), torch.sin(omega * t)
        back = torch.stack([c * y[..., 0] + s * y[..., 1], -s * y[..., 0] + c * y[..., 1]], -1) + centre
        return torch.exp(-12 * ((back - torch.tensor([0.65, 0.45], dtype=DT)) ** 2).sum(-1))
    errors = []
    for k in (8, 16):
        mesh = R.grid_mesh(2, 1, 30 + k, n=(k, k), affine=(np.eye(2) / k, np.zeros(2)))      # the unit square
        from tensormesh.space import FunctionSpace
        V = FunctionSpace(mesh, "DG", p)
        law = Advection().from_space(V, velocity, inflow=exact)
        U = law.project(lambda x: exact(x, 0.0)[..., None])
        U = _evolve(law, U, 0.3, 0.25, omega * 1.2)
        rule = R.own_rule_for(2, 2 * p + 6)
        errors.append(float(G.own_error(mesh, p, V.cell_dofs, U, lambda x: exact(x, 0.3)[..., None], rule)[0]))
    r = G.rate(*errors)
    print("rotation p=%d: errors %s, rate %.3f" % (p, errors, r))
    assert interval[0] < r < interval[1], (errors, r)


# catches (test 7, 2.4): a time-dependent inflow that does not reach the intermediate stages (the law
# evaluates it at t = 0, or SSPRK3 passes the wrong stage times): one SSPRK3 step of law.rhs equals my
# Shu-Osher step of my reference rhs (dense residual, exact mass), for an inflow of x and t and for one of
# t only (a 0-d result)
@G.needs_ssprk3
@pytest.mark.parametrize("which", ["x and t", "t only"])
def test_time_dependent_inflow_reaches_the_stages(which):
    V = L.space("hand2c", 1)
    a = torch.tensor([0.8, -0.5], dtype=DT)
    if which == "x and t":
        inflow = lambda x, t: torch.sin(x[..., 0] + 4 * t)  # noqa: E731
        mine = lambda x, t: torch.sin(x[..., :1] + 4 * t)  # noqa: E731
    else:
        inflow = lambda x, t: torch.sin(4 * t)  # noqa: E731
        mine = lambda x, t: torch.sin(4 * t) + 0 * x[..., :1]  # noqa: E731
    law = Advection().from_space(V, a, inflow=inflow)
    U = L.random_state(V, 1, seed=5)
    M = G.mass_blocks(V.mesh, 1)

    def my_rhs(t, u):
        vol, fac = advection_reference(V, u, t, lambda x, t: a.expand(x.shape), mine, L.orders_of(law))
        return G.solve_blocks(M, V.cell_dofs, vol + fac)
    out = G.ode("SSPRK3")(lambda t, u: law.rhs(u, t)).step(0.2, U, 0.1)
    close(out, G.ssprk3_shu_osher(my_rhs, 0.2, U, 0.1), rtol=1e-10, atol=1e-10, what="inflow at the stage times")
