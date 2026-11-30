"""Tests of ``SSPRK3``, ``RK4`` and of ``ExplicitRungeKutta.step`` on states of any shape.

Specification: section 2.4 of the DG design (draft 3), item 10 of section 9, and test 10 of section 5
(the time-stepping half; the ``time_step`` half is in tests/dg). ``SSPRK3(f=None)`` is the Shu-Osher
scheme with the Butcher tableau ``a = [[0, 0, 0], [1, 0, 0], [1/4, 1/4, 0]]``, ``b = [1/6, 1/6, 2/3]``,
``c = [0, 1, 1/2]``; ``RK4(f=None)`` the classical one; both store their tableaux in float64 and call
``f(t, u)`` when it is given. ``step(t0, u0, dt)`` accepts ``u0`` of any shape (0-d included), passes
that shape to ``forward``, combines the stages out of place and is differentiable, also twice.

The references are written here from the mathematics: the Shu-Osher form of SSPRK(3,3), the classical
RK4, a generic out-of-place Butcher step with Python-float coefficients, exact solutions of scalar ODEs.
Self-contained (tests/ode is not a package). Skipped with "feature not implemented yet" while
``tensormesh.ode`` has no ``SSPRK3``, except the tests of the existing behaviour for 1-D states.
"""
import math

import pytest
import torch
import torch.nn as nn

import tensormesh.ode as tm_ode
from tensormesh.ode import ExplicitEuler, ExplicitRungeKutta

DT = torch.float64
HAVE_TABLEAUX = hasattr(tm_ode, "SSPRK3")
needs_tableaux = pytest.mark.skipif(not HAVE_TABLEAUX,
                                    reason="feature not implemented yet: tensormesh.ode has no SSPRK3")

SSPRK3_A = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 0.0]]
SSPRK3_B = [1 / 6, 1 / 6, 2 / 3]
SSPRK3_C = [0.0, 1.0, 0.5]
RK4_A = [[0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
RK4_B = [1 / 6, 1 / 3, 1 / 3, 1 / 6]
RK4_C = [0.0, 0.5, 0.5, 1.0]


def api(name):
    if not hasattr(tm_ode, name):
        pytest.fail("tensormesh.ode does not export %r (section 2.4)" % name)
    return getattr(tm_ode, name)


def close(a, b, rtol=1e-13, atol=1e-13, what=""):
    a, b = torch.as_tensor(a).detach().to(DT), torch.as_tensor(b).detach().to(DT)
    assert tuple(a.shape) == tuple(b.shape), "%s: shape %s, expected %s" % (what, tuple(a.shape), tuple(b.shape))
    assert bool(torch.isfinite(a).all()), "%s: non-finite result" % what
    err = float((a - b).abs().max()) if a.numel() else 0.0
    tol = atol * max(1.0, float(b.abs().max()) if b.numel() else 0.0) + rtol * (float(b.abs().max()) if b.numel() else 0.0)
    assert err <= tol, "%s: max |diff| %.3e > %.3e" % (what, err, tol)


# --------------------------------------------------------------------------------------
# references of my own
# --------------------------------------------------------------------------------------
def shu_osher(f, t, u, dt):
    """SSPRK(3,3) of Shu and Osher (1988) in its convex form."""
    u1 = u + dt * f(t, u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * f(t + dt, u1))
    return u / 3 + 2.0 / 3.0 * (u2 + dt * f(t + 0.5 * dt, u2))


def classic_rk4(f, t, u, dt):
    k1 = f(t, u)
    k2 = f(t + dt / 2, u + dt / 2 * k1)
    k3 = f(t + dt / 2, u + dt / 2 * k2)
    k4 = f(t + dt, u + dt * k3)
    return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def butcher(a, b, c, f, t, u, dt):
    """One explicit Runge-Kutta step, out of place, Python-float or tensor coefficients."""
    k = []
    for i in range(len(b)):
        ui = u
        for j in range(i):
            ui = ui + dt * a[i][j] * k[j]
        k.append(f(t + c[i] * dt, ui))
    out = u
    for i in range(len(b)):
        out = out + dt * b[i] * k[i]
    return out


def ode(t, u):
    """A nonlinear, non-autonomous right-hand side (wrong stage times and wrong stage weights both show)."""
    return -u * u + torch.cos(3 * torch.as_tensor(t, dtype=DT)) * u + 0.3 * torch.sin(torch.as_tensor(t, dtype=DT))


# ======================================================================================
# the tableaux
# ======================================================================================
# catches (section 2.4): tableaux built in float32 (1/6 and 2/3 rounded, ~3e-8 per step), entries of
# another scheme (Heun's or Kutta's third-order method, the 3/8 rule), c not [0, 1, 1/2] / [0, 1/2, 1/2,
# 1]: a, b and c are float64 tensors equal entry by entry to the fractions of the design (to 2 ulp)
@needs_tableaux
@pytest.mark.parametrize("name, a, b, c", [("SSPRK3", SSPRK3_A, SSPRK3_B, SSPRK3_C), ("RK4", RK4_A, RK4_B, RK4_C)])
def test_tableau_entries_in_float64(name, a, b, c):
    stepper = api(name)()
    assert isinstance(stepper, ExplicitRungeKutta)
    for attr, want in (("a", a), ("b", b), ("c", c)):
        got = getattr(stepper, attr)
        assert isinstance(got, torch.Tensor) and got.dtype == DT, "%s.%s must be a float64 tensor, got %s" % (
            name, attr, getattr(got, "dtype", type(got)))
        close(got, torch.tensor(want, dtype=DT), rtol=5e-16, atol=5e-17, what="%s.%s" % (name, attr))
    assert stepper.s == len(b)


# catches (section 2.4): a tableau that is not of order 3 (SSPRK3) / 4 (RK4), or whose c is not the row
# sums of a: the order conditions hold exactly in float64 for the stored tableau
@needs_tableaux
@pytest.mark.parametrize("name, order", [("SSPRK3", 3), ("RK4", 4)])
def test_order_conditions(name, order):
    s = api(name)()
    a, b, c = s.a.to(DT), s.b.to(DT), s.c.to(DT)
    close(c, a.sum(1), rtol=1e-15, atol=1e-15, what="c = row sums of a")
    conds = [(b.sum(), 1.0), (b @ c, 0.5), (b @ c ** 2, 1 / 3), (b @ (a @ c), 1 / 6)]
    if order == 4:
        conds += [(b @ c ** 3, 0.25), (b @ (c * (a @ c)), 1 / 8), (b @ (a @ c ** 2), 1 / 12), (b @ (a @ (a @ c)), 1 / 24)]
    for got, want in conds:
        assert abs(float(got) - want) < 1e-15, (name, float(got), want)
    assert float(torch.triu(a).abs().max()) == 0.0, "explicit: a strictly lower triangular"


# catches (section 2.4): SSPRK3 replaced by another three-stage third-order scheme (all of which pass
# the order conditions and the observed order), a wrong c, float32 tableaux: one step on a nonlinear,
# non-autonomous ODE equals the Shu-Osher form to round-off (and RK4 the classical scheme), for vector
# states and several step sizes
@needs_tableaux
@pytest.mark.parametrize("dt", [0.3, 0.05])
def test_one_step_equals_the_schemes(dt):
    u0 = torch.tensor([0.9, -0.4, 1.3, 0.2], dtype=DT)
    t0 = 0.4
    close(api("SSPRK3")(ode).step(t0, u0, dt), shu_osher(ode, t0, u0, dt), what="SSPRK3 = Shu-Osher")
    close(api("RK4")(ode).step(t0, u0, dt), classic_rk4(ode, t0, u0, dt), what="RK4 = classical")
    heun = butcher([[0, 0, 0], [1 / 3, 0, 0], [0, 2 / 3, 0]], [0.25, 0, 0.75], [0, 1 / 3, 2 / 3], ode, t0, u0, dt)
    assert float((heun - shu_osher(ode, t0, u0, dt)).abs().max()) > 1e-8, "control: Heun's RK3 differs"


# catches (section 2.4): a scheme of lower order (a wrong weight, a wrong stage time): the observed
# orders on an autonomous ODE (u' = -u^2, u = 1 / (1 + t)) and a non-autonomous one (u' = -2 t u + cos t,
# solved by my RK4 with a tiny step) are 3 and 4
@needs_tableaux
@pytest.mark.parametrize("name, order", [("SSPRK3", 3), ("RK4", 4)])
def test_observed_orders(name, order):
    stepper = api(name)

    def solve(f, u0, T, n):
        s, u, t = stepper(f), u0.clone(), 0.0
        dt = T / n
        for _ in range(n):
            u = s.step(t, u, dt)
            t += dt
        return u

    u0 = torch.tensor([1.0, 0.5], dtype=DT)
    T = 2.0
    exact = u0 / (1 + u0 * T)

    def auto(t, u):
        return -u * u
    e = [float((solve(auto, u0, T, n) - exact).abs().max()) for n in (40, 80)]
    assert order - 0.3 < math.log2(e[0] / e[1]) < order + 0.6, (name, e)

    def nonauto(t, u):
        t = torch.as_tensor(t, dtype=DT)
        return -2 * t * u + torch.cos(t)
    ref, t = u0.clone(), 0.0
    for _ in range(4000):
        ref = classic_rk4(nonauto, t, ref, T / 4000)
        t += T / 4000
    e = [float((solve(nonauto, u0, T, n) - ref).abs().max()) for n in (40, 80)]
    assert order - 0.3 < math.log2(e[0] / e[1]) < order + 0.6, (name, e)


# ======================================================================================
# step on states of any shape
# ======================================================================================
# catches (section 2.4): a step that flattens the state before calling forward (forward must receive
# the shape of u0), flattens and reassembles in the wrong order, rejects 0-d or multi-dimensional
# states, modifies u0 in place or returns u0 itself: on a [2, 3, 4] state with a right-hand side that
# acts along the last axis (a matrix product) the step equals my Butcher step on the same state and
# the step of the flattened system; a 0-d state works; u0 is unchanged
@needs_tableaux
@pytest.mark.parametrize("name, tableau", [("SSPRK3", (SSPRK3_A, SSPRK3_B, SSPRK3_C)),
                                           ("RK4", (RK4_A, RK4_B, RK4_C))])
def test_step_on_states_of_any_shape(name, tableau):
    g = torch.Generator().manual_seed(1)
    M = torch.randn(4, 4, generator=g, dtype=DT) * 0.5
    shape = (2, 3, 4)
    seen = []

    def f(t, u):
        seen.append(tuple(u.shape))
        return u @ M + torch.sin(torch.as_tensor(t, dtype=DT)) * u * u

    u0 = torch.randn(shape, generator=g, dtype=DT)
    keep = u0.clone()
    out = api(name)(f).step(0.3, u0, 0.07)
    assert tuple(out.shape) == shape and out.dtype == DT
    assert set(seen) == {shape}, "forward must receive the shape of u0, got %s" % sorted(set(seen))
    assert torch.equal(u0, keep) and out.data_ptr() != u0.data_ptr()
    close(out, butcher(*tableau, f, 0.3, u0, 0.07), what="step on [2, 3, 4]")

    def f_flat(t, v):
        return f(t, v.reshape(shape)).reshape(-1)
    close(out.reshape(-1), butcher(*tableau, f_flat, 0.3, u0.reshape(-1), 0.07), what="flattened system")
    flat = api(name)(f_flat).step(0.3, u0.reshape(-1), 0.07)
    close(flat, out.reshape(-1), what="the 1-D step of the flattened system")
    s0 = torch.tensor(0.7, dtype=DT)
    out0 = api(name)(lambda t, u: -u * u).step(0.0, s0, 0.1)
    assert out0.dim() == 0
    close(out0, butcher(*tableau, lambda t, u: -u * u, 0.0, s0, 0.1), what="0-d state")


# catches (section 2.4, "for 1-D states the results are unchanged"): the existing behaviour of
# ExplicitRungeKutta.step for 1-D states: ExplicitEuler subclasses, a custom tableau given as float32
# tensors (converted to the state's dtype), an integer t0, a float32 state giving a float32 result
def test_existing_behaviour_for_1d_states():
    class Growth(ExplicitEuler):
        def forward(self, t, u):
            return u
    u0 = torch.tensor([0.3, 0.8, -0.1, 0.4], dtype=DT)
    close(Growth().step(0, u0, 0.1), u0 + 0.1 * u0, what="ExplicitEuler")

    class Heun(ExplicitRungeKutta):
        def forward(self, t, u):
            return ode(t, u)
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([0.5, 0.5])
    out = Heun(a, b).step(0, u0, 0.2)
    assert out.dtype == DT and tuple(out.shape) == (4,)
    close(out, butcher(a.to(DT).tolist(), b.to(DT).tolist(), [0.0, 1.0], ode, 0.0, u0, 0.2), what="custom tableau")
    out32 = Heun(a, b).step(0, u0.float(), 0.2)
    assert out32.dtype == torch.float32
    close(out32, out, rtol=1e-6, atol=1e-6, what="float32 state")


# ======================================================================================
# derivatives
# ======================================================================================
class _Param(nn.Module):
    def __init__(self, theta):
        super().__init__()
        self.theta = theta


# catches (section 2.4): stages combined in place (k[i] += f breaks the backward of any scheme with two
# or more stages), dt or t detached, a step that is not twice differentiable: the gradients of a
# scalar of the step with respect to u0, dt (a 0-d tensor) and a parameter of forward (a tensor that
# requires grad and an nn.Parameter) equal those of my out-of-place Butcher step, and so do the
# Hessian-vector products with respect to u0 and dt (double backward), checked also by finite differences
@needs_tableaux
@pytest.mark.parametrize("name, tableau", [("SSPRK3", (SSPRK3_A, SSPRK3_B, SSPRK3_C)),
                                           ("RK4", (RK4_A, RK4_B, RK4_C))])
@pytest.mark.parametrize("param", ["tensor", "parameter"])
def test_first_and_second_derivatives_through_a_step(name, tableau, param):
    g = torch.Generator().manual_seed(2)
    theta0 = torch.tensor(0.6, dtype=DT)
    w = torch.randn(3, 2, generator=g, dtype=DT)
    u00 = torch.randn(3, 2, generator=g, dtype=DT) * 0.5

    def make(theta):
        def f(t, u):
            return -theta * u * u + torch.sin(t) * u
        return f

    def run(step, u0, dt, theta):
        out = step(make(theta), torch.tensor(0.25, dtype=DT), u0, dt)
        return (w * out).sum() + 0.3 * (out ** 3).sum()

    def library(f, t, u, dt):
        return api(name)(f).step(t, u, dt)

    def mine(f, t, u, dt):
        return butcher(*tableau, f, t, u, dt)

    results = {}
    for which, step in (("library", library), ("mine", mine)):
        u0 = u00.clone().requires_grad_(True)
        dt = torch.tensor(0.15, dtype=DT, requires_grad=True)
        theta = nn.Parameter(theta0.clone()) if param == "parameter" else (theta0.clone().requires_grad_(True) * 1.0)
        holder = _Param(theta) if param == "parameter" else None
        th = holder.theta if holder is not None else theta
        J = run(step, u0, dt, th)
        gu, gdt, gth = torch.autograd.grad(J, (u0, dt, th), create_graph=True)
        v = torch.ones_like(u0) * 0.3
        hu = torch.autograd.grad((gu * v).sum() + gdt, (u0, dt), retain_graph=True)
        results[which] = [gu.detach(), gdt.detach(), gth.detach(), hu[0].detach(), hu[1].detach()]
    for got, want, what in zip(results["library"], results["mine"], ("du0", "ddt", "dtheta", "Hu0", "Hdt")):
        close(got, want, rtol=1e-12, atol=1e-12, what=what)
    eps = 1e-6
    d = torch.randn(3, 2, generator=g, dtype=DT)

    def J_of(u0):
        return run(library, u0, torch.tensor(0.15, dtype=DT), theta0)
    fd = (float(J_of(u00 + eps * d)) - float(J_of(u00 - eps * d))) / (2 * eps)
    assert abs(float((results["library"][0] * d).sum()) - fd) < 1e-7 * max(1.0, abs(fd))


# ======================================================================================
# f= and the subclass form
# ======================================================================================
# catches (section 9, item 10): f ignored, f stored after the base constructor (a __post_init__ that
# calls forward then fails), a non-callable f accepted, no fallback to the base forward without f
# (u' = u), a subclass whose forward is ignored in favour of f
@needs_tableaux
@pytest.mark.parametrize("name", ["SSPRK3", "RK4"])
def test_f_and_the_subclass_form(name):
    Cls = api(name)
    u0 = torch.tensor([0.5, -0.2], dtype=DT)
    tableau = (SSPRK3_A, SSPRK3_B, SSPRK3_C) if name == "SSPRK3" else (RK4_A, RK4_B, RK4_C)
    close(Cls(ode).step(0.1, u0, 0.2), butcher(*tableau, ode, 0.1, u0, 0.2), what="f=")
    close(Cls(f=ode).step(0.1, u0, 0.2), butcher(*tableau, ode, 0.1, u0, 0.2), what="f= by keyword")
    close(Cls().step(0.1, u0, 0.2), butcher(*tableau, lambda t, u: u, 0.1, u0, 0.2), what="no f: forward returns u")

    class Sub(Cls):
        def forward(self, t, u):
            return -3.0 * u
    close(Sub(ode).step(0.0, u0, 0.1), butcher(*tableau, lambda t, u: -3.0 * u, 0.0, u0, 0.1),
          what="a subclass that overrides forward ignores f")
    close(Sub().step(0.0, u0, 0.1), butcher(*tableau, lambda t, u: -3.0 * u, 0.0, u0, 0.1), what="subclass form")

    class Probe(Cls):
        def __post_init__(self):
            self.seen = self.forward(0.0, torch.ones(1, dtype=DT))
    assert float(Probe(lambda t, u: 2.0 * u).seen) == 2.0, "f must be stored before the base constructor runs"
    for bad in (1.0, "f", torch.ones(2)):
        with pytest.raises(TypeError):
            Cls(bad)
