"""Tests of the stage hooks of ``ExplicitRungeKutta`` (``stage_hook=``, ``stage``, ``Stage``).

A stage hook ``hook(t, u, stage)`` is called with every stage value before the right-hand side is evaluated at it
(index 0 is the state at the start of the step) and with the new state (index ``s``). A hook that returns ``None`` or
its argument changes nothing, bitwise and in the derivatives; a hook that replaces a stage value follows the
Shu-Osher form of the scheme (SSPRK3: ``u1 = H(u0 + dt f(u0))``, ``u2 = H(3/4 u0 + 1/4 (u1 + dt f(u1)))``, ``u_new =
H(1/3 u0 + 2/3 (u2 + dt f(u2)))``, with ``u0 = H(u_n)``) and, without a Shu-Osher form (RK4), changes only the
slope evaluated at the replaced value. The references are written here from these formulas.
"""
import math

import pytest
import torch

from tensormesh.ode import RK4, SSPRK3, ExplicitEuler, ExplicitRungeKutta, Stage

DT = torch.float64


def ode(t, u):
    t = torch.as_tensor(t, dtype=u.dtype, device=u.device)
    return -u * u + torch.cos(3 * t) * u + 0.3 * torch.sin(t)


def clamp_hook(t, u, stage):
    """A limiter of the simplest kind: the states of [0.1, inf) are kept, the others moved into it."""
    return u.clamp(min=0.1)


def overshooting(t0, dt):
    """A right-hand side whose forward Euler steps of size dt overshoot: a relaxation at the rate 1.5 / dt to a target
    that is low at t0 and t0 + dt and high at t0 + dt / 2 (the times of the slopes of SSPRK3), so that clamp_hook moves
    stage values 1 and 2 of states that end the step above its floor."""
    def f(t, u):
        t = torch.as_tensor(t, dtype=u.dtype, device=u.device)
        return -(1.5 / dt) * (u - 0.3) - (0.4 / dt) * torch.cos(2 * math.pi * (t - t0) / dt) + ode(t, u)
    return f


def shu_osher_limited(f, H, t, u, dt):
    u = H(t, u, None)
    u1 = H(t + dt, u + dt * f(t, u), None)
    u2 = H(t + 0.5 * dt, 0.75 * u + 0.25 * (u1 + dt * f(t + dt, u1)), None)
    return H(t + dt, u / 3 + 2.0 / 3.0 * (u2 + dt * f(t + 0.5 * dt, u2)), None)


def rk4_limited(f, H, t, u, dt):
    u = H(t, u, None)
    k1 = f(t, u)
    y = H(t + dt / 2, u + dt / 2 * k1, None)
    k2 = f(t + dt / 2, y)
    y = H(t + dt / 2, u + dt / 2 * k2, None)
    k3 = f(t + dt / 2, y)
    y = H(t + dt, u + dt * k3, None)
    k4 = f(t + dt, y)
    return H(t + dt, u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None)


def close(a, b, tol=1e-14, what=""):
    err = float((a - b).abs().max())
    assert err <= tol * max(1.0, float(b.abs().max())), f"{what}: max |diff| {err:.3e}"


# catches: a hook that is not called at every stage, called after the right-hand side, called with the wrong time or
# index, or not with the new state; a check-only hook (returning None or its argument) that changes the results
@pytest.mark.parametrize("scheme, c", [(SSPRK3, [0.0, 1.0, 0.5]), (RK4, [0.0, 0.5, 0.5, 1.0]), (ExplicitEuler, [0.0])])
@pytest.mark.parametrize("returns", ["none", "argument"])
def test_a_check_sees_every_stage_value_and_changes_nothing(scheme, c, returns):
    u0 = torch.tensor([0.9, -0.4, 1.3, 0.2], dtype=DT)
    t0, dt = 0.4, 0.3
    seen, evaluated = [], []

    def f(t, u):
        evaluated.append(u.clone())
        return ode(t, u)

    def hook(t, u, stage):
        assert isinstance(stage, Stage) and stage.count == len(c)
        assert t.dtype == DT and t.dim() == 0
        seen.append((stage.index, float(t), stage.final, u.clone(), float(stage.start), float(stage.step)))
        return None if returns == "none" else u

    plain = scheme(ode).step(t0, u0, dt)
    out = scheme(f, stage_hook=hook).step(t0, u0, dt)
    assert torch.equal(out, plain), "a hook that keeps the states must not change the step"
    assert [s[0] for s in seen] == list(range(len(c) + 1))
    for (index, t, final, u, start, step), ci in zip(seen, c + [1.0]):
        assert math.isclose(t, t0 + ci * dt, rel_tol=0, abs_tol=1e-15) and final == (index == len(c))
        assert (start, step) == (t0, dt)
    for i in range(len(c)):
        assert torch.equal(seen[i][3], evaluated[i]), "the hook sees the stage value the right-hand side gets"
    assert torch.equal(seen[-1][3], out)


# catches: replaced stage values that are ignored, used in the slope only (SSPRK3 must follow its Shu-Osher form, so
# that the convex combinations keep what the hook enforces), a replaced u0 that is not the base of every stage, or a
# final state that is not passed through the hook; RK4 (no Shu-Osher form) replaces only the evaluated values. The
# hook moves the stage values 1 and 2 of states that end the step above its floor (the control), so that a change of
# either that enters the later stages wrongly changes the result.
@pytest.mark.parametrize("dt", [0.3, 0.05])
def test_replaced_stage_values_follow_the_shu_osher_form(dt):
    u0 = torch.linspace(-0.5, 3.0, 36, dtype=DT)
    t0 = torch.tensor(0.4, dtype=DT)
    f = overshooting(t0, dt)
    moved = {}

    def hook(t, u, stage):
        moved[stage.index] = u < 0.1
        return clamp_hook(t, u, stage)
    got = SSPRK3(f, stage_hook=hook).step(t0, u0, dt)
    close(got, shu_osher_limited(f, clamp_hook, t0, u0, dt), what="SSPRK3 with a limiter")
    above = got > 0.1
    assert bool((moved[1] & above).any()) and bool((moved[2] & above).any()), \
        "control: the hook moves stage values 1 and 2 of states that end the step above the floor"
    assert float((got - SSPRK3(f).step(t0, u0, dt)).abs().max()) > 1e-3, "control: the hook acts"
    moved.clear()
    rk4 = RK4(f, stage_hook=hook).step(t0, u0, dt)
    close(rk4, rk4_limited(f, clamp_hook, t0, u0, dt), what="RK4 with a limiter")
    assert bool(moved[1].any()) and bool(moved[3].any()), "control: the hook moves inner stage values of RK4"
    euler = ExplicitEuler(f, stage_hook=clamp_hook).step(t0, u0, dt)
    v = u0.clamp(min=0.1)
    close(euler, (v + dt * f(t0, v)).clamp(min=0.1), what="explicit Euler with a limiter")


# catches: stage values evaluated in the Butcher form plus the changes of the hook (u^(2) = u0 + dt/4 (k0 + k1) + (ũ1 -
# u1)/4, which adds and subtracts dt k0 / 4) instead of the Shu-Osher form u^(2) = 3/4 u0 + 1/4 (ũ1 + dt k1), in which
# k0 does not appear: a slope much larger than a state near zero (a vacuum) wipes out its digits (2 % at |dt k0| =
# 10, all of them at 1e3)
@pytest.mark.parametrize("slope", [1e2, 1e4])
def test_a_replaced_stage_keeps_the_digits_of_a_state_near_zero(slope):
    def f(t, u):                                                     # a large slope at the start of the step only
        return torch.full_like(u, -slope) if float(t) == 0.0 else torch.zeros_like(u)
    seen = []

    def floor(t, u, stage):
        seen.append(float(u))
        return u.clamp(min=1e-14)
    out = SSPRK3(f, stage_hook=floor).step(0.0, torch.tensor([1e-14], dtype=DT), 0.1)
    assert seen[1] < -1.0, "control: the first forward Euler step leaves the set by far"
    for index, value in ((2, seen[2]), (3, seen[3]), ("the new state", float(out))):
        assert abs(value - 1e-14) <= 1e-29, f"stage {index}: {value!r}, the Shu-Osher form gives 1e-14"


# catches: the Shu-Osher form summed term by term, whose weights 1/3 and 2/3 sum to 1 - 5.6e-17 in float64: every step
# with a replaced stage value then takes that much of the state away, and a conservative scheme drifts (1.6e-13 here
# after 3000 steps; 2.3e-14 with the weights made to sum to one but the state rounded in every term)
def test_a_replaced_stage_keeps_a_conservative_scheme_conservative():
    def upwind(t, u):                                                # periodic differences: the sum of u is conserved
        return 50.0 * (torch.roll(u, 1, -1) - u)
    u0 = 1.0 + 0.5 * torch.rand(400, generator=torch.Generator().manual_seed(0), dtype=DT)

    def run(hook):
        stepper, u = SSPRK3(upwind, stage_hook=hook), u0
        for i in range(3000):
            u = stepper.step(0.01 * i, u, 0.01)
        return u, abs(float(u.sum() - u0.sum())) / float(u0.sum())
    (plain, drift_plain), (copied, drift) = run(None), run(lambda t, u, stage: u.clone())
    assert not torch.equal(copied, plain), "control: a copy counts as replaced, the steps take the Shu-Osher form"
    assert drift_plain < 2e-15, f"control: the Butcher form keeps the sum ({drift_plain:.1e})"
    assert drift < 2e-15, f"the Shu-Osher form changed the sum by {drift:.1e} of it in 3000 steps"


# catches: the Shu-Osher form (beta from the tableau) computed wrongly for a scheme given by its own alpha (a two-stage
# SSP scheme, Heun's method in its convex form u1 = u0 + dt f(u0), u_new = 1/2 u0 + 1/2 (u1 + dt f(u1)))
def test_a_custom_shu_osher_form():
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DT)
    b = torch.tensor([0.5, 0.5], dtype=DT)
    alpha = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=DT)

    def decay(t, u):
        return -5.0 * u + 0.1 * torch.sin(t)

    class Heun(ExplicitRungeKutta):
        def forward(self, t, u):
            return decay(t, u)

    u0 = torch.tensor([0.9, 0.15, 0.12, -0.3], dtype=DT)              # the first stage leaves [0.1, inf) where u0 < 0.2
    t0, dt = torch.tensor(0.1, dtype=DT), 0.2
    H = clamp_hook
    v = H(t0, u0, None)
    u1 = H(t0 + dt, v + dt * decay(t0, v), None)
    want = H(t0 + dt, 0.5 * v + 0.5 * (u1 + dt * decay(t0 + dt, u1)), None)
    close(Heun(a, b, alpha=alpha, stage_hook=H).step(t0, u0, dt), want, what="Heun with alpha")
    trivial = H(t0 + dt, v + dt * 0.5 * (decay(t0, v) + decay(t0 + dt, u1)), None)
    close(Heun(a, b, stage_hook=H).step(t0, u0, dt), trivial, what="Heun without alpha: the Butcher form")
    assert float((want - trivial).abs().max()) > 1e-6, "control: the two forms differ with a limiter"


# catches: a hook path that flattens states or loses their shape, or that is not differentiable (twice) through a
# replacing hook: gradients and a Hessian-vector product of a scalar of the step equal those of the reference form
def test_shapes_and_derivatives_through_a_hook():
    g = torch.Generator().manual_seed(3)
    u00 = torch.rand(2, 3, 4, generator=g, dtype=DT) - 0.2

    def soft(t, u, stage):                                           # a smooth replacement, differentiable twice
        return u + 0.1 * torch.nn.functional.softplus(-10 * u)

    w = torch.randn(2, 3, 4, generator=g, dtype=DT)
    results = []
    for which in ("library", "reference"):
        u0 = u00.clone().requires_grad_(True)
        dt = torch.tensor(0.15, dtype=DT, requires_grad=True)
        t0 = torch.tensor(0.2, dtype=DT)
        if which == "library":
            out = SSPRK3(ode, stage_hook=soft).step(t0, u0, dt)
        else:
            out = shu_osher_limited(ode, soft, t0, u0, dt)
        assert out.shape == u00.shape
        J = (w * out).sum() + (out ** 3).sum()
        gu, gdt = torch.autograd.grad(J, (u0, dt), create_graph=True)
        hu, = torch.autograd.grad((gu * 0.3).sum() + gdt, (u0,))
        results.append((out.detach(), gu.detach(), gdt.detach(), hu.detach()))
    for got, want, what in zip(results[0], results[1], ("step", "du0", "ddt", "Hu0")):
        close(got, want, tol=1e-12, what=what)


# catches: several hooks not applied in order, a hook result of another shape / dtype / device or type accepted,
# a non-callable hook accepted, an assignment of stage_hook that is not validated
def test_hook_validation_and_sequences():
    u0 = torch.tensor([0.9, -0.4], dtype=DT)
    order = []

    def first(t, u, stage):
        order.append("first")
        return u + 1.0

    def second(t, u, stage):
        order.append("second")
        return u * 2.0
    out = ExplicitEuler(lambda t, u: 0 * u, stage_hook=[first, second]).step(0.0, u0, 0.1)
    close(out, ((u0 + 1) * 2 + 1) * 2, what="two hooks in order, at the start and at the end")
    assert order == ["first", "second"] * 2
    for bad in (1.0, "hook", torch.ones(2), [clamp_hook, 3]):
        with pytest.raises(TypeError):
            SSPRK3(ode, stage_hook=bad)
    stepper = SSPRK3(ode)
    with pytest.raises(TypeError):
        stepper.stage_hook = "hook"
    for bad_result in (lambda t, u, s: u[:-1], lambda t, u, s: u.float(), lambda t, u, s: u.tolist()):
        with pytest.raises((ValueError, TypeError)):
            SSPRK3(ode, stage_hook=bad_result).step(0.0, u0, 0.1)
    stepper.stage_hook = clamp_hook
    close(stepper.step(0.0, u0, 0.1), shu_osher_limited(ode, clamp_hook, torch.tensor(0.0, dtype=DT), u0, 0.1),
          what="assigned hook")
    stepper.stage_hook = None
    assert torch.equal(stepper.step(0.0, u0, 0.1), SSPRK3(ode).step(0.0, u0, 0.1))


# catches: an override of stage in a subclass that is ignored; an exception of a hook swallowed (a check stops the
# step before the right-hand side is evaluated at the stage it rejects)
def test_stage_override_and_exceptions():
    class Limited(SSPRK3):
        def stage(self, t, u, stage):
            return u.clamp(min=0.1)
    u0 = torch.tensor([0.9, -0.4, 0.05], dtype=DT)
    t0 = torch.tensor(0.0, dtype=DT)
    close(Limited(ode).step(t0, u0, 0.2), shu_osher_limited(ode, clamp_hook, t0, u0, 0.2), what="override")
    evaluated = []

    def f(t, u):
        evaluated.append(float(t))
        return -10.0 * torch.ones_like(u)

    def check(t, u, stage):
        if bool((u < 0).any()):
            raise ArithmeticError(f"negative at {stage.describe()}")
    with pytest.raises(ArithmeticError, match="stage 2 of 3"):
        SSPRK3(f, stage_hook=check).step(0.0, torch.tensor([0.5], dtype=DT), 0.1)
    assert evaluated == [0.0], "the right-hand side must not be evaluated at the rejected stage"


# catches: invalid Shu-Osher coefficients accepted (another shape, upper entries, rows that do not sum to one)
def test_alpha_validation():
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=DT)
    b = torch.tensor([0.5, 0.5], dtype=DT)
    for bad in ([[1.0, 0.0]], [[1.0, 0.5], [0.5, 0.5]], [[1.0, 0.0], [0.6, 0.5]], [[math.nan, 0.0], [0.5, 0.5]]):
        with pytest.raises(ValueError):
            ExplicitRungeKutta(a, b, alpha=bad)
    with pytest.raises(TypeError):
        ExplicitRungeKutta(a, b, alpha=torch.ones(2, 2, dtype=torch.complex128))
    assert SSPRK3().alpha.dtype == DT and RK4().alpha is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_hooks_on_cuda():
    u0 = torch.tensor([0.9, -0.4, 1.3, 0.05], dtype=DT, device="cuda")
    t0 = torch.tensor(0.4, dtype=DT, device="cuda")
    seen = []

    def check(t, u, stage):
        seen.append(t.device)
    plain = SSPRK3(ode).step(t0, u0, 0.3)
    assert torch.equal(SSPRK3(ode, stage_hook=check).step(t0, u0, 0.3), plain)
    assert all(d.type == "cuda" for d in seen) and len(seen) == 4
    got = SSPRK3(ode, stage_hook=clamp_hook).step(t0, u0, 0.3)
    close(got.cpu(), shu_osher_limited(ode, clamp_hook, t0.cpu(), u0.cpu(), 0.3), what="CUDA limited step")
