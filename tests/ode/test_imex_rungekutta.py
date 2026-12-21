"""Tests of the implicit-explicit Runge-Kutta schemes (``ImplicitExplicitRungeKutta``, ``ARS222``, ``ARS232``,
``ARK324L2SA``).

The tableaus are checked against their order conditions (the classical ones of each tableau and, for ARK324L2SA, the
coupling conditions of order 3), the L-stability of the implicit parts and the stability polynomials of the explicit
parts; the step against a reference written here from the Butcher form ``U_i = u0 + τ Σ_j<i a^E_ij f_E(U_j) + τ Σ_j<=i
a^I_ij f_I(U_j)``, ``u1 = u0 + τ Σ_i (b^E_i f_E(U_i) + b^I_i f_I(U_i))`` with the stage equations solved exactly; the
orders on a non-stiff linear system; the stage hooks (indices, times, replaced values); derivatives through the
solves against finite differences.
"""
import math

import numpy as np
import pytest
import torch

from tensormesh.ode import ARK324L2SA, ARS222, ARS232, ExplicitRungeKutta, ImplicitExplicitRungeKutta, Stage

DT = torch.float64
SCHEMES = [ARS222, ARS232, ARK324L2SA]
ORDER = {ARS222: 2, ARS232: 2, ARK324L2SA: 3}

#: a linear test system u' = E(t) u + I u + g(t): E a rotation with a time-dependent rate (explicit), I a symmetric
#: negative definite matrix (implicit), g a forcing split between the two parts
I_MATRIX = torch.tensor([[-2.0, 0.5, 0.0], [0.5, -1.5, 0.3], [0.0, 0.3, -1.0]], dtype=DT)


def f_explicit(t, u):
    w = 1.0 + 0.5 * torch.sin(t)
    out = torch.stack([-w * u[..., 1], w * u[..., 0], 0.3 * u[..., 0] * 0 + 0.2 * torch.cos(2 * t) * u[..., 2]], -1)
    return out + 0.1 * torch.cos(t)


def f_implicit(t, u, scale=1.0):
    return scale * (u @ I_MATRIX.T.to(u.dtype)) + 0.2 * torch.sin(3 * t)


def solver(scale=1.0):
    def solve(t, h, r):
        n = I_MATRIX.shape[0]
        lhs = torch.eye(n, dtype=r.dtype) - h * scale * I_MATRIX.to(r.dtype)
        rhs = r + h * 0.2 * torch.sin(3 * t)
        return torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
    return solve


def reference_step(scheme, t0, u0, dt, fE, fI, solve, hook=None):
    """The Butcher form, slopes by evaluation (no slope taken from the solve), every stage hooked (the last one of a
    stiffly accurate scheme only as the new state)."""
    s = scheme.s
    aE, aI = scheme.a_explicit.tolist(), scheme.a_implicit.tolist()
    bE, bI, c = scheme.b_explicit.tolist(), scheme.b_implicit.tolist(), scheme.c.tolist()
    if hook is not None and aI[0][0] == 0:                       # an explicit first stage: a replaced u0 is the base
        u0 = hook(torch.as_tensor(t0, dtype=DT), u0, Stage(0, s, t0, dt))
    kE, kI = [], []
    for i in range(s):
        r = u0 + dt * sum(aE[i][j] * kE[j] + aI[i][j] * kI[j] for j in range(i)) if i else u0
        ti = torch.as_tensor(t0 + c[i] * dt, dtype=DT)
        u = solve(ti, aI[i][i] * dt, r) if aI[i][i] else r
        if hook is not None and i and not (scheme.stiffly_accurate and i == s - 1):
            u = hook(ti, u, Stage(i, s, t0, dt))
        kE.append(fE(ti, u))
        kI.append(fI(ti, u))
    if scheme.stiffly_accurate:
        new = u
    else:
        new = u0 + dt * sum(bE[i] * kE[i] + bI[i] * kI[i] for i in range(s))
    if hook is not None:
        new = hook(torch.as_tensor(t0 + dt, dtype=DT), new, Stage(s, s, t0, dt))
    return new


def close(a, b, tol=1e-13, what=""):
    err = float((a - b).abs().max())
    assert err <= tol * max(1.0, float(b.abs().max())), f"{what}: max |diff| {err:.3e}"


# catches: a tableau mistyped from the papers (an order condition fails), an implicit part that is not L-stable or a
# stability polynomial other than the documented one (ARS222: 1 + z + z²/2; ARS232: that of SSPRK3; ARK324L2SA: the
# fourth-order term 0.0285714), or a wrong stiffly-accurate flag
@pytest.mark.parametrize("scheme", SCHEMES)
def test_tableaus(scheme):
    s = scheme()
    aE, bE, aI, bI, c = (x.numpy() for x in (s.a_explicit, s.b_explicit, s.a_implicit, s.b_implicit, s.c))
    one = np.ones(s.s)
    for A, b in ((aE, bE), (aI, bI)):
        assert abs(b.sum() - 1) < 1e-15 and abs(b @ c - 0.5) < 1e-15
        assert np.allclose(A.sum(1), c, rtol=0, atol=1e-15)
    if ORDER[scheme] >= 3:
        for b in (bE, bI):
            assert abs(b @ c ** 2 - 1 / 3) < 1e-15
        for b in (bE, bI):
            for A in (aE, aI):                                   # with c^E = c^I the coupling conditions of order 3
                assert abs(b @ A @ c - 1 / 6) < 1e-15
    else:
        assert abs(bE @ c ** 2 - 1 / 3) > 1e-3 or abs(bE @ aE @ c - 1 / 6) > 1e-3     # control: order 2, not 3
    assert np.all(np.diag(aE) == 0) and np.all(np.triu(aE, 1) == 0) and np.all(np.triu(aI, 1) == 0)
    diagonal = np.diag(aI)[np.diag(aI) != 0]
    assert np.all(diagonal == diagonal[0]), "equal diagonal entries: one factorisation for all stages"
    for z in (-1e8, 1e8, 1e8j, -1e8 + 1e8j):                        # L-stability: R(z) -> 0
        R = 1 + z * bI @ np.linalg.solve(np.eye(s.s) - z * aI, one)
        assert abs(R) < 1e-6
    y = np.linspace(-200, 200, 4001)
    R = [1 + 1j * v * bI @ np.linalg.solve(np.eye(s.s) - 1j * v * aI, one) for v in y]
    assert max(abs(r) for r in R) <= 1 + 1e-12, "A-stable on the imaginary axis"
    poly = [float(bE @ np.linalg.matrix_power(aE, j) @ one) for j in range(s.s)]
    expected = {ARS222: [1.0, 0.5, 0.0], ARS232: [1.0, 0.5, 1 / 6],
                ARK324L2SA: [1.0, 0.5, 1 / 6, 0.028571]}[scheme]
    assert np.allclose(poly, expected, rtol=0, atol=5e-7)
    assert bool((s.a_explicit < 0).any() or (s.b_explicit < 0).any()), "the explicit parts are not SSP"
    assert s.stiffly_accurate == (scheme is ARS222)


# catches: a step that is not the Butcher form, a slope taken from the solve with the wrong coefficient, a skipped
# term, stage times shifted, or the new state of a stiffly accurate scheme not being the last stage value
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("t0, dt", [(0.0, 0.1), (0.7, 0.37)])
def test_step_is_the_butcher_form(scheme, t0, dt):
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    stepper = scheme(f_explicit, f_implicit, solver())
    close(stepper.step(t0, u0, dt), reference_step(stepper, t0, u0, dt, f_explicit, f_implicit, solver()),
          what=scheme.__name__)


# catches: an order below the design order on a non-stiff problem (a coupling condition, a wrong time argument)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_orders(scheme):
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)

    def run(n, S=scheme):
        stepper, u, t = S(f_explicit, f_implicit, solver()), u0, 0.0
        for i in range(n):
            u = stepper.step(t, u, 1.0 / n)
            t = (i + 1) / n
        return u
    ref = run(2048, ARK324L2SA)
    errors = [float((run(n) - ref).abs().max()) for n in (16, 32, 64)]
    rates = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert min(rates) > ORDER[scheme] - 0.15, f"{scheme.__name__}: errors {errors}, rates {rates}"


# catches: an implicit part that is not damped at steps far above its time scale (a scheme that is not L-stable, a
# final explicit combination of a stiff slope), or a slope taken from an evaluation (which multiplies the error of
# the solve by the stiffness). The new state of ARS222 is the last solve, on the slow manifold up to O(1 / scale);
# that of ARS232 and ARK324L2SA adds explicit increments to it, off the manifold by O(dt^2) (5.4e-5 and 2.1e-4 here)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_very_stiff_implicit_part(scheme):
    scale = 1e9
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    stepper = scheme(f_explicit, lambda t, u: f_implicit(t, u, scale), solver(scale))
    u, t = u0, 0.0
    for i in range(10):
        u = stepper.step(t, u, 0.1)
        t = (i + 1) * 0.1
    # the slow manifold: I u + g / scale = 0 up to O(1 / scale)
    g = 0.2 * torch.sin(3 * torch.tensor(t, dtype=DT)) * torch.ones(3, dtype=DT)
    slow = torch.linalg.solve(I_MATRIX, -g / scale)
    assert float((u - slow).abs().max()) < (1e-9 if scheme().stiffly_accurate else 1e-3)


# catches: evaluations of slopes that no stage uses (the cost per step), solves with different h (no reuse of one
# factorisation), the implicit slope of a solved stage evaluated instead of taken from the solve
# catches: a change of the stiff limit of the coupled scheme on u' = z_E u + z_I u (dt = 1): as z_I -> -inf, ARS222
# (stiffly accurate as a whole) and ARK324L2SA damp every mode whatever z_E, R -> 0 like 1 / z_I; ARS232 keeps the
# explicit increment of its first stage, R -> -delta z_E, so a strongly damped mode grows once |z_E| > 1 / |delta|
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_stiff_limit(scheme):
    zI = -1e8
    delta = -2.0 * math.sqrt(2.0) / 3.0
    for zE in (0.5j, 2j, -3.0, 1.0 + 4j):
        stepper = scheme(lambda t, u: zE * u, lambda t, u: zI * u, lambda t, h, r: r / (1 - h * zI))
        R = complex(stepper.step(0.0, torch.ones(1, dtype=torch.complex128), 1.0)[0])
        if scheme is ARS232:
            assert abs(R + delta * zE) < 1e-6 * abs(zE), f"ARS232: R = {R}, expected {-delta * zE}"
        else:
            assert abs(R) < 1e-6, f"{scheme.__name__}: R = {R} at z_E = {zE}"


@pytest.mark.parametrize("scheme, explicit, implicit, solves", [(ARS222, 2, 0, 2), (ARS232, 3, 0, 2),
                                                                (ARK324L2SA, 4, 1, 3)])
def test_evaluations_per_step(scheme, explicit, implicit, solves):
    calls = {"explicit": 0, "implicit": 0, "h": []}

    def fE(t, u):
        calls["explicit"] += 1
        return f_explicit(t, u)

    def fI(t, u):
        calls["implicit"] += 1
        return f_implicit(t, u)
    base = solver()

    def solve(t, h, r):
        calls["h"].append(h)
        return base(t, h, r)
    scheme(fE, fI, solve).step(0.0, torch.ones(3, dtype=DT), 0.25)
    assert (calls["explicit"], calls["implicit"], len(calls["h"])) == (explicit, implicit, solves)
    assert len(set(calls["h"])) == 1 and isinstance(calls["h"][0], float)


# catches: an absent part that is evaluated or that changes the step; the explicit tableau alone not being an
# explicit Runge-Kutta scheme
@pytest.mark.parametrize("scheme", SCHEMES)
def test_absent_parts(scheme):
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    s = scheme(explicit=f_explicit)
    tableau = ExplicitRungeKutta(s.a_explicit, s.b_explicit)
    tableau.forward = f_explicit
    close(s.step(0.3, u0, 0.2), tableau.step(0.3, u0, 0.2), what="explicit part alone")
    only = scheme(implicit=f_implicit, solve=solver())
    close(only.step(0.3, u0, 0.2), reference_step(only, 0.3, u0, 0.2, lambda t, u: 0 * u, f_implicit, solver()),
          what="implicit part alone")
    assert torch.equal(scheme().step(0.3, u0, 0.2), u0)


# catches: a hook that is not called with every stage value (after the solve, before the slopes), with the wrong
# index or time, a last stage value of a stiffly accurate scheme that is hooked twice, a check-only hook that changes
# the step, a replaced value whose slopes are not evaluated at it (the implicit one still taken from the solve)
@pytest.mark.parametrize("scheme, indices", [(ARS222, [0, 1, 3]), (ARS232, [0, 1, 2, 3]),
                                             (ARK324L2SA, [0, 1, 2, 3, 4])])
def test_stage_hooks(scheme, indices):
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    t0, dt = 0.4, 0.3
    seen, evaluated = [], []

    def fE(t, u):
        evaluated.append(u.clone())
        return f_explicit(t, u)

    def check(t, u, stage):
        assert isinstance(stage, Stage) and t.dtype == DT and t.dim() == 0
        seen.append((stage.index, float(t), u.clone()))
    plain = scheme(f_explicit, f_implicit, solver()).step(t0, u0, dt)
    got = scheme(fE, f_implicit, solver(), stage_hook=check).step(t0, u0, dt)
    assert torch.equal(got, plain), "a check changes nothing, bitwise"
    assert [i for i, _, _ in seen] == indices
    c = scheme().c.tolist() + [1.0]
    for i, t, _ in seen:
        assert math.isclose(t, t0 + c[i] * dt, rel_tol=0, abs_tol=1e-15)
    for (_, _, u), v in zip(seen, evaluated):
        assert torch.equal(u, v), "the hook sees the stage value the slopes are evaluated at"
    assert torch.equal(seen[-1][2], got)

    def shrink(t, u, stage):
        return 0.9 * u + 0.05
    limited = scheme(f_explicit, f_implicit, solver(), stage_hook=shrink).step(t0, u0, dt)
    stepper = scheme(f_explicit, f_implicit, solver())
    close(limited, reference_step(stepper, t0, u0, dt, f_explicit, f_implicit, solver(), hook=shrink),
          what="replaced stage values")
    assert float((limited - plain).abs().max()) > 1e-2, "control: the hook acts"


# catches: a stage hook that is not validated, a hook that returns something else, an override of stage that is not
# called
def test_hook_validation_and_override():
    with pytest.raises(TypeError, match="stage_hook"):
        ARS222(f_explicit, f_implicit, solver(), stage_hook=3)
    with pytest.raises(TypeError, match="a stage hook must return"):
        ARS232(f_explicit, f_implicit, solver(), stage_hook=lambda t, u, s: 1.0).step(0.0, torch.ones(3, dtype=DT), 0.1)
    seen = []

    class Recorded(ARK324L2SA):
        def stage(self, t, u, stage):
            seen.append(stage.index)
            return u
    Recorded(f_explicit, f_implicit, solver()).step(0.0, torch.ones(3, dtype=DT), 0.1)
    assert seen == [0, 1, 2, 3, 4]


# catches: a step that does not keep leading batch dimensions, a float dt and a tensor dt that differ, derivatives
# with respect to the state, dt and a parameter of either part that do not go through the solve
@pytest.mark.parametrize("scheme", SCHEMES)
def test_batches_and_derivatives(scheme):
    u0 = torch.tensor([[0.9, -0.4, 1.3], [0.1, 0.2, -0.3]], dtype=DT)
    stepper = scheme(f_explicit, f_implicit, solver())
    batched = stepper.step(0.3, u0, 0.2)
    assert batched.shape == u0.shape
    close(batched[1], stepper.step(0.3, u0[1], 0.2), tol=1e-15, what="batch row")
    close(stepper.step(0.3, u0, torch.tensor(0.2, dtype=DT)), batched, tol=1e-15, what="tensor dt")

    def loss(u, dt, scale):
        st = scheme(lambda t, v: scale * f_explicit(t, v), lambda t, v: f_implicit(t, v, scale), solver(scale))
        v, t = u, 0.1
        for _ in range(3):
            v = st.step(t, v, dt)
            t = t + dt
        return (v ** 2).sum() + v[..., 0].sum()
    args = [u0.clone().requires_grad_(), torch.tensor(0.2, dtype=DT, requires_grad=True),
            torch.tensor(1.3, dtype=DT, requires_grad=True)]
    grads = torch.autograd.grad(loss(*args), args)
    eps = 1e-6
    for k, (a, g) in enumerate(zip(args, grads)):
        flat = a.detach().reshape(-1)
        for i in range(min(flat.numel(), 3)):
            plus, minus = [x.detach().clone() for x in args], [x.detach().clone() for x in args]
            plus[k].reshape(-1)[i] += eps
            minus[k].reshape(-1)[i] -= eps
            fd = (loss(*plus) - loss(*minus)) / (2 * eps)
            assert torch.isfinite(g).all()
            assert abs(float(g.reshape(-1)[i]) - float(fd)) < 1e-7 * max(1.0, abs(float(fd))), (k, i)


# catches: tableaus that are accepted with the wrong shape, triangularity, sums or nodes; parts that are not
# callable; an implicit part without a solve
def test_validation():
    z, e = [[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5]
    implicit = [[0.0, 0.0], [0.5, 0.5]]
    ImplicitExplicitRungeKutta(z, e, implicit, e)
    with pytest.raises(ValueError, match="strictly lower"):
        ImplicitExplicitRungeKutta([[0.1, 0.0], [0.9, 0.0]], e, [[0.1, 0.0], [0.5, 0.5]], e)
    with pytest.raises(ValueError, match="lower triangular"):
        ImplicitExplicitRungeKutta(z, e, [[0.0, 0.1], [0.5, 0.4]], e)
    with pytest.raises(ValueError, match="sum to one"):
        ImplicitExplicitRungeKutta(z, [0.5, 0.6], implicit, e)
    with pytest.raises(ValueError, match="same nodes"):
        ImplicitExplicitRungeKutta(z, e, [[0.0, 0.0], [0.2, 0.5]], e)
    with pytest.raises(ValueError, match="shape"):
        ImplicitExplicitRungeKutta(z, [1.0], implicit, e)
    with pytest.raises(ValueError, match="square"):
        ImplicitExplicitRungeKutta([[0.0, 0.0]], [1.0], implicit, e)
    with pytest.raises(ValueError, match="finite"):
        ImplicitExplicitRungeKutta(z, e, [[0.0, 0.0], [float("nan"), 1.0]], e)
    with pytest.raises(TypeError, match="real"):
        ImplicitExplicitRungeKutta(torch.zeros(2, 2, dtype=torch.complex128), e, implicit, e)
    with pytest.raises(TypeError, match="explicit must be"):
        ARS222(explicit=3)
    with pytest.raises(TypeError, match="implicit must be"):
        ARS222(implicit="f")
    with pytest.raises(TypeError, match="needs a solve"):
        ARS232(f_explicit, f_implicit)
    with pytest.raises(TypeError, match="solve must be"):
        ARS232(f_explicit, f_implicit, solve=1)

    class Part:
        def __call__(self, t, u):
            return f_implicit(t, u)

        solve = staticmethod(solver())
    stepper = ARK324L2SA(f_explicit, Part())
    close(stepper.step(0.0, torch.ones(3, dtype=DT), 0.1),
          ARK324L2SA(f_explicit, f_implicit, solver()).step(0.0, torch.ones(3, dtype=DT), 0.1), tol=0,
          what="solve taken from the implicit part")


# catches: a solve given without implicit (or an overridden solve) that is silently ignored, so that the step
# integrates u' = f_E alone; a scheme that evaluates f_I (ARK324L2SA, at u0) or a hook that replaces a solved stage
# value taking zero for the missing f_I instead of refusing
def test_a_solve_alone_is_an_implicit_part():
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    base = solver()
    calls = []

    def solve(t, h, r):
        calls.append(h)
        return base(t, h, r)
    for scheme in (ARS222, ARS232):
        calls.clear()
        alone = scheme(explicit=f_explicit, solve=solve).step(0.3, u0, 0.2)
        assert len(calls) == 2, f"{scheme.__name__}: the solve is called"
        both = scheme(explicit=f_explicit, implicit=f_implicit, solve=base).step(0.3, u0, 0.2)
        assert torch.equal(alone, both), f"{scheme.__name__}: solve alone, bitwise as with implicit too"

        class Overridden(scheme):
            def solve(self, t, h, r):
                return base(t, h, r)
        assert torch.equal(Overridden(explicit=f_explicit).step(0.3, u0, 0.2), both), "an overridden solve"
        checked = scheme(explicit=f_explicit, solve=base, stage_hook=lambda t, u, stage: None).step(0.3, u0, 0.2)
        assert torch.equal(checked, both), "a hook that replaces nothing needs no f_I"
        replacing = scheme(explicit=f_explicit, solve=base, stage_hook=lambda t, u, stage: 0.9 * u)
        with pytest.raises(TypeError, match="replaced the solved stage value 1"):
            replacing.step(0.3, u0, 0.2)
        with pytest.raises(TypeError, match="solve alone"):
            scheme(explicit=f_explicit, solve=base).implicit(0.3, u0)
    with pytest.raises(TypeError, match="stage 0 is not solved"):
        ARK324L2SA(explicit=f_explicit, solve=base)

    class OverriddenARK(ARK324L2SA):
        def solve(self, t, h, r):
            return base(t, h, r)
    with pytest.raises(TypeError, match="stage 0 is not solved"):
        OverriddenARK(explicit=f_explicit)


# catches: an implicit first stage (a_implicit[0, 0] != 0, which the shared node c_0 = 0 excludes) accepted within the
# tolerance of the nodes, whose implicit slope would then be the error of a solve divided by a_implicit[0, 0]
def test_an_implicit_first_stage_is_rejected():
    z, e = [[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5]
    with pytest.raises(ValueError, match=r"a_implicit\[0, 0\] must be 0"):
        ImplicitExplicitRungeKutta(z, e, [[1e-13, 0.0], [0.5, 0.5]], e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_imex_on_cuda():
    u0 = torch.tensor([0.9, -0.4, 1.3], dtype=DT)
    for scheme in SCHEMES:
        def solve(t, h, r):
            lhs = torch.eye(3, dtype=DT, device=r.device) - h * I_MATRIX.to(r.device)
            return torch.linalg.solve(lhs, (r + h * 0.2 * torch.sin(3 * t)).unsqueeze(-1)).squeeze(-1)

        def fI(t, u):
            return u @ I_MATRIX.T.to(u.device) + 0.2 * torch.sin(3 * t)
        seen = []
        stepper = scheme(f_explicit, fI, solve, stage_hook=lambda t, u, s: seen.append(t.device))
        got = stepper.step(torch.tensor(0.3, dtype=DT, device="cuda"), u0.cuda(), 0.2)
        assert got.device.type == "cuda" and all(d.type == "cuda" for d in seen)
        close(got.cpu(), scheme(f_explicit, f_implicit, solver()).step(0.3, u0, 0.2), tol=1e-12, what="cuda")
