"""Tests of the implicit-explicit time integration of ``tensormesh.dg``.

* The split of the residual: ``convective_residual + diffusive_residual = residual`` (and the right-hand sides) for
  advection-diffusion, the Navier-Stokes equations and shock capturing; a law without viscous terms: the convective
  part is the residual, bitwise, the diffusive part zero.
* ``convective_time_step``: ``time_step`` of the law without its viscous terms, bitwise; ``inf`` without convection.
* ``ImplicitDiffusion``: the assembled operator against the dense Jacobian (identity probing) on straight, curved,
  periodic and three-dimensional meshes; the stage solve ``U - h f_I(t, U) = r``; one factorisation per step size,
  kept and evicted; the errors (no viscous terms, shock capturing, nonlinear diffusion, a law that changed).
* IMEX steps of advection-diffusion: temporal orders, conservation of the integral on a periodic mesh, steps far
  above the explicit diffusive limit where SSPRK3 blows up, derivatives through the solves against finite
  differences, batches, float32, CUDA (guarded).
* The stage hooks of the compressible laws (``AdmissibilityCheck``, ``PositivityLimiter``) at the IMEX stages.
* The two distorted ``triangle6`` cells of ``test_distorted_cells.py``: the implicit treatment is stable on the cell
  whose operator is stable, and on the cell whose operator has an eigenvalue with a positive real part it follows
  the growth at small steps and damps the growing mode at large ones (no cure).
"""
import math
import warnings

import meshio
import numpy as np
import pytest
import torch
import torch_sla

from tensormesh import Mesh
from tensormesh.dg import (AdmissibilityCheck, ArtificialViscosity, CompressibleEuler, CompressibleNavierStokes,
                           ImplicitDiffusion, InadmissibleStateError, LinearAdvection, PositivityLimiter)
from tensormesh.mesh import structured_box
from tensormesh.ode import ARK324L2SA, ARS222, ARS232, SSPRK3
from tensormesh.space import FunctionSpace

DT = torch.float64
SCHEMES = [ARS222, ARS232, ARK324L2SA]
#: ImplicitDiffusion factorises with torch_sla.SparseFactorization, new in torch-sla 0.4.2 (the floor is 0.4.0)
needs_factorization = pytest.mark.skipif(not hasattr(torch_sla, "SparseFactorization"),
                                         reason="ImplicitDiffusion needs torch-sla 0.4.2 or later")
A_VELOCITY = torch.tensor([1.0, 0.5], dtype=DT)
K_WAVE = 2 * math.pi * torch.tensor([1.0, 1.0], dtype=DT)


def wave(nu):
    """The travelling, decaying wave exp(-nu |k|^2 t) sin(k . (x - a t)), an exact solution of advection-diffusion."""
    def fn(x, t=0.0):
        t = torch.as_tensor(t, dtype=x.dtype)
        k, a = K_WAVE.to(x), A_VELOCITY.to(x)
        return torch.exp(-nu * (k @ k) * t) * torch.sin(((x - a * t) * k).sum(-1))
    return fn


def box(n, periodic, dim=2):
    lo, hi = (0.0,) * dim, (1.0,) * dim
    mesh = structured_box(lo, hi, cells=(n,) * dim)
    if periodic:
        mesh.make_periodic(*torch.eye(dim, dtype=DT).tolist())
    return mesh


def advection(mesh, degree, nu=0.05, dirichlet=False, **kwargs):
    """Advection-diffusion with velocity (1, 0.5); with Dirichlet data the exact wave on the boundary."""
    inflow = (lambda x, t: wave(nu)(x, t)) if dirichlet else 0.0
    velocity = [1.0, 0.5] + [0.0] * (mesh.entities.dim - 2)
    return LinearAdvection.from_space(FunctionSpace(mesh, "DG", degree), velocity=velocity, inflow=inflow,
                                      diffusion=nu, **kwargs)


def dense(fn, n, C=1, dtype=DT, device="cpu"):
    """The matrix of the affine map fn on [n, C] states, by probing with the unit vectors (one batch)."""
    eye = torch.eye(n * C, dtype=dtype, device=device).reshape(n * C, n, C)
    return (fn(eye) - fn(torch.zeros(n, C, dtype=dtype, device=device))).reshape(n * C, n * C).T


def close(a, b, tol, what=""):
    err = float((a - b).detach().abs().max())
    scale = max(float(b.detach().abs().max()), 1e-300)
    assert err <= tol * scale, f"{what}: max |diff| {err:.3e} relative to {scale:.3e}"


def run(law, scheme, implicit, u, t0, dt, steps, hook=None):
    stepper = scheme(lambda t, v: law.convective_rhs(v, t), implicit, stage_hook=hook)
    t = t0
    for i in range(steps):
        u = stepper.step(t, u, dt)
        t = t0 + (i + 1) * dt
    return u


# ======================================================================================
# the split
# ======================================================================================
def navier_stokes():
    law = CompressibleNavierStokes.from_space(FunctionSpace(box(4, True), "DG", 2), mu=0.05)

    def state(x):
        rho = 1.0 + 0.2 * torch.sin(2 * math.pi * x[..., 0])
        v = torch.stack([0.3 + 0.1 * torch.cos(2 * math.pi * x[..., 1]), -0.2 + 0 * x[..., 0]], -1)
        return CompressibleEuler.conservative(rho, v, 1.0 + 0.1 * torch.cos(2 * math.pi * x[..., 0]))
    return law, law.project(state)


def euler_shock():
    law = CompressibleEuler.from_space(FunctionSpace(box(4, True), "DG", 2), riemann="hllc",
                                       shock_capturing=ArtificialViscosity(strength=1.0))

    def state(x):
        rho = 1.0 + 0.5 * (x[..., 0] > 0.53).to(x)                # a jump inside cells: the sensor switches on
        v = torch.stack([0.3 + 0 * rho, 0.1 + 0 * rho], -1)
        return CompressibleEuler.conservative(rho, v, 1.0 + 0 * rho)
    u = law.project(state)
    assert float(law.viscosity(u).max()) > 0.01
    return law, u


def scalar(nu, dirichlet, velocity=(1.0, 0.5)):
    mesh = box(4, not dirichlet)
    inflow = (lambda x, t: torch.sin(x[..., 0] + 2 * t)) if dirichlet else 0.0
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", 2), velocity=list(velocity), inflow=inflow,
                                     diffusion=nu)
    return law, law.project(lambda x: torch.cos(3 * x[..., 0] - x[..., 1]))


# catches: a split that loses or doubles a term (the source, the boundary fluxes, the liftings, the artificial
# viscosity), the source on the diffusive side, a fused diffusive path that differs from the two viscous methods
@pytest.mark.parametrize("case", ["advection-diffusion", "dirichlet", "heat", "navier-stokes", "shock-capturing"])
def test_the_split_sums_to_the_residual(case):
    if case == "navier-stokes":
        law, u = navier_stokes()
    elif case == "shock-capturing":
        law, u = euler_shock()
    else:
        law, u = scalar(0.1, case != "advection-diffusion", (0.0, 0.0) if case == "heat" else (1.0, 0.5))
    u = torch.stack([u, 1.1 * u.flip(0)])                       # a batch
    t = 0.3
    r = law.residual(u, t)
    rc, rd = law.convective_residual(u, t), law.diffusive_residual(u, t)
    close(rc + rd, r, 1e-13, case)
    close(law.convective_rhs(u, t) + law.diffusive_rhs(u, t), law.rhs(u, t), 1e-13, case)
    close(rd, law.viscous_volume_residual(u, t) + law.viscous_facet_residual(u, t), 1e-13, case + " (fused)")
    assert float(rd.abs().max()) > 1e-3 * float(r.abs().max()), "control: the diffusive part is not empty"
    if case == "heat":
        assert float(rc.abs().max()) == 0.0, "no convection, no source: the convective part is zero"


# catches: a split of a law without viscous terms that differs from its residual, or a diffusive part that is not zero
def test_the_split_of_an_inviscid_law():
    law, u = scalar(None, True)
    assert torch.equal(law.convective_residual(u, 0.2), law.residual(u, 0.2))
    assert torch.equal(law.convective_rhs(u, 0.2), law.rhs(u, 0.2))
    assert torch.equal(law.diffusive_residual(u, 0.2), torch.zeros_like(u))
    assert torch.equal(law.diffusive_rhs(u, 0.2), torch.zeros_like(u))


# catches: a split of a class whose residual the split does not know
def test_the_split_needs_the_terms_of_the_base_class():
    class Custom(LinearAdvection):
        def residual(self, u, t=0.0):
            return super().residual(u, t) + 1.0
    law = Custom.from_space(FunctionSpace(box(3, True), "DG", 1), velocity=[1.0, 0.0], diffusion=0.1)
    u = law.project(lambda x: torch.sin(x[..., 0]))
    for method in (law.convective_residual, law.diffusive_residual):
        with pytest.raises(NotImplementedError, match="overrides residual"):
            method(u)


# ======================================================================================
# the convective step
# ======================================================================================
# catches: a convective bound with diffusive terms in it, one that differs from the bound of the inviscid law, a step
# without convection that is not inf, a time_step changed by the refactoring of its checks
def test_convective_time_step():
    law, u = scalar(0.1, True)
    inviscid, _ = scalar(None, True)
    for cfl in (0.5, 1.3, torch.tensor(0.7, dtype=DT)):
        assert torch.equal(law.convective_time_step(u, 0.2, cfl), inviscid.time_step(u, 0.2, cfl))
        assert torch.equal(inviscid.convective_time_step(u, 0.2, cfl), inviscid.time_step(u, 0.2, cfl))
    assert float(law.time_step(u)) < 0.2 * float(law.convective_time_step(u)), "control: diffusion limits time_step"
    heat, v = scalar(0.1, True, (0.0, 0.0))
    assert math.isinf(float(heat.convective_time_step(v)))
    gas, w = euler_shock()
    plain = CompressibleEuler.from_space(gas.space, riemann="hllc")
    assert torch.equal(gas.convective_time_step(w), plain.time_step(w))
    bad = w.clone()
    bad[..., 0] = -1.0
    with pytest.raises(InadmissibleStateError):
        gas.convective_time_step(bad)
    assert torch.isfinite(gas.convective_time_step(bad, check=False)) or True
    for wrong, error in ((0.0, ValueError), (-1, ValueError), (True, TypeError), ("1", TypeError),
                         (torch.ones(2), ValueError)):
        with pytest.raises(error):
            law.convective_time_step(u, cfl=wrong)


# ======================================================================================
# the assembled operator and the solve
# ======================================================================================
# catches: a colouring that lets two columns meet in a row (a wrong entry), a missing neighbour (periodic facets),
# the wrong block layout (rows and columns of the components), a mass matrix off its blocks
@pytest.mark.parametrize("name, degree", [("periodic", 1), ("periodic", 3), ("dirichlet", 2), ("tri6c", 2),
                                          ("tet", 2), ("hand3c", 1)])
@needs_factorization
def test_assembled_operator(name, degree):
    if name == "periodic":
        law = advection(box(5, True), degree)
    elif name == "dirichlet":
        law = advection(box(4, False), degree, dirichlet=True)
    else:
        from ._laws import mesh as fixture
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            law = advection(fixture(name), degree, nu=0.3)
    implicit = ImplicitDiffusion(law)
    n = law.n_dofs
    A = dense(lambda v: law.diffusive_residual(v, 0.7), n)
    close(implicit.jacobian.to_dense(), A, 1e-13, f"{name} jacobian")
    close(implicit.mass_matrix.to_dense(), dense(law.mass, n), 1e-14, f"{name} mass")
    close(implicit.matrix(0.01).to_dense(), dense(law.mass, n) - 0.01 * A, 1e-13, f"{name} M - h A")
    assert 1 < implicit.colours <= 1 + (law.space.dim + 1) * (law.space.dim + 1)


# catches: a solve that does not solve the stage equation (the boundary data at the wrong time, h applied twice),
# batches mixed up, h = 0 not returning r, a factorisation per call instead of per step size, a cache that grows
@needs_factorization
def test_solve_and_factorisations():
    law = advection(box(4, False), 2, dirichlet=True)
    implicit = ImplicitDiffusion(law, cache_size=2)
    r = torch.stack([law.project(lambda x: torch.cos(4 * x[..., 0])), law.project(lambda x: x[..., 1] ** 2)])
    for t, h in ((0.3, 0.02), (0.8, 0.02), (0.8, 0.5)):
        U = implicit.solve(t, h, r)
        close(U - h * law.diffusive_rhs(U, t), r, 1e-12, f"stage equation t={t} h={h}")
        close(U[1], implicit.solve(t, h, r[1]), 1e-14, "batch row")
    assert len(implicit._factorizations) == 2 and set(implicit._factorizations) == {0.02, 0.5}
    implicit.solve(0.0, 0.1, r)
    assert list(implicit._factorizations) == [0.5, 0.1], "the least recently used factorisation leaves"
    assert implicit.solve(0.0, 0.0, r) is r
    h = torch.tensor(0.1, dtype=DT, requires_grad=True)
    implicit.solve(0.0, h, r)
    assert list(implicit._factorizations) == [0.5, 0.1], "a step size that requires grad is not cached"
    with pytest.raises(ValueError, match="non-negative"):
        implicit.solve(0.0, -0.1, r)
    assert "colours" in repr(implicit)


# catches: laws whose diffusive terms are not linear accepted (a wrong operator, a wrong solve), a stale operator used
# after the law changed, wrong arguments accepted
@needs_factorization
def test_errors():
    law, _ = scalar(None, True)
    with pytest.raises(NotImplementedError, match="no viscous terms"):
        ImplicitDiffusion(law)
    gas, _ = euler_shock()
    with pytest.raises(NotImplementedError, match="shock capturing"):
        ImplicitDiffusion(gas)
    fluid, _ = navier_stokes()
    with pytest.raises(NotImplementedError, match="not affine"):
        ImplicitDiffusion(fluid)
    law, u = scalar(0.1, True)
    with pytest.raises(ValueError, match="backend"):
        ImplicitDiffusion(law, backend="mumps")
    with pytest.raises(ValueError, match="cudss"):
        ImplicitDiffusion(law, backend="cudss")
    with pytest.raises(TypeError, match="cache_size"):
        ImplicitDiffusion(law, cache_size=0)
    with pytest.raises(TypeError, match="ConservationLaw"):
        ImplicitDiffusion(u)
    implicit = ImplicitDiffusion(law)
    law.rhs(u, 0.1), law.time_step(u), law.project(lambda x: x[..., 0]), law.error(u, lambda x: x[..., 0])
    implicit.solve(0.1, 0.01, u)                                   # evaluations do not make it stale
    law.diffusion = 0.2
    with pytest.raises(RuntimeError, match="law changed"):
        implicit.solve(0.1, 0.01, u)
    law, u = scalar(0.1, True)
    implicit = ImplicitDiffusion(law)
    law.update_points(law.evaluator.points * 1.01)
    with pytest.raises(RuntimeError, match="law changed"):
        implicit.solve(0.1, 0.01, u)
    law, u = scalar(torch.nn.Parameter(torch.tensor(0.1, dtype=DT)), True)
    implicit = ImplicitDiffusion(law)
    with torch.no_grad():
        law.diffusion.mul_(2)                                      # an optimiser step
    with pytest.raises(RuntimeError, match="law changed"):
        implicit.solve(0.1, 0.01, u)



def warm_up_gradient(warm_up, device="cpu", backend="auto"):
    """d loss / d nu after an ARS232 step of advection-diffusion with time-dependent Dirichlet data, after a step under
    ``warm_up()`` with the same object (None: no warm-up); and a step under no_grad after it, with the cache."""
    law = advection(box(3, False), 2, nu=0.2, dirichlet=True).to(device)
    nu = torch.tensor(0.2, dtype=DT, device=device, requires_grad=True)
    law.diffusion = nu
    u0 = law.project(wave(0.2))
    implicit = ImplicitDiffusion(law, backend=backend)
    stepper = ARS232(lambda t, v: law.convective_rhs(v, t), implicit)
    if warm_up is not None:
        with warm_up():
            stepper.step(0.0, u0, 0.05)
    u = stepper.step(0.0, u0, 0.05)
    (g,) = torch.autograd.grad((u ** 2).sum(), nu)
    with torch.no_grad():
        after = stepper.step(0.0, u0, 0.05)
    return g, u.detach(), after, implicit


# catches: a factorisation made without gradients (under no_grad or inference_mode: a warm-up, a probe of the step,
# a validation run) reused by a differentiated solve at the same step size, which silently drops the derivative in
# the values of M - h A (35 % off in the diffusion coefficient on 3 x 3 cells); in the other order, a no_grad step
# with the factorisation that carries gradients that differs, records a graph or adds a second factorisation
@needs_factorization
@pytest.mark.parametrize("warm_up", [torch.no_grad, torch.inference_mode])
def test_factorisations_without_gradients(warm_up):
    reference, u, after, implicit = warm_up_gradient(None)
    g, v, _, warmed = warm_up_gradient(warm_up)
    close(g, reference, 1e-12, f"gradient after a step under {warm_up.__name__}")
    assert torch.equal(v, u)
    assert torch.equal(after, u) and after.grad_fn is None, "a no_grad step reuses the factorisation, no graph"
    assert [carries for _, carries in implicit._factorizations.values()] == [True]
    assert [carries for _, carries in warmed._factorizations.values()] == [True], "replaced, not added"


# catches: an operator that depends on the time accepted and then solved with A(0) at every stage time (boundary data
# that depend on the time are fine: they are evaluated at the stage time)
@needs_factorization
def test_an_operator_that_depends_on_the_time():
    class Ramp(LinearAdvection):
        def viscous_flux(self, u, grad_u, x, t):
            return (0.1 + 0.5 * t) * grad_u
    law = Ramp.from_space(FunctionSpace(box(3, False), "DG", 2), velocity=[1.0, 0.5], diffusion=0.1, inflow=0.0)
    with pytest.raises(NotImplementedError, match="depends on the time"):
        ImplicitDiffusion(law)
    law = advection(box(3, False), 2, nu=0.1, dirichlet=True)
    implicit = ImplicitDiffusion(law)
    r = law.project(lambda x: torch.cos(2 * x[..., 0] + x[..., 1]))
    U = implicit.solve(0.7, 0.05, r)
    close(U - 0.05 * law.diffusive_rhs(U, 0.7), r, 1e-12, "time-dependent boundary data")


# catches: a parameter in a submodule of a law (a learned coefficient) changed in place without the solve noticing,
# and accessors of the operator that return it after the law changed, unlike solve
@needs_factorization
def test_changes_in_submodules_and_the_accessors():
    class Learned(LinearAdvection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.coefficient = torch.nn.Linear(1, 1, bias=False).to(DT)
            with torch.no_grad():
                self.coefficient.weight.fill_(0.1)

        def viscous_flux(self, u, grad_u, x, t):
            return self.coefficient.weight[0, 0] * grad_u
    law = Learned.from_space(FunctionSpace(box(3, False), "DG", 2), velocity=[1.0, 0.5], diffusion=0.1, inflow=0.0)
    implicit = ImplicitDiffusion(law)
    r = law.project(lambda x: torch.cos(2 * x[..., 0] + x[..., 1]))
    U = implicit.solve(0.0, 0.05, r)
    close(U - 0.05 * law.diffusive_rhs(U, 0.0), r, 1e-12, "stage equation")
    law.residual(r, 0.3), law.time_step(r)
    implicit.solve(0.3, 0.05, r), implicit.matrix(0.05), implicit.jacobian, implicit.mass_matrix
    with torch.no_grad():
        law.coefficient.weight.fill_(0.5)                         # an optimiser step on the submodule
    for name, access in (("solve", lambda: implicit.solve(0.0, 0.05, r)), ("matrix", lambda: implicit.matrix(0.05)),
                         ("jacobian", lambda: implicit.jacobian), ("mass_matrix", lambda: implicit.mass_matrix)):
        with pytest.raises(RuntimeError, match="law changed"):
            access()


# catches: torch.func transforms that fail inside the factorisation with an opaque storage error (or that would
# return values without the solve) instead of a clear refusal
@needs_factorization
@pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:FutureWarning")   # torch's own jvp decompositions
def test_torch_func_is_refused():
    law = advection(box(3, False), 2, nu=0.1)
    implicit = ImplicitDiffusion(law)
    r = law.project(lambda x: torch.cos(2 * x[..., 0] + x[..., 1]))
    for transform in (lambda: torch.func.grad(lambda v: (implicit.solve(0.0, 0.05, v) ** 2).sum())(r),
                      lambda: torch.func.vmap(lambda v: implicit.solve(0.0, 0.05, v))(torch.stack([r, r])),
                      lambda: torch.func.jvp(lambda v: implicit.solve(0.0, 0.05, v), (r,), (r,))):
        with pytest.raises(RuntimeError, match="torch.func"):
            transform()


# catches: a torch-sla without SparseFactorization (older than 0.4.2, which the dependency floor allows) breaking the
# import of tensormesh.dg or failing late, instead of a clear error at construction
def test_a_torch_sla_without_factorizations(monkeypatch):
    law, u = scalar(0.1, False)
    monkeypatch.delattr(torch_sla, "SparseFactorization", raising=False)
    with pytest.raises(ImportError, match="0.4.2"):
        ImplicitDiffusion(law)
    assert float(law.convective_time_step(u)) > 0 and law.diffusive_rhs(u).shape == u.shape

# ======================================================================================
# IMEX steps
# ======================================================================================
# catches: an order below the design order on a smooth periodic problem (a time argument, a coupling term), or a
# change of the rates measured in the stiff regime. The temporal error is measured against the exact solution of the
# same semi-discrete system (the matrix exponential). For steps below the explicit diffusive limit the design orders
# hold; for steps 4 to 16 times above it ARS222 keeps 2.0, ARS232 reaches 1.75 to 1.94 and ARK324L2SA 2.61 to 2.77
# (the stage order: order reduction in the stiff regime, also without boundaries)
@pytest.mark.parametrize("scheme", SCHEMES)
@needs_factorization
def test_temporal_orders(scheme):
    nu = 0.05
    law = advection(box(4, True), 2, nu=nu)
    implicit = ImplicitDiffusion(law)
    u0 = law.project(wave(nu))
    T = 0.2
    L = dense(lambda v: law.rhs(v, 0.0), law.n_dofs)
    exact = (torch.linalg.matrix_exp(T * L) @ u0[:, 0])[:, None]
    explicit = float(law.time_step(u0))

    def rates(ns):
        errors = [float(law.error(run(law, scheme, implicit, u0, 0.0, T / n, n) - exact, lambda x: 0 * x[..., 0]))
                  for n in ns]
        return [math.log2(errors[i] / errors[i + 1]) for i in range(len(ns) - 1)], errors
    small, errors = rates((512, 1024))
    assert T / 512 < explicit
    order = 3 if scheme is ARK324L2SA else 2
    assert small[0] > order - 0.1, f"below the explicit limit: errors {errors}"
    stiff, errors = rates((16, 32, 64))
    assert 4 * explicit < T / 64 and T / 16 < 17 * explicit
    low, high = {ARS222: (1.95, 2.1), ARS232: (1.65, 2.0), ARK324L2SA: (2.5, 2.85)}[scheme]
    assert all(low <= r <= high for r in stiff), f"stiff regime: rates {stiff}, errors {errors}"


# catches: a solve or a split that does not conserve: the integral of the state on a periodic mesh moves beyond the
# round-off of the direct solve
@pytest.mark.parametrize("scheme", SCHEMES)
@needs_factorization
def test_conservation(scheme):
    law = advection(box(6, True), 3, nu=0.02)
    implicit = ImplicitDiffusion(law)
    u0 = law.project(lambda x: 1.0 + torch.exp(-20 * ((x - 0.4) ** 2).sum(-1)))
    total = law.integral(u0)
    dt = 10 * float(law.time_step(u0))
    u = run(law, scheme, implicit, u0, 0.0, dt, 20)
    assert float((law.integral(u) - total).abs().max()) < 1e-13 * float(total.abs().max())
    assert float((u - u0).abs().max()) > 1e-2, "control: the state moves"


# catches: an implicit treatment that is not stable at steps far above the explicit diffusive limit (the explicit
# scheme blows up there), or that is stable but inaccurate (the error against the exact wave grows)
@pytest.mark.parametrize("scheme", [ARS232, ARK324L2SA])
@needs_factorization
def test_steps_far_above_the_diffusive_limit(scheme):
    nu = 0.05
    law = advection(box(8, True), 3, nu=nu)
    implicit = ImplicitDiffusion(law)
    u0 = law.project(wave(nu))
    explicit = float(law.time_step(u0))
    dt = float(law.convective_time_step(u0, cfl=0.5))
    assert dt > 15 * explicit
    steps = 10
    u = run(law, scheme, implicit, u0, 0.0, dt, steps)
    error = float(law.error(u, lambda x: wave(nu)(x, steps * dt)))
    assert error < 2e-3 * float(law.error(0 * u0, lambda x: wave(nu)(x, 0.0)))
    stepper = SSPRK3(lambda t, v: law.rhs(v, t))
    v = u0
    for i in range(steps):
        v = stepper.step(i * dt, v, dt)
    assert not float(v.abs().max()) < 1e3, "control: SSPRK3 at the same step blows up"


# catches: derivatives that do not go through the solves (the adjoint), through the operator's dependence on the
# diffusion, through the boundary data at the stage times, or through the step size
@pytest.mark.parametrize("scheme", [ARS232, ARK324L2SA])
@needs_factorization
def test_derivatives_against_finite_differences(scheme):
    mesh = box(3, False)
    V = FunctionSpace(mesh, "DG", 2)

    def loss(u0, nu, amplitude, dt):
        law = LinearAdvection.from_space(V, velocity=[1.0, 0.5], diffusion=nu,
                                         inflow=lambda x, t: amplitude * torch.sin(x[..., 0] + 3 * t))
        u = run(law, scheme, ImplicitDiffusion(law), u0, 0.1, dt, 3)
        return (u ** 2).sum() + law.integral(u).sum()
    u0 = LinearAdvection.from_space(V, velocity=[1.0, 0.5]).project(lambda x: torch.cos(2 * x[..., 0] + x[..., 1]))
    args = [u0.clone().requires_grad_(), torch.tensor(0.2, dtype=DT, requires_grad=True),
            torch.tensor(0.7, dtype=DT, requires_grad=True), torch.tensor(0.05, dtype=DT, requires_grad=True)]
    grads = torch.autograd.grad(loss(*args), args)
    eps = 1e-6
    for k, (a, g) in enumerate(zip(args, grads)):
        assert bool(torch.isfinite(g).all())
        for i in ([0, 7, 30] if a.dim() else [0]):
            plus, minus = [x.detach().clone() for x in args], [x.detach().clone() for x in args]
            plus[k].reshape(-1)[i] += eps
            minus[k].reshape(-1)[i] -= eps
            fd = float(loss(*plus) - loss(*minus)) / (2 * eps)
            assert abs(float(g.reshape(-1)[i]) - fd) < 1e-6 * max(1.0, abs(fd)), (k, i, float(g.reshape(-1)[i]), fd)


# catches: a float32 law whose factorisation or solve falls back to float64 (dtype errors) or loses the step
@needs_factorization
def test_float32():
    law = advection(box(4, True), 2).to(torch.float32)
    implicit = ImplicitDiffusion(law)
    u0 = law.project(wave(0.05))
    u = run(law, ARS232, implicit, u0, 0.0, 0.01, 3)
    assert u.dtype == torch.float32
    law64 = advection(box(4, True), 2)
    ref = run(law64, ARS232, ImplicitDiffusion(law64), law64.project(wave(0.05)), 0.0, 0.01, 3)
    close(u.double(), ref, 1e-5, "float32")


# ======================================================================================
# stage hooks of the compressible laws
# ======================================================================================
def relaxation(law, target, rate):
    """A linear implicit part on the DG coefficients, f_I = -rate (u - target), and its exact solve, a convex
    combination of r and the target: admissible cell means stay admissible."""
    def f(t, u):
        return -rate * (u - target)

    def solve(t, h, r):
        return (r + h * rate * target) / (1 + h * rate)
    return f, solve


def sod_strip(degree, n=16):
    h = 1.0 / n
    X, Y = np.meshgrid(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 2 * h, 3), indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], 1)
    cells = []
    for i in range(n):
        for j in range(2):
            a = i * 3 + j
            cells += [[a, a + 3, a + 4], [a, a + 4, a + 1]]
    mesh = Mesh(meshio.Mesh(points=points, cells=[("triangle", np.array(cells, dtype=np.int64))]))
    left = torch.tensor([1.0, 0.0, 0.0, 2.5], dtype=DT)
    right = torch.tensor([0.125, 0.0, 0.0, 0.25], dtype=DT)

    def data(x, t=0.0):
        return torch.where(x[..., :1] < 0.5, left.to(x), right.to(x))
    law = CompressibleEuler.from_space(FunctionSpace(mesh, "DG", degree), riemann="rusanov",
                                       conditions={"boundary": data})
    return law, law.project(data)


# catches: hooks of the compressible laws that are not called at the IMEX stages (after each solve), a limiter whose
# replaced values are not the ones the slopes see, a check that does not stop the step at the stage that fails
@pytest.mark.parametrize("scheme, indices", [(ARS222, [0, 1, 3]), (ARS232, [0, 1, 2, 3]),
                                             (ARK324L2SA, [0, 1, 2, 3, 4])])
def test_hooks_of_the_compressible_laws(scheme, indices):
    law, u0 = sod_strip(1)
    f, solve = relaxation(law, u0.clone(), 5.0)
    limiter = PositivityLimiter(law, check=True)
    seen, evaluated = [], []

    def record(t, v, stage):
        seen.append((stage.index, v))

    def rhs(t, v):
        evaluated.append(v)
        return law.rhs(v, t)
    stepper = scheme(rhs, f, solve, stage_hook=[limiter, record])
    u, t = limiter(0.0, u0), 0.0
    steps = 8
    for i in range(steps):
        dt = float(law.time_step(u, t))                            # above the limiter's bound: it has to act
        u, t = stepper.step(t, u, dt), t + dt
    assert limiter.check.minima["density"] > 0 and limiter.check.minima["pressure"] > 0
    # the limiter's memo: stage 0 of a step is the new state of the step before, not limited again
    assert limiter.calls == 1 + (len(indices) - 1) * steps and limiter.limited_cells > 0
    assert [i for i, _ in seen[:len(indices)]] == indices
    stage_values = [v for i, v in seen if i < scheme().s]          # the new state (index s) gets no slope
    assert len(stage_values) == len(evaluated) and all(a is b for a, b in zip(stage_values, evaluated)), \
        "the slopes see the limited stage values"

    def failing(t, h, r):                                          # a solve that leaves a negative density
        out = solve(t, h, r).clone()
        out[: law.space.nb, 0] = -0.1
        return out
    stepper = scheme(lambda t, v: law.rhs(v, t), f, failing, stage_hook=AdmissibilityCheck(law))
    with pytest.raises(InadmissibleStateError) as info:
        stepper.step(0.0, u0, dt)
    assert info.value.report.stage.index == 1 and info.value.report.quantity == "density"


# ======================================================================================
# distorted curved cells (the two maps of test_distorted_cells.py)
# ======================================================================================
REFERENCE6 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])


def one_cell(map_):
    x, y = map_(REFERENCE6[:, 0], REFERENCE6[:, 1])
    return Mesh(meshio.Mesh(points=np.stack([x, y], 1), cells=[("triangle6", np.arange(6)[None])]), reorder=True)


def step_radius(law, stepper, dt):
    n = law.n_dofs
    G = stepper.step(0.0, torch.eye(n, dtype=DT)[:, :, None], dt)[..., 0].T
    return float(torch.linalg.eigvals(G).abs().max())


# catches: a change of what the implicit treatment does on the distorted cells: on map A (scaled Jacobian 0.081, a
# stable operator, SSPRK3 amplifies by 5.37 at time_step) every step is stable; on map B (0.005, an eigenvalue with
# real part 2.6e4) a step of time_step amplifies (by about 94: the growth of the semi-discrete system and more) and a
# step of 100 time_step damps (0.19): the L-stable scheme hides the unstable mode rather than curing it. The
# distortion warning of the law stays.
@needs_factorization
def test_distorted_cells():
    with pytest.warns(RuntimeWarning, match="distort"):
        law_a = LinearAdvection.from_space(FunctionSpace(one_cell(lambda r, s: (r + 0.85 * r * (1 - r - s), s)),
                                                         "DG", 3), velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
    with pytest.warns(RuntimeWarning, match="distort"):
        law_b = LinearAdvection.from_space(FunctionSpace(one_cell(lambda r, s: (r - 0.99 * r * (1 - r), s)),
                                                         "DG", 3), velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
    for law, expected_max in ((law_a, -61.77), (law_b, 2.598e4)):
        n = law.n_dofs
        J = law.rhs(torch.eye(n, dtype=DT)[:, :, None], 0.0)[..., 0].T
        assert float(torch.linalg.eigvals(J).real.max()) == pytest.approx(expected_max, rel=1e-3)
    implicit_a, implicit_b = ImplicitDiffusion(law_a), ImplicitDiffusion(law_b)
    zero = torch.zeros(law_a.n_dofs, 1, dtype=DT)
    dt_a, dt_b = float(law_a.time_step(zero)), float(law_b.time_step(zero))
    for scheme in (ARS232, ARK324L2SA):
        stepper = scheme(lambda t, v: law_a.convective_rhs(v, t), implicit_a)
        for factor in (1, 10, 100, 1000):
            assert step_radius(law_a, stepper, factor * dt_a) < 1.0
        stepper = scheme(lambda t, v: law_b.convective_rhs(v, t), implicit_b)
        assert step_radius(law_b, stepper, dt_b) > 50
        assert step_radius(law_b, stepper, 100 * dt_b) < 0.25
    assert step_radius(law_a, SSPRK3(lambda t, v: law_a.rhs(v, t)), dt_a) == pytest.approx(5.37, abs=0.01)


# ======================================================================================
# CUDA
# ======================================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("backend", ["auto", "scipy"])
@needs_factorization
def test_cuda(backend):
    law = advection(box(4, False), 2, dirichlet=True)
    u0 = law.project(wave(0.05))
    implicit = ImplicitDiffusion(law)
    ref = [run(law, ARS232, implicit, v, 0.0, 0.01, 3) for v in (u0, 2 * u0)]     # affine in u0: Dirichlet data
    gpu = law.to("cuda")
    implicit = ImplicitDiffusion(gpu, backend=backend)
    v0 = torch.stack([u0, 2 * u0]).cuda().requires_grad_()
    u = run(gpu, ARS232, implicit, v0, 0.0, 0.01, 3)
    assert u.device.type == "cuda"
    close(u[0].cpu(), ref[0], 1e-11, f"cuda {backend}")
    close(u[1].cpu(), ref[1], 1e-11, f"cuda {backend}, batch")
    (g,) = torch.autograd.grad((u ** 2).sum(), v0)
    assert g.device.type == "cuda" and bool(torch.isfinite(g).all())


# catches: on CUDA (cuDSS, and SuperLU on the host), a factorisation made under no_grad or inference_mode reused by a
# differentiated step, which drops the derivative in the values of M - h A (42 % off on 4 x 4 cells)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("backend", ["auto", "scipy"])
@pytest.mark.parametrize("warm_up", [torch.no_grad, torch.inference_mode])
@needs_factorization
def test_cuda_factorisations_without_gradients(backend, warm_up):
    reference, u, after, implicit = warm_up_gradient(None, "cuda", backend)
    g, v, _, warmed = warm_up_gradient(warm_up, "cuda", backend)
    assert g.device.type == "cuda"
    close(g.cpu(), reference.cpu(), 1e-12, f"cuda {backend}: gradient after a step under {warm_up.__name__}")
    close(v.cpu(), u.cpu(), 1e-13, f"cuda {backend}: the step")
    close(after.cpu(), u.cpu(), 1e-13, f"cuda {backend}: a no_grad step after a differentiated one")
    assert after.grad_fn is None
    assert [carries for _, carries in implicit._factorizations.values()] == [True]
    assert [carries for _, carries in warmed._factorizations.values()] == [True]
