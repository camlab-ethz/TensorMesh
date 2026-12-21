r"""Conservation: the integral of the solution of advection–diffusion on the periodic square under IMEX steps.

On a periodic mesh the residual of every cell sums to zero over the mesh, so
the integral ``∫ u`` is invariant under the semidiscrete system; the explicit
stages conserve it up to round-off, and so does the implicit solve
``(M − hA) δ = h R_d(r)``: the constant test function annihilates ``A`` and
``R_d``, so ``∫ δ = 0`` up to the backward error of the solve.
:class:`~tensormesh.dg.ImplicitDiffusion` solves directly (SuperLU on the CPU,
cuDSS or SuperLU on the host for CUDA), so the integral is kept to round-off,
not to a solver tolerance.

The state is ``1 + exp(−20 |x − (0.4, 0.4)|²)`` (``∫ u ≈ 1.157``), ``n = 16``,
``p = 3``, ``ν = 0.01``; every scheme takes ``--steps`` steps of the
convective bound (``cfl = 0.5``; about nine times the explicit step) and
SSPRK3 runs to the same time at its own step. Printed: the largest relative
change of the integral over all steps, ``max_k |∫u_k − ∫u_0| / |∫u_0|``, and
that change in units of the machine epsilon.

Usage::

    python conservation.py
    python conservation.py --device cuda --steps 200
"""
import argparse
import math
import warnings

import torch

import common as C


def drift(law, stepper, u0, dt, steps):
    total = law.integral(u0)
    worst, u = 0.0, u0
    for i in range(steps):
        u = stepper.step(i * dt, u, dt)
        worst = max(worst, float(((law.integral(u) - total).abs() / total.abs()).max()))
    return worst, float((u - u0).abs().max())


def main(n=16, degree=3, nu=0.01, steps=400, device="cpu"):
    torch.set_default_dtype(torch.float64)
    law = C.make_law(n, degree, nu, device=device)
    u0 = law.project(lambda x: 1.0 + torch.exp(-20 * ((x - 0.4) ** 2).sum(-1)))
    dt = float(law.convective_time_step(u0))
    dt_e = float(law.time_step(u0))
    eps = torch.finfo(u0.dtype).eps
    implicit = C.ImplicitDiffusion(law)
    print(f"n = {n}, p = {degree}, nu = {nu}, {law.n_dofs} DOFs, {device}; integral {float(law.integral(u0)):.6f}; "
          f"IMEX step {dt:.3e} = {dt / dt_e:.1f} x the explicit step, {steps} steps")
    for name, scheme in C.SCHEMES.items():
        worst, moved = drift(law, scheme(lambda t, v: law.convective_rhs(v, t), implicit), u0, dt, steps)
        print(f"   {name:10s} max relative change {worst:.2e} = {worst / eps:6.1f} eps (max |u - u0| = {moved:.2f})")
    explicit_steps = math.ceil(steps * dt / dt_e)
    worst, moved = drift(law, C.SSPRK3(lambda t, v: law.rhs(v, t)), u0, steps * dt / explicit_steps, explicit_steps)
    print(f"   {'SSPRK3':10s} max relative change {worst:.2e} = {worst / eps:6.1f} eps ({explicit_steps} steps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    main(steps=args.steps, device=args.device)
