r"""The Taylor–Green vortex: discontinuous Galerkin for the compressible Navier–Stokes equations.

The periodic box ``[−π, π]³`` (``L = 1``), ``ρ_0 = V_0 = 1``, ``γ = 1.4``,
``Pr = 0.71``, zero bulk viscosity, ``μ = 1 / Re`` (``Re = 1600`` by default),
the gas constant 1 and the initial state

.. math::

    v = (\sin x \cos y \cos z,\ -\cos x \sin y \cos z,\ 0), \qquad
    p = p_0 + \tfrac{1}{16} (\cos 2x + \cos 2y)(\cos 2z + 2), \qquad
    \rho = p / T_0,

with the uniform temperature ``T_0 = p_0 = 1 / (γ M_0²)`` and ``M_0 = 0.1``
(the case of the high-order CFD workshops). ``run(n, degree)`` meshes the box
with ``n³`` cubes of six tetrahedra each (built from connectivity, made
periodic in the three directions), projects the initial state onto the
``"DG"`` space of the given degree, steps with
:class:`~tensormesh.ode.SSPRK3` and
:meth:`~tensormesh.dg.ConservationLaw.time_step` to ``t_end`` and records, at
the start, every ``every`` steps and at the end, the kinetic energy
``E_k = (1/|Ω|) ∫ ρ |v|² / 2`` and the dissipation rate
``ε = (1/|Ω|) ∫ τ : ∇v = (2 μ / |Ω|) ∫ S^d : S^d``, with ``∇v`` from
:meth:`~tensormesh.dg.ConservationLaw.lifted_gradient` (the broken gradient
alone underestimates it). For a resolved flow ``ε ≈ −dE_k/dt`` up to the
pressure–dilatation term, of order ``M_0²``; an under-resolved run loses
kinetic energy faster than ``ε`` through its numerical fluxes. The README
states the resolutions it was run at.

Usage::

    python taylor_green.py --n 8 --degree 2 --device cuda
"""
import argparse
import math
import os
import sys
import time

import meshio
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from tensormesh import Mesh                                  # noqa: E402
from tensormesh.dg import CompressibleNavierStokes           # noqa: E402
from tensormesh.ode import SSPRK3                            # noqa: E402
from tensormesh.space import FunctionSpace                   # noqa: E402

GAMMA, PRANDTL, MACH = 1.4, 0.71, 0.1
P0 = 1.0 / (GAMMA * MACH ** 2)
T0 = P0                                                      # gas constant 1, rho_0 = 1


def initial_state(x: torch.Tensor) -> torch.Tensor:
    r"""The conservative initial state ``[..., 5]`` at the points ``x [..., 3]``."""
    s, c = torch.sin(x), torch.cos(x)
    v = torch.stack([s[..., 0] * c[..., 1] * c[..., 2], -c[..., 0] * s[..., 1] * c[..., 2],
                     torch.zeros_like(x[..., 0])], -1)
    p = P0 + (torch.cos(2 * x[..., 0]) + torch.cos(2 * x[..., 1])) * (torch.cos(2 * x[..., 2]) + 2) / 16
    return CompressibleNavierStokes.conservative(p / T0, v, p, GAMMA)


def box_mesh(n: int) -> Mesh:
    r"""``n³`` cubes covering ``[−π, π]³``, six tetrahedra each (Kuhn), periodic in the three directions."""
    s = np.linspace(-math.pi, math.pi, n + 1)
    X, Y, Z = np.meshgrid(s, s, s, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    base = idx[:-1, :-1, :-1].ravel()
    stride = np.array([(n + 1) ** 2, n + 1, 1])
    cells = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        v = base.copy()
        tet = [v]
        for ax in perm:
            v = v + stride[ax]
            tet.append(v)
        cells.append(np.stack(tet, 1))
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", np.concatenate(cells).astype(np.int64))]))
    period = 2 * math.pi
    return mesh.make_periodic([period, 0.0, 0.0], [0.0, period, 0.0], [0.0, 0.0, period])


def diagnostics(law, u: torch.Tensor, volume: float):
    r"""``(E_k, ε)`` per unit volume of the state ``u [n_dofs, 5]``, ``ε`` from the lifted gradient."""
    NS = CompressibleNavierStokes
    ev = law.evaluator
    uq = ev.value(u.movedim(-1, -2)).movedim(-3, -1)                          # [E, Q, 5]
    rho, v, _ = NS.primitive(uq, GAMMA)
    kinetic = (0.5 * rho * (v * v).sum(-1) * ev.JxW).sum() / volume
    g = law.lifted_gradient(u)                                                # [E, Q, 5, 3]
    tau = NS.stress(uq, g, law.mu)
    grad_v = (g[..., 1:-1, :] - v[..., :, None] * g[..., 0, None, :]) / rho[..., None, None]
    dissipation = ((tau * grad_v).sum((-2, -1)) * ev.JxW).sum() / volume
    return kinetic, dissipation


def run(n: int, degree: int, reynolds: float = 1600.0, t_end: float = 20.0, cfl: float = 0.5, device="cpu",
        every: int = 10) -> dict:
    r"""The vortex on ``n³`` cubes at the given degree.

    Returns ``{"t", "kinetic_energy", "dissipation", "steps", "n_dofs"}``:
    the histories (``float64`` tensors on the CPU, at the start, every
    ``every`` steps and at the end), the number of time steps and the number
    of DOFs per component. ``t_end=0`` gives the initial values and no step.
    The last step ends at ``t_end``: a remainder shorter than a tenth of a
    step is merged into it (a last step of at most 1.1 times the step of
    ``time_step``), so the histories never end with a sliver of a step, which
    would amplify round-off in a derivative of ``E_k``.
    """
    device = torch.device(device)
    V = FunctionSpace(box_mesh(n), "DG", degree)
    law = CompressibleNavierStokes.from_space(V, mu=1.0 / reynolds, gamma=GAMMA, prandtl=PRANDTL,
                                              gas_constant=1.0).to(device)
    volume = (2 * math.pi) ** 3
    u = law.project(initial_state)
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    times, kinetic, dissipation = [], [], []

    def record(t, u):
        k, e = diagnostics(law, u, volume)
        times.append(t)
        kinetic.append(float(k))
        dissipation.append(float(e))

    t, steps = 0.0, 0
    with torch.no_grad():
        record(t, u)
        while t < t_end * (1 - 1e-12):
            dt = float(law.time_step(u, t, cfl=cfl))
            if t + 1.1 * dt >= t_end:                                         # the last step, sliver merged
                dt = t_end - t
            u = stepper.step(t, u, dt)
            t += dt
            steps += 1
            if steps % every == 0 or t >= t_end * (1 - 1e-12):
                record(t, u)

    def history(values):
        return torch.tensor(values, dtype=torch.float64, device="cpu")
    return {"t": history(times), "kinetic_energy": history(kinetic), "dissipation": history(dissipation),
            "steps": steps, "n_dofs": V.n_dofs}


def main(n=4, degree=2, reynolds=1600.0, t_end=20.0, device="cpu"):
    start = time.perf_counter()
    out = run(n, degree, reynolds, t_end, device=device, every=50)
    t, k, e = out["t"], out["kinetic_energy"], out["dissipation"]
    rate = -torch.gradient(k, spacing=(t,))[0] if len(t) > 1 else torch.zeros_like(k)
    print(f"Taylor-Green vortex, Re = {reynolds}, n = {n}, p = {degree}: {out['n_dofs']} DOFs per component, "
          f"{out['steps']} steps, {time.perf_counter() - start:.1f} s")
    print("     t      E_k        eps     -dE_k/dt")
    for i in range(0, len(t), max(1, len(t) // 20)):
        print(f"{float(t[i]):6.2f}  {float(k[i]):.6f}  {float(e[i]):.6f}  {float(rate[i]):.6f}")
    peak = int(torch.argmax(e))
    print(f"peak dissipation {float(e[peak]):.5f} at t = {float(t[peak]):.2f}; peak -dE_k/dt "
          f"{float(rate.max()):.5f} at t = {float(t[int(torch.argmax(rate))]):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--reynolds", type=float, default=1600.0)
    parser.add_argument("--t-end", type=float, default=20.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    main(args.n, args.degree, args.reynolds, args.t_end, args.device)
