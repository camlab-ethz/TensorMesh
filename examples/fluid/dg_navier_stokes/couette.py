r"""Compressible Couette flow: discontinuous Galerkin for the compressible Navier–Stokes equations.

A plane channel ``0 <= y <= H`` between two isothermal no-slip walls at the
temperature ``T_w``, the lower one at rest and the upper one moving at
``U_w``, periodic in ``x``, with constant viscosity and Prandtl number and no
pressure gradient. The steady exact solution is

.. math::

    v_1 = U_w \frac{y}{H}, \qquad v_2 = 0, \qquad p = p_c, \qquad
    T = T_w + \frac{\mathrm{Pr}\,U_w^2}{2 c_p} \frac{y}{H}\Big(1 - \frac{y}{H}\Big), \qquad
    \rho = \frac{p_c}{R T},

with ``c_p = γ R / (γ − 1)`` (the energy balance ``κ T'' + μ (v_1')² = 0``).
Parameters: ``H = 1``, ``R = 1``, ``p_c = T_w = 1``, ``γ = 1.4``,
``Pr = 0.72``, the wall Mach number ``M_w = U_w / sqrt(γ R T_w) = 0.4`` and
the Reynolds number ``Re = ρ U_w H / μ = 3`` (so ``μ = U_w / 3``); the
diffusive time is ``τ_d = H² / μ``.

The mesh is a strip of ``3 × n`` squares of side ``1 / n`` (three across the
periodic direction ``x``), each split into two triangles, built from
connectivity in ``float64`` and made periodic in ``x``
(``mesh.make_periodic([3 / n, 0])``): the only boundary facets are the two
walls, one group each (``CompressibleNavierStokes.wall``).

``run(n, degree)`` projects the exact solution onto the ``"DG"`` space of the
given degree (with the streamwise velocity perturbed by ``perturbation · U_w ·
sin(π y / H)`` at the exact density and pressure, the energy recomputed, so
that the total mass is the exact one), steps with
:class:`~tensormesh.ode.SSPRK3` and
:meth:`~tensormesh.dg.ConservationLaw.time_step` to ``t_end`` (``0.25 τ_d``
by default, the last step shortened to end there) and returns the ``L2``
errors of the four conserved variables against the exact solution per unit
area, ``‖u_h − u‖_{L2(Ω_n)} / sqrt(|Ω_n|)`` (the root mean square over the
strip, whose area ``3 H / n`` shrinks with ``n``). ``main()`` prints the
errors and the observed orders for two meshes (the expected order is
``degree + 1``) and the relaxation of a perturbation, measured on the
difference of the states of a perturbed and an unperturbed run.

Usage::

    python couette.py               # CPU
    python couette.py --device cuda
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

GAMMA, PRANDTL, GAS_CONSTANT = 1.4, 0.72, 1.0
P_C = T_W = H = 1.0
MACH_WALL, REYNOLDS = 0.4, 3.0
U_W = MACH_WALL * math.sqrt(GAMMA * GAS_CONSTANT * T_W)
MU = U_W * H / REYNOLDS
C_P = GAMMA * GAS_CONSTANT / (GAMMA - 1)
TAU_D = H * H / MU
CELLS_ACROSS = 3                                             # squares across the periodic direction


def exact(x: torch.Tensor, perturbation: float = 0.0) -> torch.Tensor:
    r"""The conservative state ``[..., 4]`` at the points ``x [..., 2]`` (``v_1`` optionally perturbed)."""
    eta = x[..., 1] / H
    T = T_W + PRANDTL * U_W ** 2 / (2 * C_P) * eta * (1 - eta)
    rho = P_C / (GAS_CONSTANT * T)
    v1 = U_W * eta + perturbation * U_W * torch.sin(math.pi * eta)
    v = torch.stack([v1, torch.zeros_like(v1)], -1)
    return CompressibleNavierStokes.conservative(rho, v, torch.full_like(rho, P_C), GAMMA)


def strip_mesh(n: int) -> Mesh:
    r"""``3 × n`` squares of side ``1 / n`` covering ``[0, 3/n] × [0, H]``, two triangles each, periodic in ``x``."""
    nx, ny = CELLS_ACROSS, n
    xs = np.linspace(0.0, nx / n, nx + 1)
    ys = np.linspace(0.0, H, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a = (i * (ny + 1) + j).ravel()
    b, c, d = a + (ny + 1), a + 1, a + (ny + 1) + 1
    cells = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]).astype(np.int64)
    mesh = Mesh(meshio.Mesh(points=points.astype(np.float64), cells=[("triangle", cells)]))
    return mesh.make_periodic([nx / n, 0.0])


def strip_area(n: int) -> float:
    r"""``|Ω_n| = 3 H / n``, the area of :func:`strip_mesh` ``(n)``."""
    return CELLS_ACROSS / n * H


def _simulate(n: int, degree: int, t_end: float, perturbation: float, cfl: float, device):
    r"""The law, the state at ``t_end`` and the number of steps of the run behind :func:`run`."""
    NS = CompressibleNavierStokes
    mesh = strip_mesh(n)
    V = FunctionSpace(mesh, "DG", degree)
    facets = mesh.entities.boundary_facets                        # the two walls (x is periodic)
    y = V.trace(facets, 1).x[:, 0, 1]                             # the y of each wall facet
    law = NS.from_space(V, mu=MU, gamma=GAMMA, prandtl=PRANDTL, gas_constant=GAS_CONSTANT,
                        boundary={"bottom": facets[y < 0.5 * H], "top": facets[y >= 0.5 * H]},
                        conditions={"bottom": NS.wall(temperature=T_W),
                                    "top": NS.wall(velocity=[U_W, 0.0], temperature=T_W)}).to(torch.device(device))
    u = law.project(lambda x: exact(x, perturbation))
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    t, steps = 0.0, 0
    while t < t_end * (1 - 1e-12):
        dt = min(float(law.time_step(u, t, cfl=cfl)), t_end - t)
        u = stepper.step(t, u, dt)
        t += dt
        steps += 1
    return law, u, steps


def _per_unit_area(law, u: torch.Tensor, n: int, fn) -> torch.Tensor:
    r"""``‖u_h − fn‖_{L2(Ω_n)} / sqrt(|Ω_n|)`` per component, ``float64`` on the CPU."""
    return (law.error(u, fn) / math.sqrt(strip_area(n))).to(device="cpu", dtype=torch.float64)


def run(n: int, degree: int, t_end=None, perturbation: float = 0.0, cfl: float = 0.5, device="cpu") -> dict:
    r"""Couette flow on ``3 × n`` squares at the given degree.

    Returns ``{"error": tensor [4], "steps": int, "n_dofs": int, "t_end":
    float}``: the ``L2`` errors of ``(ρ, ρ v_1, ρ v_2, E)`` at ``t_end`` per
    unit area, ``‖u_h − u‖_{L2(Ω_n)} / sqrt(|Ω_n|)`` (the root mean square
    over the strip, ``float64`` on the CPU: the area ``|Ω_n| = 3 H / n`` of the
    strip shrinks with ``n``, and the plain norm would add ``1/2`` to the
    observed orders), the number of time steps, the number of DOFs per
    component and the final time. ``t_end=None`` means ``0.25 τ_d``;
    ``t_end=0`` gives the error of the projected (perturbed) solution and no
    step.
    """
    t_end = 0.25 * TAU_D if t_end is None else float(t_end)
    law, u, steps = _simulate(n, degree, t_end, perturbation, cfl, device)
    return {"error": _per_unit_area(law, u, n, exact), "steps": steps, "n_dofs": law.space.n_dofs, "t_end": t_end}


def main(meshes=(2, 4), degrees=(1, 2), device="cpu"):
    print(f"Couette flow: M_w = {MACH_WALL}, Re = {REYNOLDS}, Pr = {PRANDTL}, tau_d = {TAU_D:.4f}; "
          f"L2 errors per unit area of (rho, rho v1, rho v2, E) at t = 0.25 tau_d")
    for degree in degrees:
        results = []
        for n in meshes:
            start = time.perf_counter()
            out = run(n, degree, device=device)
            results.append(out)
            print(f"p={degree} n={n} ({out['n_dofs']} DOFs, {out['steps']} steps, "
                  f"{time.perf_counter() - start:.1f} s): {['%.3e' % e for e in out['error'].tolist()]}")
        ratio = results[0]["error"] / results[1]["error"]
        scale = math.log(meshes[1] / meshes[0])
        orders = torch.log(ratio) / scale
        norm = math.log(float(results[0]["error"].norm() / results[1]["error"].norm())) / scale
        print(f"p={degree}: observed order {norm:.2f} for the norm of the four errors, "
              f"{['%.2f' % o for o in orders.tolist()]} per component (expected {degree + 1})")
    # relaxation (7.2 a): the difference of the states of a perturbed and an unperturbed run
    n, zero = 2, lambda x: torch.zeros(x.shape[:-1] + (4,), dtype=x.dtype, device=x.device)
    runs = {(t, delta): _simulate(n, 1, t, delta, 0.5, device) for t in (0.0, 0.5 * TAU_D) for delta in (0.0, 0.1)}
    law = runs[0.0, 0.0][0]
    before = _per_unit_area(law, runs[0.0, 0.1][1] - runs[0.0, 0.0][1], n, zero).norm()
    after = _per_unit_area(law, runs[0.5 * TAU_D, 0.1][1] - runs[0.5 * TAU_D, 0.0][1], n, zero).norm()
    error = {key: _per_unit_area(law, u, n, exact).norm() for key, (_, u, _) in runs.items()}
    print(f"relaxation (p=1, n=2, v1 perturbed by 0.1 U_w sin(pi y / H)): ||u_pert - u_unpert|| per unit area "
          f"{float(before):.3e} at t = 0 and {float(after):.3e} at t = 0.5 tau_d ({runs[0.5 * TAU_D, 0.1][2]} steps), "
          f"a factor {float(before / after):.0f}; errors per unit area {float(error[0.0, 0.1]):.3e} -> "
          f"{float(error[0.5 * TAU_D, 0.1]):.3e} (perturbed), {float(error[0.0, 0.0]):.3e} -> "
          f"{float(error[0.5 * TAU_D, 0.0]):.3e} (unperturbed)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    main(device=args.device)
