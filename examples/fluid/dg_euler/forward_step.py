r"""Mach 3 flow over a forward-facing step: shock capturing by artificial viscosity.

The wind tunnel of Emery (1968) and Woodward and Colella (1984): the channel
``[0, 3] × [0, 1]`` with a step of height 0.2 at ``x = 0.6`` (the block
``[0.6, 3] × [0, 0.2]`` removed), filled at ``t = 0`` with the inflow state
``(ρ, v_1, v_2, p) = (1.4, 3, 0, 1)`` (``γ = 1.4``, Mach 3), which also enters
at ``x = 0``; ``x = 3`` is a supersonic outflow (the exterior state is the
interior one) and every other side is a slip wall (``"wall"``). The bow shock
in front of the step reflects from the upper wall, a Mach stem forms near
``x ≈ 0.6–0.7`` and a contact (slip line) trails from the triple point. The
corner of the step is a singular expansion point; nothing special is done
there (Woodward and Colella reset the entropy near it, which is not
differentiable), so the solution is least accurate next to the corner.

The mesh is built from connectivity: squares of side ``1 / n`` (``n`` a
multiple of 5, so that the step lies on grid lines), each split into two
triangles, minus the step block. ``"DG"`` of degree 1 or 2, HLLC,
:class:`~tensormesh.dg.ArtificialViscosity` with its defaults (density
sensor), :class:`~tensormesh.ode.SSPRK3` with
:meth:`ConservationLaw.time_step` (the artificial viscosity enters the step
bound), run to ``t = 4``.

``run(n, degree)`` returns the final state, the law, the number of steps
and timings; ``--plot path.png`` saves a picture of the density
(matplotlib, the solution evaluated at the nodes of each cell) with
contour lines.

Usage::

    python forward_step.py --n 40 --degree 1                       # CPU, small
    python forward_step.py --n 80 --degree 1 --device cuda --plot forward_step.png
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

from tensormesh import Mesh                                             # noqa: E402
from tensormesh.dg import ArtificialViscosity, CompressibleEuler        # noqa: E402
from tensormesh.ode import SSPRK3                                       # noqa: E402
from tensormesh.space import FunctionSpace                              # noqa: E402

GAMMA = 1.4
INFLOW = (1.4, 3.0, 0.0, 1.0)                                           # rho, v_1, v_2, p
LENGTH, HEIGHT, STEP_X, STEP_H = 3.0, 1.0, 0.6, 0.2


def step_mesh(n: int) -> Mesh:
    r"""Squares of side ``1 / n`` of ``[0, 3] × [0, 1]`` outside the step ``[0.6, 3] × [0, 0.2]``, two triangles each.

    ``n`` must be a multiple of 5 (the step on grid lines); ``float64``.
    """
    if n % 5:
        raise ValueError(f"n must be a multiple of 5 (the step lies on grid lines), got {n}")
    nx, ny = 3 * n, n
    i0, j0 = round(STEP_X * n), round(STEP_H * n)                       # the first column and row outside the step
    keep = np.ones((nx, ny), dtype=bool)
    keep[i0:, :j0] = False
    index = -np.ones((nx + 1, ny + 1), dtype=np.int64)
    used = np.zeros((nx + 1, ny + 1), dtype=bool)
    ii, jj = np.nonzero(keep)
    for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
        used[ii + di, jj + dj] = True
    index[used] = np.arange(int(used.sum()))
    gi, gj = np.nonzero(used)
    points = np.stack([gi / n, gj / n], 1).astype(np.float64)
    a, b = index[ii, jj], index[ii + 1, jj]
    c, d = index[ii, jj + 1], index[ii + 1, jj + 1]
    cells = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]).astype(np.int64)
    return Mesh(meshio.Mesh(points=points, cells=[("triangle", cells)]))


def boundary_groups(mesh) -> dict:
    """``{"inflow": x = 0, "outflow": x = 3, "walls": the others}`` (facet ids)."""
    ent = mesh.entities
    ids = ent.boundary_facets.cpu()
    centre = mesh.points.detach().cpu()[ent.facets[ids].cpu()].mean(1)
    inflow = centre[:, 0].abs() < 1e-9
    outflow = (centre[:, 0] - LENGTH).abs() < 1e-9
    return {"inflow": ids[inflow], "outflow": ids[outflow], "walls": ids[~(inflow | outflow)]}


class StepFlow(CompressibleEuler):
    """:class:`~tensormesh.dg.CompressibleEuler` with a supersonic outflow: the exterior state of ``"outflow"`` is
    the interior state (the numerical flux is then the physical one)."""

    def boundary_state(self, name, u, n, x, t):
        if name == "outflow":
            return u
        return super().boundary_state(name, u, n, x, t)


def inflow_state(dtype=torch.float64, device="cpu") -> torch.Tensor:
    rho, v1, v2, p = INFLOW
    return CompressibleEuler.conservative(torch.tensor(rho, dtype=dtype, device=device),
                                          torch.tensor([v1, v2], dtype=dtype, device=device),
                                          torch.tensor(p, dtype=dtype, device=device), GAMMA)


def initial_state(x: torch.Tensor, n: int, soft_start: float = 0.0) -> torch.Tensor:
    r"""The initial state ``[..., 4]`` at points ``x [..., 2]``: the inflow state everywhere, and with ``soft_start
    > 0`` the velocity in front of the step face (``y < 0.2``) falling linearly to zero over ``soft_start`` cells
    (``soft_start / n``) at the face, density and pressure unchanged."""
    rho, v1, v2, p = INFLOW
    ones = torch.ones(x.shape[:-1], dtype=x.dtype, device=x.device)
    factor = ones
    if soft_start > 0:
        ramp = ((STEP_X - x[..., 0]) * n / soft_start).clamp(0, 1)
        factor = torch.where(x[..., 1] < STEP_H, ramp, ones)
    velocity = torch.stack([v1 * factor, v2 * factor], -1)
    return CompressibleEuler.conservative(rho * ones, velocity, p * ones, GAMMA)


def run(n: int, degree: int, t_end: float = 4.0, cfl: float = 0.5, shock_capturing=None, device="cpu",
        report_every: float = 0.25, soft_start: float = 0.0) -> dict:
    r"""The forward-facing step on ``step_mesh(n)`` with ``"DG"`` of the given degree, to ``t_end``.

    Parameters
    ----------
    shock_capturing : ArtificialViscosity, optional
        Default: :class:`~tensormesh.dg.ArtificialViscosity` with its
        defaults.
    report_every : float
        Prints a line (time, steps, extrema of density and pressure, wall
        time) every ``report_every`` of simulated time.
    soft_start : float
        ``0`` (default): the impulsive start of the classical problem. ``k >
        0``: the initial velocity in front of the step face falls to zero
        over ``k`` cells (:func:`initial_state`).

    Returns
    -------
    dict
        ``{"law", "u"`` (the final state), ``"t"`` (the time reached: less than
        ``t_end`` when a state stops being admissible, which ends the run),
        ``"steps", "cells", "n_dofs", "min_density", "min_pressure"`` (over
        the run, at the quadrature points), ``"seconds"`` (the time loop),
        ``"ms_per_step"}``.
    """
    mesh = step_mesh(n)
    space = FunctionSpace(mesh, "DG", degree)
    free = inflow_state().tolist()                  # numbers: stored as buffers, moved with the law
    av = ArtificialViscosity() if shock_capturing is None else shock_capturing
    law = StepFlow.from_space(space, gamma=GAMMA, riemann="hllc", boundary=boundary_groups(mesh),
                              conditions={"inflow": free, "outflow": free, "walls": "wall"},
                              shock_capturing=av).to(device)
    u = law.project(lambda x: initial_state(x, n, soft_start))
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    ev = law.evaluator

    def extrema(u):                                                     # [4] on the device: no synchronisation
        rho, _, p = CompressibleEuler.primitive(ev.value(u.movedim(-1, -2)).movedim(-3, -1), law.gamma)
        return torch.stack([rho.min(), rho.max(), p.min(), p.max()])
    lows = extrema(u)[[0, 2]]                                           # the smallest density and pressure so far
    t, steps, next_report = 0.0, 0, report_every
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    while t_end - t > 1e-12 * t_end:
        dt = float(law.time_step(u, t, cfl))
        if not (math.isfinite(dt) and dt > 0):                         # a state that is not admissible (NaN speeds)
            print(f"  broke down at t = {t:.4f} after {steps} steps (time step {dt})", flush=True)
            break
        dt = min(dt, t_end - t)
        u = stepper.step(t, u, dt)
        t += dt
        steps += 1
        now = extrema(u)
        lows = torch.minimum(lows, now[[0, 2]])
        if t >= next_report - 1e-12 or t_end - t <= 1e-12 * t_end:
            r0, r1, p0, p1 = now.tolist()
            print(f"  t = {t:6.3f}  steps {steps:7d}  dt {dt:.2e}  rho [{r0:.3f}, {r1:.3f}]  p [{p0:.3f}, {p1:.3f}]  "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)
            next_report += report_every
            if not all(math.isfinite(v) for v in (r0, r1, p0, p1)):
                break
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    lo_rho, lo_p = lows.tolist()
    return {"law": law, "u": u, "t": t, "steps": steps, "cells": space.cell_dofs.shape[0], "n_dofs": law.n_dofs,
            "min_density": lo_rho, "min_pressure": lo_p, "seconds": seconds,
            "ms_per_step": 1000 * seconds / max(steps, 1)}


def nodal_values(law, u: torch.Tensor):
    r"""``(points [3 S E, 2], triangles [S E, 3], density [3 S E])``: the density at the nodes of a sub-triangulation
    of every cell (``S = p²`` sub-triangles of the nodal lattice of degree ``p``), cell by cell (discontinuous)."""
    p = max(1, law.degree)
    lattice = [(i / p, j / p) for j in range(p + 1) for i in range(p + 1 - j)]
    where = {node: k for k, node in enumerate(lattice)}
    subs = []
    for j in range(p):
        for i in range(p - j):
            subs.append([where[i / p, j / p], where[(i + 1) / p, j / p], where[i / p, (j + 1) / p]])
            if i + j < p - 1:
                subs.append([where[(i + 1) / p, j / p], where[(i + 1) / p, (j + 1) / p], where[i / p, (j + 1) / p]])
    ref = torch.tensor(lattice, dtype=torch.float64)
    space = law.space
    table = space.tabulate(ref)["value"].to(u.device, u.dtype)                         # [E, P, nb]
    U = u[space.cell_dofs.to(u.device)]                                               # [E, nb, C]
    values = torch.einsum("epi,eic->epc", table, U)                                   # [E, P, C]
    rho = values[..., 0].detach().cpu().numpy()
    corners = law.mesh.points.detach().cpu().numpy()[law.mesh.elements().cpu().numpy()[:, :3]]   # [E, 3, 2]
    lam = np.array([[1 - a - b, a, b] for a, b in lattice])                            # barycentric weights
    xy = np.einsum("pk,ekd->epd", lam, corners)                                       # [E, P, 2]
    E, P = rho.shape
    tris = (np.arange(E)[:, None, None] * P + np.array(subs)[None]).reshape(-1, 3)
    return xy.reshape(-1, 2), tris, rho.reshape(-1)


def plot_density(law, u: torch.Tensor, path: str, title: str = "") -> None:
    """Save the density (Gouraud-shaded per cell) with 30 contour lines of the cell means, as in Woodward and
    Colella."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    xy, tris, rho = nodal_values(law, u)
    fig, ax = plt.subplots(figsize=(12, 4.4), dpi=150)
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
    image = ax.tripcolor(tri, rho, shading="gouraud", cmap="viridis")
    # contours of a continuous field: the cell means interpolated at the vertices of the mesh
    mesh = law.mesh
    points = mesh.points.detach().cpu().numpy()
    elements = mesh.elements().cpu().numpy()[:, :3]
    means = rho.reshape(elements.shape[0], -1).mean(1)
    acc = np.zeros(points.shape[0])
    count = np.zeros(points.shape[0])
    np.add.at(acc, elements.ravel(), np.repeat(means, 3))
    np.add.at(count, elements.ravel(), 1)
    ax.tricontour(mtri.Triangulation(points[:, 0], points[:, 1], elements), acc / np.maximum(count, 1),
                  levels=np.linspace(0.2568, 6.067, 30), colors="k", linewidths=0.35)
    ax.set_aspect("equal")
    ax.set_xlim(0, LENGTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="density")
    fig.tight_layout()
    if os.path.exists(path):
        os.remove(path)                                                                # no stale tail of an old file
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=40, help="cells per unit length (a multiple of 5)")
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--t-end", type=float, default=4.0)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plot", default=None, help="save a density picture to this path")
    parser.add_argument("--soft-start", type=float, default=0.0,
                        help="cells over which the initial velocity falls to zero at the step face (0: impulsive)")
    args = parser.parse_args()
    print(f"forward-facing step, Mach 3, gamma = {GAMMA}, n = {args.n}, degree {args.degree}, t_end = {args.t_end}, "
          f"HLLC, SSPRK3, cfl {args.cfl}, ArtificialViscosity defaults, soft start {args.soft_start}, {args.device}")
    out = run(args.n, args.degree, t_end=args.t_end, cfl=args.cfl, device=args.device, soft_start=args.soft_start)
    done = args.t_end - out["t"] <= 1e-9 * args.t_end and out["min_density"] > 0 and out["min_pressure"] > 0
    print(f"{'reached' if done else 'did not reach'} t = {args.t_end}: cells {out['cells']}, dofs {out['n_dofs']}, "
          f"steps {out['steps']}, {out['seconds']:.0f} s ({out['ms_per_step']:.1f} ms per step), min density "
          f"{out['min_density']:.4f}, min pressure {out['min_pressure']:.4f}")
    if args.plot and done:
        plot_density(out["law"], out["u"], args.plot,
                     title=f"density at t = {out['t']:.2f}, DG p = {args.degree}, h = 1/{args.n} "
                           f"({out['cells']} triangles), artificial viscosity")
        print(f"saved {args.plot}")
    if not done:
        sys.exit(1)


if __name__ == "__main__":
    main()
