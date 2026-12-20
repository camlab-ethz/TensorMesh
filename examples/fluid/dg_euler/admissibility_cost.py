r"""What the admissibility check and the positivity limiter cost: a step of SSPRK3 with and without them.

The check (:meth:`ConservationLaw.check_admissible
<tensormesh.dg.ConservationLaw.check_admissible>`) evaluates the density and
the pressure at every point the residual evaluates: the cell quadrature
points, both sides of every interior facet, the interior side of every
boundary facet and the exterior states. It runs

* in :meth:`ConservationLaw.time_step <tensormesh.dg.ConservationLaw.time_step>`
  of a compressible law, by default, on the states that the step evaluates
  for its wave speeds anyway (``check=False`` turns it off), and
* as the stage hook :class:`~tensormesh.dg.AdmissibilityCheck` of an
  integrator, on every stage value (three checks per step of
  :class:`~tensormesh.ode.SSPRK3`: the state at the start of a step is the new
  state of the step before, checked already).

This script times, per case (dimension, degree, shock capturing), the
residual ``rhs``, one ``check_admissible``, ``time_step`` with and without
its check, and a whole step (``time_step`` and an SSPRK3 step) without any
check, with the check of ``time_step`` (the default) and with the stage hook
as well; it prints the medians and the overheads relative to the step
without any check. On triangles also one call of
:meth:`PositivityLimiter.limit <tensormesh.dg.PositivityLimiter.limit>` and
a step with :class:`~tensormesh.dg.PositivityLimiter` as the stage hook,
without and with its check, of the length ``min(law.time_step,
limiter.time_step)`` (the limiter evaluates the state at its points and
computes its scaling on every cell, limited or not, so its cost does not
depend on the state). The state is the isentropic vortex of Shu (a smooth
admissible state), on the unit square (``n x n`` squares, two triangles
each) or the unit cube (``n^3`` cubes, six tetrahedra each) with slip walls,
``float64``.

Usage::

    python admissibility_cost.py                     # CPU
    python admissibility_cost.py --device cuda
    python admissibility_cost.py --degrees 1 2 --repeat 20
"""
import argparse
import itertools
import math
import os
import statistics
import sys
import time

import meshio
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from tensormesh import Mesh                                                      # noqa: E402
from tensormesh.dg import (AdmissibilityCheck, ArtificialViscosity, CompressibleEuler,  # noqa: E402
                           PositivityLimiter)
from tensormesh.ode import SSPRK3                                                # noqa: E402
from tensormesh.space import FunctionSpace                                       # noqa: E402

GAMMA = 1.4


def square(n: int) -> Mesh:
    """The unit square as ``n x n`` squares, two triangles each."""
    X, Y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], 1)
    cells = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            cells += [[a, a + n + 1, a + n + 2], [a, a + n + 2, a + 1]]
    return Mesh(meshio.Mesh(points=points, cells=[("triangle", np.array(cells, dtype=np.int64))]))


def cube(n: int) -> Mesh:
    """The unit cube as ``n^3`` cubes, six tetrahedra each (around the main diagonal)."""
    g = np.linspace(0, 1, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def v(i, j, k):
        return (i * (n + 1) + j) * (n + 1) + k
    cells = []
    for i, j, k in itertools.product(range(n), repeat=3):
        corner = [v(i + a, j + b, k + c) for a, b, c in itertools.product((0, 1), repeat=3)]
        for perm in itertools.permutations(range(3)):                  # the Kuhn tetrahedra
            path, step = [0], [0, 0, 0]
            for axis in perm:
                step[axis] = 1
                path.append(step[0] * 4 + step[1] * 2 + step[2])
            cells.append([corner[p] for p in path])
    return Mesh(meshio.Mesh(points=points, cells=[("tetra", np.array(cells, dtype=np.int64))]))


def vortex(x: torch.Tensor) -> torch.Tensor:
    """The isentropic vortex (strength 5, centred at 0.5) on a uniform flow (1, 1, ...) of the first two
    coordinates: a smooth admissible state."""
    r2 = ((x[..., :2] - 0.5) ** 2).sum(-1) / 0.1 ** 2
    beta = 5.0 / 10
    du = beta / (2 * math.pi) * torch.exp(0.5 * (1 - r2))
    T = 1 - (GAMMA - 1) * beta ** 2 / (8 * GAMMA * math.pi ** 2) * torch.exp(1 - r2)
    rho = T ** (1 / (GAMMA - 1))
    v = torch.zeros_like(x)
    v[..., 0] = 0.3 - du * (x[..., 1] - 0.5) / 0.1
    v[..., 1] = 0.3 + du * (x[..., 0] - 0.5) / 0.1
    return CompressibleEuler.conservative(rho, v, rho ** GAMMA, GAMMA)


def median_time(fn, repeat: int, device: str) -> float:
    """The median wall time of ``fn()`` over ``repeat`` calls (after two warm-up calls), in milliseconds."""
    for _ in range(2):
        fn()
    times = []
    for _ in range(repeat):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


def case(dim: int, n: int, degree: int, av: bool, repeat: int, device: str) -> dict:
    mesh = square(n) if dim == 2 else cube(n)
    space = FunctionSpace(mesh, "DG", degree)
    law = CompressibleEuler.from_space(space, gamma=GAMMA, riemann="hllc", conditions={"boundary": "wall"},
                                       shock_capturing=ArtificialViscosity() if av else None).to(device)
    u = law.project(vortex)
    t = 0.0
    dt = float(law.time_step(u, t))
    plain = SSPRK3(lambda t, u: law.rhs(u, t))
    check = AdmissibilityCheck(law)
    hooked = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=check)
    state = {"u": u}

    def hooked_step():                                   # from the new state of the step before: checked already
        state["u"] = hooked.step(t, state["u"], float(law.time_step(state["u"], t)))
    out = {"dim": dim, "n": n, "cells": int(mesh.elements().shape[0]), "degree": degree, "av": av,
           "dofs": int(law.n_dofs),
           "rhs": median_time(lambda: law.rhs(u, t), repeat, device),
           "check": median_time(lambda: law.check_admissible(u, t), repeat, device),
           "time_step": median_time(lambda: law.time_step(u, t), repeat, device),
           "time_step_unchecked": median_time(lambda: law.time_step(u, t, check=False), repeat, device),
           "step_unchecked": median_time(lambda: plain.step(t, u, float(law.time_step(u, t, check=False))),
                                         repeat, device),
           "step_time_step_check": median_time(lambda: plain.step(t, u, float(law.time_step(u, t))), repeat,
                                               device),
           "step_hook": median_time(hooked_step, repeat, device)}
    if dim == 2:                                         # the limiter: triangles only
        bare = PositivityLimiter(law)
        out["limit"] = median_time(lambda: bare.limit(u, t), repeat, device)
        for name, limiter in (("step_limiter", PositivityLimiter(law)),
                              ("step_limiter_check", PositivityLimiter(law, check=True))):
            stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=limiter)
            state[name] = limiter(t, u)

            def limited_step(name=name, limiter=limiter, stepper=stepper):
                v = state[name]
                state[name] = stepper.step(t, v, min(float(law.time_step(v, t)), float(limiter.time_step(v, t))))
            out[name] = median_time(limited_step, repeat, device)
    assert dt > 0
    return out


def main(dims=(2, 3), degrees=(1, 2, 3), sizes=None, repeat=10, device="cpu") -> None:
    sizes = sizes or {2: 32, 3: 6}
    print(f"torch {torch.__version__}, {device}" + (f" ({torch.cuda.get_device_name()})" if device.startswith("cuda")
                                                     else f", {torch.get_num_threads()} threads") + ", float64")
    print("| D | cells | p | AV | DOFs | rhs (ms) | check (ms) | time_step: unchecked / checked (ms) | "
          "step: unchecked / time_step check / + stage hook (ms) | overhead: time_step check / + hook | "
          "limit (ms) | step + limiter: without / with check (ms) | overhead: limiter / + check |")
    print("|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dim, degree, av in itertools.product(dims, degrees, (False, True)):
        r = case(dim, sizes[dim], degree, av, repeat, device)
        base = r["step_unchecked"]
        line = (f"| {dim} | {r['cells']} | {degree} | {'yes' if av else 'no'} | {r['dofs']} | {r['rhs']:.2f} | "
                f"{r['check']:.2f} | {r['time_step_unchecked']:.2f} / {r['time_step']:.2f} | "
                f"{base:.2f} / {r['step_time_step_check']:.2f} / {r['step_hook']:.2f} | "
                f"{100 * (r['step_time_step_check'] / base - 1):+.1f} % / {100 * (r['step_hook'] / base - 1):+.1f} % |")
        if dim == 2:
            line += (f" {r['limit']:.2f} | {r['step_limiter']:.2f} / {r['step_limiter_check']:.2f} | "
                     f"{100 * (r['step_limiter'] / base - 1):+.1f} % / "
                     f"{100 * (r['step_limiter_check'] / base - 1):+.1f} % |")
        else:
            line += " | | |"
        print(line, flush=True)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--n2", type=int, default=32, help="squares per side of the unit square")
    parser.add_argument("--n3", type=int, default=6, help="cubes per side of the unit cube")
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    main(dims=tuple(args.dims), degrees=tuple(args.degrees), sizes={2: args.n2, 3: args.n3}, repeat=args.repeat,
         device=args.device)
