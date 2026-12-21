r"""The Mach 3 forward-facing step of Woodward and Colella with the positivity limiter.

The wind tunnel of Woodward and Colella (*The numerical simulation of
two-dimensional fluid flow with strong shocks*, J. Comput. Phys. 54 (1984)
115–173): ``[0, 3] × [0, 1]`` with a step of height 0.2 from ``x = 0.6`` to
the end, filled at ``t = 0`` with the uniform flow ``(ρ, v, p) = (1.4, (3, 0),
1)`` of Mach 3 (``γ = 1.4``, sound speed 1), which also enters at the left
end. The right end above the step is an outflow (the exterior state is the
interior state, and that of a wall at points of backflow, see
:class:`StepFlow`), the other sides reflect (``"wall"``). A bow shock
forms in front of the step, reflects off the top wall and the top of the
step, and a Mach stem grows on the top wall; Woodward and Colella show the
flow at ``t = 4``. The corner of the step is a singular point of the
expansion around it, and the stagnation corner, where the bottom wall meets
the face of the step, is compressed by the impulsive start. The corner of
the step is not treated specially here (Woodward and Colella modify the
scheme near it to suppress the spurious entropy layer that grows along the
top of the step).

The mesh: squares of side ``1 / n`` (``n`` a multiple of 5), each split into
two triangles along its ``(1, 1)`` diagonal, built from connectivity.
``"DG"`` of degree ``p``, :class:`~tensormesh.ode.SSPRK3` with
:meth:`ConservationLaw.time_step` at ``cfl = 0.5``, HLLC
(``riemann="rusanov"``: the Rusanov flux) and
:class:`~tensormesh.dg.ArtificialViscosity` with its defaults
(``shock_capturing=False``: none), as in ``sod.py``. With ``limiter=True``
(default) the stage hook is :class:`~tensormesh.dg.PositivityLimiter` with
its check, the time step the smaller of :meth:`ConservationLaw.time_step`
and :meth:`PositivityLimiter.time_step`, and a step with a stage value whose
cell mean left the admissible set is repeated with half the time step
(``retries`` times at most); the positivity property holds for the Rusanov
flux without shock capturing. With ``limiter=False`` the stage hook is
:class:`~tensormesh.dg.AdmissibilityCheck`, and the run stops at the first
stage value with a negative density or pressure at a point the residual
evaluates.

``run(n, degree)`` returns the time reached, the report of a failure, the
smallest density and pressure over every stage value of the run (at every
point the residual evaluates), the cell means of density and pressure at
the time reached with the centroids of the cells, the number of steps and,
with the limiter, the cells it changed, its calls and the repeated steps.

Usage::

    python forward_step.py --n 20 --degree 1 --t-end 0.5              # CPU
    python forward_step.py --n 80 --degree 1 --device cuda
    python forward_step.py --n 80 --degree 1 --device cuda --riemann rusanov --no-shock-capturing
    python forward_step.py --n 80 --degree 1 --device cuda --no-limiter   # stops where the state fails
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
from tensormesh.dg import (AdmissibilityCheck, ArtificialViscosity, CompressibleEuler,  # noqa: E402
                           InadmissibleStateError, PositivityLimiter)
from tensormesh.ode import SSPRK3                                       # noqa: E402
from tensormesh.space import FunctionSpace                              # noqa: E402

GAMMA = 1.4
INFLOW = (1.4, (3.0, 0.0), 1.0)          # (rho, v, p): Mach 3
LENGTH, STEP_X, STEP_Y = 3.0, 0.6, 0.2   # the tunnel [0, 3] x [0, 1], the step [0.6, 3] x [0, 0.2]
T_END = 4.0


def step_mesh(n: int) -> Mesh:
    r"""The tunnel without the step: squares of side ``1 / n``, two triangles each (``n`` a multiple of 5)."""
    if n <= 0 or n % 5:
        raise ValueError(f"n must be a positive multiple of 5 (the step is 0.2 high), got {n}")
    h = 1.0 / n
    nx, sx, sy = round(LENGTH * n), round(STEP_X * n), round(STEP_Y * n)
    cells = []
    for i in range(nx):
        for j in range(n):
            if i >= sx and j < sy:                                       # inside the step
                continue
            a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            cells += [(a, b, c), (a, c, d)]
    used = sorted({v for cell in cells for v in cell})
    number = {v: k for k, v in enumerate(used)}
    points = np.array([(i * h, j * h) for i, j in used], dtype=np.float64)
    triangles = np.array([[number[v] for v in cell] for cell in cells], dtype=np.int64)
    return Mesh(meshio.Mesh(points=points, cells=[("triangle", triangles)]))


def step_groups(mesh: Mesh) -> dict:
    """``{"inflow": x = 0, "outflow": x = 3, "walls": the other boundary facets}`` (facet ids)."""
    ent = mesh.entities
    ids = ent.boundary_facets.cpu()
    centre = mesh.points.detach().cpu()[ent.facets[ids].cpu()].mean(1)
    inflow = centre[:, 0].abs() < 1e-9
    outflow = (centre[:, 0] - LENGTH).abs() < 1e-9
    return {"inflow": ids[inflow], "outflow": ids[outflow], "walls": ids[~(inflow | outflow)]}


class StepFlow(CompressibleEuler):
    r"""``CompressibleEuler`` with an outflow: the group ``"outflow"`` takes the interior state outside where the flow
    leaves the domain, and the state of a wall where it enters (backflow).

    The exact solution leaves through the right end at supersonic speed,
    where the interior state is the exterior state. A numerical solution can
    turn back at points of that end, near the top of the step, where the
    interior state outside would let mass enter at a rate proportional to the
    state of the cell itself, which grows without bound; the state of a wall
    (the condition ``"wall"`` of the group, mirrored normal momentum) lets
    nothing enter there. The flux is continuous where the normal velocity
    changes sign. This closure is specific to this example, not a general
    outflow condition: it reflects any flow that turns back.
    """

    def boundary_state(self, name, u, n, x, t):
        if name == "outflow":
            backflow = (u[..., 1:-1] * n).sum(-1, keepdim=True) < 0
            return torch.where(backflow, super().boundary_state(name, u, n, x, t), u)
        return super().boundary_state(name, u, n, x, t)


def cell_means(law, u: torch.Tensor) -> torch.Tensor:
    r"""``[E, C]``: the means of the conserved variables over every cell."""
    ev = law.evaluator
    jxw = ev.JxW
    values = ev.value(u.movedim(-1, -2)).movedim(-3, -1)                 # [E, Q, C]
    return (values * jxw[..., None]).sum(-2) / jxw.sum(-1)[:, None]


def run(n: int = 40, degree: int = 1, t_end: float = T_END, cfl: float = 0.5, shock_capturing=True,
        riemann: str = "hllc", limiter: bool = True, device="cpu", retries: int = 3, progress=None) -> dict:
    r"""The forward-facing step on the mesh of ``n`` squares per unit length with ``"DG"`` of the given degree.

    Parameters
    ----------
    shock_capturing : bool or ArtificialViscosity
        ``True`` (default): :class:`~tensormesh.dg.ArtificialViscosity` with
        its defaults; ``False``: none; or an instance.
    riemann : str
        The numerical flux, ``"hllc"`` (default) or ``"rusanov"``.
    limiter : bool
        :class:`~tensormesh.dg.PositivityLimiter` (with its check) as the
        stage hook and its time step as a bound (default); ``False``:
        :class:`~tensormesh.dg.AdmissibilityCheck` as the stage hook.
    retries : int
        With the limiter: how often a step is repeated with half the time
        step when a cell mean leaves the admissible set; default 3.
    progress : float, optional
        Print a line every ``progress`` units of time.

    Returns
    -------
    dict
        ``{"time": float`` (``t_end`` or the end of the last admissible
        step), ``"failure"`` (:class:`~tensormesh.dg.AdmissibilityReport`
        or ``None``), ``"min_density", "min_pressure": float`` (over every
        admissible stage value, at every point the residual evaluates),
        ``"centroids": array [E, 2], "density", "pressure": array [E]`` (of
        the cell means at the time reached), ``"steps", "n_dofs", "cells":
        int, "seconds": float``; with the limiter also ``"limited_cells",
        "limiter_calls", "rejected": int}``.
    """
    mesh = step_mesh(n)
    space = FunctionSpace(mesh, "DG", degree)
    state = CompressibleEuler.conservative(*(torch.tensor(q, dtype=torch.float64) for q in INFLOW), GAMMA)
    av = ArtificialViscosity() if shock_capturing is True else (shock_capturing or None)
    law = StepFlow.from_space(space, gamma=GAMMA, riemann=riemann, boundary=step_groups(mesh), shock_capturing=av,
                              conditions={"inflow": state.tolist(), "outflow": "wall", "walls": "wall"}).to(device)
    u = law.project(lambda x: state.to(x).expand(x.shape[:-1] + state.shape))
    if limiter:
        positivity = PositivityLimiter(law, check=True)  # limited, then checked at every point the residual evaluates
        hook, check = positivity, positivity.check
    else:
        positivity = None
        hook = check = AdmissibilityCheck(law)           # every stage value, at every point the residual evaluates
    stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=hook)
    t, steps, failure, rejected = 0.0, 0, None, 0
    mark = progress
    clock = time.perf_counter()
    try:
        while t_end - t > 1e-12 * t_end:
            dt = float(law.time_step(u, t, cfl))
            if positivity is not None:
                dt = min(dt, float(positivity.time_step(u, t)))
            dt = min(dt, t_end - t)
            for attempt in range(retries + 1):
                try:
                    new = stepper.step(t, u, dt)
                    break
                except InadmissibleStateError as error:  # a cell mean left the admissible set: a shorter step
                    if positivity is None or error.report.where != "cell mean" or attempt == retries:
                        raise
                    rejected += 1
                    dt *= 0.5
            u = new
            t += dt
            steps += 1
            if progress is not None and t >= mark - 1e-12:
                line = (f"    t = {t:.3f}  steps = {steps}  dt = {dt:.2e}  min rho {check.minima['density']:.3g}  "
                        f"min p {check.minima['pressure']:.3g}")
                if positivity is not None:
                    line += f"  limited {positivity.limited_cells} cells, {rejected} steps repeated"
                print(f"{line}  ({time.perf_counter() - clock:.0f} s)", flush=True)
                mark += progress
    except InadmissibleStateError as error:          # a stage value left the admissible set: stop there
        failure = error.report
    seconds = time.perf_counter() - clock
    with torch.no_grad():
        means = cell_means(law, u.detach())
        rho, _, p = CompressibleEuler.primitive(means, GAMMA)
        centroids = law.evaluator.x.detach().mean(-2)
    out = dict(time=t, failure=failure, min_density=check.minima.get("density", math.nan),
               min_pressure=check.minima.get("pressure", math.nan), centroids=centroids.cpu().numpy(),
               density=rho.cpu().numpy(), pressure=p.cpu().numpy(), steps=steps, n_dofs=law.n_dofs,
               cells=rho.shape[0], seconds=seconds)
    if positivity is not None:
        out.update(limited_cells=positivity.limited_cells, limiter_calls=positivity.calls, rejected=rejected)
    return out


def main(n=40, degree=1, t_end=T_END, device="cpu", riemann="hllc", shock_capturing=True, limiter=True,
         progress=0.5, save=None) -> None:
    print(f"forward-facing step, Mach 3, t_end = {t_end}: n = {n} (h = 1/{n}), p = {degree}, {riemann.upper()}, "
          f"SSPRK3, cfl 0.5, {'ArtificialViscosity defaults' if shock_capturing else 'no shock capturing'}, "
          f"{'PositivityLimiter' if limiter else 'AdmissibilityCheck'}, {device}", flush=True)
    out = run(n, degree, t_end=t_end, device=device, riemann=riemann, shock_capturing=shock_capturing,
              limiter=limiter, progress=progress)
    line = (f"n = {n} p = {degree}  cells = {out['cells']}  dofs = {out['n_dofs']}  t = {out['time']:.4g}  "
            f"steps = {out['steps']}  min rho {out['min_density']:.3g}  min p {out['min_pressure']:.3g}  "
            f"density of the cell means {out['density'].min():.3g} to {out['density'].max():.3g}")
    if limiter:
        line += (f"  limited {out['limited_cells']} cells in {out['limiter_calls']} calls, "
                 f"{out['rejected']} steps repeated")
    print(f"{line}  ({out['seconds']:.0f} s)", flush=True)
    if out["failure"] is not None:
        print(f"    stopped: {out['failure'].message()}", flush=True)
    if save:
        np.savez(save, centroids=out["centroids"], density=out["density"], pressure=out["pressure"],
                 time=out["time"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=40, help="squares per unit length (a multiple of 5)")
    parser.add_argument("--degree", type=int, default=1)
    parser.add_argument("--t-end", type=float, default=T_END)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--riemann", choices=["hllc", "rusanov"], default="hllc")
    parser.add_argument("--no-shock-capturing", action="store_true", help="no artificial viscosity")
    parser.add_argument("--no-limiter", action="store_true", help="AdmissibilityCheck instead of the limiter")
    parser.add_argument("--progress", type=float, default=0.5, help="print a line every so much time")
    parser.add_argument("--save", help="write the cell means of density and pressure to this .npz file")
    args = parser.parse_args()
    main(n=args.n, degree=args.degree, t_end=args.t_end, device=args.device, riemann=args.riemann,
         shock_capturing=not args.no_shock_capturing, limiter=not args.no_limiter, progress=args.progress,
         save=args.save)
