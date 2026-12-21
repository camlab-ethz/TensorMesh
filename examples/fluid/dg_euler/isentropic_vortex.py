r"""Isentropic vortex: discontinuous Galerkin for the compressible Euler equations.

The vortex is an exact solution of the Euler equations of an ideal gas
(``γ = 1.4``) in the whole plane for all times, here computed on the square
``[−10, 10]²``. With ``x' = x − t``, ``y' = y − t``, ``r² = x'² + y'²`` and
``β = 5``:

.. math::

    (v_1, v_2) = (1, 1) + \frac{\beta}{2\pi} e^{(1 - r^2)/2} (-y', x'), \qquad
    T = 1 - \frac{(\gamma - 1)\beta^2}{8\gamma\pi^2} e^{1 - r^2}, \qquad
    \rho = T^{1/(\gamma - 1)}, \qquad p = \rho^\gamma .

The vortex is carried along the diagonal with the mean flow ``(1, 1)``;
density and pressure stay positive (``ρ ≥ 0.49``, ``p ≥ 0.37``). Every
boundary facet is in one group whose exterior state is this exact solution,
so the boundary treatment adds no error of its own.

``beta`` sets the strength: at ``β = 10.0828`` (:data:`LOW_DENSITY_BETA`)
the temperature at the centre is ``2.3e-6``, the density ``7.8e-15`` and
the pressure ``1.8e-20``, the low-density vortex of X. Zhang and C.-W. Shu
(*Positivity-preserving high order finite difference WENO schemes for
compressible Euler equations*, J. Comput. Phys. 231 (2012) 2245–2258).
The projection of so steep a
profile is negative at quadrature points near the centre, and the unlimited
scheme stops at once (:meth:`ConservationLaw.time_step` raises
:class:`~tensormesh.dg.InadmissibleStateError`). With ``limiter=True``
:class:`~tensormesh.dg.PositivityLimiter` limits the projection and every
stage value (and checks them at every point the residual evaluates), and
the time step is at most :meth:`PositivityLimiter.time_step`; its
positivity property needs ``riemann="rusanov"``.

With ``periodic=True`` the square is a periodic box instead
(``mesh.make_periodic([20, 0], [0, 20])``): the law has no boundary group,
and the exact solution is the vortex wrapped into the box, ``x' = ((x − t +
10) mod 20) − 10`` and likewise ``y'`` (on ``[−10, 10]²`` the vortex differs
from the free stream by ``e^{−49.5}`` at the boundary). After one period,
``t = 20``, it is back where it started.

``run(n, degree)`` meshes the square with ``n × n`` squares, each split into
two triangles (built from connectivity, in ``float64``), projects the exact
solution at ``t = 0`` onto the ``"DG"`` space of the given degree, steps with
:class:`~tensormesh.ode.SSPRK3` and :meth:`ConservationLaw.time_step` to
``t_end`` (the last step shortened to end there) and returns the ``L2``
errors of the four conserved variables; in the periodic box also the drift
of their integrals over the run (round-off: the scheme and the limiter
conserve them), with the limiter the number of cells it changed and the
smallest density and pressure of the stage values. ``main()`` prints the
errors and the observed orders for two meshes and degrees 1 to 3; the
expected order is ``degree + 1``.

Usage::

    python isentropic_vortex.py               # CPU
    python isentropic_vortex.py --device cuda
    python isentropic_vortex.py --periodic --t-end 20 --degrees 2   # one period in the periodic box
    python isentropic_vortex.py --periodic --beta 10.0828 --limiter --riemann rusanov --meshes 32 64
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
from tensormesh.dg import (CompressibleEuler, InadmissibleStateError,  # noqa: E402
                           PositivityLimiter)
from tensormesh.ode import SSPRK3                            # noqa: E402
from tensormesh.space import FunctionSpace                   # noqa: E402

GAMMA = 1.4
BETA = 5.0
#: the strength of the low-density vortex of Zhang and Shu: density 7.8e-15 and pressure 1.8e-20 at the centre
LOW_DENSITY_BETA = 10.0828
HALF_WIDTH = 10.0


def _vortex(xp: torch.Tensor, yp: torch.Tensor, beta: float = BETA) -> torch.Tensor:
    r"""The conservative state ``[..., 4]`` at the offsets ``(x', y')`` from the centre of the vortex."""
    r2 = xp * xp + yp * yp
    swirl = beta / (2 * math.pi) * torch.exp(0.5 * (1 - r2))
    v = torch.stack([1 - swirl * yp, 1 + swirl * xp], dim=-1)
    T = 1 - (GAMMA - 1) * beta ** 2 / (8 * GAMMA * math.pi ** 2) * torch.exp(1 - r2)
    rho = T ** (1 / (GAMMA - 1))
    return CompressibleEuler.conservative(rho, v, rho ** GAMMA, GAMMA)


def exact(x: torch.Tensor, t, beta: float = BETA) -> torch.Tensor:
    r"""The conservative state ``[..., 4]`` of the vortex at points ``x [..., 2]`` and time ``t``."""
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    return _vortex(x[..., 0] - t, x[..., 1] - t, beta)


def exact_periodic(x: torch.Tensor, t, beta: float = BETA) -> torch.Tensor:
    r"""The vortex wrapped into the periodic box: ``x' = ((x − t + 10) mod 20) − 10``, likewise ``y'``."""
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    period = 2 * HALF_WIDTH
    xp = torch.remainder(x[..., 0] - t + HALF_WIDTH, period) - HALF_WIDTH
    yp = torch.remainder(x[..., 1] - t + HALF_WIDTH, period) - HALF_WIDTH
    return _vortex(xp, yp, beta)


def square_mesh(n: int) -> Mesh:
    r"""``n × n`` squares of ``[−10, 10]²``, each split into two triangles, ``float64``."""
    s = np.linspace(-HALF_WIDTH, HALF_WIDTH, n + 1)
    X, Y = np.meshgrid(s, s, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (i * (n + 1) + j).ravel()
    b, c, d = a + (n + 1), a + 1, a + (n + 1) + 1        # (i+1, j), (i, j+1), (i+1, j+1)
    cells = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]).astype(np.int64)
    return Mesh(meshio.Mesh(points=points.astype(np.float64), cells=[("triangle", cells)]))


def run(n: int, degree: int, t_end: float = 1.0, riemann: str = "hllc", cfl: float = 0.3,
        device="cpu", periodic: bool = False, beta: float = BETA, limiter: bool = False) -> dict:
    r"""Advect the vortex to ``t_end`` on an ``n × n`` mesh with ``"DG"`` of the given degree.

    With ``periodic=True`` the mesh is made periodic with the translations
    ``(20, 0)`` and ``(0, 20)``, the law has no boundary group and the exact
    solution is the wrapped vortex (:func:`exact_periodic`); a periodic
    direction needs ``n >= 3``. ``beta`` is the strength of the vortex
    (:data:`BETA`, or :data:`LOW_DENSITY_BETA` for the low-density vortex);
    ``limiter=True`` limits the projection and every stage value with
    :class:`~tensormesh.dg.PositivityLimiter` (and checks them) and bounds
    the time step by its :meth:`~tensormesh.dg.PositivityLimiter.time_step`.

    Returns
    -------
    dict
        ``{"error": tensor [4]`` (the ``L2`` errors of ``ρ, ρ v_1, ρ v_2, E``
        at ``t_end``, ``float64`` on the CPU; NaN after a failure),
        ``"steps": int, "n_dofs": int, "failure"``
        (:class:`~tensormesh.dg.AdmissibilityReport` of the state that
        stopped the run, or ``None``), ``"drift"`` (periodic: ``tensor [4]``,
        ``|∫ u(t_end) − ∫ u(0)| / |∫ u(0)|`` per component; else ``None``);
        with the limiter also ``"limited_cells", "limiter_calls": int,
        "min_density", "min_pressure": float`` (over every stage value, at
        every point the residual evaluates)``}``. ``t_end = 0`` gives
        ``steps = 0`` and the error of the projection.
    """
    mesh = square_mesh(n)
    if periodic:
        mesh.make_periodic([2 * HALF_WIDTH, 0.0], [0.0, 2 * HALF_WIDTH])

        def solution(x, t):
            return exact_periodic(x, t, beta)
        conditions = None
    else:
        def solution(x, t):
            return exact(x, t, beta)
        conditions = {"boundary": solution}
    space = FunctionSpace(mesh, "DG", degree)
    law = CompressibleEuler.from_space(space, gamma=GAMMA, riemann=riemann, conditions=conditions)
    law = law.to(device)
    u = law.project(lambda x: solution(x, 0.0))
    positivity = PositivityLimiter(law, check=True) if limiter else None
    stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=positivity)
    t, steps, failure, total = 0.0, 0, None, None
    try:
        if positivity is not None:
            u = positivity(0.0, u)                           # the projection, limited (and checked)
        total = law.integral(u).detach()
        while t_end - t > 1e-12 * t_end:                     # a tiny positive t_end still takes a step
            dt = float(law.time_step(u, t, cfl))             # raises for a state not admissible at its points
            if positivity is not None:
                dt = min(dt, float(positivity.time_step(u, t)))
            if t + dt > t_end:
                dt = t_end - t                               # the last step ends at t_end
            u = stepper.step(t, u, dt)
            t += dt
            steps += 1
    except InadmissibleStateError as error:
        failure = error.report
    if failure is None:
        error = law.error(u, lambda x: solution(x, t_end)).detach().to(device="cpu", dtype=torch.float64)
    else:
        error = torch.full((law.components,), math.nan, dtype=torch.float64)
    drift = None
    if periodic and failure is None:
        drift = ((law.integral(u).detach() - total).abs() / total.abs()).to(device="cpu", dtype=torch.float64)
    out = {"error": error, "steps": steps, "n_dofs": law.n_dofs, "failure": failure, "drift": drift}
    if positivity is not None:
        out.update(limited_cells=positivity.limited_cells, limiter_calls=positivity.calls,
                   min_density=positivity.check.minima.get("density", math.nan),
                   min_pressure=positivity.check.minima.get("pressure", math.nan))
    return out


def main(meshes=(16, 32), degrees=(1, 2, 3), t_end: float = 1.0, device="cpu", periodic: bool = False,
         beta: float = BETA, riemann: str = "hllc", limiter: bool = False) -> None:
    box = "periodic box" if periodic else "exact exterior state"
    print(f"isentropic vortex, gamma = {GAMMA}, beta = {beta}, t_end = {t_end}, {riemann.upper()}, SSPRK3, {box}, "
          f"{'PositivityLimiter, ' if limiter else ''}{device}")
    for degree in degrees:
        previous = None
        for n in meshes:
            start = time.perf_counter()
            out = run(n, degree, t_end=t_end, riemann=riemann, device=device, periodic=periodic, beta=beta,
                      limiter=limiter)
            seconds = time.perf_counter() - start
            error = out["error"]
            line = (f"p = {degree}  n = {n:3d}  dofs = {out['n_dofs']:6d}  steps = {out['steps']:4d}  "
                    f"L2 error rho {error[0]:.3e}  rho v {error[1]:.3e} {error[2]:.3e}  E {error[3]:.3e}")
            if previous is not None and out["failure"] is None:   # h ~ 1 / n, whatever the ratio of the meshes
                rates = torch.log(previous[1] / error) / math.log(n / previous[0])
                line += "  orders " + " ".join(f"{r:.2f}" for r in rates.tolist())
            if out["drift"] is not None:
                line += f"  drift of the integrals {float(out['drift'].max()):.1e}"
            if limiter:
                line += (f"  limited {out['limited_cells']} cells in {out['limiter_calls']} calls, "
                         f"min rho {out['min_density']:.2e} min p {out['min_pressure']:.2e}")
            print(f"{line}  ({seconds:.1f} s)", flush=True)
            if out["failure"] is not None:
                print(f"    stopped: {out['failure'].message()}", flush=True)
            previous = (n, error) if out["failure"] is None else None
        print(f"   expected order {degree + 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=1.0)
    parser.add_argument("--periodic", action="store_true", help="the periodic box instead of exact exterior states")
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--meshes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--beta", type=float, default=BETA, help=f"the strength (low density: {LOW_DENSITY_BETA})")
    parser.add_argument("--riemann", choices=["hllc", "rusanov"], default="hllc")
    parser.add_argument("--limiter", action="store_true", help="PositivityLimiter as the stage hook")
    args = parser.parse_args()
    main(meshes=tuple(args.meshes), degrees=tuple(args.degrees), t_end=args.t_end, device=args.device,
         periodic=args.periodic, beta=args.beta, riemann=args.riemann, limiter=args.limiter)
