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
errors of the four conserved variables. ``main()`` prints the errors and the
observed orders for two meshes and degrees 1 to 3; the expected order is
``degree + 1``.

Usage::

    python isentropic_vortex.py               # CPU
    python isentropic_vortex.py --device cuda
    python isentropic_vortex.py --periodic --t-end 20 --degrees 2   # one period in the periodic box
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
from tensormesh.dg import CompressibleEuler                  # noqa: E402
from tensormesh.ode import SSPRK3                            # noqa: E402
from tensormesh.space import FunctionSpace                   # noqa: E402

GAMMA = 1.4
BETA = 5.0
HALF_WIDTH = 10.0


def _vortex(xp: torch.Tensor, yp: torch.Tensor) -> torch.Tensor:
    r"""The conservative state ``[..., 4]`` at the offsets ``(x', y')`` from the centre of the vortex."""
    r2 = xp * xp + yp * yp
    swirl = BETA / (2 * math.pi) * torch.exp(0.5 * (1 - r2))
    v = torch.stack([1 - swirl * yp, 1 + swirl * xp], dim=-1)
    T = 1 - (GAMMA - 1) * BETA ** 2 / (8 * GAMMA * math.pi ** 2) * torch.exp(1 - r2)
    rho = T ** (1 / (GAMMA - 1))
    return CompressibleEuler.conservative(rho, v, rho ** GAMMA, GAMMA)


def exact(x: torch.Tensor, t) -> torch.Tensor:
    r"""The conservative state ``[..., 4]`` of the vortex at points ``x [..., 2]`` and time ``t``."""
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    return _vortex(x[..., 0] - t, x[..., 1] - t)


def exact_periodic(x: torch.Tensor, t) -> torch.Tensor:
    r"""The vortex wrapped into the periodic box: ``x' = ((x − t + 10) mod 20) − 10``, likewise ``y'``."""
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    period = 2 * HALF_WIDTH
    xp = torch.remainder(x[..., 0] - t + HALF_WIDTH, period) - HALF_WIDTH
    yp = torch.remainder(x[..., 1] - t + HALF_WIDTH, period) - HALF_WIDTH
    return _vortex(xp, yp)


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
        device="cpu", periodic: bool = False) -> dict:
    r"""Advect the vortex to ``t_end`` on an ``n × n`` mesh with ``"DG"`` of the given degree.

    With ``periodic=True`` the mesh is made periodic with the translations
    ``(20, 0)`` and ``(0, 20)``, the law has no boundary group and the exact
    solution is the wrapped vortex (:func:`exact_periodic`); a periodic
    direction needs ``n >= 3``.

    Returns
    -------
    dict
        ``{"error": tensor [4]`` (the ``L2`` errors of ``ρ, ρ v_1, ρ v_2, E``
        at ``t_end``, ``float64`` on the CPU), ``"steps": int, "n_dofs":
        int}``. ``t_end = 0`` gives ``steps = 0`` and the error of the
        projection.
    """
    mesh = square_mesh(n)
    if periodic:
        mesh.make_periodic([2 * HALF_WIDTH, 0.0], [0.0, 2 * HALF_WIDTH])
        solution, conditions = exact_periodic, None
    else:
        solution, conditions = exact, {"boundary": exact}
    space = FunctionSpace(mesh, "DG", degree)
    law = CompressibleEuler.from_space(space, gamma=GAMMA, riemann=riemann, conditions=conditions)
    law = law.to(device)
    u = law.project(lambda x: solution(x, 0.0))
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    t, steps = 0.0, 0
    while t_end - t > 1e-12 * t_end:                         # a tiny positive t_end still takes a step
        dt = float(law.time_step(u, t, cfl))
        if t + dt > t_end:
            dt = t_end - t                                   # the last step ends at t_end
        u = stepper.step(t, u, dt)
        t += dt
        steps += 1
    error = law.error(u, lambda x: solution(x, t_end))
    return {"error": error.detach().to(device="cpu", dtype=torch.float64), "steps": steps,
            "n_dofs": law.n_dofs}


def main(meshes=(16, 32), degrees=(1, 2, 3), t_end: float = 1.0, device="cpu", periodic: bool = False) -> None:
    box = "periodic box" if periodic else "exact exterior state"
    print(f"isentropic vortex, gamma = {GAMMA}, beta = {BETA}, t_end = {t_end}, HLLC, SSPRK3, {box}, {device}")
    for degree in degrees:
        previous = None
        for n in meshes:
            start = time.perf_counter()
            out = run(n, degree, t_end=t_end, device=device, periodic=periodic)
            seconds = time.perf_counter() - start
            error = out["error"]
            line = (f"p = {degree}  n = {n:3d}  dofs = {out['n_dofs']:6d}  steps = {out['steps']:4d}  "
                    f"L2 error rho {error[0]:.3e}  rho v {error[1]:.3e} {error[2]:.3e}  E {error[3]:.3e}")
            if previous is not None:                         # h ~ 1 / n, whatever the ratio of the meshes
                rates = torch.log(previous[1] / error) / math.log(n / previous[0])
                line += "  orders " + " ".join(f"{r:.2f}" for r in rates.tolist())
            print(f"{line}  ({seconds:.1f} s)")
            previous = (n, error)
        print(f"   expected order {degree + 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--t-end", type=float, default=1.0)
    parser.add_argument("--periodic", action="store_true", help="the periodic box instead of exact exterior states")
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--meshes", type=int, nargs="+", default=[16, 32])
    args = parser.parse_args()
    main(meshes=tuple(args.meshes), degrees=tuple(args.degrees), t_end=args.t_end, device=args.device,
         periodic=args.periodic)
