r"""The implicit treatment of BR2 diffusion on the two distorted ``triangle6`` cells of ``curved_cells.py``.

The heat equation ``∂_t u = Δu`` with homogeneous Dirichlet data
(``LinearAdvection`` with a zero velocity, ``diffusion=1``, ``inflow=0``),
``"DG"`` of degree 3, on one quadratic cell mapped from the reference triangle
by

* ``A``: ``x = r + 0.85 r (1 − r − s), y = s`` (scaled Jacobian 0.081): the
  semidiscrete operator is stable (its eigenvalues have negative real parts),
  but stiffer than on the straight cell;
* ``B``: ``x = r − 0.99 r (1 − r), y = s`` (scaled Jacobian 0.005): the
  operator has an eigenvalue with a large positive real part, so the
  semidiscrete system itself grows, at every step size;

and, for comparison, the straight cell. The law warns about both distorted
cells at construction (the warning stays). For each cell it prints the
eigenvalue of the semidiscrete operator ``L`` with the largest real part, the
spectral radius of one step (the step is linear: its matrix by probing with
the unit vectors) of SSPRK3 and of the IMEX schemes (convective part zero,
:class:`~tensormesh.dg.ImplicitDiffusion`) at multiples of ``law.time_step``,
and on ``B``:

* the steps near ``dt* = 1 / (γ λ)`` (``γ`` the diagonal of the implicit
  tableau, ``λ`` the positive real eigenvalue), where ``M − γ dt A`` is
  singular: the condition number of the stage matrix and the spectral radius
  of the step;
* a run to ``t = 100 · time_step`` from a random state: the growth of the
  exact semidiscrete solution against the IMEX solution at several steps.

Usage::

    python distorted_cells.py
"""
import math
import warnings

import meshio
import numpy as np
import torch

import common as C                                                   # noqa: F401 (the project root on the path)
from tensormesh import Mesh
from tensormesh.dg import ImplicitDiffusion, LinearAdvection
from tensormesh.ode import ARK324L2SA, ARS222, ARS232, SSPRK3
from tensormesh.space import FunctionSpace

#: the six nodes of the reference triangle6 in Gmsh order
REFERENCE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
MAPS = {"straight": lambda r, s: (r, s),
        "A (a = 0.85)": lambda r, s: (r + 0.85 * r * (1 - r - s), s),
        "B (b = 0.99)": lambda r, s: (r - 0.99 * r * (1 - r), s)}
FACTORS = (1, 10, 100, 1e3, 1e4, 1e5)
IMEX = {"ARS222": ARS222, "ARS232": ARS232, "ARK324L2SA": ARK324L2SA}


def one_cell(map_):
    x, y = map_(REFERENCE[:, 0], REFERENCE[:, 1])
    return Mesh(meshio.Mesh(points=np.stack([x, y], 1), cells=[("triangle6", np.arange(6)[None])]), reorder=True)


def heat(map_):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        law = LinearAdvection.from_space(FunctionSpace(one_cell(map_), "DG", 3), velocity=[0.0, 0.0], diffusion=1.0,
                                         inflow=0.0)
    warned = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    return law, warned


def step_matrix(law, stepper, dt):
    n = law.n_dofs
    return stepper.step(0.0, torch.eye(n, dtype=law.dtype)[:, :, None], dt)[..., 0].T


def radius(G):
    return float(torch.linalg.eigvals(G).abs().max())


def main():
    torch.set_default_dtype(torch.float64)
    for name, map_ in MAPS.items():
        law, warned = heat(map_)
        n = law.n_dofs
        L = law.rhs(torch.eye(n)[:, :, None], 0.0)[..., 0].T
        eig = torch.linalg.eigvals(L)
        top = eig[eig.real.argmax()]
        dt = float(law.time_step(torch.zeros(n, 1)))
        implicit = ImplicitDiffusion(law)
        print(f"\n== {name}: scaled Jacobian {float(law.scaled_jacobian.min()):.3f}, warning at construction: "
              f"{'yes' if warned else 'no'}; eigenvalue of L with the largest real part {top.real:.4g}"
              f"{top.imag:+.3g}i; time_step {dt:.3e}")
        print("   spectral radius of one step at dt / time_step =", "  ".join(f"{f:g}" for f in FACTORS))
        steppers = {"SSPRK3": SSPRK3(lambda t, v: law.rhs(v, t))}
        steppers.update({key: scheme(lambda t, v: law.convective_rhs(v, t), implicit) for key, scheme in IMEX.items()})
        for key, stepper in steppers.items():
            row = []
            for f in FACTORS:
                rho = radius(step_matrix(law, stepper, f * dt))
                row.append(f"{rho:.3g}" if math.isfinite(rho) and rho < 1e12 else "inf")
            print(f"   {key:10s}", "  ".join(row))
        if not top.real > 0:
            continue
        lam = float(top.real)
        print(f"   near the singular stage matrix (lambda = {lam:.4g}):")
        for key, scheme in IMEX.items():
            gamma = float(scheme().a_implicit[-1, -1])
            star = 1.0 / (gamma * lam)
            stepper = scheme(lambda t, v: law.convective_rhs(v, t), implicit)
            row = []
            for rel in (0.5, 0.9, 0.99, 0.999, 1.001, 1.01, 1.1, 2.0):
                h = rel * star
                stage = implicit.matrix(gamma * h).to_dense()
                row.append(f"{rel:g}: cond {float(torch.linalg.cond(stage)):.1e}, "
                           f"rho {radius(step_matrix(law, stepper, h)):.3g}")
            print(f"   {key:10s} dt* = {star:.3e} = {star / dt:.2f} time_step;", "; ".join(row))
        generator = torch.Generator().manual_seed(0)
        u0 = torch.randn(n, 1, generator=generator)
        t_end = 100 * dt
        exact = torch.linalg.matrix_exp(t_end * L) @ u0[:, 0]
        print(f"   from a random state to t = 100 time_step = {t_end:.3e}: the exact semidiscrete solution grows by "
              f"{float(exact.norm() / u0.norm()):.3e}")
        for key, scheme in IMEX.items():
            stepper = scheme(lambda t, v: law.convective_rhs(v, t), implicit)
            row = []
            for steps in (1000, 100, 10, 1):
                u = u0
                for i in range(steps):
                    u = stepper.step(i * t_end / steps, u, t_end / steps)
                row.append(f"{steps} steps: {float(u.norm() / u0.norm()):.3e}")
            print(f"   {key:10s}", "; ".join(row))


if __name__ == "__main__":
    main()
