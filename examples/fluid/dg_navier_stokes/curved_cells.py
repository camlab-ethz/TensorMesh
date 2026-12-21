r"""BR2 on distorted curved cells: the spectrum of the heat equation against the distortion of the cells.

The viscous terms of :mod:`tensormesh.dg` (the second scheme of Bassi and
Rebay, BR2) are symmetric and negative semi-definite on straight cells for a
penalty above the number of facets; on curved cells the physical gradient of
a polynomial is no longer a polynomial and neither property holds. This
script measures how far that goes, on the heat equation ``∂_t u = Δu`` with
homogeneous Dirichlet data (``LinearAdvection`` with a zero velocity,
``diffusion=1``, ``inflow=0``), ``"DG"`` of degree ``p``, for families of
quadratic (``triangle6``) cells:

* ``A``: ``x = r + a r (1 − r − s), y = s`` (the cell of the reference
  triangle, its edge nodes moved along ``x``; ``det J = 1 + a (1 − 2r − s)``),
* ``B``: ``x = r − b r (1 − r), y = s`` (``det J = 1 − b + 2 b r``),
* ``bulge``: ``(x, y) = (r, s) + 4 c r s (1, 1) / √2`` (the edge opposite the
  right angle bulges out, ``c > 0``, or in, ``c < 0``, by ``c`` at its
  midpoint: a curved boundary cell),
* ``shear``: ``x = r + d s², y = s`` (``det J = 1`` everywhere, the Jacobian
  matrix varies),

on one cell (``cell``: every facet a boundary facet), on the reference
triangle refined into 16 cells and mapped by the same map (``patch``:
interior facets, milder cells), and ``random``: the unit square as ``4 × 4``
squares of two triangles each whose edge nodes are moved by ``δ h`` in random
directions. For each case it prints the smallest *scaled Jacobian* of the
cells (``ConservationLaw.scaled_jacobian``: ``min det J / max det J`` on a
lattice of the cell, 1 on an affine cell), the largest real part of the eigenvalues of the
semidiscrete operator (``rhs`` applied to the unit vectors; positive: the
discrete heat equation is unstable for every step), the spectral radius of
one :class:`~tensormesh.ode.SSPRK3` step at ``law.time_step(u)`` (``cfl =
0.5``) and the largest stable ``cfl`` of SSPRK3 for that operator, at the
default penalty ``D + 2`` and the default quadrature orders, at twice the
penalty, and with both quadrature orders raised by 6.

``--penalties`` sweeps the penalty ``η`` on the most distorted single cell
(``B``, ``b = 0.99``, scaled Jacobian 0.005) instead: the largest real part of
the eigenvalues, the growth rate of the ``L²`` energy (the largest eigenvalue
of the symmetric part of the operator in the inner product of the mass
matrix; negative: every solution decays), the largest stable step of SSPRK3
(from the eigenvalues), and that step relative to the one on the undistorted
cell at the default penalty and to the step of ``law.time_step``.

Usage::

    python curved_cells.py                 # every family, p = 1 to 4
    python curved_cells.py --degrees 3 --families A B
    python curved_cells.py --penalties     # the penalty on the cell B, b = 0.99
"""
import argparse
import itertools
import math
import os
import sys
import warnings

import meshio
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from tensormesh import Mesh                                              # noqa: E402
from tensormesh.dg import LinearAdvection                                # noqa: E402
from tensormesh.space import FunctionSpace                               # noqa: E402

#: the six nodes of the reference triangle6 in Gmsh order: the vertices, then the midpoints of the edges 01, 12, 20
REFERENCE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])

FAMILIES = {
    "A": (lambda a: lambda r, s: (r + a * r * (1 - r - s), s),
          [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]),
    "B": (lambda b: lambda r, s: (r - b * r * (1 - r), s),
          [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]),
    "bulge": (lambda c: lambda r, s: (r + 4 * c * r * s / math.sqrt(2), s + 4 * c * r * s / math.sqrt(2)),
              [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
    "shear": (lambda d: lambda r, s: (r + d * s * s, s), [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]),
}


def _mesh(points, cells) -> Mesh:
    return Mesh(meshio.Mesh(points=np.asarray(points, dtype=np.float64),
                            cells=[("triangle6", np.asarray(cells, dtype=np.int64))]), reorder=True)


def _refined(levels: int):
    """The reference triangle split ``levels`` times into four: triangle6 nodes in Gmsh order (points, cells)."""
    tris = [np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])]
    for _ in range(levels):
        new = []
        for t in tris:
            m01, m12, m20 = (t[0] + t[1]) / 2, (t[1] + t[2]) / 2, (t[2] + t[0]) / 2
            new += [np.array([t[0], m01, m20]), np.array([m01, t[1], m12]), np.array([m20, m12, t[2]]),
                    np.array([m12, m20, m01])]
        tris = new
    return _quadratic(tris)


def _quadratic(tris):
    """triangle6 cells (Gmsh order) of straight triangles, with shared nodes merged."""
    index, points, cells = {}, [], []

    def node(p):
        key = (round(float(p[0]), 12), round(float(p[1]), 12))
        if key not in index:
            index[key] = len(points)
            points.append(np.array(p, dtype=np.float64))
        return index[key]
    for t in tris:
        nodes = [t[0], t[1], t[2], (t[0] + t[1]) / 2, (t[1] + t[2]) / 2, (t[2] + t[0]) / 2]
        cells.append([node(p) for p in nodes])
    return np.array(points), np.array(cells)


def mapped(family: str, value: float, config: str) -> Mesh:
    """The mesh of a family, its parameter and a configuration (``"cell"`` or ``"patch"``)."""
    phi = FAMILIES[family][0](value)
    points, cells = (REFERENCE, np.arange(6)[None]) if config == "cell" else _refined(2)
    x, y = phi(points[:, 0], points[:, 1])
    return _mesh(np.stack([x, y], 1), cells)


def random_square(delta: float, n: int = 4, seed: int = 0) -> Mesh:
    """The unit square as ``n x n`` squares of two triangles, edge nodes moved by ``delta / n`` at random."""
    h = 1.0 / n
    tris = []
    for i, j in itertools.product(range(n), repeat=2):
        a, b, c, d = (np.array(p) * h for p in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))
        tris += [np.array([a, b, c]), np.array([a, c, d])]
    points, cells = _quadratic(tris)
    edge_nodes = np.unique(cells[:, 3:])
    angle = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(edge_nodes))
    points = points.copy()
    points[edge_nodes] += delta * h * np.stack([np.cos(angle), np.sin(angle)], 1)
    return _mesh(points, cells)


def spectrum(law) -> torch.Tensor:
    """The eigenvalues of the semidiscrete operator ``u ↦ rhs(u)`` (columns from the unit vectors)."""
    n = law.n_dofs
    columns = law.rhs(torch.eye(n, dtype=law.dtype)[:, :, None], 0.0)[..., 0]       # [n (unit vector), n]
    return torch.linalg.eigvals(columns.T)


def ssprk3_radius(z: torch.Tensor) -> float:
    return float((1 + z + z ** 2 / 2 + z ** 3 / 6).abs().max())


def largest_stable_cfl(eigenvalues: torch.Tensor, dt_per_cfl: float) -> float:
    """The largest ``cfl`` below 8 with ``|R(cfl dt_1 λ)| <= 1`` for every eigenvalue (SSPRK3), by a scan."""
    if float(eigenvalues.real.max()) > 1e-9 * float(eigenvalues.abs().max()):
        return 0.0
    grid = torch.linspace(0.005, 8.0, 1600, dtype=torch.float64)
    for k, c in enumerate(grid.tolist()):
        if ssprk3_radius(c * dt_per_cfl * eigenvalues) > 1 + 1e-10:
            return grid[k - 1].item() if k else 0.0
    return 8.0


def largest_stable_step(eigenvalues: torch.Tensor) -> float:
    """The largest step of SSPRK3 with ``|R(Δt λ)| <= 1`` for every eigenvalue (bisection); 0 if some ``Re λ > 0``."""
    if float(eigenvalues.real.max()) > 1e-9 * float(eigenvalues.abs().max()):
        return 0.0
    low, high = 0.0, 10.0 / float(eigenvalues.abs().max())
    for _ in range(100):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if ssprk3_radius(mid * eigenvalues) <= 1 + 1e-12 else (low, mid)
    return low


def energy_rate(law) -> float:
    """``max_u (u, R u)_M / (u, u)_M``: the largest eigenvalue of the symmetric part of the operator ``R`` in the
    inner product of the mass matrix ``M`` (negative: the ``L²`` energy of every solution decays)."""
    eye = torch.eye(law.n_dofs, dtype=law.dtype)[:, :, None]
    R = law.rhs(eye, 0.0)[..., 0].T
    M = law.mass(eye)[..., 0].T
    A = M @ R                                                              # the bilinear form: (u, R v)_M = uᵀ A v
    L_inv = torch.linalg.inv(torch.linalg.cholesky(0.5 * (M + M.T)))
    return float(torch.linalg.eigvalsh(L_inv @ (0.5 * (A + A.T)) @ L_inv.T).max())


def heat_law(mesh: Mesh, degree: int, penalty: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # the distortion warning: measured here
        return LinearAdvection.from_space(FunctionSpace(mesh, "DG", degree), velocity=[0.0, 0.0], diffusion=1.0,
                                          inflow=0.0, viscous_penalty=penalty)


def penalties(degrees=(1, 2, 3, 4), values=(4, 6, 8, 12, 16, 24, 32, 48, 64)) -> None:
    """The penalty sweep on the single cell ``B``, ``b = 0.99`` (``--penalties``)."""
    torch.set_default_dtype(torch.float64)
    print("| p | η | max Re λ | min Re λ | L² energy rate | stable step | / undistorted cell, η = 4 | "
          "/ time_step |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for degree in degrees:
        straight = largest_stable_step(spectrum(heat_law(mapped("B", 0.0, "cell"), degree, 4.0)))
        for eta in values:
            law = heat_law(mapped("B", 0.99, "cell"), degree, float(eta))
            lam = spectrum(law)
            step = largest_stable_step(lam)
            dt = float(law.time_step(torch.zeros(law.n_dofs, 1, dtype=law.dtype)))
            print(f"| {degree} | {eta} | {float(lam.real.max()):.4g} | {float(lam.real.min()):.4g} | "
                  f"{energy_rate(law):.4g} | {step:.3g} | {step / straight:.3f} | {step / dt:.3f} |", flush=True)


def measure(mesh: Mesh, degree: int, penalty_factor: float = 1.0, extra_order: int = 0) -> dict:
    space = FunctionSpace(mesh, "DG", degree)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # the distortion warning: measured here
        base = LinearAdvection.from_space(space, velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
    kwargs = {}
    if extra_order:
        kwargs = dict(quadrature_order=base.quadrature_order + extra_order,
                      facet_quadrature_order=base.facet_quadrature_order + extra_order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        law = LinearAdvection.from_space(space, velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0,
                                         viscous_penalty=penalty_factor * base.viscous_penalty, **kwargs)
    lam = spectrum(law)
    dt = float(law.time_step(torch.zeros(law.n_dofs, 1, dtype=law.dtype)))
    return {"jacobian": float(base.scaled_jacobian.min()), "max_re": float(lam.real.max()),
            "min_re": float(lam.real.min()), "radius": ssprk3_radius(dt * lam),
            "cfl": largest_stable_cfl(lam, dt / 0.5), "dofs": law.n_dofs}


def main(families=("A", "B", "bulge", "shear", "random"), degrees=(1, 2, 3, 4)) -> None:
    torch.set_default_dtype(torch.float64)
    print("| family | value | config | p | scaled J | max Re λ | radius at dt | stable cfl | max Re λ, 2η | "
          "stable cfl, 2η | max Re λ, orders + 6 | stable cfl, orders + 6 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    cases = []
    for family in families:
        if family == "random":
            cases += [("random", delta, "square", lambda d=delta: random_square(d))
                      for delta in (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15)]
            continue
        for value in FAMILIES[family][1]:
            for config in ("cell", "patch"):
                cases.append((family, value, config, lambda f=family, v=value, c=config: mapped(f, v, c)))
    for (family, value, config, build), degree in itertools.product(cases, degrees):
        try:
            mesh = build()
        except ValueError:
            # Mesh's node-ordering check: on a single cell whose edge nodes lie nearer to other edges'
            # chords than to their own (shear d >= 2) it cannot tell distortion from a mis-ordered mesh
            print(f"| {family} | {value:g} | {config} | {degree} | rejected by the node-ordering check "
                  "| | | | | | | |", flush=True)
            continue
        a = measure(mesh, degree)
        b = measure(mesh, degree, penalty_factor=2.0)
        c = measure(mesh, degree, extra_order=6)
        print(f"| {family} | {value:g} | {config} | {degree} | {a['jacobian']:.4f} | {a['max_re']:.4g} | "
              f"{a['radius']:.4f} | {a['cfl']:.3f} | {b['max_re']:.4g} | {b['cfl']:.3f} | {c['max_re']:.4g} | "
              f"{c['cfl']:.3f} |", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--families", nargs="+", default=["A", "B", "bulge", "shear", "random"])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--penalties", action="store_true",
                        help="sweep the penalty on the single cell B, b = 0.99, instead")
    args = parser.parse_args()
    if args.penalties:
        penalties(degrees=tuple(args.degrees))
    else:
        main(families=tuple(args.families), degrees=tuple(args.degrees))
