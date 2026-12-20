"""h-convergence of continuous Lagrange elements of degrees 1 to 4 on unstructured tetrahedral meshes.

Solves -Δu = f in the unit cube with u = g on the boundary for the smooth solution

    u(x, y, z) = sin(2x + 0.5) cos(1.5y - 0.2) exp(0.8z),    -Δu = (4 + 2.25 - 0.64) u,

on a sequence of unstructured gmsh meshes (``Mesh.gen_cube`` with decreasing characteristic
lengths) with ``tensormesh.space.FunctionSpace(mesh, "Lagrange", k)`` and ``SpaceAssembler``,
and prints the errors in L2 and in the H1 seminorm with the observed orders between
consecutive meshes and the least-squares orders over the finest meshes. The optimal orders are
k + 1 (L2) and k (H1). The mesh size of a mesh is the mean cell size h = (|Ω| / n_cells)^(1/3);
the meshes are not nested, so the orders between consecutive meshes scatter around the fitted
ones. A mesh whose mean cell size is within 5 % of that of the previous one is skipped.

Usage::

    python poisson_3d_lagrange_convergence.py                       # degrees 1-4, four meshes
    python poisson_3d_lagrange_convergence.py --degrees 3 4 --h 0.2 0.16 0.125 0.1 0.08 --fit 4
    python poisson_3d_lagrange_convergence.py --device cuda --json results.json

The boundary values are imposed by interpolation (``Condenser``); the linear systems are solved
with ``SparseMatrix.solve``. The stiffness matrix is integrated exactly (order 2k - 2, positive
weights) and the load vector and the errors with a rule of order 2k + 2.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402

from tensormesh import Condenser, Mesh  # noqa: E402
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceField  # noqa: E402
from tensormesh.space.tables import positive_order  # noqa: E402

C = (2.0, 1.5, 0.8)
LAMBDA = C[0] ** 2 + C[1] ** 2 - C[2] ** 2


def exact(x):
    return torch.sin(C[0] * x[..., 0] + 0.5) * torch.cos(C[1] * x[..., 1] - 0.2) * torch.exp(C[2] * x[..., 2])


def exact_grad(x):
    a, b, c = C[0] * x[..., 0] + 0.5, C[1] * x[..., 1] - 0.2, torch.exp(C[2] * x[..., 2])
    return torch.stack([C[0] * torch.cos(a) * torch.cos(b) * c,
                        -C[1] * torch.sin(a) * torch.sin(b) * c,
                        C[2] * torch.sin(a) * torch.cos(b) * c], -1)


class Poisson(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, gradu, gradv):
        return (gradu * gradv).sum()

    def forward_vector(self, v, f):
        return f * v


def solve(mesh, degree, batch_size):
    """(n_dofs, L2 error, H1 seminorm error, seconds) on one mesh."""
    start = time.perf_counter()
    V = FunctionSpace(mesh, "Lagrange", degree)
    tet = V.cell
    stiffness = Poisson.from_spaces({"u": V}, quadrature_order=positive_order(tet, max(1, 2 * degree - 2)))
    loads = Poisson.from_spaces({"u": V}, quadrature_order=positive_order(tet, 2 * degree + 2))
    K = stiffness(batch_size=batch_size)
    E, Q = mesh.entities.n_cell, loads.n_quadrature
    f = LAMBDA * exact(loads.x)
    b = loads.assemble_vector(quadrature_data={"f": f.reshape(E, Q)}, batch_size=batch_size)
    layout = stiffness.layout
    cond = Condenser(layout.boundary_mask("u"), layout.cat({"u": V.interpolate(exact)}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    ev = V.evaluator(quadrature_order=positive_order(tet, 2 * degree + 2))
    l2 = torch.sqrt(((ev.value(u) - exact(ev.x)) ** 2 * ev.JxW).sum())
    h1 = torch.sqrt((((ev.grad(u) - exact_grad(ev.x)) ** 2).sum(-1) * ev.JxW).sum())
    if mesh.points.is_cuda:
        torch.cuda.synchronize()
    return V.n_dofs, float(l2), float(h1), time.perf_counter() - start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--h", type=float, nargs="+", default=[0.5, 0.34, 0.25, 0.2],
                        help="characteristic lengths of the gmsh meshes (1 / h edges along a side)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096, help="cells per assembly chunk")
    parser.add_argument("--fit", type=int, default=3, help="number of finest meshes of the least-squares orders")
    parser.add_argument("--json", default=None, help="write the results to this file")
    args = parser.parse_args(argv)

    meshes = []
    for h in args.h:
        mesh = Mesh.gen_cube(chara_length=h).to(device=args.device).double()
        h_mean = (1.0 / mesh.entities.n_cell) ** (1.0 / 3.0)
        if meshes and abs(math.log(meshes[-1][2] / h_mean)) < 0.05:
            print(f"skipping h_gmsh = {h}: {mesh.entities.n_cell} cells, as many as the previous mesh")
            continue
        meshes.append((h, mesh, h_mean))

    results, summary = [], []
    for degree in args.degrees:
        print(f"Lagrange degree {degree} (optimal orders: L2 {degree + 1}, H1 {degree})")
        print(f"{'h_gmsh':>7} {'cells':>8} {'h_mean':>8} {'DOFs':>9} {'L2 error':>11} {'order':>6} "
              f"{'H1 error':>11} {'order':>6} {'time [s]':>9}")
        previous = None
        for h, mesh, h_mean in meshes:
            n_dofs, l2, h1, seconds = solve(mesh, degree, args.batch_size)
            row = dict(degree=degree, h_gmsh=h, cells=mesh.entities.n_cell, h_mean=h_mean, dofs=n_dofs,
                       l2=l2, h1=h1, seconds=seconds, l2_order=None, h1_order=None)
            if previous is not None:
                ratio = math.log(previous["h_mean"] / h_mean)
                row["l2_order"] = math.log(previous["l2"] / l2) / ratio
                row["h1_order"] = math.log(previous["h1"] / h1) / ratio
            o2 = "" if row["l2_order"] is None else f"{row['l2_order']:.2f}"
            o1 = "" if row["h1_order"] is None else f"{row['h1_order']:.2f}"
            print(f"{h:7.3f} {row['cells']:8d} {h_mean:8.4f} {n_dofs:9d} {l2:11.3e} {o2:>6} {h1:11.3e} {o1:>6} "
                  f"{seconds:9.2f}")
            results.append(row)
            previous = row
        rows = [r for r in results if r["degree"] == degree][-args.fit:]
        if len(rows) >= 2:
            # least-squares slopes of log(error) against log(h_mean) over the finest meshes
            fit = [fitted_order([r["h_mean"] for r in rows], [r[key] for r in rows]) for key in ("l2", "h1")]
            print(f"  fitted orders over the {len(rows)} finest meshes: L2 {fit[0]:.2f}, H1 {fit[1]:.2f}")
            summary.append(dict(degree=degree, meshes=len(rows), l2_fit=fit[0], h1_fit=fit[1]))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(dict(device=args.device, torch=torch.__version__, results=results, fits=summary),
                      handle, indent=2)
    return results


def fitted_order(h, error):
    """The slope of the least-squares line through (log h, log error)."""
    x, y = [math.log(v) for v in h], [math.log(v) for v in error]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


if __name__ == "__main__":
    main()
