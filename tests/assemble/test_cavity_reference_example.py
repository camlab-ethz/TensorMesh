"""The 2-D lid-driven cavity example against Botella & Peyret (1998), Re = 100.

``examples/fluid/cavity/cavity.py`` solves steady incompressible
Navier-Stokes on the unit square with Taylor-Hood elements. The lid y = 1
moves with u_x = 1, but its end points (0, 1) and (1, 1) belong to the
stationary side walls and keep u = 0 (``test_cavity_lid_example.py`` checks
the lid itself). A lid that includes them prescribes u_x = 1, the
wall-normal velocity, at the top of both side walls: the two corner
elements leak, and the error then decays at first order only.

Reference: O. Botella and R. Peyret, "Benchmark spectral results on the
lid-driven cavity flow", Computers & Fluids 27 (1998) 421-433, Chebyshev
collocation with the corner singularity subtracted, Re = 100:

    u_min on x = 1/2:  -0.2140424  at y = 0.4581
    v_max on y = 1/2:   0.1795728  at x = 0.2370
    v_min on y = 1/2:  -0.2538030  at x = 0.8104
"""

import importlib.util
from pathlib import Path

import torch

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "cavity" / "cavity.py"

RE = 100
#: Mesh of the reference run: ``n_grid`` of the example, chara_length 1/20.
N_GRID = 20
#: Botella & Peyret (1998), Re = 100.
REFERENCE = {"u_min": -0.2140424, "v_max": 0.1795728, "v_min": -0.2538030}
#: Absolute tolerance on each extremum (the lid speed is 1), about 1 % of
#: the extrema. With the lid corners at rest the errors are at most 1.3e-4
#: at h = 1/20 and about 1e-5 at h = 1/30, and keep falling faster than
#: first order. With the corners on the lid they fall at first order only,
#: 0.3 h to 0.4 h: at least 1.4e-2 at h = 1/20 and 9.7e-3 at h = 1/30. At
#: h = 1/20, 2e-3 is 15 times the first and 7 times below the second.
ATOL = 2e-3


def _load_example():
    spec = importlib.util.spec_from_file_location("cavity_reference_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _p2_evaluator(points, cells, values):
    """Evaluate the continuous P2 field with nodal ``values`` [n_points, C]
    on the 6-node triangles ``cells`` at points ``xy`` [S, 2] of the mesh.

    The quadratic of each cell is fitted to its six nodes in the reference
    coordinates of its vertices (nodes 0, 1, 2), so the order of the edge
    nodes does not matter.
    """
    cell_xy = points[cells]                                   # [E, 6, 2]
    origin = cell_xy[:, 0]
    jacobian = torch.stack([cell_xy[:, 1] - origin, cell_xy[:, 2] - origin], dim=-1)
    inverse = torch.linalg.inv(jacobian)                      # [E, 2, 2]

    def reference(xy):                                        # [S, 2] -> [E, S, 2]
        return torch.einsum("eij,esj->esi", inverse, xy[None] - origin[:, None])

    def monomials(r):                                         # [..., 2] -> [..., 6]
        a, b = r[..., 0], r[..., 1]
        return torch.stack([torch.ones_like(a), a, b, a * a, a * b, b * b], dim=-1)

    nodes = torch.einsum("eij,ekj->eki", inverse, cell_xy - origin[:, None])
    off_lattice = float((2 * nodes - (2 * nodes).round()).abs().max())
    assert off_lattice < 1e-8 and float(nodes.min()) > -1e-8 \
        and float(nodes.sum(-1).max()) < 1 + 1e-8, \
        "cells are not straight-sided P2 triangles with their vertices first"
    coefficients = torch.linalg.solve(monomials(nodes), values[cells])   # [E, 6, C]

    def evaluate(xy):
        out = []
        for chunk in xy.split(256):
            r = reference(chunk)
            barycentric = torch.cat([r, 1 - r.sum(-1, keepdim=True)], dim=-1)
            inside = (barycentric > -1e-10).all(-1)           # [E, S]
            assert bool(inside.any(0).all()), "sample point outside the mesh"
            cell = inside.long().argmax(0)
            r = r[cell, torch.arange(chunk.shape[0])]
            out.append(torch.einsum("sk,skc->sc", monomials(r), coefficients[cell]))
        return torch.cat(out)

    return evaluate


def _extremum(evaluate, line, component, sign):
    """Maximum (``sign`` = 1) or minimum (-1) of one velocity component along
    ``line(s)``, s in [0, 1], as (value, s): 1001 samples, then 1001 samples
    between the neighbours of the best one."""
    s = torch.linspace(0.0, 1.0, 1001, dtype=torch.float64)
    for _ in range(2):
        f = sign * evaluate(line(s))[:, component]
        k = int(f.argmax())
        best = (sign * float(f[k]), float(s[k]))
        s = torch.linspace(float(s[max(k - 1, 0)]), float(s[min(k + 1, len(s) - 1)]),
                           1001, dtype=torch.float64)
    return best


def _vertical_centreline(s):
    return torch.stack([torch.full_like(s, 0.5), s], dim=-1)


def _horizontal_centreline(s):
    return torch.stack([s, torch.full_like(s, 0.5)], dim=-1)


def _centreline_extrema(mesh, layout, solution):
    """u_min on x = 1/2 and v_max, v_min on y = 1/2 of the velocity in the
    DOF vector ``solution``, each as (value, position along the line)."""
    assert mesh.default_element_type == "triangle6", \
        f"expected a 6-node triangle mesh, got {mesh.default_element_type}"
    cells = mesh.elements("triangle6")
    velocity = torch.full((mesh.n_points, 2), float("nan"), dtype=torch.float64)
    velocity[layout.node_ids("u")] = layout.split(solution)["u"].to(torch.float64)
    assert bool(torch.isfinite(velocity[cells]).all()), \
        "the velocity is not finite on every mesh node of the cells"
    evaluate = _p2_evaluator(mesh.points.to(torch.float64), cells, velocity)
    return {
        "u_min": _extremum(evaluate, _vertical_centreline, 0, -1.0),
        "v_max": _extremum(evaluate, _horizontal_centreline, 1, 1.0),
        "v_min": _extremum(evaluate, _horizontal_centreline, 1, -1.0),
    }


def test_centreline_extrema_match_botella_peyret(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the example caches its gmsh mesh in the working directory
    mesh, layout, sol = _load_example().solve_cavity(re=RE, n_grid=N_GRID, make_plot=False)
    extrema = _centreline_extrema(mesh, layout, sol)
    report = "; ".join(
        f"{key} = {value:+.6f} at {where:.4f} (reference {REFERENCE[key]:+.7f}, "
        f"error {abs(value - REFERENCE[key]):.1e})"
        for key, (value, where) in extrema.items())
    print(f"h = 1/{N_GRID}: {report}")
    off = [key for key, (value, _) in extrema.items() if not abs(value - REFERENCE[key]) <= ATOL]
    assert not off, (
        f"{', '.join(off)} differ from Botella & Peyret (1998) by more than {ATOL:g} "
        f"at h = 1/{N_GRID}: {report}")
