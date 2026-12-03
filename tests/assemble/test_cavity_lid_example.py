"""White-box check of the lid of the lid-driven cavity examples.

The lid is the top wall without the nodes it shares with the side walls,
the two top corners in 2D and the four top edges in 3D: those belong to
walls that do not move and keep the no-slip value. A lid velocity at the
2D corners, or on the 3D edges at x = 0 and x = 1, would carry fluid
through those walls in the elements next to them.
"""

import importlib.util
from pathlib import Path

import torch

EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "fluid" / "cavity"
TOL = 1e-6


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_example", EXAMPLE_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_velocity(velocity, mask, ux):
    expected = torch.zeros_like(velocity[mask])
    expected[:, 0] = ux
    torch.testing.assert_close(velocity[mask], expected, rtol=0.0, atol=1e-12)


def test_cavity_2d_lid_leaves_the_top_corners_at_rest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the example caches its gmsh mesh in the working directory
    example = _load("cavity")
    mesh, layout, sol = example.solve_cavity(n_grid=4, max_iter=1, make_plot=False)
    velocity = layout.split(sol)["u"]                       # P2 velocity at the mesh points
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    top = y > 1.0 - TOL
    corners = top & ((x < TOL) | (x > 1.0 - TOL))
    assert int(corners.sum()) == 2
    assert int((top & ~corners).sum()) > 0
    _assert_velocity(velocity, top & ~corners, 1.0)          # the lid
    _assert_velocity(velocity, corners, 0.0)                 # the corners belong to the side walls
    _assert_velocity(velocity, mesh.boundary_mask & ~top, 0.0)


def test_cavity_3d_lid_leaves_the_top_edges_at_rest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the example caches its gmsh mesh in the working directory
    example = _load("cavity_3d")
    mesh, layout, sol = example.solve_cavity_3d(chara_length=0.5, max_iter=1, make_plot=False)
    velocity = layout.split(sol)["u"]                       # P2 velocity at layout.points("u")
    x_u = layout.points("u")
    x, y, z = x_u[:, 0], x_u[:, 1], x_u[:, 2]
    is_boundary = layout.split(layout.boundary_mask("u"))["u"][:, 0]
    top = y > 1.0 - TOL
    on_x_wall = (x < TOL) | (x > 1.0 - TOL)
    on_z_wall = (z < TOL) | (z > 1.0 - TOL)
    edges = top & (on_x_wall | on_z_wall)
    assert int((edges & on_x_wall & on_z_wall).sum()) == 4  # the four corners
    assert int(edges.sum()) > 4                             # and nodes along the edges between them
    assert int((top & ~edges).sum()) > 0
    assert bool((is_boundary | ~top).all())                 # every top node is a boundary node
    _assert_velocity(velocity, top & ~edges, 1.0)            # the lid
    _assert_velocity(velocity, edges, 0.0)                   # the edges belong to the side walls
    _assert_velocity(velocity, is_boundary & ~top, 0.0)      # the five walls at rest
