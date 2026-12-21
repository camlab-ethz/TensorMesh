"""BR2 on distorted curved cells: the measured behaviour, pinned (the study: examples/fluid/dg_navier_stokes/curved_cells.py).

* ``scaled_jacobian``: 1 on straight cells; ``(1 − a) / (1 + a)`` for ``x = r + a r (1 − r − s)`` and ``(1 − b) / (1 +
  b)`` for ``x = r − b r (1 − r)`` on one ``triangle6`` (Gmsh node order, reordered); not positive on a folded cell;
  0 on a collapsed one (``det J = 0`` everywhere), NaN for points that are not finite; blind to a shear with ``det J =
  1``.
* The heat equation (``LinearAdvection``, zero velocity, ``diffusion=1``, homogeneous Dirichlet data, ``"DG"`` of degree
  3, the default penalty and rules) on those single cells: map A (``a = 0.85``, scaled Jacobian 0.081) has every
  eigenvalue in the left half-plane, but one SSPRK3 step at ``time_step`` amplifies by 5.37; map B (``b = 0.99``,
  0.005) has an eigenvalue with real part 2.6e4: no step is stable. At ``p = 1`` a penalty three times the default
  moves every eigenvalue into the left half-plane and makes the operator dissipate the ``L²`` energy.
* The warning: a law with viscous terms on cells below ``distortion_warning`` warns once, at the line of the caller;
  an inviscid law, a straight mesh and a threshold of 0 do not; assigning shock capturing to an inviscid law on such
  cells warns; ``update_points`` onto such cells warns (once per law); collapsed cells and points that are not finite
  warn.
"""
import math
import warnings

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.dg import ArtificialViscosity, CompressibleEuler, LinearAdvection
from tensormesh.space import FunctionSpace

DT = torch.float64
#: the six nodes of the reference triangle6 in Gmsh order: the vertices, then the midpoints of the edges 01, 12, 20
REFERENCE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])


def one_cell(map_):
    x, y = map_(REFERENCE[:, 0], REFERENCE[:, 1])
    return Mesh(meshio.Mesh(points=np.stack([x, y], 1), cells=[("triangle6", np.arange(6)[None])]), reorder=True)


def map_a(a):
    return lambda r, s: (r + a * r * (1 - r - s), s)


def map_b(b):
    return lambda r, s: (r - b * r * (1 - r), s)


def heat(mesh, degree=3, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return LinearAdvection.from_space(FunctionSpace(mesh, "DG", degree), velocity=[0.0, 0.0], diffusion=1.0,
                                          inflow=0.0, **kwargs)


def collapsed_cell():
    """One triangle6 with its six nodes on a line (vertices at x = 0, 1, 3, edge nodes at the midpoints)."""
    v = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    nodes = np.concatenate([v, (v + v[[1, 2, 0]]) / 2])
    return Mesh(meshio.Mesh(points=nodes, cells=[("triangle6", np.arange(6)[None])]), reorder=True)


def spectrum(law):
    n = law.n_dofs
    columns = law.rhs(torch.eye(n, dtype=DT)[:, :, None], 0.0)[..., 0]               # [n (unit vector), n]
    return torch.linalg.eigvals(columns.T)


def ssprk3_radius(z):
    return float((1 + z + z ** 2 / 2 + z ** 3 / 6).abs().max())


def test_scaled_jacobian():
    straight = Mesh(meshio.Mesh(points=REFERENCE[:3], cells=[("triangle", np.arange(3)[None])]))
    assert torch.equal(heat(straight, 1).scaled_jacobian, torch.ones(1, dtype=DT))
    for a in (0.2, 0.85):
        assert float(heat(one_cell(map_a(a)), 1).scaled_jacobian) == pytest.approx((1 - a) / (1 + a), rel=1e-12)
    assert float(heat(one_cell(map_b(0.99)), 1).scaled_jacobian) == pytest.approx(0.01 / 1.99, rel=1e-12)
    assert float(heat(one_cell(map_a(1.5)), 1).scaled_jacobian) < 0                  # folded: det J < 0 near r = 1
    assert float(heat(collapsed_cell(), 1).scaled_jacobian) == 0.0                     # det J = 0 everywhere: not 0/0
    sheared = heat(one_cell(lambda r, s: (r + 1.0 * s * s, s)), 1)                    # det J = 1: not seen
    assert float(sheared.scaled_jacobian) == pytest.approx(1.0, rel=1e-12)
    law = heat(one_cell(map_a(0.85)), 1)
    assert law.scaled_jacobian is law.scaled_jacobian                                 # cached


def test_heat_operator_on_map_a_unstable_at_the_default_step():
    law = heat(one_cell(map_a(0.85)))
    lam = spectrum(law)
    dt = float(law.time_step(torch.zeros(law.n_dofs, 1, dtype=DT)))
    assert float(lam.real.max()) == pytest.approx(-61.77, rel=1e-3)                    # stable operator ...
    assert float(lam.real.min()) == pytest.approx(-15310.96, rel=1e-6)
    assert ssprk3_radius(dt * lam) == pytest.approx(5.374, rel=1e-3)                  # ... unstable default step
    assert ssprk3_radius(0.315 / 0.5 * dt * lam) <= 1 + 1e-10 < ssprk3_radius(0.32 / 0.5 * dt * lam)


def test_heat_operator_on_map_b_has_growing_modes():
    law = heat(one_cell(map_b(0.99)))
    lam = spectrum(law)
    assert float(lam.real.max()) == pytest.approx(2.598e4, rel=1e-3)                  # no step is stable
    assert float(lam.real.min()) == pytest.approx(-67956.37, rel=1e-6)


def energy_rate(law):
    """The largest eigenvalue of the symmetric part of the operator in the inner product of the mass matrix."""
    eye = torch.eye(law.n_dofs, dtype=DT)[:, :, None]
    R = law.rhs(eye, 0.0)[..., 0].T
    M = law.mass(eye)[..., 0].T
    A = M @ R
    L_inv = torch.linalg.inv(torch.linalg.cholesky(0.5 * (M + M.T)))
    return float(torch.linalg.eigvalsh(L_inv @ (0.5 * (A + A.T)) @ L_inv.T).max())


def test_larger_penalty_stabilises_map_b():
    mesh = one_cell(map_b(0.99))
    default = heat(mesh, 1)
    assert default.viscous_penalty == 4.0
    assert float(spectrum(default).real.max()) == pytest.approx(1683.0, rel=1e-3)      # growing modes ...
    assert energy_rate(default) == pytest.approx(2155.0, rel=1e-3)
    law = heat(mesh, 1, viscous_penalty=12.0)
    lam = spectrum(law)
    assert float(lam.real.max()) == pytest.approx(-908.5, rel=1e-3)                    # ... none at three times it,
    assert energy_rate(law) == pytest.approx(-365.2, rel=1e-3)                         # and the L² energy decays
    assert float(lam.real.min()) == pytest.approx(-4540.0, rel=1e-3)                   # at the price of stiffness


def test_distortion_warning():
    distorted = one_cell(map_a(0.85))                                                 # 0.081
    V = FunctionSpace(distorted, "DG", 1)
    with pytest.warns(RuntimeWarning, match=r"1 of 1 curved cells have a scaled Jacobian .* below 0\.3") as caught:
        law = LinearAdvection.from_space(V, velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
    assert [w.filename for w in caught if "scaled Jacobian" in str(w.message)] == [__file__]   # the caller's line
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law._warn_distortion()                                                        # once per law
        CompressibleEuler.from_space(V, conditions={"boundary": "wall"})              # inviscid: nothing to warn
        LinearAdvection.from_space(FunctionSpace(one_cell(map_a(0.2)), "DG", 1), velocity=[0.0, 0.0],
                                   diffusion=1.0, inflow=0.0)                         # 0.667: above the threshold

        class Quiet(LinearAdvection):
            distortion_warning = 0.0
        Quiet.from_space(V, velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
        gas = CompressibleEuler.from_space(V, conditions={"boundary": "wall"})
    with pytest.warns(RuntimeWarning, match="scaled Jacobian") as caught:
        gas.shock_capturing = ArtificialViscosity()                                   # now viscous
    assert [w.filename for w in caught if "scaled Jacobian" in str(w.message)] == [__file__]


def test_distortion_warning_after_update_points():
    mild = FunctionSpace(one_cell(map_a(0.2)), "DG", 1)                               # 0.667: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law = LinearAdvection.from_space(mild, velocity=[0.0, 0.0], diffusion=1.0, inflow=0.0)
        law.update_points(law.evaluator.points.detach() * 2.0)                       # still 0.667
    distorted = one_cell(map_a(0.85)).points.to(law.evaluator.points)
    with pytest.warns(RuntimeWarning, match=r"scaled Jacobian .* the smallest 0\.081") as caught:
        law.update_points(distorted)
    assert [w.filename for w in caught if "scaled Jacobian" in str(w.message)] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law.update_points(distorted.clone())                                          # once per law


def test_collapsed_and_non_finite_cells_warn():
    with pytest.warns(RuntimeWarning, match=r"scaled Jacobian .* the smallest 0 "):
        heat_ = LinearAdvection.from_space(FunctionSpace(collapsed_cell(), "DG", 1), velocity=[0.0, 0.0],
                                           diffusion=1.0, inflow=0.0)
    assert float(heat_.scaled_jacobian) == 0.0
    law = heat(one_cell(map_a(0.2)), 1)
    points = law.evaluator.points.detach().clone()
    points[4, 0] = float("nan")
    with pytest.warns(RuntimeWarning, match=r"scaled Jacobian .* or not finite, the smallest nan"):
        law.update_points(points)
    assert math.isnan(float(law.scaled_jacobian))
