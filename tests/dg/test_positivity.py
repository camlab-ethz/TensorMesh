"""Tests of the positivity-preserving limiter of Zhang, Xia and Shu (``tensormesh.dg.PositivityLimiter``).

* The special quadrature of the limiter's point set: exact for degree ``p``, positive weights, the facet points with
  the weight ``(2/3) ŵ_1 w_β``; the point set holds the cell and facet quadrature points of the residual.
* A state positive in the mean but not at the points (a perturbation with zero cell means; one unlimited step of
  Sod's shock tube with the jump on facets): limited, it passes ``check_admissible`` at every point the residual
  evaluates; the cell means and the integrals are unchanged to round-off; cells admissible at their points are
  returned bitwise; the floors ``ε ρ̄`` and ``ε p(w̄)`` hold at every point of the set. Copies of a cell of the
  low-density vortex: the relative floors alone leave negative pressures (round-off at points of low density), the
  floors above the round-off do not.
* A cell mean that is not admissible: ``InadmissibleStateError`` with ``where = "cell mean"``, the cell, the value
  and the stage (density, pressure, not finite, batch).
* SSPRK3 steps with the limiter as stage hook from the sharp Sod start (Rusanov): no failure, every stage value
  admissible at every point; without it the check stops the first step.
* ``time_step``: the bound ``(2/3) ŵ_1 |K| / (|∂K| a_K)`` for a uniform flow.
* Batches, gradients against finite differences (through the limiter and through a hooked step), the memo of the
  hook, curved cells (the curved mean), float32, errors, CUDA (guarded).
* The example ``examples/fluid/dg_euler/forward_step.py`` (the Mach 3 step): stopped in the first step without the
  limiter, admissible to the end with it.
"""
import importlib.util
import math
import os
import warnings

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.dg import (AdmissibilityCheck, ArtificialViscosity, CompressibleEuler, CompressibleNavierStokes,
                           InadmissibleStateError, LinearAdvection, PositivityLimiter)
from tensormesh.dg.positivity import _gauss_lobatto, _lobatto_size, _zhang_shu_rule
from tensormesh.ode import SSPRK3, Stage
from tensormesh.space import FunctionSpace

from ..space import _reference as R

DT = torch.float64
E_ = CompressibleEuler
LEFT = (1.0, 0.0, 0.0, 2.5)          # (rho, rho u, rho v, E) of (rho, u, p) = (1, 0, 1), gamma = 1.4
RIGHT = (0.125, 0.0, 0.0, 0.25)      # of (0.125, 0, 0.1)


# ======================================================================================
# problems
# ======================================================================================
def strip(n, rows=2):
    """[0, 1] x [0, rows / n] as n x rows squares, two triangles each; the groups "walls" and "ends"."""
    h = 1.0 / n
    X, Y = np.meshgrid(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, rows * h, rows + 1), indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], 1)
    cells = []
    for i in range(n):
        for j in range(rows):
            a = i * (rows + 1) + j
            cells += [[a, a + rows + 1, a + rows + 2], [a, a + rows + 2, a + 1]]
    mesh = Mesh(meshio.Mesh(points=points, cells=[("triangle", np.array(cells, dtype=np.int64))]))
    ids = mesh.entities.boundary_facets.cpu()
    y = mesh.points.detach().cpu()[mesh.entities.facets[ids].cpu()][..., 1]
    wall = ((y.abs() < 1e-12) | ((y - rows * h).abs() < 1e-12)).all(1)
    return mesh, {"walls": ids[wall], "ends": ids[~wall]}


def sod(degree, n=16, riemann="rusanov", shock_capturing=None, device="cpu"):
    """Sod with the jump on facets: the law (walls, the Riemann data at the ends) and the state, constant per cell."""
    mesh, groups = strip(n)
    V = FunctionSpace(mesh, "DG", degree)
    left, right = torch.tensor(LEFT, dtype=DT), torch.tensor(RIGHT, dtype=DT)

    def data(x, t=0.0):
        return torch.where(x[..., :1] < 0.5, left.to(x), right.to(x))
    law = E_.from_space(V, riemann=riemann, boundary=groups, conditions={"walls": "wall", "ends": data},
                        shock_capturing=shock_capturing)
    return law.to(device), law.project(data).to(device)


def euler_on(name="tri", degree=1, **kwargs):
    V = FunctionSpace(R.fixture(name), "DG", degree)
    return E_.from_space(V, riemann="rusanov", conditions={"boundary": "wall"}, **kwargs)


def smooth_state(law):
    """An admissible smooth state: density 1 + 0.2 sin, velocity (0.3, -0.2), pressure 1 + 0.3 cos."""
    def fn(x):
        rho = 1.0 + 0.2 * torch.sin(2.0 * x[..., 0] + x[..., 1])
        p = 1.0 + 0.3 * torch.cos(x[..., 0] - 1.5 * x[..., 1])
        v = torch.zeros_like(x)
        v[..., 0], v[..., 1] = 0.3, -0.2
        return E_.conservative(rho, v, p, law.gamma)
    return law.project(fn)


def means(law, limiter, u):
    """[*batch, E, C]: the cell means the limiter preserves (an independent evaluation: the law's mass matrix)."""
    E, nb, C = law._n_cells, law.space.nb, law.components
    one = torch.ones(law.n_dofs, 1, dtype=u.dtype, device=u.device).expand(law.n_dofs, C)
    Mu = law.mass(u).reshape(tuple(u.shape[:-2]) + (E, nb, C)).sum(-2)                 # ∫_K u
    volume = law.mass(one.contiguous()).reshape(E, nb, C).sum(-2)                      # |K|
    return Mu / volume


def perturbed(law, limiter, u, size=3.0, seed=0):
    """``u`` plus a random perturbation with zero cell means on every other cell: the same means, values far from
    them at the points of the perturbed cells."""
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(u.shape, generator=g, dtype=u.dtype).to(u.device)
    d = d - means(law, limiter, d).repeat_interleave(law.space.nb, dim=-2)            # zero means (nodal basis)
    scale = means(law, limiter, u).abs().repeat_interleave(law.space.nb, dim=-2)
    every_other = (torch.arange(law._n_cells, device=u.device) % 2 == 0).repeat_interleave(law.space.nb)
    return u + size * scale * d * every_other[:, None].to(u.dtype)


def point_values(limiter, u):
    """[*batch, E, P, C]: ``u`` at the points of the limiter's set."""
    law = limiter.law
    T = limiter._tables(u.dtype, u.device)["value"]
    c = u.reshape(tuple(u.shape[:-2]) + (law._n_cells, law.space.nb, law.components))
    return torch.einsum("pb,...ebc->...epc", T, c)


def stepper(law, hook=None):
    return SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=hook)


# ======================================================================================
# the special quadrature and the point set
# ======================================================================================
def test_gauss_lobatto():
    u, w = _gauss_lobatto(3)
    assert np.allclose(u, [-0.5, 0.0, 0.5], atol=1e-15) and np.allclose(w, [1 / 6, 2 / 3, 1 / 6], atol=1e-15)
    for n in range(2, 8):
        u, w = _gauss_lobatto(n)
        assert w.sum() == pytest.approx(1.0, abs=1e-14) and w[0] == pytest.approx(1 / (n * (n - 1)), abs=1e-14)
        for k in range(2 * n - 2):                                    # exact for degree 2n - 3
            assert (w * u ** k).sum() == pytest.approx((0.5 ** (k + 1) - (-0.5) ** (k + 1)) / (k + 1), abs=1e-14)
    assert [_lobatto_size(p) for p in range(7)] == [2, 2, 3, 3, 4, 4, 5]


@pytest.mark.parametrize("degree", range(0, 7))
def test_zhang_shu_rule(degree):
    """Exact for degree p (barycentric monomials), positive weights, the facet points with (2/3) ŵ_1 w_β."""
    x, w = np.polynomial.legendre.leggauss(degree + 1)
    r, w = (x + 1) / 2, w / 2
    bary, weights = _zhang_shu_rule(degree, r, w)
    assert np.allclose(bary.sum(1), 1.0, atol=1e-15) and (bary > -1e-15).all() and (weights > 0).all()
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            exact = 2 * math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            assert (weights * bary[:, 1] ** i * bary[:, 2] ** j).sum() == pytest.approx(exact, abs=1e-15)
    n = _lobatto_size(degree)
    edge = (bary < 1e-12).any(1)
    assert edge.sum() == 3 * len(r)
    assert np.allclose(np.sort(weights[edge]), np.sort(np.tile(2 / 3 * w / (n * (n - 1)), 3)), atol=1e-15)
    assert (~edge).sum() == 3 * (n - 2) * len(r)
    with pytest.raises(ValueError, match="symmetric"):
        _zhang_shu_rule(degree, r ** 1.1, w)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_point_set_holds_the_points_of_the_residual(degree):
    law = euler_on("tri", degree)
    limiter = PositivityLimiter(law)
    points, n_cell = limiter._points()
    keys = {tuple(round(c, 12) for c in row) for row in points.tolist()}
    cell = law.space._cell_tables(law.quadrature_order)["xi"]
    facet = law.space._facet_tables(law.facet_quadrature_order)["xi"].reshape(-1, 2)
    assert n_cell == cell.shape[0] and torch.equal(points[:n_cell], cell)
    assert all(tuple(round(c, 12) for c in row) in keys for row in facet.tolist())
    inside = (points > 1e-12).all(1) & (points.sum(1) < 1 - 1e-12)
    assert int(inside.sum()) >= 3 * (_lobatto_size(degree) - 2) * (degree + 1)
    # the physical points: the facet traces of every cell are among them
    x = limiter._x(limiter._tables(DT, torch.device("cpu")))                         # [E, P, 2]
    tr = law.interior
    for side in ("minus", "plus"):
        cells = tr.cells(side)
        d = torch.cdist(tr.x, x[cells], compute_mode="donot_use_mm_for_euclid_dist")     # [F, Qf, P]
        assert float(d.amin(-1).max()) < 1e-12


# ======================================================================================
# the limiter on single states
# ======================================================================================
@pytest.mark.parametrize("name,degree", [("tri", 1), ("tri", 2), ("tri", 3), ("tri6c", 2)])
def test_limited_state_admissible_means_and_totals_kept(name, degree):
    law = euler_on(name, degree)
    limiter = PositivityLimiter(law)
    u = perturbed(law, limiter, smooth_state(law), size=3.0)
    with pytest.raises(InadmissibleStateError):
        law.check_admissible(u)
    out = limiter(0.0, u)
    minima = law.check_admissible(out)                                                # every point of the residual
    assert minima["density"] > 0 and minima["pressure"] > 0
    before, after = means(law, limiter, u), means(law, limiter, out)
    assert float((after - before).abs().max()) <= 1e-14 * float(before.abs().max())
    totals = law.integral(u), law.integral(out)
    assert torch.allclose(totals[0], totals[1], rtol=0, atol=1e-14 * float(totals[0].abs().max()))
    assert limiter.limited_cells > 0 and limiter.calls == 1
    # the floors at every point of the set, and cells admissible at their points untouched
    values = point_values(limiter, out)
    rho_bar, _, p_bar = E_.primitive(before, law.gamma)
    rho, _, p = E_.primitive(values, law.gamma)
    eps = 1e-13
    assert bool((rho >= eps * rho_bar[..., None] * (1 - 1e-6)).all())
    assert bool((p >= eps * p_bar[..., None] * (1 - 1e-6) - 1e-14).all())
    raw_rho, _, raw_p = E_.primitive(point_values(limiter, u), law.gamma)
    good = (raw_rho.amin(-1) >= 0.5 * rho_bar) & (raw_p.amin(-1) >= 0.5 * p_bar)      # above every floor
    bad = (raw_rho.amin(-1) <= 0) | (raw_p.amin(-1) <= 0)
    blocks = (u.reshape(law._n_cells, law.space.nb, 4), out.reshape(law._n_cells, law.space.nb, 4))
    assert bool(good.any()) and torch.equal(blocks[0][good], blocks[1][good])
    assert bool(bad.any()) and bool((blocks[0][bad] != blocks[1][bad]).flatten(1).any(1).all())


def test_admissible_state_returned_bitwise():
    law = euler_on("tri", 2)
    limiter = PositivityLimiter(law)
    u = smooth_state(law)
    assert torch.equal(limiter(0.0, u), u) and limiter.limited_cells == 0


def test_one_unlimited_sod_step_limited():
    """The failure of the sharp start (one unlimited step from the jump on facets, HLLC, artificial viscosity):
    negative pressure on facet traces, admissible means; limited, admissible at every point with the same means."""
    law, u0 = sod(1, riemann="hllc", shock_capturing=ArtificialViscosity())
    u1 = stepper(law).step(0.0, u0, float(law.time_step(u0)))
    with pytest.raises(InadmissibleStateError, match="pressure"):
        law.check_admissible(u1)
    limiter = PositivityLimiter(law)
    out = limiter(0.0, u1)
    assert law.check_admissible(out)["pressure"] > 0
    assert torch.allclose(means(law, limiter, out), means(law, limiter, u1), rtol=0, atol=1e-14)


#: a cell of the low-density vortex (beta = 10.0828, 64 x 64 cells of [-10, 10]^2, p = 1, Rusanov, the eleventh step):
#: the nodal values (rho, rho u, rho v, E) at its vertices
NEAR_VACUUM = ([[0.006948057787852371, 0.01191196552384584, 0.002740832682667926, 0.012649282801881583],
                [0.003647759074771142, 0.004709507820735065, 0.0030470476341472263, 0.0045981241350035425],
                [-0.0009259966126922674, -0.0013528011885906915, -0.0008818217431504959, -0.0011427605459194664]],
               [[-0.3125, -0.3125], [0.0, -0.3125], [0.0, 0.0]])


@pytest.mark.parametrize("roundoff", [True, False])
def test_floors_above_the_roundoff_near_vacuum(monkeypatch, roundoff):
    """The cell of NEAR_VACUUM (mean density 3.2e-3, pressure 3.7e-4; a point of density 4.1e-5 with a negative
    pressure) on 4000 cells, every copy perturbed by 1 % and scaled by 1e-2 to 1e2 (a p = 1 function is the same at the
    reference points of every cell). With the relative floors alone (no round-off term) the root t_x is off by
    round-off where the density at the point is far below the mean, and the limited pressure is negative at points
    of some of the cells (351 of the 4000 here; the cell itself gave -1.1e-17 against the floor 3.7e-17); with the
    floors above the round-off every point is admissible. The means are kept either way."""
    values, _ = NEAR_VACUUM
    mesh, groups = strip(1000)
    law = E_.from_space(FunctionSpace(mesh, "DG", 1), riemann="rusanov", boundary=groups,
                        conditions={"walls": "wall", "ends": "wall"})
    E = law._n_cells
    g = torch.Generator().manual_seed(1)
    c = torch.tensor(values, dtype=DT).expand(E, 3, 4)
    c = c * (1 + 1e-2 * torch.randn(c.shape, generator=g, dtype=DT))
    u = (c * 10 ** (4 * torch.rand(E, 1, 1, generator=g, dtype=DT) - 2)).reshape(E * 3, 4)
    with pytest.raises(InadmissibleStateError, match="pressure"):
        law.check_admissible(u)
    if not roundoff:
        import tensormesh.dg.positivity as positivity
        monkeypatch.setattr(positivity, "_ROUNDOFF", 0)                   # the relative floors alone
    limiter = PositivityLimiter(law)
    out = limiter.limit(u)
    assert limiter.limited_cells > E // 2
    assert torch.allclose(means(law, limiter, out), means(law, limiter, u), rtol=1e-13, atol=0)
    rho, _, p = E_.primitive(point_values(limiter, out), law.gamma)
    failed = int(((rho <= 0) | (p <= 0)).any(-1).sum())
    if roundoff:
        assert failed == 0
        minima = law.check_admissible(out)
        assert minima["density"] > 0 and minima["pressure"] > 0
    else:
        assert failed > E // 100, failed                                    # 351 of 4000 here
        with pytest.raises(InadmissibleStateError, match="pressure"):
            law.check_admissible(out)


def test_batch_equals_entries():
    law = euler_on("tri", 2)
    limiter = PositivityLimiter(law)
    a = perturbed(law, limiter, smooth_state(law), seed=1)
    b = perturbed(law, limiter, smooth_state(law), seed=2)
    out = limiter.limit(torch.stack([a, b]))
    for entry, single in zip(out, (limiter.limit(a), limiter.limit(b))):
        assert torch.allclose(entry, single, rtol=0, atol=1e-14)


# ======================================================================================
# inadmissible means
# ======================================================================================
def _with_mean(law, u, cell, component, value):
    """``u`` with the mean of ``component`` on ``cell`` set to ``value`` (a constant shift of the nodal values)."""
    nb = law.space.nb
    blocks = u.clone().reshape(-1, law._n_cells, nb, law.components)
    mean = means(law, None, u).reshape(-1, law._n_cells, law.components)[:, cell, component]
    blocks[:, cell, :, component] += (value - mean)[:, None]
    return blocks.reshape(u.shape)


def test_inadmissible_mean_rejected():
    law = euler_on("tri", 1)
    limiter = PositivityLimiter(law)
    u = smooth_state(law)
    stage = Stage(2, 3, 0.25, 0.01)
    bad = _with_mean(law, u, 5, 0, -0.5)                         # density mean -0.5 (p = 1: nodal mean = cell mean)
    with pytest.raises(InadmissibleStateError) as info:
        limiter(0.3, bad, stage)
    report = info.value.report
    assert (report.where, report.index, report.cell, report.quantity, report.point) == ("cell mean", 5, 5,
                                                                                         "density", None)
    assert report.value == pytest.approx(-0.5, abs=1e-13) and report.stage is stage and report.time == 0.3
    assert report.minima["density"] == pytest.approx(-0.5, abs=1e-13)
    assert "the mean of cell 5" in str(info.value) and "quadrature point" not in str(info.value)
    centroid = law.evaluator.points[law.evaluator.elements[5]].mean(0)
    assert np.allclose(report.x, centroid.tolist(), atol=1e-14)
    # pressure: the energy of the mean below its kinetic energy
    bad = _with_mean(law, u, 7, 3, 0.01)
    report = pytest.raises(InadmissibleStateError, limiter, 0.0, bad).value.report
    assert (report.quantity, report.index) == ("pressure", 7) and report.value < 0
    # not finite, first; and a batch index
    bad = torch.stack([u, _with_mean(law, _with_mean(law, u, 3, 0, -1.0), 9, 1, math.inf)])
    report = pytest.raises(InadmissibleStateError, limiter, 0.0, bad).value.report
    assert (report.quantity, report.index, report.batch) == ("finite", 9, (1,))
    assert limiter.calls == 0
    # a state and a time in a graph: the report reads them without gradients (no warning)
    t = torch.tensor(0.3, dtype=DT, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bad = _with_mean(law, u, 5, 0, -0.5).requires_grad_(True)
        report = pytest.raises(InadmissibleStateError, limiter, t, 2.0 * bad).value.report
    assert (report.where, report.index, report.time) == ("cell mean", 5, 0.3)


# ======================================================================================
# time stepping
# ======================================================================================
@pytest.mark.parametrize("degree,completed", [(1, 1), (2, 15)])
def test_limited_steps_from_the_sharp_start(degree, completed):
    """Rusanov, no artificial viscosity, the jump on facets, the law's default time step: without the limiter the check
    stops the step after ``completed`` steps; with it twenty steps run, every stage value admissible at every point
    the residual evaluates (at p = 2 the default step is longer than the limiter's bound: no guarantee, measured)."""
    law, u = sod(degree)
    hooked, t, done = stepper(law, AdmissibilityCheck(law)), 0.0, 0
    with pytest.raises(InadmissibleStateError):
        for _ in range(20):
            dt = float(law.time_step(u, t))
            u, t = hooked.step(t, u, dt), t + dt
            done += 1
    assert done == completed
    law, u = sod(degree)
    limiter = PositivityLimiter(law, check=True)
    hooked = stepper(law, limiter)
    u, t = limiter(0.0, u), 0.0
    for _ in range(20):
        dt = float(law.time_step(u, t))
        u, t = hooked.step(t, u, dt), t + dt
    assert limiter.check.minima["pressure"] > 0 and limiter.check.minima["density"] > 0
    assert limiter.limited_cells > 0 and limiter.calls == 1 + 20 * 3     # the start, three stage values per step


@pytest.mark.parametrize("degree,factor", [(0, 1.0), (1, 1 / 3), (2, 1 / 9), (3, 1 / 9), (4, 1 / 18)])
def test_time_step_bound(degree, factor):
    law = euler_on("tri", degree)
    v = torch.tensor([0.3, -0.4], dtype=DT)
    state = E_.conservative(torch.tensor(1.0, dtype=DT), v, torch.tensor(1.0, dtype=DT), law.gamma)
    u = state.expand(law.n_dofs, 4).contiguous()
    a = 0.5 + math.sqrt(1.4)                                          # |v| + c everywhere (walls mirror v)
    ratio = law._cell_size() / 4                                      # |K| / |∂K|
    dt = PositivityLimiter(law).time_step(u)
    assert float(dt) == pytest.approx(factor * float(ratio.min()) / a, rel=1e-13)
    assert float(PositivityLimiter(law).time_step(u, cfl=0.5)) == pytest.approx(0.5 * float(dt), rel=1e-15)


# catches: a time step that is NaN, silently, for a state that is not admissible at a point of S_K that the residual
# does not evaluate (inside a cell: the density below, at least 0.1 at the cell and facet quadrature points, is -0.41
# at the point (1/4, 1/4) of the special quadrature of p = 2), or at a cell point
def test_time_step_rejects_a_state_not_admissible_at_its_points():
    law = euler_on("tri", 2)
    limiter = PositivityLimiter(law)
    u = smooth_state(law)
    nb = law.space.nb
    dip = torch.tensor([0.774819, 5.0, 5.0, 0.464787, 0.720845, 0.720845], dtype=DT)
    u[3 * nb:4 * nb] = E_.conservative(dip, torch.zeros(nb, 2, dtype=DT), torch.ones(nb, dtype=DT), law.gamma)
    assert law.check_admissible(u)["density"] > 0.09, "control: admissible where the residual evaluates it"
    assert float(point_values(limiter, u)[3, :, 0].min()) < -0.4
    with pytest.raises(InadmissibleStateError) as caught:
        limiter.time_step(u, 0.2)
    report = caught.value.report
    assert (report.quantity, report.where, report.index, report.time) == ("density", "limiter point", 3, 0.2)
    assert report.value == pytest.approx(float(point_values(limiter, u)[3, :, 0].min()), rel=1e-12)
    xi = limiter._points()[0][report.point]
    nodes = law.evaluator.points[law.evaluator.elements[3]][:3]
    assert np.allclose(report.x, (nodes[0] + xi[0] * (nodes[1] - nodes[0]) + xi[1] * (nodes[2] - nodes[0])).tolist(),
                       atol=1e-13)
    assert "point %d of the positivity limiter" % report.point in str(caught.value)
    assert math.isnan(float(limiter.time_step(u, 0.2, check=False)))       # the silent result of before
    bad = smooth_state(law)
    bad[6 * nb:7 * nb, 0] = -0.5                                   # the same at every point: a cell point reported
    report = pytest.raises(InadmissibleStateError, limiter.time_step, bad).value.report
    assert (report.where, report.index, report.value) == ("cell", 6, -0.5) and report.point < law.space._cell_tables(
        law.quadrature_order)["xi"].shape[0]
    assert torch.equal(limiter.time_step(smooth_state(law)), limiter.time_step(smooth_state(law), check=False))


# ======================================================================================
# derivatives
# ======================================================================================
def test_gradients_match_finite_differences():
    law = euler_on("small-tri", 2)
    limiter = PositivityLimiter(law)
    u = perturbed(law, limiter, smooth_state(law), size=2.0, seed=3)
    g = torch.Generator().manual_seed(4)
    d = torch.randn(u.shape, generator=g, dtype=DT)
    w = torch.randn(u.shape, generator=g, dtype=DT)
    hooked = stepper(law, limiter)
    dt = 0.2 * float(limiter.time_step(limiter.limit(u)))

    for f in (lambda v: (w * limiter.limit(v)).sum(), lambda v: (w * hooked.step(0.0, v, dt)).sum()):
        x = u.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(f(x), x)
        assert bool(torch.isfinite(grad).all())
        exact = float((grad * d).sum())
        with torch.no_grad():
            fd = [(float(f(u + h * d)) - float(f(u - h * d))) / (2 * h) for h in (1e-5, 1e-6)]
        assert limiter.limited_cells > 0
        assert fd[0] == pytest.approx(exact, rel=1e-7) and fd[1] == pytest.approx(exact, rel=1e-6)


def test_memo_and_reset():
    law = euler_on("tri", 1)
    limiter = PositivityLimiter(law)
    u = perturbed(law, limiter, smooth_state(law))
    out = limiter(0.0, u)
    assert limiter(0.1, out) is out and limiter.calls == 1                # the new state of the step before
    out.add_(0.0)                                                         # an in-place change: checked again
    limiter(0.1, out)
    assert limiter.calls == 2
    limiter.reset()
    assert (limiter.calls, limiter.limited_cells, limiter._last) == (0, 0, None)


# catches: a memo that returns the state limited for other points of the law (update_points moves the means of curved
# cells, and with them the floors) or another epsilon, or that skips the check of check=True at a later time (a
# boundary state admissible before t = 0.5 only)
def test_memo_follows_the_points_and_the_check_the_time():
    law = euler_on("tri6c", 2)
    limiter = PositivityLimiter(law, epsilon=0.5)                  # floors of half the means: new means show
    out = limiter(0.0, perturbed(law, limiter, smooth_state(law), size=6.0))
    assert limiter(0.0, out) is out and limiter.calls == 1
    points = law.evaluator.points.detach().clone()
    law.update_points(points + 0.04 * torch.randn(points.shape, generator=torch.Generator().manual_seed(1),
                                                  dtype=DT))
    again = limiter(0.0, out)
    assert limiter.calls == 2 and torch.equal(again, PositivityLimiter(law, epsilon=0.5).limit(out))
    assert float((again - out).abs().max()) > 1e-3, "control: the means on the new points limit the state again"
    limiter.epsilon = 0.25
    limiter(0.0, again)
    assert limiter.calls == 3                                      # another epsilon: limited again

    good, bad = torch.tensor(LEFT, dtype=DT), torch.tensor((1.0, 0.0, 0.0, -1.0), dtype=DT)   # bad: p = -0.4

    def by_time(x, t=0.0):
        return torch.where(torch.as_tensor(t) < 0.5, good.to(x), bad.to(x)).expand(*x.shape[:-1], 4)
    law = E_.from_space(FunctionSpace(R.fixture("tri"), "DG", 1), riemann="rusanov",
                        conditions={"boundary": by_time})
    limiter = PositivityLimiter(law, check=True)
    out = limiter(0.0, smooth_state(law))
    assert limiter(0.0, out) is out and limiter.check.checks == 1  # the same state at the same time: one check
    with pytest.raises(InadmissibleStateError) as caught:
        limiter(1.0, out)
    assert (caught.value.report.where, caught.value.report.time) == ("exterior state", 1.0)
    assert limiter.calls == 1                                      # limited once


# ======================================================================================
# other laws, cells, precisions; errors
# ======================================================================================
def test_navier_stokes_and_float32():
    V = FunctionSpace(R.fixture("tri"), "DG", 1)
    ns = CompressibleNavierStokes.from_space(V, mu=1e-3, conditions={"boundary": CompressibleNavierStokes.wall()})
    limiter = PositivityLimiter(ns)
    u = perturbed(ns, limiter, smooth_state(ns))
    assert ns.check_admissible(limiter(0.0, u))["pressure"] > 0
    law = euler_on("tri", 2).float()
    limiter = PositivityLimiter(law)
    u = perturbed(law, limiter, smooth_state(law).float())
    out = limiter(0.0, u)
    assert out.dtype == torch.float32 and law.check_admissible(out)["pressure"] > 0


def test_errors():
    V = FunctionSpace(R.fixture("tri"), "DG", 1)
    with pytest.raises(TypeError, match="CompressibleEuler"):
        PositivityLimiter(LinearAdvection.from_space(V, velocity=[1.0, 0.0], inflow=0.0))
    with pytest.raises(NotImplementedError, match="triangles"):
        PositivityLimiter(euler_on("tet", 1))
    law = euler_on("tri", 1)
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        PositivityLimiter(law, epsilon=0.0)
    with pytest.raises(TypeError, match="real"):
        PositivityLimiter(law, epsilon="1e-13")
    with pytest.raises(ValueError, match="cfl"):
        PositivityLimiter(law).time_step(smooth_state(law), cfl=0)
    V2 = FunctionSpace(R.fixture("tri"), "DG", 2)
    with pytest.raises(ValueError, match="facet_quadrature_order >= 3"):            # the special rule not exact
        PositivityLimiter(E_.from_space(V2, conditions={"boundary": "wall"}, facet_quadrature_order=2))
    PositivityLimiter(E_.from_space(V2, conditions={"boundary": "wall"}, facet_quadrature_order=3))
    limiter = PositivityLimiter(law)
    u = smooth_state(law)
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.vmap(lambda v: limiter.limit(v))(torch.stack([u, u]))
    assert "PositivityLimiter(CompressibleEuler" in repr(limiter)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    law = euler_on("tri", 2)
    limiter = PositivityLimiter(law)
    u = perturbed(law, limiter, smooth_state(law))
    cpu = limiter(0.0, u)
    gpu_law = euler_on("tri", 2).to("cuda")
    gpu = PositivityLimiter(gpu_law)(0.0, u.to("cuda"))
    assert torch.allclose(gpu.cpu(), cpu, rtol=0, atol=1e-12)
    bad = _with_mean(law, u, 4, 0, -1.0).to("cuda")
    report = pytest.raises(InadmissibleStateError, PositivityLimiter(gpu_law), 0.0, bad).value.report
    assert (report.where, report.index) == ("cell mean", 4)


def _load_forward_step():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "fluid", "dg_euler", "forward_step.py")
    spec = importlib.util.spec_from_file_location("forward_step_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_forward_step_example():
    """The Mach 3 step of the example on squares of side 1/5 (p = 1, HLLC, artificial viscosity): the tunnel without
    the step (63 squares, 126 triangles) and its groups (inflow at x = 0, outflow at x = 3, walls: every other boundary
    facet); without the limiter the impulsive start stops in its first step with a negative pressure, with it the run
    reaches t_end, every stage value admissible at every point."""
    module = _load_forward_step()
    mesh = module.step_mesh(5)
    groups = module.step_groups(mesh)
    assert {name: int(ids.numel()) for name, ids in groups.items()} == {"inflow": 5, "outflow": 4, "walls": 31}
    assert sorted(torch.cat(list(groups.values())).tolist()) == sorted(mesh.entities.boundary_facets.cpu().tolist())
    with pytest.raises(ValueError, match="multiple of 5"):
        module.step_mesh(12)
    plain = module.run(5, 1, t_end=0.02, limiter=False)
    assert plain["failure"] is not None and plain["failure"].quantity == "pressure" and plain["steps"] == 0
    out = module.run(5, 1, t_end=0.02)
    assert out["failure"] is None and abs(out["time"] - 0.02) < 1e-12 and out["steps"] > 0
    assert out["limited_cells"] > 0 and out["rejected"] == 0
    assert out["min_density"] > 0 and out["min_pressure"] > 0
    assert out["cells"] == 126 and out["density"].shape == (126,) and out["centroids"].shape == (126, 2)
    assert (out["density"] > 0).all() and (out["pressure"] > 0).all()
