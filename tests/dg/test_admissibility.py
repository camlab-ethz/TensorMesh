"""Tests of the admissibility check of the DG laws (``tensormesh.dg.admissibility``, ``ConservationLaw.check_admissible``,
the check of ``time_step``) and of its stage hook ``AdmissibilityCheck``.

* Sod's shock tube with the jump on facets (constant cells, ``p = 1``, HLLC, the default artificial viscosity): after
  one SSPRK3 step the pressure is positive at every cell quadrature point but negative on facet traces, the state is
  finite, and the time step of the stepped state was NaN. The check as a stage hook stops the step at its end (the
  start and both inner stage values pass), with the time, the stage, the place and the value; ``check_admissible`` and
  ``time_step`` raise the same report on the stepped state; ``time_step(..., check=False)`` returns the NaN of before.
  At ``p = 2`` the same start stays admissible and the hooked steps equal the plain ones bitwise.
* The report is the worst point: its value is the state of the reported cell at the reported point, evaluated
  independently through ``FunctionSpace.tabulate``, the point lies on the reported facet, and the value is the smallest
  over every point set, enumerated independently by evaluators and traces built from the space; cell points, interior
  traces, non-finite states (first), batch indices, exterior states and viscous exterior states.
* ``time_step`` with the check equals ``time_step`` without it for admissible states (it reuses the evaluated states).
* A law without ``admissibility`` (advection): finite states only; ``time_step`` unchanged. A custom quantity, and
  malformed results.
* ``AdmissibilityCheck``: the skipped re-check of the state at the start of a step, the running minima, inference
  tensors, ``reset``.
* Derivatives: hooked SSPRK3 steps give the same outputs, gradients and second derivatives, bitwise.
* ``torch.func``: a ``RuntimeError`` that says why. Errors pickle with their report.
* CUDA (guarded): the report of the CPU.
"""
import dataclasses
import math
import pickle

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.dg import (AdmissibilityCheck, AdmissibilityReport, ArtificialViscosity, CompressibleEuler,
                           CompressibleNavierStokes, InadmissibleStateError, LinearAdvection)
from tensormesh.ode import SSPRK3, Stage
from tensormesh.space import FunctionSpace

from ..space import _reference as R

DT = torch.float64
E_ = CompressibleEuler
NS = CompressibleNavierStokes
LEFT = (1.0, 0.0, 0.0, 2.5)          # (rho, rho u, rho v, E) of (rho, u, p) = (1, 0, 1), gamma = 1.4
RIGHT = (0.125, 0.0, 0.0, 0.25)      # of (0.125, 0, 0.1)


# ======================================================================================
# problems
# ======================================================================================
def strip(n, rows=2):
    """[0, 1] x [0, rows / n] as n x rows squares, two triangles each; the groups "walls" (the long sides) and
    "ends"."""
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
    y = mesh.points.detach().cpu()[mesh.entities.facets[ids].cpu()][..., 1]          # [F, 2]
    wall = ((y.abs() < 1e-12) | ((y - rows * h).abs() < 1e-12)).all(1)
    return mesh, {"walls": ids[wall], "ends": ids[~wall]}


def sharp_sod(degree, n=16, device="cpu"):
    """Sod with the jump on facets (n even): the law (HLLC, walls, the Riemann data at the ends, the default
    artificial viscosity) and the state, constant per cell."""
    mesh, groups = strip(n)
    V = FunctionSpace(mesh, "DG", degree)
    left, right = torch.tensor(LEFT, dtype=DT), torch.tensor(RIGHT, dtype=DT)

    def riemann(x, t=0.0):
        return torch.where(x[..., :1] < 0.5, left.to(x), right.to(x))
    law = E_.from_space(V, riemann="hllc", boundary=groups, conditions={"walls": "wall", "ends": riemann},
                        shock_capturing=ArtificialViscosity())
    u = law.project(riemann)
    return law.to(device), u.to(device), groups


def euler_on(name="tri", degree=1, conditions=None, **kwargs):
    V = FunctionSpace(R.fixture(name), "DG", degree)
    return E_.from_space(V, riemann="hllc", conditions=conditions or {"boundary": "wall"}, **kwargs)


def smooth_state(law, shift=0.0):
    """An admissible smooth state: density 1 + 0.2 sin, velocity (0.3, -0.2), pressure 1 + 0.3 cos."""
    def fn(x):
        rho = 1.0 + 0.2 * torch.sin(2.0 * x[..., 0] + x[..., 1] + shift)
        p = 1.0 + 0.3 * torch.cos(x[..., 0] - 1.5 * x[..., 1] + shift)
        v = torch.zeros_like(x)
        v[..., 0], v[..., 1] = 0.3, -0.2
        return E_.conservative(rho, v, p, law.gamma)
    return law.project(fn)


def stepper(law, hook=None):
    return SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=hook)


def pressure(u, gamma=1.4):
    return E_.primitive(u, gamma)[2]


# ======================================================================================
# independent evaluation of the report
# ======================================================================================
def value_at(V, u, cell, x):
    """The function ``u`` of the space ``V`` (straight triangles) in ``cell`` at the physical point ``x``: the affine
    map inverted, the basis through ``FunctionSpace.tabulate`` (which the law does not use)."""
    nodes = V.mesh.points.detach().to(DT)[V.mesh.elements()[cell]]                    # [3, 2]
    J = torch.stack([nodes[1] - nodes[0], nodes[2] - nodes[0]], 1)
    r = torch.linalg.solve(J, torch.as_tensor(x, dtype=DT) - nodes[0])
    phi = V.tabulate(r[None], cells=torch.tensor([cell]))["value"][0, 0]               # [nb]
    return torch.einsum("b,...bc->...c", phi, u[..., V.cell_dofs[cell], :])


def on_segment(x, a, b, tol=1e-12):
    x, a, b = (torch.as_tensor(v, dtype=DT) for v in (x, a, b))
    s = ((x - a) @ (b - a)) / ((b - a) @ (b - a))
    return bool(-tol <= s <= 1 + tol) and float((a + s * (b - a) - x).norm()) < tol


def every_point(law, V, groups, u, t, quantity, exterior=True):
    """``[(value, where, side, group, index, cell, point, batch)]`` of ``quantity`` at every point the residual
    evaluates, by an evaluator and traces built here from the space with the law's quadrature orders."""
    out = []
    t = torch.as_tensor(t, dtype=DT)
    batch_shape = tuple(u.shape[:-2])

    def add(where, side, group, states, x, ids, cells):
        q = law.admissibility(states, x, t)[quantity] if quantity != "finite" else None
        finite = torch.isfinite(states).all(-1)
        for flat in range(int(np.prod(states.shape[:-1]))):
            loc = np.unravel_index(flat, tuple(states.shape[:-1]))
            *b, p, k = (int(i) for i in loc)
            value = float(q[tuple(loc)]) if q is not None else (0.0 if bool(finite[tuple(loc)]) else math.nan)
            out.append((value, where, side, group, p if ids is None else int(ids[p]),
                        p if cells is None else int(cells[p]), k, tuple(b)))
    ev = V.evaluator(law.quadrature_order)
    add("cell", None, None, ev.value(u.movedim(-1, -2)).movedim(-3, -1), ev.x, None, None)
    ut = u.movedim(-1, -2)
    tr = V.trace(V.mesh.entities.interior_facets, law.facet_quadrature_order)
    for side in ("minus", "plus"):
        add("interior facet", side, None, tr.value(ut, side).movedim(-3, -1), tr.x, tr.facets, tr.cells(side))
    for name, ids in groups.items():
        trb = V.trace(ids, law.facet_quadrature_order)
        um = trb.value(ut, "minus").movedim(-3, -1)
        add("boundary facet", None, name, um, trb.x, trb.facets, trb.cells("minus"))
        if exterior:
            ub = law.boundary_state(name, um, trb.normal, trb.x, t).expand(um.shape)
            add("exterior state", None, name, ub, trb.x, trb.facets, trb.cells("minus"))
    assert batch_shape == () or all(len(e[-1]) == len(batch_shape) for e in out)
    return out


def assert_is_the_worst_point(report, law, V, groups, u, t, exterior=True):
    """The report against the independent enumeration: the same value, and the same place as the first point that
    attains it (in the order cells, interior facets, boundary facets, exterior states), and the value of the reported
    cell at the reported point."""
    points = every_point(law, V, groups, u, t, report.quantity, exterior)
    if report.quantity == "finite":
        worst = next(e for e in points if math.isnan(e[0]))
    else:
        best = min(e[0] for e in points)
        worst = next(e for e in points if e[0] <= best + 4 * torch.finfo(DT).eps * abs(best))
        assert report.value == pytest.approx(worst[0], rel=1e-13, abs=1e-15)
        assert report.minima[report.quantity] == pytest.approx(best, rel=1e-13, abs=1e-15)
    value, where, side, group, index, cell, point, batch = worst
    assert (report.where, report.side, report.group, report.index, report.cell, report.point, report.batch) == \
        (where, side, group, index, cell, point, batch)
    if report.quantity != "finite" and report.where in ("cell", "interior facet", "boundary facet"):
        state = value_at(V, u[report.batch] if report.batch else u, report.cell, report.x)
        own = law.admissibility(state, torch.tensor(report.x, dtype=DT), torch.tensor(report.time, dtype=DT))
        assert float(own[report.quantity]) == pytest.approx(report.value, rel=1e-11, abs=1e-13)
    if report.where != "cell":                                    # the point lies on the facet, of the cell
        a, b = V.mesh.points.detach().to(DT)[V.mesh.entities.facets[report.index]]
        assert on_segment(report.x, a, b)
        assert set(V.mesh.entities.facets[report.index].tolist()) <= set(V.mesh.elements()[report.cell].tolist())


# ======================================================================================
# Sod with the jump on facets
# ======================================================================================
# catches: a check at the cell quadrature points only (the volume points stay positive), a check that runs after the
# right-hand side of the stage, a report without the stage or the time, a time_step that returns NaN silently
def test_sharp_sod_stops_at_the_stage_that_leaves_the_admissible_set():
    law, u0, groups = sharp_sod(1)
    dt = law.time_step(u0)
    assert torch.equal(dt, law.time_step(u0, check=False))                   # admissible: the same step
    dt = float(dt)
    check = AdmissibilityCheck(law)
    with pytest.raises(InadmissibleStateError) as caught:
        stepper(law, check).step(0.0, u0, dt)
    report = caught.value.report
    assert isinstance(report, AdmissibilityReport) and str(caught.value) == report.message()
    # the start and both inner stage values pass (three checks), the new state does not
    assert check.checks == 3 and check.minima["density"] > 0 and check.minima["pressure"] > 0
    assert report.stage == Stage(3, 3, 0.0, dt) and report.stage.final and report.time == dt
    print("Sod p=1:", report.message(), "| minima of the stages:", check.minima)
    # measured: p = -0.0349 on the wall facets (the interior traces down to -0.028, the cell points stay >= 0.042)
    assert (report.quantity, report.where, report.group) == ("pressure", "boundary facet", "walls")
    assert report.value == pytest.approx(-0.0349017660, rel=1e-6)
    assert "pressure = -0.0349018 is not positive at boundary facet" in str(caught.value)
    assert "(the end of the step from t = 0 with dt = " in str(caught.value)
    # the same step without the hook: finite, positive at the cell points, the same report
    u1 = stepper(law).step(0.0, u0, dt)
    assert bool(torch.isfinite(u1).all())
    assert float(pressure(law.evaluator.value(u1.movedim(-1, -2)).movedim(-3, -1)).min()) > 0.04
    assert_is_the_worst_point(report, law, law.space, groups, u1, dt)
    with pytest.raises(InadmissibleStateError) as direct:
        law.check_admissible(u1, dt)
    assert direct.value.report == dataclasses.replace(report, stage=None)
    with pytest.raises(InadmissibleStateError) as from_time_step:
        law.time_step(u1, dt)
    assert from_time_step.value.report == dataclasses.replace(report, stage=None)
    assert math.isnan(float(law.time_step(u1, dt, check=False)))              # the silent result of before


def test_sharp_sod_at_p2_stays_admissible_and_the_hook_changes_nothing():
    law, u, groups = sharp_sod(2)
    check = AdmissibilityCheck(law)
    hooked, plain = stepper(law, check), stepper(law)
    t, v = 0.0, u.clone()
    for _ in range(3):
        dt = float(law.time_step(u, t))
        u, v, t = hooked.step(t, u, dt), plain.step(t, v, dt), t + dt
        assert torch.equal(u, v)
    # four checks in the first step, three in the next ones (their start is the new state, checked already)
    assert check.checks == 10
    minima = law.check_admissible(u, t)
    assert check.minima["density"] <= minima["density"] and 0 < check.minima["pressure"] <= minima["pressure"]
    print("Sod p=2, three steps: minima", check.minima)


# ======================================================================================
# the report is the worst point
# ======================================================================================
def _dof_at(V, cell, ref):
    """The DOF of ``cell`` whose basis function is 1 at the reference point ``ref``."""
    phi = V.tabulate(torch.tensor([ref], dtype=DT), cells=torch.tensor([cell]))["value"][0, 0]
    local = int(phi.argmax())
    assert abs(float(phi[local]) - 1.0) < 1e-12
    return int(V.cell_dofs[cell, local])


def _interior_vertex(V):
    """(cell, reference vertex) of a vertex that is on no boundary facet."""
    ent = V.mesh.entities
    boundary = set(ent.facets[ent.boundary_facets].reshape(-1).tolist())
    elements = V.mesh.elements()
    for cell in range(elements.shape[0]):
        for local, ref in enumerate([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]):
            if int(elements[cell, local]) not in boundary:
                return cell, ref
    raise AssertionError("no interior vertex")


# catches: the minimum of one point set only, a wrong facet or cell id (the position in the trace instead of the facet
# id, the other side's cell), the point of another set, the batch index lost or reversed
@pytest.mark.parametrize("case", ["cell", "interior facet", "finite", "batch"])
def test_the_report_is_the_worst_point(case):
    degree = 3 if case == "cell" else 1
    law = euler_on("tri", degree)
    V = law.space
    groups = {"boundary": V.mesh.entities.boundary_facets}
    u = smooth_state(law)
    if case == "cell":                       # the bubble of the centroid node: zero on every facet
        cell = 5
        u[_dof_at(V, cell, (1 / 3, 1 / 3)), 3] -= 40.0
    elif case == "interior facet":           # a vertex value of a cell: the worst point on a facet next to it
        cell, ref = _interior_vertex(V)
        u[_dof_at(V, cell, ref), 3] -= 6.0
    elif case == "finite":
        cell = 7
        u[V.cell_dofs[cell, 1], 2] = math.nan
    else:
        u = torch.stack([torch.stack([smooth_state(law, shift=0.1 * (i + 3 * j)) for i in range(3)])
                         for j in range(2)])                                          # [2, 3, n_dofs, 4]
        cell = 11
        u[1, 2, V.cell_dofs[cell, 0], 3] -= 6.0
    with pytest.raises(InadmissibleStateError) as caught:
        law.check_admissible(u, 0.25)
    report = caught.value.report
    print(case, report.message())
    assert report.time == 0.25 and report.stage is None and report.cell == cell
    if case == "finite":
        assert report.quantity == "finite" and math.isnan(report.value) and report.where == "cell"
        assert report.point == 0 and "the state is not finite (nan)" in str(caught.value)
        assert report.minima["density"] > 0 and math.isnan(report.minima["pressure"])      # a NaN momentum
    else:
        assert report.quantity == "pressure" and report.value < 0
        assert report.where == ("interior facet" if case in ("interior facet", "batch") else "cell")
    if case == "batch":
        assert report.batch == (1, 2) and "batch index (1, 2)" in str(caught.value)
        u[0, 1, 0, 0] = math.inf                                   # not finite comes first, wherever it is
        with pytest.raises(InadmissibleStateError) as caught:
            law.check_admissible(u, 0.25)
        report = caught.value.report
        assert (report.quantity, report.value, report.batch, report.where) == ("finite", math.inf, (0, 1), "cell")
    assert_is_the_worst_point(report, law, V, groups, u, 0.25)


def test_exterior_states():
    """A constant exterior state with a negative pressure, and an isothermal wall at a negative temperature (the
    state of the viscous terms only): reported as such, also by time_step, whose step was NaN."""
    far = [1.0, 0.0, 0.0, -0.5]                                    # p = (gamma - 1) E = -0.2
    law = euler_on("tri", 1, conditions={"boundary": far})
    u = smooth_state(law)
    with pytest.raises(InadmissibleStateError) as caught:
        law.check_admissible(u, 0.5)
    report = caught.value.report
    assert (report.quantity, report.where, report.group) == ("pressure", "exterior state", "boundary")
    assert report.value == pytest.approx(-0.2, rel=1e-14) and report.minima["pressure"] == report.value
    assert "the exterior state of boundary facet" in str(caught.value)
    assert_is_the_worst_point(report, law, law.space, {"boundary": law.space.mesh.entities.boundary_facets}, u, 0.5)
    with pytest.raises(InadmissibleStateError):
        law.time_step(u)
    assert math.isnan(float(law.time_step(u, check=False)))
    V = law.space
    cold = NS.wall(temperature=lambda x, t: torch.full(x.shape[:-1], -1.0, dtype=x.dtype))
    ns = NS.from_space(V, mu=0.05, conditions={"boundary": cold})
    with pytest.raises(InadmissibleStateError) as caught:
        ns.check_admissible(u)
    report = caught.value.report
    assert (report.quantity, report.where, report.group) == ("pressure", "viscous exterior state", "boundary")
    trb = ns._boundary_traces[0]                                   # p = rho R T_w at the wall points: -rho there
    rho = trb.value(u.movedim(-1, -2), "minus")[0]                 # [F, Qf]
    assert report.value == pytest.approx(-float(rho.max()) * float(ns.gas_constant), rel=1e-12)
    position = (trb.facets == report.index).nonzero()[0, 0]
    assert float(rho[position, report.point]) == pytest.approx(float(rho.max()), rel=1e-14)
    with pytest.raises(InadmissibleStateError):
        ns.time_step(u)
    warm = NS.from_space(V, mu=0.05, conditions={"boundary": NS.wall(temperature=1.2)})
    assert set(warm.check_admissible(u)) == {"density", "pressure"}


# catches: time_step that evaluates other states when it checks (the states shared with the speeds and the
# diffusivities), or that changes its result
@pytest.mark.parametrize("kind", ["euler", "euler+av", "function", "navier_stokes+av"])
@pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")   # walls of several orientations
def test_time_step_with_the_check_is_the_time_step(kind):
    V = FunctionSpace(R.fixture("tri"), "DG", 2)
    b = V.mesh.entities.boundary_facets
    if kind == "navier_stokes+av":
        law = NS.from_space(V, mu=0.05, boundary={"walls": b[:5], "far": b[5:]},
                            conditions={"walls": NS.wall(velocity=[0.1, 0.0]), "far": [1.0, 0.2, 0.0, 2.6]},
                            shock_capturing=ArtificialViscosity(threshold=-3.0))
    else:
        conditions = {"boundary": "wall"}
        if kind == "function":
            conditions = {"boundary": lambda x, t: E_.conservative(1.0 + 0.1 * x[..., 0], 0.2 * torch.ones_like(x),
                                                                   1.0 + t + 0 * x[..., 1])}
        law = E_.from_space(V, riemann="hllc", conditions=conditions,
                            shock_capturing=ArtificialViscosity(threshold=-3.0) if "av" in kind else None)
    u = torch.stack([smooth_state(law), smooth_state(law, shift=0.7)])
    for t in (0.0, 0.3):
        checked, plain = law.time_step(u, t), law.time_step(u, t, check=False)
        assert torch.equal(checked, plain) and math.isfinite(float(plain))


# ======================================================================================
# other laws
# ======================================================================================
class _PositiveAdvection(LinearAdvection):
    """Advection of a quantity that must stay positive (a depth, a concentration)."""

    def admissibility(self, u, x, t):
        return {"depth": u[..., 0]}


def test_laws_without_quantities_and_custom_quantities():
    V = FunctionSpace(R.fixture("tri"), "DG", 1)
    law = LinearAdvection.from_space(V, [0.6, -0.3], inflow=1.3)
    u = law.project(lambda x: 1.0 + 0.5 * torch.sin(3 * x[..., 0]))
    assert law.check_admissible(u) == {}                           # finite states only
    assert torch.equal(law.time_step(u), law.time_step(u, check=False))
    bad = u.clone()
    bad[4, 0] = math.nan
    with pytest.raises(InadmissibleStateError, match="not finite"):
        law.check_admissible(bad)
    law.time_step(bad)                                             # no quantities: time_step does not check
    custom = _PositiveAdvection.from_space(V, [0.6, -0.3], inflow=1.3)
    minima = custom.check_admissible(u)
    assert list(minima) == ["depth"] and 0.4 < minima["depth"] < 0.6
    with pytest.raises(InadmissibleStateError) as caught:
        custom.check_admissible(u - 1.0)
    assert caught.value.report.quantity == "depth" and caught.value.report.value < 0
    with pytest.raises(InadmissibleStateError):
        custom.time_step(u - 1.0)                                  # overrides admissibility: time_step checks

    class Listing(LinearAdvection):
        def admissibility(self, u, x, t):
            return [u[..., 0]]

    class Shaped(LinearAdvection):
        def admissibility(self, u, x, t):
            return {"depth": u[..., 0, None]}

    with pytest.raises(TypeError, match="mapping"):
        Listing.from_space(V, [0.6, -0.3], inflow=1.3).check_admissible(u)
    with pytest.raises(ValueError, match="does not broadcast"):
        Shaped.from_space(V, [0.6, -0.3], inflow=1.3).check_admissible(u)


class _OutflowDepth(_PositiveAdvection):
    """A positive quantity with an outflow flux on the boundary (no exterior state for the flux), whose diffusion sees
    boundary_state all the same: the default viscous boundary state (the Dirichlet data)."""

    def boundary_flux(self, name, u, n, x, t):
        return (self.flux(u, x, t) * n[..., None, :]).sum(-1)


# catches: the viscous exterior state of a law that overrides boundary_flux and boundary_state but not
# viscous_boundary_state left unchecked (its viscous terms see boundary_state), or boundary_state checked for a law
# that does not use it (no diffusion)
def test_the_default_viscous_exterior_state_of_a_law_with_its_own_boundary_flux():
    V = FunctionSpace(R.fixture("tri"), "DG", 1)
    law = _OutflowDepth.from_space(V, [0.6, -0.3], inflow=-1.0, diffusion=0.1)
    u = law.project(lambda x: 1.0 + 0.5 * torch.sin(3 * x[..., 0]))
    with pytest.raises(InadmissibleStateError) as caught:
        law.check_admissible(u)
    report = caught.value.report
    assert (report.quantity, report.where, report.value) == ("depth", "viscous exterior state", -1.0)
    with pytest.raises(InadmissibleStateError):
        law.time_step(u)
    inviscid = _OutflowDepth.from_space(V, [0.6, -0.3], inflow=-1.0)
    assert 0.4 < inviscid.check_admissible(u)["depth"] < 0.6
    assert law.has_viscous and not inviscid.has_viscous


# ======================================================================================
# the stage hook
# ======================================================================================
def test_admissibility_check_memo_minima_and_reset():
    law = euler_on("tri", 1)
    u = smooth_state(law)
    check = AdmissibilityCheck(law)
    assert check(0.0, u, None) is None and check.checks == 1
    check(0.0, u, None)
    assert check.checks == 1                                       # the same tensor, unchanged: skipped
    u.add_(0.0)
    check(0.0, u, None)
    assert check.checks == 2                                       # changed in place: checked again
    check(0.0, u.clone(), None)
    assert check.checks == 3                                       # another tensor
    v = smooth_state(law, shift=1.0)
    check(0.1, v, Stage(1, 3, 0.0, 0.2))
    own = [law.check_admissible(w) for w in (u, v)]
    assert check.minima == {name: min(m[name] for m in own) for name in ("density", "pressure")}
    with torch.inference_mode():
        w = u.clone()
    check(0.0, w, None)
    check(0.0, w, None)
    assert check.checks == 6                                       # inference tensors: always checked
    check.reset()
    assert check.checks == 0 and check.minima == {} and "checks=0" in repr(check)
    with pytest.raises(TypeError, match="ConservationLaw"):
        AdmissibilityCheck(lambda t, u: u)


# catches: a memo that skips the check of the state checked last at another time (a boundary state that depends on
# t), on other points (update_points, or the points changed in place) or with other constants of the law (assigned or
# changed in place), or for a time that requires grad
def test_the_memo_follows_the_time_and_the_points():
    good, bad = torch.tensor(LEFT, dtype=DT), torch.tensor((1.0, 0.0, 0.0, -1.0), dtype=DT)     # bad: p = -0.4

    def by_time(x, t=0.0):                                         # admissible before t = 0.5, not after
        return torch.where(torch.as_tensor(t) < 0.5, good.to(x), bad.to(x)).expand(*x.shape[:-1], 4)

    def by_place(x, t=0.0):                                        # admissible for x < 2, not beyond
        return torch.where(x[..., :1] < 2.0, good.to(x), bad.to(x))
    law = euler_on("tri", 1, conditions={"boundary": by_time})
    u = smooth_state(law)
    check = AdmissibilityCheck(law)
    check(0.0, u)
    check(torch.tensor(0.0, dtype=DT), u, Stage(0, 3, 0.0, 0.1))
    assert check.checks == 1                                       # the same state, time and points: skipped
    with pytest.raises(InadmissibleStateError) as caught:
        check(1.0, u)
    assert (caught.value.report.where, caught.value.report.time) == ("exterior state", 1.0)
    t = torch.tensor(0.25, dtype=DT, requires_grad=True)
    check(t, u)
    check(t, u)
    assert check.checks == 3                                       # a time that requires grad: always checked

    law = euler_on("tri", 1, conditions={"boundary": by_place})
    u = smooth_state(law)
    check = AdmissibilityCheck(law)
    check(0.0, u)
    points = law.evaluator.points.detach().clone()
    shift = torch.tensor([5.0, 0.0], dtype=DT)
    law.update_points(points + shift)
    with pytest.raises(InadmissibleStateError) as caught:
        check(0.0, u)
    assert caught.value.report.where == "exterior state"
    law.update_points(points)
    check(0.0, u)
    assert check.checks == 2
    with torch.no_grad():
        points.add_(shift)                                         # the points of the law, changed in place
    with pytest.raises(InadmissibleStateError) as caught:
        check(0.0, u)
    assert caught.value.report.where == "exterior state"

    V = FunctionSpace(R.fixture("tri"), "DG", 1)
    law = _PositiveAdvection.from_space(V, [0.6, -0.3], inflow=1.3)
    u = law.project(lambda x: 1.0 + 0.5 * torch.sin(3 * x[..., 0]))
    check = AdmissibilityCheck(law)
    check(0.0, u)
    law.inflow = -1.0                                              # a constant of the law, assigned
    with pytest.raises(InadmissibleStateError) as caught:
        check(0.0, u)
    assert caught.value.report.where == "exterior state"
    law.inflow = 1.3
    check(0.0, u)
    with torch.no_grad():
        law.inflow.fill_(-1.0)                                     # and changed in place
    with pytest.raises(InadmissibleStateError):
        check(0.0, u)


# catches: a hook that detaches, copies or reorders the stage values (the graph of the step changes)
def test_derivatives_through_a_checked_step():
    law = euler_on("tri", 1, shock_capturing=ArtificialViscosity(threshold=-3.0))
    u0 = smooth_state(law)
    direction = torch.randn(u0.shape, generator=torch.Generator().manual_seed(3), dtype=DT)
    dt = float(law.time_step(u0))

    def derivatives(hook):
        u = u0.clone().requires_grad_(True)
        step = stepper(law, hook)
        u1 = step.step(dt, step.step(0.0, u, dt), dt)
        loss = (u1 ** 2).sum()
        g, = torch.autograd.grad(loss, u, create_graph=True)
        hvp, = torch.autograd.grad((g * direction).sum(), u)
        return u1.detach(), g.detach(), hvp

    check = AdmissibilityCheck(law)
    for a, b in zip(derivatives(None), derivatives(check)):
        assert torch.equal(a, b)
    assert check.checks == 7


def test_torch_func_transforms_are_refused():
    law = euler_on("tri", 1)
    u = torch.stack([smooth_state(law), smooth_state(law, shift=0.5)])
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.vmap(lambda v: torch.tensor(len(law.check_admissible(v))))(u)
    with pytest.raises(RuntimeError, match="check=False"):
        torch.func.vmap(law.time_step)(u)
    check = AdmissibilityCheck(law)
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.grad(lambda v: stepper(law, check).step(0.0, v, 1e-3).sum())(u[0])


def test_errors_pickle_with_their_report():
    law, u0, _ = sharp_sod(1, n=8)
    dt = float(law.time_step(u0))
    with pytest.raises(InadmissibleStateError) as caught:
        stepper(law, AdmissibilityCheck(law)).step(0.0, u0, dt)
    copy = pickle.loads(pickle.dumps(caught.value))
    assert isinstance(copy, InadmissibleStateError) and copy.report == caught.value.report
    assert str(copy) == str(caught.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_reports_what_the_cpu_reports():
    law, u0, _ = sharp_sod(1)
    dt = law.time_step(u0)
    with pytest.raises(InadmissibleStateError) as on_cpu:
        stepper(law, AdmissibilityCheck(law)).step(0.0, u0, float(dt))
    law_c, u0_c, _ = sharp_sod(1, device="cuda")
    dt_c = law_c.time_step(u0_c)
    assert dt_c.device.type == "cuda" and float(dt_c) == pytest.approx(float(dt), rel=1e-12)
    assert law_c.check_admissible(u0_c) == pytest.approx(law.check_admissible(u0), rel=1e-12)
    with pytest.raises(InadmissibleStateError) as on_gpu:
        stepper(law_c, AdmissibilityCheck(law_c)).step(0.0, u0_c, float(dt))
    a, b = on_cpu.value.report, on_gpu.value.report
    assert (a.quantity, a.where, a.index, a.cell, a.side, a.group, a.point, a.stage.index) == \
        (b.quantity, b.where, b.index, b.cell, b.side, b.group, b.point, b.stage.index)
    assert b.value == pytest.approx(a.value, rel=1e-10)
    u1 = stepper(law_c).step(0.0, u0_c, float(dt))
    with pytest.raises(InadmissibleStateError):
        law_c.time_step(u1, float(dt))
