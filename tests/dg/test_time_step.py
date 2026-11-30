"""Tests of ``ConservationLaw.time_step`` and of the stability of explicit time stepping.

Specification: section 2.2 (``time_step``), section 3.2.5 and section 9, item 1 of the DG design
(draft 3); tests 10 of section 5 (the ``time_step`` half) and the ``time_step`` tests of section 9,
item 13: ``cfl min_K h_K / ((p + 1)(p + D) lambda_K)`` with ``h_K = 2 D |K| / |dK|`` (``|K|`` at
mass_order, ``|dK|`` from the facet weights of the residual's facet rule) and ``lambda_K`` the largest of
the facet speeds of the cell (its own state and the state on the other side: the neighbour's, or the
exterior state exactly when the class overrides ``boundary_state`` and not ``boundary_flux``;
``max_speed`` with the facet normal, or ``cell_speed`` when ``max_speed`` is not overridden) and of
``cell_speed`` at the cell points; the minimum runs over the batch; no gradients; ``inf`` for zero speed,
no cells or an empty batch; ``cfl <= 0`` raises ``ValueError``.

The expected values come from my own formula (``_reference_dg.time_step_reference``) on hand-made meshes
whose cells differ in size; each case is built so that the ingredient it tests decides the result (a
control shows that leaving it out changes the value). The stable ``cfl`` of SSPRK3 is measured here from
the eigenvalues of the (linear) advection operator; no tabulated value is asserted.
"""
import math

import numpy as np
import pytest
import torch

from ..space import _reference as R
from . import _laws as L
from . import _reference_dg as G
from ._reference_dg import DT, close, needs_dg

pytestmark = needs_dg


def gen(seed):
    return torch.Generator().manual_seed(seed)


B = [1.0, -0.2, 0.1]


def speed(u, n, x, t):
    """A speed that depends on the state, the direction (symmetric in n), x and t. Over the directions it
    is at most 1.35 |u| (1 + 0.02 |x|^2)(1 + t / 2), while the default cell speed sqrt(D) max_d is at least
    1.83 |u| (...): on nearly uniform states the default cell speed decides."""
    b = torch.tensor(B[:n.shape[-1]], dtype=DT)
    return u[..., 0].abs() * (0.3 + (n * b).sum(-1) ** 2) * (1 + 0.02 * (x * x).sum(-1)) * (1 + 0.5 * t)


def cell_speed_big(u, x, t):
    return 10.0 * u[..., 0].abs() * (1 + 0.1 * (x * x).sum(-1))


def exterior(u, n, x, t):
    return 3.0 * u + 0.5


def flux(u, x, t):
    D = x.shape[-1]
    return 0.5 * u[..., None] ** 2 * torch.tensor(B[:D], dtype=DT)


def numerical_flux(um, up, n, x, t):
    D = x.shape[-1]
    b = torch.tensor(B[:D], dtype=DT)
    return 0.25 * (um ** 2 + up ** 2) * (n * b).sum(-1, keepdim=True) - 0.5 * (up - um)


def _maker(name, **methods):
    def maker(Base):
        ns = {"components": 1, "flux": lambda self, u, x, t: flux(u, x, t)}
        ns.update({k: (lambda f: lambda self, *a: f(*a))(v) for k, v in methods.items()})
        return type(name, (Base,), ns)
    return L.law_class(name, maker)


#: (class name, overridden user functions, max_speed, cell_speed, exterior counted)
CASES = {
    "SpeedExterior": (dict(max_speed=speed, boundary_state=lambda name, u, n, x, t: exterior(u, n, x, t)),
                      speed, None, True),
    "SpeedBoth": (dict(max_speed=speed, boundary_state=lambda name, u, n, x, t: exterior(u, n, x, t),
                       boundary_flux=lambda name, u, n, x, t: u), speed, None, False),
    "SpeedFluxOnly": (dict(max_speed=speed, boundary_flux=lambda name, u, n, x, t: u), speed, None, False),
    "SpeedCellSpeed": (dict(max_speed=speed, cell_speed=cell_speed_big,
                            boundary_state=lambda name, u, n, x, t: exterior(u, n, x, t)), speed, cell_speed_big, True),
    "CellSpeedOnly": (dict(cell_speed=cell_speed_big, numerical_flux=numerical_flux,
                           boundary_state=lambda name, u, n, x, t: exterior(u, n, x, t)), None, cell_speed_big, True),
}


def law_of(case, name, p, **kwargs):
    methods, _, _, _ = CASES[case]
    return _maker(case, **methods).from_space(L.space(name, p), **kwargs)


def reference(case, law, U, t, cfl, ext=None, cs=None, neighbours=True):
    """My formula for the case (one boundary group: every boundary facet); ext / cs override the case's
    choices and neighbours=False leaves the neighbours' states out (the controls)."""
    _, max_speed, cell_speed, counted = CASES[case]
    counted = counted if ext is None else ext
    cell_speed = cell_speed if cs is None else cs
    V = law.space
    groups = [(V.mesh.entities.boundary_facets.cpu(), exterior if counted else None)]
    return G.time_step_reference(V.mesh, V.degree, V.cell_dofs, U, t, cfl,
                                 (law.quadrature_order, law.facet_quadrature_order, law.mass_order),
                                 max_speed=max_speed, cell_speed=cell_speed, groups=groups, neighbours=neighbours)


def peaked_state(V, big_cell, seed):
    """A random state, of moderate size everywhere and large in one cell."""
    U = 0.2 + 0.1 * torch.rand(V.n_dofs, 1, generator=gen(seed), dtype=DT)
    U[V.cell_dofs[big_cell]] = 3.0 + torch.rand(V.nb, 1, generator=gen(seed + 1), dtype=DT)
    return U


def uniform_state(V, seed):
    return 0.3 + 0.02 * torch.rand(V.n_dofs, 1, generator=gen(seed), dtype=DT)


# catches (2.2, 9 item 1, 9 item 13): another scaling than (p + 1)(p + D) (2p + 1, missing D), another h_K,
# another speed at the facets (the cell's own state only, the exterior state counted when the class
# overrides boundary_flux or not counted when it overrides boundary_state only, max_speed with another
# normal), cell_speed left out or not defaulted to sqrt(D) max_d max_speed(e_d), a class with cell_speed only
# (facet speeds from cell_speed), t not passed: time_step equals my formula for states peaked in one cell
# and nearly uniform states, on hand-made meshes whose cells differ in size
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("name", ["hand2", "hand3", "hand2c"])
@pytest.mark.parametrize("p", [0, 2])
def test_time_step_against_my_formula(case, name, p):
    law = law_of(case, name, p)
    V = law.space
    big = 2 if L.dim(name) == 2 else 1
    for U in (peaked_state(V, big, seed=7 + p), uniform_state(V, seed=9)):
        dt = law.time_step(U, 0.4, 0.37)
        assert isinstance(dt, torch.Tensor) and dt.dim() == 0 and dt.dtype == DT
        close(dt, reference(case, law, U, 0.4, 0.37), rtol=1e-12, atol=0, what="time_step (%s)" % case)
    close(law.time_step(U), reference(case, law, U, 0.0, 0.5), rtol=1e-12, atol=0, what="defaults t = 0, cfl = 0.5")


# catches (2.2, 9 item 1): the controls of the formula test -- each ingredient decides in some case, so a
# time step without it differs: the exterior state (nearly uniform states, exterior 3 u + 0.5), the default
# and the overridden cell speed (nearly uniform states without exterior: the cell speed exceeds every facet
# speed), the neighbour's state (the large state in the largest cell, whose smaller neighbours then decide)
@pytest.mark.parametrize("name", ["hand2", "hand3"])
def test_time_step_ingredients_matter(name):
    D = L.dim(name)
    zero = lambda u, x, t: torch.zeros(u.shape[:-1], dtype=DT)  # noqa: E731
    for case in ("SpeedExterior", "CellSpeedOnly"):
        law = law_of(case, name, 1)
        U = uniform_state(law.space, seed=13)
        dt = float(law.time_step(U))
        assert dt == pytest.approx(float(reference(case, law, U, 0.0, 0.5)), rel=1e-12)
        assert float(reference(case, law, U, 0.0, 0.5, ext=False)) > 1.05 * dt, "control: exterior state, " + case
    for case in ("SpeedFluxOnly", "SpeedCellSpeed"):
        law = law_of(case, name, 1)
        U = uniform_state(law.space, seed=14)
        dt = float(law.time_step(U))
        assert dt == pytest.approx(float(reference(case, law, U, 0.0, 0.5)), rel=1e-12)
        assert float(reference(case, law, U, 0.0, 0.5, cs=zero)) > 1.05 * dt, "control: cell speed, " + case
    if D == 2:
        law = law_of("SpeedFluxOnly", name, 1)
        V = law.space
        U = peaked_state(V, 2, seed=11)
        dt = float(law.time_step(U))
        h = G.cell_sizes(V.mesh, law.mass_order, law.facet_quadrature_order)
        assert float(h[2]) > 1.3 * float(h[:2].max())
        assert float(reference("SpeedFluxOnly", law, U, 0.0, 0.5, neighbours=False)) > 1.05 * dt, \
            "control: the neighbours of the large cell see its state"


# catches (2.2, 9 item 1): the minimum not taken over the batch, a batch flattened into the cells wrongly:
# the time step of a batch is the smallest of the time steps of its members
def test_time_step_minimum_over_the_batch():
    law = law_of("SpeedExterior", "hand3", 1)
    V = law.space
    Ub = torch.stack([peaked_state(V, K, seed=20 + K) * s for K, s in zip(range(3), (1.0, 2.5, 0.7))])
    Ub = Ub.reshape(3, 1, V.n_dofs, 1)
    dt = law.time_step(Ub, 0.1)
    each = [float(law.time_step(Ub[i, 0], 0.1)) for i in range(3)]
    assert float(dt) == pytest.approx(min(each), rel=1e-12)
    assert float(dt) == pytest.approx(float(reference("SpeedExterior", law, Ub, 0.1, 0.5)), rel=1e-12)
    assert max(each) > 1.5 * min(each)


# catches (2.2, 9 item 1, test 10): a time step that does not scale as 1/lambda and as h, that is not inf
# for zero speed, without cells or for an empty batch, that is computed with gradients, has another dtype,
# or accepts cfl <= 0: dt(s u) = dt(u) / s for a speed linear in |u|; dt on points scaled by s (a speed
# independent of x) is s dt; zero state: inf; empty mesh, batch of size zero: inf; requires_grad False with
# a state, t and points that require grad; ValueError for cfl = 0 and cfl < 0; NotImplementedError without
# max_speed and cell_speed, also on an empty mesh
def test_time_step_properties():
    law = law_of("SpeedFluxOnly", "hand2c", 1)
    V = law.space
    U = peaked_state(V, 1, seed=30)
    dt = float(law.time_step(U, 0.0))
    assert float(law.time_step(2.5 * U, 0.0)) == pytest.approx(dt / 2.5, rel=1e-12)
    assert float(law.time_step(U, 0.0, cfl=1.0)) == pytest.approx(2 * dt, rel=1e-12)

    def plain_speed(u, n, x, t):
        return u[..., 0].abs() * (0.3 + (n * torch.tensor(B[:2], dtype=DT)).sum(-1) ** 2)
    Plain = _maker("PlainSpeed", max_speed=plain_speed, boundary_flux=lambda name, u, n, x, t: u)
    plain = Plain.from_space(V)
    d1 = float(plain.time_step(U))
    plain.update_points(V.mesh.points * 3.0)
    assert float(plain.time_step(U)) == pytest.approx(3.0 * d1, rel=1e-11)
    zero = law.time_step(torch.zeros_like(U))
    assert zero.dim() == 0 and zero.dtype == DT and math.isinf(float(zero)) and float(zero) > 0
    assert math.isinf(float(law.time_step(U[None][:0])))
    empty = _maker("SpeedOnEmpty", max_speed=speed).from_space(R_empty_space(2))
    e = empty.time_step(torch.zeros(0, 1, dtype=DT))
    assert e.dim() == 0 and e.dtype == DT and math.isinf(float(e))
    u = U.clone().requires_grad_(True)
    t = torch.tensor(0.2, dtype=DT, requires_grad=True)
    points = V.mesh.points.clone().requires_grad_(True)
    law.update_points(points)
    out = law.time_step(u, t)
    assert not out.requires_grad and out.grad_fn is None
    law.update_points(V.mesh.points)
    for bad in (0.0, -0.5, 0, float("nan")):
        with pytest.raises(ValueError):
            law.time_step(U, 0.0, cfl=bad)
    for bad in ("0.5", None, [0.5]):                      # section 10, item 3: not a real number
        with pytest.raises(TypeError):
            law.time_step(U, 0.0, cfl=bad)
    Neither = _maker("NoSpeeds", numerical_flux=numerical_flux, boundary_flux=lambda name, u, n, x, t: u)
    for W in (V, R_empty_space(2)):
        with pytest.raises(NotImplementedError):
            Neither.from_space(W).time_step(torch.zeros(W.n_dofs, 1, dtype=DT))


def R_empty_space(D):
    from tensormesh.space import FunctionSpace
    return FunctionSpace(R.empty_mesh(D), "DG", 1)


# catches (2.3): the time step of the ready-made laws with another speed (|a . n| and |a| for advection,
# |v . n| + c and |v| + c for Euler, the exterior states counted: both override boundary_state only)
@pytest.mark.parametrize("name", ["hand2c", "hand3"])
def test_time_step_of_the_ready_made_laws(name):
    V = L.space(name, 1)
    D = V.dim
    a = torch.tensor([0.7, -1.2, 0.4][:D], dtype=DT)
    adv = G.dg("LinearAdvection").from_space(V, a, inflow=0.0)
    U = torch.randn(V.n_dofs, 1, generator=gen(40), dtype=DT)
    want = G.time_step_reference(V.mesh, 1, V.cell_dofs, U, 0.0, 0.5,
                                 (adv.quadrature_order, adv.facet_quadrature_order, adv.mass_order),
                                 max_speed=lambda u, n, x, t: (n * a).sum(-1).abs(),
                                 cell_speed=lambda u, x, t: torch.linalg.vector_norm(a),
                                 groups=[(V.mesh.entities.boundary_facets.cpu(), lambda u, n, x, t: torch.zeros_like(u))])
    close(adv.time_step(U), want, rtol=1e-12, atol=0, what="advection time step")
    far = G.euler_conservative(torch.tensor(0.5, dtype=DT), torch.tensor([2.0, 0.0, 0.0][:D], dtype=DT),
                               torch.tensor(3.0, dtype=DT))
    law = G.dg("CompressibleEuler").from_space(V, conditions={"boundary": far})
    Ue = L.euler_state(V, seed=41)
    want = G.time_step_reference(V.mesh, 1, V.cell_dofs, Ue, 0.0, 0.5,
                                 (law.quadrature_order, law.facet_quadrature_order, law.mass_order),
                                 max_speed=lambda u, n, x, t: G.euler_max_speed(u, n),
                                 cell_speed=lambda u, x, t: G.euler_cell_speed(u),
                                 groups=[(V.mesh.entities.boundary_facets.cpu(), lambda u, n, x, t: far)])
    close(law.time_step(Ue), want, rtol=1e-12, atol=0, what="Euler time step")
    no_far = G.time_step_reference(V.mesh, 1, V.cell_dofs, Ue, 0.0, 0.5,
                                   (law.quadrature_order, law.facet_quadrature_order, law.mass_order),
                                   max_speed=lambda u, n, x, t: G.euler_max_speed(u, n),
                                   cell_speed=lambda u, x, t: G.euler_cell_speed(u),
                                   groups=[(V.mesh.entities.boundary_facets.cpu(), None)])
    assert float(no_far) > 1.05 * float(want), "control: the far-field state is faster"


# ======================================================================================
# stability with SSPRK3 (test 10)
# ======================================================================================
STEPS = 60


def closed_flow(x, t):
    """A divergence-free flow tangential to the boundary of the unit square / cube, (sin pi x cos pi y,
    -cos pi x sin pi y, 0): nothing enters or leaves, so the stability of the time stepping is not hidden by
    the outflow of the data (with inflow and outflow boundaries the advection operator is far from normal and
    a random state leaves a small domain within a few tens of large steps)."""
    s, c = torch.sin(math.pi * x), torch.cos(math.pi * x)
    a = torch.stack([s[..., 0] * c[..., 1], -c[..., 0] * s[..., 1]], -1)
    if x.shape[-1] == 3:
        a = torch.cat([a, torch.zeros_like(a[..., :1])], -1)
    return a


def _energy(M, cd, u):
    return float((u * G.apply_blocks(M, cd, u)).sum())


def _growth(law, stepper, u0, cfl, M):
    """||u||_M after STEPS steps of SSPRK3 with dt = law.time_step(u, t, cfl), relative to ||u0||_M (my own exact
    mass; inf once the state is not finite)."""
    cd = law.space.cell_dofs
    u, t = u0.clone(), 0.0
    for _ in range(STEPS):
        dt = law.time_step(u, t, cfl=cfl)
        u = stepper.step(t, u, dt)
        t += float(dt)
        if not bool(torch.isfinite(u).all()) or float(u.abs().max()) > 1e12:
            return math.inf
    return math.sqrt(_energy(M, cd, u) / _energy(M, cd, u0))


def _measured_limit(law, stepper, u0, M):
    """The largest cfl (to 2 %) for which STEPS SSPRK3 steps from u0 grow ||u||_M by less than a factor 2, by
    doubling and bisection."""
    lo, hi = 0.0, 0.125
    while _growth(law, stepper, u0, hi, M) < 2.0:
        lo, hi = hi, 2 * hi
        assert hi < 100, "no instability found: the time step does not scale with the speed"
    while hi - lo > 0.02 * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _growth(law, stepper, u0, mid, M) < 2.0 else (lo, mid)
    return lo


# catches (3.2.5, 10 item 2, test 10): a time step with the wrong scaling in p, D or h (the measured stable cfl of
# the (p + 1)(p + D) scaling stays within a factor 6 for p = 0 to 3 instead of drifting by the ratio of two
# scalings), a step that is not stable at a cfl below the measured limit: advection in a closed flow with SSPRK3
# and law.time_step over 60 steps from random data keeps its energy at half the measured limit and blows up at
# ten times it; the measured limits are printed (see the report), lie in (0.1, 10) and above the default 0.5
# (measured with the verifier's mock: 2.6, 3.6, 4.2, 4.5 for p = 0 to 3 on triangles, 3.1, 5.2 for p = 0, 1 on
# tetrahedra)
@G.needs_ssprk3
@pytest.mark.parametrize("D, k, degrees", [(2, 4, [0, 1, 2, 3]), (3, 2, [0, 1])])
def test_ssprk3_stability_at_the_measured_cfl(D, k, degrees):
    SSPRK3 = G.ode("SSPRK3")
    from tensormesh.space import FunctionSpace
    mesh = R.grid_mesh(D, 1, 80 + D, n=(k, k) if D == 2 else (k,), affine=(np.eye(D) / k, np.zeros(D)))
    limits = {}
    for p in degrees:
        V = FunctionSpace(mesh, "DG", p)
        law = G.dg("LinearAdvection").from_space(V, closed_flow, inflow=0.0)
        stepper = SSPRK3(lambda t, u: law.rhs(u, t))
        M = G.mass_blocks(mesh, p)
        u0 = torch.randn(V.n_dofs, 1, generator=gen(50 + p), dtype=DT)
        limit = limits[p] = _measured_limit(law, stepper, u0, M)
        assert _growth(law, stepper, u0, 0.5 * limit, M) < 1.05, (p, limit)
        assert _growth(law, stepper, u0, 10.0 * limit, M) > 1e3, (p, limit)
    print("measured SSPRK3 cfl limits, D = %d:" % D, {p: round(v, 4) for p, v in limits.items()})
    assert all(0.5 < v < 10.0 for v in limits.values()), limits
    assert max(limits.values()) < 6 * min(limits.values()), limits
