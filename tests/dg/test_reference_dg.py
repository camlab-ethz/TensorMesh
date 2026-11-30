"""Self-tests of the DG reference machinery (``_reference_dg.py``).

None of these tests needs ``tensormesh.dg``, ``load`` or the new integrators. They establish the
controls the feature tests rely on: the positive-weight orders read from the library's rules, the
exactness of those rules, the hand-made meshes, the Euler formulas (flux Jacobian eigenvalues, the
two HLLC implementations against each other and against exact Riemann facts), the exact solutions
(the PDE residual by autograd, with a control that a wrong variant fails), my own Runge-Kutta steps
(order conditions, observed orders), the dense residual (free stream, conservation and consistency
identities on straight and curved fixtures) and my own time-step formula. A failure of a feature test
can therefore be attributed to the feature.
"""
import math

import numpy as np
import pytest
import torch

from ..space import _reference as R
from . import _reference_dg as G
from ._reference_dg import DT, close


def gen(seed):
    return torch.Generator().manual_seed(seed)


# ======================================================================================
# quadrature
# ======================================================================================
# catches: a wrong P(q) (the default orders of every law test depend on it): the values read from the
# rules equal the list of section 9 (triangles 1, 2, 4, 4, 5, 6, 8, 8, 9, 10; tetrahedra 1, 2, 5, 5, 5, 6,
# 7, 8, 9, 10; lines q), and the library's rules are exact to the order claimed (the consistency and
# free-stream degrees of section 3.2 rely on it)
def test_reference_positive_orders_and_exactness():
    assert [G.positive_order(G.cell_element(2), q) for q in range(1, 11)] == [1, 2, 4, 4, 5, 6, 8, 8, 9, 10]
    assert [G.positive_order(G.cell_element(3), q) for q in range(1, 11)] == [1, 2, 5, 5, 5, 6, 7, 8, 9, 10]
    assert [G.positive_order(G.facet_element(2), q) for q in range(1, 11)] == list(range(1, 11))
    assert [G.positive_order(G.facet_element(3), q) for q in range(1, 11)] == [1, 2, 4, 4, 5, 6, 8, 8, 9, 10]
    for D in (2, 3):
        for order in range(1, 15):
            xi, w = G.library_rule(D, order)
            for e in R.exponents(D, order):
                exact = math.prod(math.factorial(k) for k in e) / math.factorial(sum(e) + D)
                got = float((w * torch.prod(xi ** torch.tensor(e, dtype=DT), -1)).sum())
                assert abs(got - exact) < 1e-13, (D, order, e)
    d = G.default_orders(3, 0, 2)
    assert (d["cell"], d["facet"], d["mass"]) == (1, 2, 5)
    d = G.default_orders(3, 1, 3)
    assert (d["cell"], d["facet"], d["mass"], d["error"]) == (5, 5, 8, 8)
    d = G.default_orders(2, 1, 1)
    assert (d["cell"], d["facet"], d["mass"], d["project"], d["error"]) == (2, 3, 2, 4, 6)


# ======================================================================================
# meshes
# ======================================================================================
# catches: hand-made fixtures without the properties the tests rely on: three cells of different
# sizes, both signs of det J, shared facets, valid curved variants (det J of one sign in each cell)
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("curved", [False, True])
def test_reference_hand_meshes(D, curved):
    mesh = G.hand_mesh(D, order=2 if curved else 1, curved=curved)
    ent = mesh.entities
    assert ent.n_cell == 3 and len(ent.interior_facets) == (3 if D == 2 else 2)
    vol = R.cell_volumes(mesh, n=6)
    expected = [0.6, 0.75, 3.15] if D == 2 else [1 / 6, 1 / 3, 0.1]
    if not curved:
        close(vol, torch.tensor(expected, dtype=DT), what="cell volumes")
    pts, _ = R.simplex_rule(D, 4)
    _, J = R.Geometry(mesh).map(pts)
    det = torch.linalg.det(J)
    assert bool(((det > 0).all(1) | (det < 0).all(1)).all()), "a cell with det J of both signs"
    signs = torch.sign(det[:, 0]).tolist()
    assert 1.0 in signs and -1.0 in signs
    if curved:
        assert float(torch.std(det, dim=1).max()) > 1e-3, "the curved cells are straight"
    h = G.cell_sizes(mesh, 6, 6)
    assert float(h.max() / h.min()) > 1.5


# catches: a wrong h_K (time-step tests): on the straight hand-made triangles h_K = 4 |K| / |dK| from the
# coordinates directly
def test_reference_cell_sizes_by_hand():
    coords, cells = G.HAND_2D
    mesh = G.hand_mesh(2)
    expected = []
    for c in cells:
        P = coords[c]
        e1, e2 = P[1] - P[0], P[2] - P[0]
        area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
        perim = sum(np.linalg.norm(P[(i + 1) % 3] - P[i]) for i in range(3))
        expected.append(4 * area / perim)
    close(G.cell_sizes(mesh, 2, 1), torch.tensor(expected, dtype=DT), what="h_K by hand")
    coords, cells = G.HAND_3D
    mesh = G.hand_mesh(3)
    expected = []
    for c in cells:
        P = coords[c]
        vol = abs(np.linalg.det(np.stack([P[1] - P[0], P[2] - P[0], P[3] - P[0]]))) / 6
        faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        area = sum(0.5 * np.linalg.norm(np.cross(P[b] - P[a], P[e] - P[a])) for a, b, e in faces)
        expected.append(6 * vol / area)
    close(G.cell_sizes(mesh, 2, 1), torch.tensor(expected, dtype=DT), what="h_K of the tetrahedra by hand")


# ======================================================================================
# Euler
# ======================================================================================
# catches: wrong Euler formulas in the reference: primitive / conservative not inverse to each other,
# a flux whose Jacobian in the direction n does not have the eigenvalues q - c, q (D times), q + c (the
# speeds the max_speed formula of section 2.3 bounds), a flux that is not rotation covariant
@pytest.mark.parametrize("D", [2, 3])
def test_reference_euler_formulas(D):
    g = gen(3)
    U = G.random_euler_states((6,), D, g)
    rho, v, p = G.euler_primitive(U)
    close(G.euler_conservative(rho, v, p), U, what="round trip")
    n = G.random_unit_vectors((6,), D, g)
    for k in range(6):
        A = torch.autograd.functional.jacobian(lambda X: G.euler_normal_flux(X, n[k]), U[k])
        ev = torch.sort(torch.linalg.eigvals(A).real).values
        q = float(v[k] @ n[k])
        c = float(G.sound_speed(rho[k], p[k]))
        close(ev, torch.tensor([q - c] + [q] * D + [q + c], dtype=DT), what="eigenvalues of dF.n/dU")
        assert abs(float(G.euler_max_speed(U[k], n[k])) - (abs(q) + c)) < 1e-14
    Q = G.random_rotation(D, g)
    lhs = G.euler_normal_flux(G.rotate_state(U, Q), n @ Q.T)
    close(lhs, G.rotate_state(G.euler_normal_flux(U, n), Q), what="rotation covariance")
    close(G.euler_cell_speed(U), torch.linalg.vector_norm(v, dim=-1) + G.sound_speed(rho, p), what="cell speed")


def _branch_states(D, g, branch, count=40):
    """States (UL, UR, n) whose HLLC wave speeds fall into the requested branch: "L*" (S_L < 0 <= S*),
    "R*" (S* < 0 <= S_R), "L" (S_L >= 0), "R" (S_R < 0)."""
    out = []
    while len(out) < count:
        UL = G.random_euler_states((200,), D, g, speed=2.5)
        UR = G.random_euler_states((200,), D, g, speed=2.5)
        n = G.random_unit_vectors((200,), D, g)
        SL, Ss, SR = G.hllc_wave_speeds(UL, UR, n)
        pick = {"L*": (SL < -0.05) & (Ss > 0.05), "R*": (Ss < -0.05) & (SR > 0.05),
                "L": SL > 0.05, "R": SR < -0.05}[branch]
        idx = torch.nonzero(pick).reshape(-1)
        out += [(UL[i], UR[i], n[i]) for i in idx.tolist()]
    UL, UR, n = (torch.stack([o[j] for o in out[:count]]) for j in range(3))
    return UL, UR, n


# catches: my two HLLC references disagreeing (the vector formulas of section 2.3 and Toro's rotated
# frame), a reference that is not consistent or conservative, that does not resolve a moving contact
# with shear exactly or upwind supersonic states, or a wall state with mass or energy flux; Rusanov
# consistent and conservative
@pytest.mark.parametrize("D", [2, 3])
def test_reference_hllc_and_rusanov(D):
    g = gen(5)
    for branch in ("L*", "R*", "L", "R"):
        UL, UR, n = _branch_states(D, g, branch)
        close(G.hllc_design(UL, UR, n), G.hllc_toro(UL, UR, n), rtol=1e-12, atol=1e-12, what="HLLC %s" % branch)
        for flux in (G.hllc_toro, G.euler_rusanov):
            close(flux(UL, UR, n), -flux(UR, UL, -n), rtol=1e-12, atol=1e-12, what="conservation")
        if branch == "L":
            close(G.hllc_toro(UL, UR, n), G.euler_normal_flux(UL, n), what="supersonic, left")
        if branch == "R":
            close(G.hllc_toro(UL, UR, n), G.euler_normal_flux(UR, n), what="supersonic, right")
    U = G.random_euler_states((20,), D, g)
    n = G.random_unit_vectors((20,), D, g)
    for flux in (G.hllc_toro, G.hllc_design, G.euler_rusanov):
        close(flux(U, U, n), G.euler_normal_flux(U, n), what="consistency")
    # a moving contact with tangential shear: equal pressure and normal velocity q, different density
    # and tangential velocity: the exact flux is the upwind side's
    for q in (0.4, -0.3):
        rhoL, rhoR = torch.full((20,), 1.3, dtype=DT), torch.full((20,), 0.6, dtype=DT)
        t = torch.randn(20, D, generator=g, dtype=DT)
        t = t - (t * n).sum(-1, keepdim=True) * n
        vL, vR = q * n + t, q * n - 0.7 * t
        UL, UR = G.euler_conservative(rhoL, vL, torch.ones(20, dtype=DT)), G.euler_conservative(rhoR, vR, torch.ones(20, dtype=DT))
        close(G.hllc_toro(UL, UR, n), G.euler_normal_flux(UL if q > 0 else UR, n), what="moving contact")
        assert float((G.euler_rusanov(UL, UR, n) - G.euler_normal_flux(UL if q > 0 else UR, n)).abs().max()) > 1e-2
    Ub = G.euler_wall_state(U, n)
    for flux in (G.hllc_toro, G.euler_rusanov):
        F = flux(U, Ub, n)
        close(F[..., 0], torch.zeros(20, dtype=DT), atol=1e-12, what="wall mass flux")
        close(F[..., -1], torch.zeros(20, dtype=DT), atol=1e-12, what="wall energy flux")
        m = F[..., 1:-1]
        close(m - (m * n).sum(-1, keepdim=True) * n, torch.zeros(20, D, dtype=DT), atol=1e-12,
              what="no tangential momentum flux at a wall")


# ======================================================================================
# exact solutions
# ======================================================================================
# catches: an exact solution that is not one (the convergence tests and the example test use them as
# references): the residual of the PDE by autograd vanishes to round-off for the vortex of section 2.5
# (and its density and pressure stay positive: T_min = 0.7541...), the density wave and the rotated
# advection profile; control: the vortex with 16 gamma pi^2 instead of 8 gamma pi^2 is not a solution
def test_reference_exact_solutions():
    g = gen(7)
    x = (torch.rand(400, 2, generator=g, dtype=DT) - 0.5) * 8
    t = torch.rand(400, generator=g, dtype=DT) * 2
    res = G.euler_pde_residual(lambda x, t: G.vortex(x, t), x, t)
    assert float(res.abs().max()) < 1e-12, float(res.abs().max())
    U0 = G.vortex(torch.zeros(1, 2, dtype=DT), 0.0)
    rho0, _, p0 = G.euler_primitive(U0)
    T0 = 1 - 0.4 * 25 / (8 * 1.4 * math.pi ** 2) * math.e
    close(rho0, torch.tensor([T0 ** 2.5], dtype=DT), what="rho at the centre")
    close(p0, torch.tensor([T0 ** 3.5], dtype=DT), what="p at the centre")
    assert abs(T0 - 0.7541) < 1e-3 and float(rho0) > 0.49 and float(p0) > 0.37

    def wrong(x, t, gamma=1.4, beta=5.0):
        xp, yp = x[..., 0] - t, x[..., 1] - t
        r2 = xp * xp + yp * yp
        f = beta / (2 * math.pi) * torch.exp((1 - r2) / 2)
        v = torch.stack([1 - f * yp, 1 + f * xp], -1)
        T = 1 - (gamma - 1) * beta ** 2 / (16 * gamma * math.pi ** 2) * torch.exp(1 - r2)
        rho = T ** (1 / (gamma - 1))
        return G.euler_conservative(rho, v, rho ** gamma)
    assert float(G.euler_pde_residual(wrong, x, t).abs().max()) > 1e-2
    for D in (2, 3):
        xx = torch.rand(300, D, generator=g, dtype=DT)
        k, vel = [1.0, -0.5, 0.25][:D], [0.5, 0.3, 0.2][:D]
        res = G.euler_pde_residual(lambda x, t: G.density_wave(x, t, k, vel), xx, t[:300])
        assert float(res.abs().max()) < 1e-11, float(res.abs().max())
    omega, centre = 1.3, torch.tensor([0.4, 0.5], dtype=DT)

    def a(x, t):
        y = x - centre
        return omega * torch.stack([-y[:, 1], y[:, 0]], -1)

    def profile(y):
        return torch.exp(-8 * ((y - torch.tensor([0.6, 0.4], dtype=DT)) ** 2).sum(-1))

    def solution(x, t):
        y = x - centre
        c, s = torch.cos(omega * t), torch.sin(omega * t)
        back = torch.stack([c * y[:, 0] + s * y[:, 1], -s * y[:, 0] + c * y[:, 1]], -1)   # R(-omega t) y
        return profile(back + centre)
    res = G.advection_pde_residual(solution, a, x / 8 + 0.5, t)
    assert float(res.abs().max()) < 1e-12, float(res.abs().max())


# ======================================================================================
# Runge-Kutta steps
# ======================================================================================
def _ode(t, u):
    return -u * u + torch.cos(3 * t) * u


# catches: my own steps not being the schemes of section 2.4: the Shu-Osher form equals the Butcher step
# of the tableau of the design, the classical RK4 that of its tableau; the tableaux satisfy the order
# conditions (3 and 4) exactly; the observed orders on a non-autonomous ODE are 3 and 4; the controls
# (Heun's and Kutta's third-order schemes) have order 3 but differ from SSPRK3 in one step
def test_reference_runge_kutta_steps():
    u0 = torch.tensor([0.8, -0.3, 1.1], dtype=DT)
    t0 = torch.tensor(0.2, dtype=DT)
    for dt in (0.1, 0.03):
        close(G.ssprk3_shu_osher(_ode, t0, u0, dt), G.butcher_step(G.SSPRK3_TABLEAU, _ode, t0, u0, dt),
              rtol=1e-14, atol=1e-14, what="Shu-Osher = Butcher")
        close(G.rk4_classic(_ode, t0, u0, dt), G.butcher_step(G.RK4_TABLEAU, _ode, t0, u0, dt),
              rtol=1e-14, atol=1e-14, what="RK4")
    for tab, order in ((G.SSPRK3_TABLEAU, 3), (G.RK4_TABLEAU, 4), (G.HEUN3_TABLEAU, 3), (G.KUTTA3_TABLEAU, 3)):
        a, b, c = (np.array(x, dtype=float) for x in tab)
        assert np.allclose(a.sum(1), c, atol=1e-15)
        conds = [(b.sum(), 1.0), (b @ c, 0.5), (b @ c ** 2, 1 / 3), (b @ (a @ c), 1 / 6)]
        if order == 4:
            conds += [(b @ c ** 3, 0.25), (b @ (c * (a @ c)), 1 / 8), (b @ (a @ c ** 2), 1 / 12),
                      (b @ (a @ (a @ c)), 1 / 24)]
        for got, want in conds:
            assert abs(got - want) < 1e-15, (tab, got, want)

        for f, exact in ((lambda t, u: -u * u, lambda t, u: u / (1 + u * t)),                # u' = -u^2
                         (lambda t, u: torch.cos(torch.as_tensor(t, dtype=DT)) * u,           # u' = cos(t) u
                          lambda t, u: u * torch.exp(torch.sin(torch.as_tensor(t, dtype=DT))))):
            def solve(dt, steps):
                u, t = u0.clone(), 0.0
                for _ in range(steps):
                    u = G.butcher_step(tab, f, t, u, dt)
                    t = t + dt
                return u
            e1, e2 = (float((solve(2.0 / n, n) - exact(2.0, u0)).abs().max()) for n in (40, 80))
            assert order - 0.3 < G.rate(e1, e2) < order + 0.6, (tab, e1, e2, G.rate(e1, e2))
    for other in (G.HEUN3_TABLEAU, G.KUTTA3_TABLEAU):
        diff = G.butcher_step(other, _ode, t0, u0, 0.1) - G.ssprk3_shu_osher(_ode, t0, u0, 0.1)
        assert float(diff.abs().max()) > 1e-6


# ======================================================================================
# the dense residual, mass, time step
# ======================================================================================
def _advection(a):
    a = torch.as_tensor(a, dtype=DT)

    def flux(u, x, t):
        return u[..., :, None] * a

    def max_speed(u, n, x, t):
        return (n * a).sum(-1).abs()
    return flux, max_speed


# catches: a dense residual with wrong signs, normals, matching points or facet geometry (every residual
# test compares against it): (1) free stream -- a constant state with a constant flux and the same
# exterior state has R = 0 at the default orders on straight and curved meshes, p = 0, 1, 2; (2)
# conservation -- the sum of R over the DOFs equals -(boundary integral of B) + (integral of S) for a
# random discontinuous state; (3) consistency -- for linear advection of a continuous polynomial on a
# straight mesh at the minimal orders, M^{-1} R is the nodal interpolant of -a . grad u
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "small-tet", "small-tet10c"])
def test_reference_dense_residual_identities(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D, m = ent.dim, R.facts(name)[1]
    a = [0.7, -0.4, 0.3][:D]
    flux, max_speed = _advection(a)
    nf = G.rusanov(flux, max_speed)
    for p in (0, 1, 2):
        nb = R.lagrange_nodes(D, p).shape[0]
        cd = torch.arange(ent.n_cell * nb).reshape(ent.n_cell, nb)
        n_dofs = ent.n_cell * nb
        o = G.default_orders(D, p, m)
        U0 = torch.full((n_dofs, 1), 1.7, dtype=DT)
        groups = [(ent.boundary_facets, lambda u, n, x, t: nf(u, torch.full_like(u, 1.7), n, x, t))]
        vol, fac = G.dense_residual(mesh, p, cd, U0, 0.0, flux, nf, groups=groups, orders=(o["cell"], o["facet"]))
        close(vol + fac, torch.zeros_like(vol), atol=1e-12, what="free stream, p = %d" % p)
        assert float(vol.abs().max()) > 1e-3 or p == 0
        U = torch.randn(n_dofs, 1, generator=gen(11), dtype=DT)

        def source(u, x, t):
            return torch.sin(x[..., :1]) + 0.3 * u
        groups = [(ent.boundary_facets, lambda u, n, x, t: nf(u, torch.cos(x[..., :1]), n, x, t))]
        vol, fac = G.dense_residual(mesh, p, cd, U, 0.0, flux, nf, source=source, groups=groups,
                                    orders=(o["cell"], o["facet"]))
        total = (vol + fac).sum(0)
        expected = -G.boundary_integrals(mesh, p, cd, U, 0.0, groups, o["facet"]) \
            + G.source_integral(mesh, p, cd, U, 0.0, source, o["cell"])
        close(total, expected, what="conservation, p = %d" % p)
        if m == 1 and p >= 1:
            poly = R.Polynomial(D, p, seed=13)
            U = G.nodal_state(mesh, p, cd, n_dofs, lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)))
            groups = [(ent.boundary_facets,
                       lambda u, n, x, t: nf(u, poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)), n, x, t))]
            vol, fac = G.dense_residual(mesh, p, cd, U, 0.0, flux, nf, groups=groups,
                                        orders=(max(1, 2 * p - 1), max(1, 2 * p)))
            rhs = G.solve_blocks(G.mass_blocks(mesh, p), cd, vol + fac)
            av = torch.as_tensor(a, dtype=DT)
            want = G.nodal_state(mesh, p, cd, n_dofs,
                                 lambda x: -(poly.grad(x.reshape(-1, D)) @ av).reshape(x.shape[:-1] + (1,)))
            close(rhs, want, rtol=1e-9, atol=1e-9, what="consistency, p = %d" % p)


# catches: a wrong time-step reference: for a constant velocity the speeds are |a . n| on facets and the
# default cell speed sqrt(D) max_d |a_d| everywhere, so dt = cfl min_K h_K / ((p + 1)(p + D) sqrt(D)
# max_d |a_d|); the exterior state and the neighbours change nothing for a state-independent speed
@pytest.mark.parametrize("D", [2, 3])
def test_reference_time_step_formula(D):
    mesh = G.hand_mesh(D)
    ent = mesh.entities
    a = [0.7, -1.1, 0.3][:D]
    _, max_speed = _advection(a)
    for p in (0, 2):
        nb = R.lagrange_nodes(D, p).shape[0]
        cd = torch.arange(ent.n_cell * nb).reshape(ent.n_cell, nb)
        U = torch.randn(ent.n_cell * nb, 1, generator=gen(5), dtype=DT)
        o = G.default_orders(D, p, 1)
        dt = G.time_step_reference(mesh, p, cd, U, 0.0, 0.4, (o["cell"], o["facet"], o["mass"]), max_speed=max_speed,
                                   groups=[(ent.boundary_facets, lambda u, n, x, t: 5 * u)])
        h = G.cell_sizes(mesh, o["mass"], o["facet"])
        want = 0.4 * float(h.min()) / ((p + 1) * (p + D) * math.sqrt(D) * max(abs(v) for v in a))
        assert abs(float(dt) - want) < 1e-13 * want


# catches: a wrong projection, integral or error of my own (the references of the mass / project tests and of
# the convergence studies): the projection reproduces polynomials of degree p on straight meshes and
# constants on curved ones, conserves the integral at its rule, has a zero error for a function of the space;
# the squares / cubes of the convergence tests have the expected cells and measure
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "small-tet", "small-tet10c"])
def test_reference_projection_integral_error(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D, m = ent.dim, R.facts(name)[1]
    for p in (0, 1, 2):
        nb = R.lagrange_nodes(D, p).shape[0]
        cd = torch.arange(ent.n_cell * nb).reshape(ent.n_cell, nb)
        n = ent.n_cell * nb
        rule = G.library_rule(D, G.default_orders(D, p, m)["project"])
        ones = G.own_projection(mesh, p, cd, n, lambda x: torch.full(tuple(x.shape[:-1]) + (1,), 1.5, dtype=DT), rule)
        close(ones, torch.full((n, 1), 1.5, dtype=DT), what="constants")
        if m == 1:
            poly = R.Polynomial(D, p, seed=3)
            U = G.own_projection(mesh, p, cd, n, lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)), rule)
            want = G.nodal_state(mesh, p, cd, n, lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)))
            close(U, want, rtol=1e-10, atol=1e-10, what="polynomials of degree p")
            e = G.own_error(mesh, p, cd, U, lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)),
                            R.own_rule_for(D, 2 * p + 2))
            assert float(e.max()) < 1e-10
        f = lambda x: torch.exp(torch.sin(2 * x[..., :1]) + 0.3 * x[..., -1:])  # noqa: E731
        U = G.own_projection(mesh, p, cd, n, f, rule)
        T = R.tables(mesh, "DG", p, rule)
        close(G.own_integral(mesh, p, cd, U, G.exact_mass_rule(mesh, p)), torch.einsum("eqc,eq->c", f(T["x"]), T["JxW"]),
              what="the projection conserves the integral at its rule")
    for L_, k in ((3.0, 4), (10.0, 2)):
        sq = G.square_mesh(L_, k)
        assert sq.entities.n_cell == 2 * k * k
        close(R.cell_volumes(sq).sum(), torch.tensor(4 * L_ * L_, dtype=DT), what="square measure")
    cube = G.cube_mesh(1.0, 2)
    assert cube.entities.n_cell == 48
    close(R.cell_volumes(cube).sum(), torch.tensor(8.0, dtype=DT), what="cube measure")
