"""Self-tests of the verifier's references for the shock capturing of tensormesh.dg (unit 7c).

They do not use the feature (``ArtificialViscosity``), so they run before it exists: my orthonormal basis, the
modal energies and their invariance, the ramp, the sweep, the dense artificial residual (symmetric, negative
semi-definite, conservative, consistent), the exact Riemann solver against an independent computation, the Burgers
solution.
"""
import math

import numpy as np
import pytest
import torch

from ..space import _reference as R
from . import _reference_dg as G
from . import _shock_reference as S
from ._reference_dg import DT


# ======================================================================================
# the orthonormal basis and the modal energies
# ======================================================================================
@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3)])
def test_orthonormal_basis(D, p):
    """D! int psi_a psi_b = delta_ab with my own exact rule; ordered by degree: the first dim P_{p-1} functions
    span P_{p-1} (the top ones are orthogonal to every monomial of lower degree); psi_0 = 1."""
    xi, w = R.own_rule_for(D, 2 * p + 2)
    P = S.psi(D, p, xi)
    M = torch.einsum("qa,q,qb->ab", P, w * math.factorial(D), P)
    assert torch.allclose(M, torch.eye(P.shape[1], dtype=DT), atol=1e-11), (M - torch.eye(P.shape[1])).abs().max()
    assert P.shape[1] == S.n_modes(D, p) and S.n_top(D, p) == math.comb(p + D - 1, D - 1)
    assert torch.allclose(P[:, 0], torch.ones_like(P[:, 0]), atol=1e-13)
    low, _ = R.monomials(xi, R.exponents(D, p - 1))
    top = P[:, -S.n_top(D, p):]
    assert torch.einsum("qa,q,qb->ab", low, w, top).abs().max() < 1e-12


@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
def test_modal_energies_invariant_under_vertex_permutations(D, p):
    """For a polynomial of degree p in the reference coordinates, E_top and E_all do not change when the reference
    cell is re-parametrised by a permutation of its vertices (xi' = sum_a lambda_{pi(a)}(xi) v_a): the subspaces
    P_p and P_{p-1} and the measure are invariant."""
    gen = torch.Generator().manual_seed(7 + 10 * D + p)
    coeff = torch.randn(len(R.exponents(D, p)), generator=gen, dtype=DT)
    xi, w = R.own_rule_for(D, 2 * p)
    V = R.ref_vertices(D)

    def poly(x):
        m, _ = R.monomials(x, R.exponents(D, p))
        return m @ coeff

    base = S.modal_energies(poly(xi)[None], xi, w, D, p)
    for perm in R.perms(D):
        lam = R.bary(xi)[:, list(perm)]
        moved = lam @ V
        e = S.modal_energies(poly(moved)[None], xi, w, D, p)
        assert torch.allclose(e[0], base[0], rtol=1e-11, atol=1e-13) and torch.allclose(e[1], base[1], rtol=1e-12)


def test_modal_energies_of_known_fields():
    """a + alpha psi_top: E_top = alpha^2, E_all = a^2 + alpha^2; a polynomial of degree < p: E_top = 0."""
    D, p = 2, 3
    xi, w = R.own_rule_for(D, 2 * p)
    P = S.psi(D, p, xi)
    vals = 0.7 + 0.3 * P[:, -1] + 0.2 * P[:, 2]
    et, ea = S.modal_energies(vals[None], xi, w, D, p)
    assert abs(float(et) - 0.09) < 1e-13 and abs(float(ea) - (0.49 + 0.09 + 0.04)) < 1e-13
    et, ea = S.modal_energies((0.7 + 0.2 * P[:, 2])[None], xi, w, D, p)
    # E_top is the square of a top-mode coefficient that is zero up to round-off, so the
    # bound is the square of the 1e-13 used for the energies above (1.1e-28 was observed).
    assert float(et) < 1e-26
    assert float(S.sensor_value(et, ea)) == pytest.approx(-16.0, abs=1e-12)
    assert float(S.sensor_value(torch.zeros(()), torch.zeros(()))) == pytest.approx(-16.0, abs=1e-12)
    assert float(S.sensor_value(torch.zeros(()), torch.zeros(()), torch.float32)) == pytest.approx(-12.0, abs=1e-12)


def test_ramp():
    """sin^2 ramp: 0 at and below s0 - kappa, 1 at and above s0 + kappa, 1/2 at s0, C^1 (zero slopes at the ends)."""
    s0, k = -2.0, 0.5
    s = torch.tensor([-10.0, s0 - k, s0 - 0.5 * k, s0, s0 + 0.5 * k, s0 + k, 3.0], dtype=DT, requires_grad=True)
    th = S.ramp(s, s0, k)
    assert th.tolist()[:2] == [0.0, 0.0] and th.tolist()[-2:] == [1.0, 1.0]
    assert float(th[3]) == pytest.approx(0.5, abs=1e-15)
    assert float(th[2]) == pytest.approx(math.sin(math.pi / 8) ** 2, abs=1e-15)
    (g,) = torch.autograd.grad(th.sum(), s)
    # zero at both ends up to round-off: at the upper end 2 sin(pi/2) cos(pi/2) pi/2 = 1.9e-16 in floating point
    # (cos(pi/2) = 6.1e-17), and whether clamp passes the gradient at its bound differs between torch versions
    assert abs(float(g[1])) < 1e-15 and abs(float(g[5])) < 1e-15
    assert float(g[3]) == pytest.approx(math.pi / (4 * k), rel=1e-12)


def test_sweep_and_tilde():
    """A chain of five cells 0-1-2-3-4: the Jacobi sweep of 6.5 and eps~ of 7.2."""
    nbrs = [[1], [0, 2], [1, 3], [2, 4], [3]]
    eps = torch.tensor([0.0, 0.0, 8.0, 0.0, 1.0], dtype=DT)
    assert S.sweep(eps, nbrs, 0).tolist() == eps.tolist()
    assert S.sweep(eps, nbrs, 1).tolist() == [0.0, 4.0, 8.0, 4.0, 1.0]
    assert S.sweep(eps, nbrs, 2).tolist() == [2.0, 4.0, 8.0, 4.0, 2.0]
    assert S.eps_tilde(eps, nbrs).tolist() == [0.0, 8.0, 8.0, 8.0, 1.0]


# ======================================================================================
# the dense artificial residual
# ======================================================================================
def _hand(D, curved=False):
    return G.hand_mesh(D, order=2 if curved else 1, curved=curved)


def _cell_dofs(mesh, p):
    """The DG layout e * nb + i (every DOF in its cell)."""
    E = mesh.entities.n_cell
    nb = R.lagrange_nodes(mesh.entities.dim, p).shape[0]
    return torch.arange(E * nb).reshape(E, nb), E * nb


@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1), (3, 2)])
def test_dense_operator_symmetric_negative_conservative(D, p):
    """With a cell-wise eps that jumps between the cells, the matrix of my dense artificial operator is symmetric,
    negative semi-definite at eta = D + 2 (section 6.1, 3.2.3) and annihilates constants (no boundary term); at
    eta far below the threshold a positive eigenvalue appears on these meshes (so the sign check has teeth)."""
    mesh = _hand(D)
    cd, n = _cell_dofs(mesh, p)
    eps = torch.tensor([0.3, 1.7, 0.05], dtype=DT)
    orders = (max(1, 2 * p), 2 * p + 1)
    A = S.dense_av_matrix(mesh, p, cd, n, eps, D + 2, orders)
    scale = A.abs().max()
    assert (A - A.T).abs().max() < 1e-12 * scale
    ev = torch.linalg.eigvalsh(0.5 * (A + A.T))
    assert float(ev.max()) < 1e-11 * float(scale), ev
    assert (A @ torch.ones(n, dtype=DT)).abs().max() < 1e-12 * scale
    low = S.dense_av_matrix(mesh, p, cd, n, eps, 0.05, orders)
    assert float(torch.linalg.eigvalsh(0.5 * (low + low.T)).max()) > 1e-6 * float(scale)


@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 2)])
def test_dense_operator_consistent(D, p):
    """Constant eps = nu and a continuous polynomial u of degree p (no jumps, no liftings): sum_i v_i R_i = nu int
    (Laplace u) v - nu int_{boundary} (d_n u) v for every v of the space (cell-wise integration by parts), checked
    for the nodal basis functions with my own exact rules."""
    mesh = _hand(D)
    cd, n = _cell_dofs(mesh, p)
    nu = 0.37
    gen = torch.Generator().manual_seed(3)
    c = torch.randn(len(R.exponents(D, p)), generator=gen, dtype=DT)
    exps = R.exponents(D, p)

    def fn(cells, y):
        m, _ = R.monomials(y.reshape(-1, D), exps)
        return (m @ c).reshape(y.shape[0], y.shape[1], 1)

    U = S.nodal_dofs(mesh, p, cd, n, fn)
    vol, fac = S.dense_av_residual(mesh, p, cd, U, torch.full((3,), nu, dtype=DT), D + 2, (2 * p, 2 * p + 1))
    Rv = (vol + fac)[:, 0]
    # nu int Laplace(u) phi_i by my own rule; the Laplacian by autograd of the polynomial
    T = R.tables(mesh, "DG", p, R.own_rule_for(D, 2 * p))
    x = T["x"].reshape(-1, D).clone().requires_grad_(True)
    m, _ = R.monomials(x, exps)
    u = m @ c
    (g,) = torch.autograd.grad(u.sum(), x, create_graph=True)
    lap = sum(torch.autograd.grad(g[:, d].sum(), x, retain_graph=True)[0][:, d] for d in range(D))
    lap = lap.detach().reshape(T["x"].shape[:2])
    ref = torch.zeros(n, dtype=DT)
    ref.index_add_(0, cd.reshape(-1), torch.einsum("eqn,eq,eq->en", T["value"], lap, T["JxW"]).reshape(-1))
    bf = mesh.entities.boundary_facets.cpu()
    Gb = R.trace_geometry(mesh, bf, 2 * p + 2)
    Bm, cm = R.trace_basis(mesh, "DG", p, bf, "minus", 2 * p + 2)
    xb = Gb["x"].reshape(-1, D)
    _, gm = R.monomials(xb, exps)
    dn = (torch.einsum("pmd,m->pd", gm, c) * Gb["normal"].reshape(-1, D)).sum(-1).reshape(Gb["x"].shape[:2])
    G._scatter(ref[:, None], cd[cm], -torch.einsum("fqn,fq,fq->fn", Bm["value"], dn, Gb["FxW"])[..., None])
    assert torch.allclose(Rv, nu * ref, atol=1e-11 * float(Rv.abs().max()))


# ======================================================================================
# the exact Riemann solver and Burgers
# ======================================================================================
def test_exact_riemann_sod_against_independent_computation():
    """Sod: Toro's solver (Newton on the pressure function) against the shock-Mach bisection: p*, u*, rho*_L,
    rho*_R and the shock speed agree; the right shock satisfies Rankine-Hugoniot with the conservative fluxes; the
    left fan keeps the Riemann invariant u + 2c/(gamma - 1) and p / rho^gamma; the sampled profile is monotone
    in density across the pattern."""
    g = 1.4
    ex = S.ExactRiemann(S.SOD_LEFT, S.SOD_RIGHT, g)
    ind = S.star_by_shock_mach(S.SOD_LEFT, S.SOD_RIGHT, g)
    dL, dR = ex.star_densities()
    for mine, other in ((ex.p_star, ind["p"]), (ex.u_star, ind["u"]), (dL, ind["rho_L"]), (dR, ind["rho_R"]),
                        (ex.shock_speed_right(), ind["shock_speed"])):
        assert abs(mine - other) < 1e-11 * max(1.0, abs(other)), (mine, other)
    print("Sod star state: p* %.6f u* %.6f rho*L %.6f rho*R %.6f shock %.6f" % (ex.p_star, ex.u_star, dL, dR,
                                                                              ex.shock_speed_right()))
    # Rankine-Hugoniot across the right shock
    U1, F1 = S.euler_1d_flux(*S.SOD_RIGHT, gamma=g)
    U2, F2 = S.euler_1d_flux(dR, ex.u_star, ex.p_star, gamma=g)
    assert np.abs(ex.shock_speed_right() * (U2 - U1) - (F2 - F1)).max() < 1e-12
    # the left fan
    head, tail = -ex.cL, ex.u_star - ex.cL * (ex.p_star / 1.0) ** ((g - 1) / (2 * g))
    Sfan = np.linspace(head, tail, 9)[1:-1]
    rho, u, p = ex.sample(Sfan)
    c = np.sqrt(g * p / rho)
    assert np.abs(u + 2 * c / (g - 1) - 2 * ex.cL / (g - 1)).max() < 1e-12
    assert np.abs(p / rho ** g - 1.0).max() < 1e-12
    rho, u, p = ex.sample(np.linspace(-2, 2, 401))
    assert np.all(np.diff(rho) <= 1e-14) and rho[0] == 1.0 and rho[-1] == 0.125


@pytest.mark.parametrize("left, right", [((1.0, -2.0, 0.4), (1.0, 2.0, 0.4)), ((1.0, 2.0, 1.0), (1.0, -2.0, 1.0)),
                                         ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950))])
def test_exact_riemann_other_patterns(left, right):
    """Two rarefactions, two shocks and Toro's test 5 (two strong shocks): the star state satisfies both wave
    curves (Rankine-Hugoniot for each shock, the isentropic relations for each fan); the symmetric problems give
    u* = 0 and equal star densities."""
    g = 1.4
    ex = S.ExactRiemann(left, right, g)
    dL, dR = ex.star_densities()
    for (rho0, u0, p0), dstar, sign in ((left, dL, -1), (right, dR, 1)):
        if ex.p_star > p0:                                       # shock: mass flux m, u* - u0 = sign (p* - p0) / m
            m = math.sqrt((ex.p_star - p0) / (1 / rho0 - 1 / dstar))
            assert abs(ex.u_star - u0 - sign * (ex.p_star - p0) / m) < 1e-10 * max(1, abs(u0))
            speed = u0 + sign * m / rho0
            U1, F1 = S.euler_1d_flux(rho0, u0, p0, g)
            U2, F2 = S.euler_1d_flux(dstar, ex.u_star, ex.p_star, g)
            assert np.abs(speed * (U2 - U1) - (F2 - F1)).max() < 1e-9 * np.abs(F1).max()
        else:                                                    # fan: isentropic, Riemann invariant
            assert abs(ex.p_star / dstar ** g - p0 / rho0 ** g) < 1e-12 * p0 / rho0 ** g
            c0, cs = math.sqrt(g * p0 / rho0), math.sqrt(g * ex.p_star / dstar)
            assert abs((ex.u_star - sign * 2 * cs / (g - 1)) - (u0 - sign * 2 * c0 / (g - 1))) < 1e-12 * (1 + c0)
    if left[0] == right[0] and left[2] == right[2] and left[1] == -right[1]:
        assert abs(ex.u_star) < 1e-12 and abs(dL - dR) < 1e-12


def test_burgers_ramp_solution():
    """The ramp solution: equal-area shock position (the mass in [X0, X1] grows by the inflow flux 1/2 per unit
    time), the shock speed 1/2, continuity at the breaking time."""
    X0, X1, x0, w = -0.2, 1.0, 0.0, 0.2
    x = torch.linspace(X0, X1, 240001, dtype=DT)
    dx = float(x[1] - x[0])
    mass0 = float(S.burgers_ramp(x, 0.0, x0, w).sum() * dx)
    for t in (0.1, 0.2, 0.3, 0.45):
        u = S.burgers_ramp(x, t, x0, w)
        assert abs(float(u.sum() * dx) - (mass0 + 0.5 * t)) < 2e-5, t
    assert S.burgers_shock_position(0.45, x0, w) - S.burgers_shock_position(0.25, x0, w) == pytest.approx(0.1)


@pytest.mark.parametrize("D, p", [(2, 1), (2, 2), (3, 1)])
def test_cell_speeds_against_the_unit5_reference(D, p):
    """My lambda_K reduces to the time step of unit 5 (the reference of _reference_dg, self-tested there):
    cfl min_K h_K / ((p + 1)(p + D) lambda_K) for Euler with walls (max_speed, cell_speed, the exterior state)."""
    mesh = G.hand_mesh(D)
    E = mesh.entities.n_cell
    nb = R.lagrange_nodes(D, p).shape[0]
    cd = torch.arange(E * nb).reshape(E, nb)
    gen = torch.Generator().manual_seed(9 + p)
    U = G.random_euler_states((E * nb,), D, gen, rho=(0.8, 1.2), speed=0.4, pressure=(0.8, 1.2))
    orders = (max(1, 2 * p), 2 * p + 1, 2 * p)
    groups = [(mesh.entities.boundary_facets, lambda u, n, x, t: G.euler_wall_state(u, n))]
    lam = S.cell_speeds(mesh, p, cd, U, 0.0, orders[:2], max_speed=lambda u, n, x, t: G.euler_max_speed(u, n),
                        cell_speed=lambda u, x, t: G.euler_cell_speed(u), groups=groups)
    h = G.cell_sizes(mesh, orders[2], orders[1])
    ref = G.time_step_reference(mesh, p, cd, U, 0.0, 0.4, orders, max_speed=lambda u, n, x, t: G.euler_max_speed(u, n),
                                cell_speed=lambda u, x, t: G.euler_cell_speed(u), groups=groups)
    assert abs(float(0.4 * (h / ((p + 1) * (p + D) * lam)).min()) - float(ref)) < 1e-14 * float(ref)
    nu, eps = torch.zeros(E, dtype=DT), torch.zeros(E, dtype=DT)
    assert abs(float(S.viscous_time_step(h, lam, nu, eps, p, D, D + 2, 1.25, 0.4)) - float(ref)) < 1e-13 * float(ref)


@pytest.mark.parametrize("D", [2, 3])
def test_local_cell_sizes(D):
    """The cell size from each cell's own corners equals that of _reference_dg (from the facets of the entities) on a
    mesh without identification (on a periodic one only the former is right)."""
    mesh = R.grid_mesh(D, 1, seed=31, n=(3, 2) if D == 2 else (2,))
    assert torch.allclose(S.cell_sizes_local(mesh), G.cell_sizes(mesh, 2, 3), rtol=1e-13, atol=0)
