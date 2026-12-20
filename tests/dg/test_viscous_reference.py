"""Self-tests of my references for the viscous terms (``_viscous_reference.py``); they do not need the feature.

What is checked here is the reference itself, by identities that do not reuse its own construction: the liftings of
continuous data vanish, the dense BR2 residual of continuous P1 data equals the jump formula written without
liftings (``consistency_rhs``), the residual of a global polynomial is the L2 projection of div G, the BR2 operator
of G = nu grad u is symmetric and negative definite with Dirichlet data, conserves (the sum over the DOFs is the
boundary integral), is compact; the Navier-Stokes flux from primitive variables matches closed forms (shear, heat
conduction) and the wall states their definitions; the exact solutions solve their equations.
"""
import math

import pytest
import torch

from ..space import _reference as R
from . import _reference_dg as G
from . import _viscous_reference as V
from ._viscous_reference import DT, close


def orders_for(D, p, m=1):
    o = G.default_orders(D, p, m)
    return o["cell"], o["facet"]


def anisotropic(D, seed=0):
    g = torch.Generator().manual_seed(1000 + seed)
    B = torch.randn(2 * D, 2 * D, generator=g, dtype=DT)
    S = B @ B.T / (2 * D) + 0.5 * torch.eye(2 * D, dtype=DT)
    return S.reshape(2, D, 2, D)


def a_flux(A):
    def vflux(u, q, x, t, cells):
        return torch.einsum("cdke,...ke->...cd", A, q)
    return vflux


def self_state(u, n, x, t):
    return u


# the lifting of continuous data matching the boundary state is zero; the lifted gradient is the broken gradient
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "small-tet10c"])
def test_reference_liftings_of_continuous_data_vanish(name):
    m = R.fixture(name)
    W = V.space(m, 2 if name != "small-tet10c" else 1)
    U = V.nodal_state(W, lambda x: torch.stack([torch.sin(x[..., 0] + 0.3), x[..., 1] * x[..., -1]], -1))
    ref = V.dense_br2(W, U, 0.0, None, [(m.entities.boundary_facets.cpu(), self_state, None)],
                      orders_for(W.dim, W.degree, 2 if "6c" in name or "10c" in name else 1), 3.0, need_residual=False)
    close(ref["L"], torch.zeros_like(ref["L"]), rtol=0, atol=1e-12, what="L of continuous data")


# the dense residual of continuous P1 data equals sum_f int_f [G . n] {phi_i} (the consistency identity without
# liftings)
@pytest.mark.parametrize("name", ["small-tri", "hand2", "small-tet"])
def test_reference_residual_of_continuous_p1_data(name):
    m = V.hand_mesh(2) if name == "hand2" else R.fixture(name)
    W = V.space(m, 1)
    A = anisotropic(W.dim)
    U = V.nodal_state(W, lambda x: torch.stack([torch.sin(1.3 * x[..., 0]) + x[..., -1] ** 2,
                                                torch.exp(0.5 * x[..., 1])], -1))
    orders = orders_for(W.dim, 1)
    ref = V.dense_br2(W, U, 0.0, a_flux(A), [(m.entities.boundary_facets.cpu(), self_state, None)], orders, 4.0)
    close(ref["volume"] + ref["facet"], V.consistency_rhs(W, A, U, orders), rtol=1e-11, atol=1e-12,
          what="dense BR2 = jump formula")


# the dense residual of a global polynomial with its trace is the L2 projection of div G (straight cells)
@pytest.mark.parametrize("D, p", [(2, 2), (2, 3), (3, 2)])
def test_reference_residual_of_a_polynomial(D, p):
    m = R.fixture("small-tri" if D == 2 else "small-tet")
    W = V.space(m, p)
    A = anisotropic(D, seed=p)
    exps = R.exponents(D, p)
    coef = torch.randn(2, len(exps), generator=V.gen(3 + p), dtype=DT)

    def poly(x):
        vals, _ = R.monomials(x.reshape(-1, D).to(DT), exps)
        return (vals @ coef.T).reshape(x.shape[:-1] + (2,))

    def div_G(x):
        flat = x.reshape(-1, D).detach().clone().requires_grad_(True)
        u = poly(flat)
        grads = torch.stack([torch.autograd.grad(u[:, k].sum(), flat, create_graph=True)[0] for k in range(2)], 1)
        Gx = torch.einsum("cdke,nke->ncd", A, grads)
        div = torch.zeros(flat.shape[0], 2, dtype=DT)
        for c in range(2):
            for d in range(D):
                g, = torch.autograd.grad(Gx[:, c, d].sum(), flat, retain_graph=True, allow_unused=True)
                if g is not None:
                    div[:, c] += g[:, d].detach()
        return div.reshape(x.shape[:-1] + (2,))
    U = V.nodal_state(W, poly)
    orders = orders_for(D, p)
    ref = V.dense_br2(W, U, 0.0, a_flux(A), [(m.entities.boundary_facets.cpu(), lambda u, n, x, t: poly(x), None)],
                      orders, 5.0)
    close(ref["volume"] + ref["facet"], V.projection_rhs(W, div_G, G.positive_order(G.cell_element(D), 2 * p)),
          rtol=1e-9, atol=1e-10, what="dense BR2 of a polynomial")


def dense_operator(W, eta, nu=1.0, state=None):
    n = W.n_dofs
    orders = orders_for(W.dim, W.degree)
    groups = [(W.mesh.entities.boundary_facets.cpu(), state or (lambda u, n_, x, t: torch.zeros_like(u)), None)]
    cols = []
    for j in range(n):
        e = torch.zeros(n, 1, dtype=DT)
        e[j] = 1.0
        ref = V.dense_br2(W, e, 0.0, V.scalar_diffusion(nu), groups, orders, eta)
        cols.append((ref["volume"] + ref["facet"])[:, 0])
    return torch.stack(cols, 1)


# the dense BR2 operator of G = nu grad u is symmetric, negative definite with Dirichlet data at eta = D + 2
@pytest.mark.parametrize("name, p", [("hand2", 1), ("hand2", 2), ("small-tet", 1)])
def test_reference_operator_symmetric_negative(name, p):
    m = V.hand_mesh(2) if name == "hand2" else R.fixture(name)
    W = V.space(m, p)
    A = dense_operator(W, W.dim + 2.0)
    close(A, A.T, rtol=0, atol=1e-12, what="symmetry")
    assert float(torch.linalg.eigvalsh(0.5 * (A + A.T)).max()) < 0


# conservation of the dense reference: the sum of R over the DOFs is the boundary integral of B^v
def test_reference_conservation():
    m = V.hand_mesh(2, curved=True)
    W = V.space(m, 2)
    U = torch.randn(W.n_dofs, 2, generator=V.gen(5), dtype=DT)
    groups = [(m.entities.boundary_facets.cpu(), lambda u, n, x, t: torch.cos(x[..., :1]) + 0.1 * u, None)]
    ref = V.dense_br2(W, U, 0.3, V.nonlinear_vflux, groups, orders_for(2, 2, 2), 4.0)
    close((ref["volume"] + ref["facet"]).sum(0), ref["bint"], rtol=1e-11, atol=1e-12, what="conservation")


# the local lifting satisfies its definition: int_K r_f . tau = -alpha int_f (j x n) : tau for tau = every basis
# function of the cell (checked with my exact mass, independently of how dense_br2 forms it)
def test_reference_lifting_definition():
    m = V.hand_mesh(2, curved=True)
    W = V.space(m, 2)
    U = torch.randn(W.n_dofs, 1, generator=V.gen(6), dtype=DT)
    orders = orders_for(2, 2, 2)
    ref = V.dense_br2(W, U, 0.0, None, [], orders, 4.0, need_residual=False)
    s = ref["sides"][0]
    # the coefficient of r_f on the minus cell from its values at the facet points is not available; test the global
    # lifting instead: int_Omega L . tau = sum_f -1/2 int_f (j x n) : (tau- + tau+) for tau = phi_i e_d
    M = V.mass_blocks(W)
    # the coefficients of L (a function of the space per cell) from its values at the residual's cell points
    Tq = V.tables(W, orders[0])
    E, nb = W.cell_dofs.shape
    b = torch.einsum("eqi,eq,eqcd->eicd", Tq["value"], Tq["JxW"], ref["L"])
    coef = torch.linalg.solve(torch.einsum("eqi,eq,eqj->eij", Tq["value"], Tq["JxW"], Tq["value"]),
                              b.reshape(E, nb, -1)).reshape(b.shape)
    lhs = torch.einsum("eij,ejcd->eicd", M, coef)                           # int_K L . phi_i (exact mass)
    geo, Bm, Bp = s["geo"], s["Bm"], s["Bp"]
    jump = (s["um"] - s["up"])
    W_ = jump[..., None] * geo["normal"][..., None, :] * geo["FxW"][..., None, None]
    rhs = torch.zeros_like(lhs)
    rhs.index_add_(0, s["cm"], -0.5 * torch.einsum("fqi,fqcd->ficd", Bm["value"], W_))
    rhs.index_add_(0, s["cp"], -0.5 * torch.einsum("fqi,fqcd->ficd", Bp["value"], W_))
    close(lhs, rhs, rtol=1e-10, atol=1e-11, what="the lifting identity")


# the Navier-Stokes flux from primitive variables against closed forms: plane shear (tau_12 = mu du/dy, the work
# tau v), pure heat conduction (kappa grad T, kappa = mu c_p / Pr), a uniform expansion (tau = 2 mu (I - I/3 tr) a)
def test_reference_ns_flux_closed_forms():
    mu, gamma, prandtl, R_ = 0.3, 1.4, 0.72, 1.7
    rho, T = torch.tensor([1.3], dtype=DT), torch.tensor([0.9], dtype=DT)
    v = torch.tensor([[0.4, -0.2]], dtype=DT)
    shear = 0.7
    gv = torch.tensor([[[0.0, shear], [0.0, 0.0]]], dtype=DT)
    conservative_with_gradient = V.conservative_with_gradient
    U, gU = conservative_with_gradient(rho, torch.zeros(1, 2, dtype=DT), v, gv, T, torch.zeros(1, 2, dtype=DT),
                                       gamma, R_)
    Gs = V.ns_viscous_flux(U, gU, mu, gamma, prandtl, R_)
    tau = torch.tensor([[0.0, mu * shear], [mu * shear, 0.0]], dtype=DT)
    close(Gs[0, 1:3], tau, rtol=1e-13, atol=1e-14, what="shear stress")
    close(Gs[0, 3], tau @ v[0], rtol=1e-13, atol=1e-14, what="shear work")
    gT = torch.tensor([[0.5, -1.0]], dtype=DT)
    U, gU = conservative_with_gradient(rho, torch.zeros(1, 2, dtype=DT), v, torch.zeros(1, 2, 2, dtype=DT), T, gT,
                                       gamma, R_)
    Gh = V.ns_viscous_flux(U, gU, mu, gamma, prandtl, R_)
    kappa = mu * gamma * R_ / ((gamma - 1) * prandtl)
    close(Gh[0, 3], kappa * gT[0], rtol=1e-13, atol=1e-14, what="heat conduction")
    close(Gh[0, :3], torch.zeros(3, 2, dtype=DT), rtol=0, atol=1e-14, what="no stress")
    a = 0.4
    U, gU = conservative_with_gradient(rho, torch.zeros(1, 2, dtype=DT), v, a * torch.eye(2, dtype=DT)[None], T,
                                       torch.zeros(1, 2, dtype=DT), gamma, R_)
    Ge = V.ns_viscous_flux(U, gU, mu, gamma, prandtl, R_)
    close(Ge[0, 1:3], 2 * mu * a * (1 - 2.0 / 3.0) * torch.eye(2, dtype=DT), rtol=1e-13, atol=1e-14,
          what="uniform expansion in 2-D (zero bulk viscosity)")


# the wall states of my reference: the mirror state keeps rho and p and mirrors v about v_w; the viscous states have
# the wall velocity, the wall temperature (isothermal) or the interior temperature (adiabatic)
def test_reference_wall_states():
    U = V.random_ns_states((6,), 2, V.gen(7), gas_constant=0.8)
    vw = torch.tensor([0.3, -0.1], dtype=DT)
    rho, v, T = V.ns_primitive(U, 1.4, 0.8)
    m = V.wall_mirror_state(U, vw)
    rm, vm, Tm = V.ns_primitive(m, 1.4, 0.8)
    close(rm, rho, rtol=1e-14, atol=0, what="mirror rho")
    close(rm * Tm, rho * T, rtol=1e-13, atol=0, what="mirror p")
    close(0.5 * (vm + v), vw.expand(v.shape), rtol=1e-13, atol=1e-14, what="mirror about v_w")
    iso = V.wall_viscous_state(U, vw, torch.tensor(1.25, dtype=DT), gas_constant=0.8)
    ri, vi, Ti = V.ns_primitive(iso, 1.4, 0.8)
    close(vi, vw.expand(v.shape), rtol=1e-13, atol=1e-14, what="isothermal velocity")
    close(Ti, torch.full_like(Ti, 1.25), rtol=1e-13, atol=0, what="isothermal temperature")
    ad = V.wall_viscous_state(U, vw, None, gas_constant=0.8)
    ra, va, Ta = V.ns_primitive(ad, 1.4, 0.8)
    close(Ta, T, rtol=1e-13, atol=0, what="adiabatic: the interior temperature")


# the exact solutions of the tests solve their equations (autograd residuals)
def test_reference_exact_solutions():
    x = torch.rand(40, 2, generator=V.gen(8), dtype=DT)
    t = torch.rand(40, generator=V.gen(9), dtype=DT)
    for velocity in (None, [1.0, 0.5]):
        fn = V.heat_solution([1.3, 0.7], 0.2, velocity=velocity)
        assert float(V.heat_pde_residual(fn, 0.2, x, t, velocity).abs().max()) < 1e-12
    c = V.couette_parameters()

    def couette_fields(y, s):
        U = V.couette_exact(y)
        return V.ns_primitive(U, c["gamma"], c["gas_constant"])
    S = V.ns_flux_divergence(couette_fields, x, torch.zeros(40, dtype=DT), c["mu"], c["gamma"], c["prandtl"],
                             c["gas_constant"])
    close(S, torch.zeros_like(S), rtol=0, atol=1e-12, what="Couette is a steady solution")
    xx = x.detach().clone().requires_grad_(True)
    vv = V.ns_primitive(V.taylor_green_2d(xx))[1]
    div = sum(torch.autograd.grad(vv[:, d].sum(), xx, retain_graph=True)[0][:, d] for d in range(2))
    assert float(div.abs().max()) < 1e-12, "the Taylor-Green velocity is divergence free"
