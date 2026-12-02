"""Reference machinery of the tests of the shock capturing of ``tensormesh.dg`` (unit 7c), written from the
specification only.

Specification: ``dg-shock-capturing-design.md`` draft 3, sections 1 to 7 (sections 6 and 7 override the earlier ones,
7 over 6), on top of the BR2 viscous terms of unit 7b (``dg-viscous-design.md``) and the residual of unit 5. Nothing
in this module calls the shock capturing of ``tensormesh.dg``; the guards only record whether it exists, so that the
self-tests in ``test_shock_reference.py`` run before the feature does.

Contents
--------
* Guards: ``ArtificialViscosity`` in ``tensormesh.dg`` (missing while there is neither the export nor
  ``tensormesh/dg/shock.py``), ``Mesh.make_periodic`` (unit 7a).
* My own orthonormal basis of ``P_p`` on the reference simplex: the monomials ordered by total degree,
  orthonormalised for ``D! int p q`` (exact rational Gram matrix, Cholesky factor), so that the last
  ``n_top = dim P_p - dim P_{p-1}`` functions span the orthogonal complement of ``P_{p-1}``.
* The sensor of section 6.3 (modal energies with the reference weights ``D! w_q`` of the residual's cell rule, the
  constants delta and r_min of 7.5, ``s = log10(r)``), the ``sin^2`` ramp of 6.3, the default form of the threshold
  (7.6), the scale ``eps = c theta h lambda / p`` (3.1), the facet-neighbour lists and the Jacobi sweep of 6.5,
  ``eps~`` of 7.2 and the time step of 7b with ``nu + eps~``.
* DG values of my own: the nodal "DG" basis in the mesh frame and in the sorted frame at reference points.
* The dense artificial residual of 6.1 on small meshes (my own bases, facet geometry, normals and mass matrices;
  local liftings by dense solves): ``- sum_K eps_K int_K (grad_h u + L_int) . grad phi`` and
  ``sum_f int_f 1/2 (eps- (grad u- + eta r-) + eps+ (grad u+ + eta r+)) . n (phi- - phi+)``, nothing on the
  boundary.
* The exact Riemann solver of the Euler equations (Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*,
  3rd ed. 2009, chapter 4) and an independent computation of the Sod star state by the shock Mach number.
* A Burgers law of my own (``flux = u^2 / 2`` along ``x``) and the exact solution of a ramp that steepens into a
  shock; strips of triangles, aligned or rotated, with their boundary groups; time stepping and ``L1`` errors.
"""
import math
import os
from fractions import Fraction

import numpy as np
import pytest
import torch

import tensormesh
from tensormesh import Mesh

from ..space import _reference as R
from . import _reference_dg as G
from ._reference_dg import DT

# ======================================================================================
# guards
# ======================================================================================
_DG_DIR = os.path.join(os.path.dirname(tensormesh.__file__), "dg")


def _find_av():
    """(class, None), or (None, None) while the feature does not exist, or (None, reason) when it exists but
    cannot be used (then every test that asks for it fails)."""
    try:
        import tensormesh.dg as module
    except ImportError as error:
        return None, ("`import tensormesh.dg` fails: %r" % (error,))
    if hasattr(module, "ArtificialViscosity"):
        return module.ArtificialViscosity, None
    if os.path.exists(os.path.join(_DG_DIR, "shock.py")):
        return None, "tensormesh/dg/shock.py exists but tensormesh.dg does not export ArtificialViscosity"
    return None, None


AV_CLASS, AV_ERROR = _find_av()
HAVE_AV = AV_CLASS is not None or AV_ERROR is not None
needs_av = pytest.mark.skipif(
    not HAVE_AV, reason="feature not implemented yet: tensormesh.dg has no ArtificialViscosity (and there is no "
                        "tensormesh/dg/shock.py)")

HAVE_PERIODIC = hasattr(Mesh, "make_periodic")
needs_periodic = pytest.mark.skipif(not HAVE_PERIODIC,
                                    reason="feature not implemented yet: periodic meshes (unit 7a)")


def av_class():
    """``tensormesh.dg.ArtificialViscosity``; a feature that exists but cannot be used fails the test."""
    if AV_ERROR is not None:
        pytest.fail(AV_ERROR)
    return AV_CLASS


def AV(*args, **kwargs):
    return av_class()(*args, **kwargs)


def dg(name):
    return G.dg(name)


# ======================================================================================
# my own orthonormal basis of P_p on the reference simplex
# ======================================================================================
def exponents(D, p):
    """Exponent tuples of the monomials xi^alpha, |alpha| <= p, ordered by total degree."""
    return R.exponents(D, p)


def _simplex_moment(alpha):
    """int over the unit simplex of xi^alpha = prod alpha_l! / (|alpha| + D)!, exact."""
    num = 1
    for a in alpha:
        num *= math.factorial(a)
    return Fraction(num, math.factorial(sum(alpha) + len(alpha)))


_BASES = {}


def orthonormal_coefficients(D, p):
    """C [n, n] (float64): psi = C m, m the monomials of ``exponents(D, p)``, orthonormal for D! int psi_a psi_b
    (C = L^{-1}, L the Cholesky factor of the exact Gram matrix: Gram-Schmidt in the order of the monomials)."""
    key = (D, p)
    if key not in _BASES:
        exps = exponents(D, p)
        scale = math.factorial(D)
        gram = [[float(scale * _simplex_moment([a + b for a, b in zip(x, y)])) for y in exps] for x in exps]
        L = torch.linalg.cholesky(torch.tensor(gram, dtype=DT))
        _BASES[key] = torch.linalg.inv(L)
    return _BASES[key]


def psi(D, p, xi):
    """[Q, n]: my orthonormal basis at reference points xi [Q, D], ordered by total degree."""
    xi = torch.as_tensor(xi, dtype=DT)
    m, _ = R.monomials(xi, exponents(D, p))
    return m @ orthonormal_coefficients(D, p).T


def n_modes(D, p):
    return math.comb(p + D, D)


def n_top(D, p):
    return n_modes(D, p) - (n_modes(D, p - 1) if p >= 1 else 0)


# ======================================================================================
# the sensor, the ramp, the scale (sections 3.1, 6.3, 6.5, 7.2, 7.5, 7.6)
# ======================================================================================
#: (delta, r_min) of section 7.5
CONSTANTS = {torch.float32: (1e-8, 1e-12), torch.float64: (1e-30, 1e-16)}


def modal_energies(values, xi, w, D, p):
    """(E_top, E_all) [..., E] of values [..., E, Q] at reference points xi [Q, D] with reference weights w [Q]:
    c_alpha = sum_q D! w_q psi_alpha(xi_q) g_q (section 6.3), in float64."""
    Psi = psi(D, p, xi) * (math.factorial(D) * torch.as_tensor(w, dtype=DT))[:, None]       # [Q, n]
    c = torch.as_tensor(values, dtype=DT) @ Psi
    c2 = c * c
    return c2[..., -n_top(D, p):].sum(-1), c2.sum(-1)


def sensor_value(E_top, E_all, dtype=torch.float64):
    """s = log10(clamp(E_top / (E_all + delta), min=r_min)) with the constants of ``dtype`` (computed in float64)."""
    delta, r_min = CONSTANTS[dtype]
    r = torch.clamp(torch.as_tensor(E_top, dtype=DT) / (torch.as_tensor(E_all, dtype=DT) + delta), min=r_min)
    return torch.log10(r)


def ramp(s, s0, kappa):
    """theta = sin^2(pi/2 clamp((s - s0) / (2 kappa) + 1/2, 0, 1)) (section 6.3)."""
    z = torch.clamp((torch.as_tensor(s, dtype=DT) - s0) / (2 * kappa) + 0.5, 0.0, 1.0)
    return torch.sin(0.5 * math.pi * z) ** 2


def threshold_from_offset(p, offset):
    """s_0 = -offset - 4 log10(p) (section 7.6)."""
    return -offset - 4 * math.log10(p)


def scale(theta, h, lam, strength, p):
    """eps = c theta h lambda / p (section 3.1)."""
    return strength * theta * h * lam / p


def neighbour_lists(mesh):
    """For every cell the list of its facet neighbours across interior facets (periodic facets included)."""
    ent = mesh.entities
    nbrs = [[] for _ in range(ent.n_cell)]
    fc = ent.facet_cells.cpu()
    for f in ent.interior_facets.cpu().tolist():
        a, b = fc[f].tolist()
        nbrs[a].append(b)
        nbrs[b].append(a)
    return nbrs


def sweep(eps, nbrs, sweeps):
    """``sweeps`` Jacobi sweeps eps_K <- max(eps_K, 1/2 max_{K' ~ K} eps_K') (section 6.5); eps [..., E]."""
    eps = torch.as_tensor(eps, dtype=DT).clone()
    for _ in range(sweeps):
        new = eps.clone()
        for K, others in enumerate(nbrs):
            if others:
                m = torch.stack([eps[..., j] for j in others], -1).amax(-1)
                new[..., K] = torch.maximum(eps[..., K], 0.5 * m)
        eps = new
    return eps


def eps_tilde(eps, nbrs):
    """eps~_K = max(eps_K, max over the facet neighbours of eps) (section 7.2)."""
    eps = torch.as_tensor(eps, dtype=DT)
    out = eps.clone()
    for K, others in enumerate(nbrs):
        for j in others:
            out[..., K] = torch.maximum(out[..., K], eps[..., j])
    return out


def cell_sizes_local(mesh):
    """h_K = 2 D |K| / |dK| of straight cells from each cell's own corner coordinates (|dK| the sum of its facet
    measures). Unlike _reference_dg.cell_sizes, which measures the facets of mesh.entities from their vertices, it is
    right on periodic meshes, where the vertices of a glued facet are class representatives that may lie on opposite
    sides of the domain."""
    D = mesh.entities.dim
    X = mesh.points.detach().cpu().to(DT)[mesh.cells[mesh.default_element_type].cpu().long()[:, :D + 1]]
    volume = torch.linalg.det(X[:, 1:] - X[:, :1]).abs() / math.factorial(D)
    area = torch.zeros_like(volume)
    for m in range(D + 1):                                   # the facet opposite local vertex m
        F = torch.cat([X[:, :m], X[:, m + 1:]], 1)
        T = F[:, 1:] - F[:, :1]                              # [E, D - 1, D]
        area = area + torch.sqrt(torch.linalg.det(T @ T.transpose(1, 2)).clamp(min=0)) / math.factorial(D - 1)
    return 2 * D * volume / area


def euler_av_speed(U, gamma=G.GAMMA):
    """The smooth wave speed of 6.4 for Euler, sqrt(|v|^2 + 1e-12 c^2) + c, [...]."""
    rho, v, p = G.euler_primitive(U, gamma)
    c = torch.sqrt(gamma * p / rho)
    return torch.sqrt((v * v).sum(-1) + 1e-12 * c * c) + c


def advection_av_speed(a, dtype=torch.float64):
    """sqrt(|a|^2 + tau^2), tau = 1e-6 (float32) or 1e-12 (float64) (section 7.3)."""
    tau = 1e-6 if dtype == torch.float32 else 1e-12
    a = torch.as_tensor(a, dtype=DT)
    return torch.sqrt((a * a).sum(-1) + tau * tau)


# ======================================================================================
# DG values of my own
# ======================================================================================
def mesh_frame_values(mesh, degree, cell_dofs, U, xi):
    """u_h at the mesh reference points xi [Q, D] of every cell for the mesh-frame nodal "DG" basis:
    [..., E, Q, C] from U [..., n_dofs, C]."""
    D = mesh.entities.dim
    val, _ = R.lagrange_basis(D, degree)(torch.as_tensor(xi, dtype=DT))               # [Q, nb]
    cd = torch.as_tensor(cell_dofs).cpu().long()
    return torch.einsum("qn,...enc->...eqc", val, torch.as_tensor(U, dtype=DT)[..., cd, :])


def sorted_frame_values(mesh, degree, cell_dofs, U, xi):
    """The same for the nodal basis defined on the sorted reference cell: phi(eta), eta = sigma_K^{-1}(xi)."""
    D = mesh.entities.dim
    et = mesh.default_element_type
    corners = mesh.cells[et].cpu().long()[:, :D + 1]
    perm, _ = R.sorted_frame(corners)
    eta = R.eta_of(torch.as_tensor(xi, dtype=DT), perm)                               # [E, Q, D]
    E, Q = eta.shape[:2]
    val, _ = R.lagrange_basis(D, degree)(eta.reshape(-1, D))
    val = val.reshape(E, Q, -1)
    cd = torch.as_tensor(cell_dofs).cpu().long()
    return torch.einsum("eqn,...enc->...eqc", val, torch.as_tensor(U, dtype=DT)[..., cd, :])


def nodal_dofs(mesh, degree, cell_dofs, n_dofs, fn, reference=False):
    """DOFs [n_dofs, C] of the mesh-frame nodal "DG" basis by the nodal property: u[cell_dofs[K, i]] =
    fn(K, y_i) with y_i = F_K(node_i) (physical) or node_i (``reference``); fn(cells [E], y [E, nb, D]) ->
    [E, nb, C]."""
    D = mesh.entities.dim
    E = mesh.entities.n_cell
    nodes = R.lagrange_nodes(D, degree)
    y = nodes[None].expand(E, -1, -1) if reference else R.Geometry(mesh).map(nodes)[0]
    vals = torch.as_tensor(fn(torch.arange(E), y), dtype=DT)
    C = vals.shape[-1]
    U = torch.zeros(n_dofs, C, dtype=DT)
    U[torch.as_tensor(cell_dofs).cpu().reshape(-1)] = vals.reshape(-1, C)
    return U


def library_cell_rule(D, order):
    """(xi [Q, D], w [Q]): the reference rule of order ``order`` (the residual's cell rule at its order)."""
    return G.library_rule(D, order)


def physical_points(mesh, xi):
    """x [E, Q, D] = F_K(xi_q) with my own geometry."""
    return R.Geometry(mesh).map(torch.as_tensor(xi, dtype=DT))[0]


# ======================================================================================
# the dense artificial residual (section 6.1)
# ======================================================================================
def dense_av_residual(mesh, degree, cell_dofs, U, eps, eta, orders):
    """(volume, facet) [n_dofs, C] of the artificial term with a frozen cell-wise eps [E] (section 6.1):

        volume_i = - sum_K eps_K int_K (grad_h u + L_int) : grad phi_i
        facet_i  = sum_{f interior} int_f ghat . (phi_i^- - phi_i^+),
        ghat     = 1/2 (eps^- (grad u^- + eta r_f^-) + eps^+ (grad u^+ + eta r_f^+)) . n,

    with the local liftings int_{K^s} r_f^s : tau = -1/2 int_f ((u^- - u^+) n) : tau^s on each side, L_int the sum
    of the interior facets' liftings, nothing on boundary facets; my own bases, geometry and mass matrices
    (exact rule), the library's rules of the given orders (cell, facet) for the residual's integrals."""
    ent = mesh.entities
    D = ent.dim
    U = torch.as_tensor(U, dtype=DT)
    n_dofs, C = U.shape
    cd = torch.as_tensor(cell_dofs).cpu().long()
    eps = torch.as_tensor(eps, dtype=DT)
    qo, fqo = orders
    E = ent.n_cell
    T = R.tables(mesh, "DG", degree, G.library_rule(D, qo))
    M = G.mass_blocks(mesh, degree)
    Minv = torch.linalg.inv(M)
    nb = M.shape[-1]
    Lcoef = torch.zeros(E, nb, C, D, dtype=DT)
    volume = torch.zeros(n_dofs, C, dtype=DT)
    facet = torch.zeros(n_dofs, C, dtype=DT)
    fi = ent.interior_facets.cpu()
    sides = {}
    if len(fi):
        Gf = R.trace_geometry(mesh, fi, fqo)
        for side in ("minus", "plus"):
            B, cells = R.trace_basis(mesh, "DG", degree, fi, side, fqo)
            sides[side] = (B, cells)
        um = G.side_values(sides["minus"][0], sides["minus"][1], U, cd)
        up = G.side_values(sides["plus"][0], sides["plus"][1], U, cd)
        W = (um - up)[..., None] * Gf["normal"][:, :, None, :] * Gf["FxW"][..., None, None]      # [F, Qf, C, D]
        coef = {}
        for side, (B, cells) in sides.items():
            b = -0.5 * torch.einsum("fqn,fqcd->fncd", B["value"], W)
            coef[side] = torch.einsum("fmn,fncd->fmcd", Minv[cells], b)
            Lcoef.index_add_(0, cells, coef[side])
    grad_u = torch.einsum("eqnd,enc->eqcd", T["der"], U[cd])
    Lq = torch.einsum("eqn,encd->eqcd", T["value"], Lcoef)
    Gv = eps[:, None, None, None] * (grad_u + Lq)
    G._scatter(volume, cd, -torch.einsum("eqnd,eqcd,eq->enc", T["der"], Gv, T["JxW"]))
    if len(fi):
        flux = 0
        for side, (B, cells) in sides.items():
            gu = torch.einsum("fqnd,fnc->fqcd", B["grad"], U[cd[cells]])
            r = torch.einsum("fqn,fncd->fqcd", B["value"], coef[side])
            flux = flux + eps[cells][:, None, None, None] * (gu + eta * r)
        ghat = 0.5 * (flux * Gf["normal"][:, :, None, :]).sum(-1)                               # [F, Qf, C]
        (Bm, cm), (Bp, cp) = sides["minus"], sides["plus"]
        G._scatter(facet, cd[cm], torch.einsum("fqn,fqc,fq->fnc", Bm["value"], ghat, Gf["FxW"]))
        G._scatter(facet, cd[cp], -torch.einsum("fqn,fqc,fq->fnc", Bp["value"], ghat, Gf["FxW"]))
    return volume, facet


def dense_av_matrix(mesh, degree, cell_dofs, n_dofs, eps, eta, orders):
    """The matrix [n_dofs, n_dofs] of the scalar artificial operator u -> volume + facet (its columns)."""
    cols = []
    for j in range(n_dofs):
        e = torch.zeros(n_dofs, 1, dtype=DT)
        e[j, 0] = 1.0
        v, f = dense_av_residual(mesh, degree, cell_dofs, e, eps, eta, orders)
        cols.append((v + f)[:, 0])
    return torch.stack(cols, 1)


# ======================================================================================
# the time step (7b with nu_K + eps~_K, section 7.2)
# ======================================================================================
def cell_speeds(mesh, degree, cell_dofs, U, t, orders, max_speed=None, cell_speed=None, groups=()):
    """lambda_K [E] of the time step of unit 5 (section 9, item 1 and 10, item 3 of its design): the largest of
    cell_speed at the cell points, max_speed (or cell_speed) of both states at the interior facet points (the facet
    value counts for both cells) and of the state (and the exterior state where given) at boundary facet points.
    ``orders`` = (cell, facet); ``groups`` = [(facet ids, exterior(u, n, x, t) or None)]."""
    ent = mesh.entities
    D, E, p = ent.dim, ent.n_cell, degree
    qo, fqo = orders
    U = torch.as_tensor(U, dtype=DT)
    t = torch.as_tensor(t, dtype=DT)
    cd = torch.as_tensor(cell_dofs).cpu().long()
    if cell_speed is None:
        cell_speed = G.default_cell_speed(max_speed, D)

    def facet_speed(u, n, x):
        s = max_speed(u, n, x, t) if max_speed is not None else cell_speed(u, x, t)
        return G.broadcast(s, u.shape[:-1])

    T = R.tables(mesh, "DG", p, G.library_rule(D, qo))
    uq = G.cell_values(T, U, cd)
    lam = G.broadcast(cell_speed(uq, T["x"], t), uq.shape[:-1]).amax(-1).clone()
    fi = ent.interior_facets.cpu()
    if len(fi):
        Gf = R.trace_geometry(mesh, fi, fqo)
        Bm, cm = R.trace_basis(mesh, "DG", p, fi, "minus", fqo)
        Bp, cp = R.trace_basis(mesh, "DG", p, fi, "plus", fqo)
        s = torch.maximum(facet_speed(G.side_values(Bm, cm, U, cd), Gf["normal"], Gf["x"]),
                          facet_speed(G.side_values(Bp, cp, U, cd), Gf["normal"], Gf["x"])).amax(-1)
        for f in range(len(fi)):
            for K in (int(cm[f]), int(cp[f])):
                lam[K] = torch.maximum(lam[K], s[f])
    for facets, exterior in groups:
        facets = torch.as_tensor(facets, dtype=torch.long).cpu().reshape(-1)
        if len(facets) == 0:
            continue
        Gf = R.trace_geometry(mesh, facets, fqo)
        Bm, cm = R.trace_basis(mesh, "DG", p, facets, "minus", fqo)
        um = G.side_values(Bm, cm, U, cd)
        s = facet_speed(um, Gf["normal"], Gf["x"])
        if exterior is not None:
            ub = G.broadcast(exterior(um, Gf["normal"], Gf["x"], t), um.shape)
            s = torch.maximum(s, facet_speed(ub, Gf["normal"], Gf["x"]))
        s = s.amax(-1)
        for f in range(len(facets)):
            K = int(cm[f])
            lam[K] = torch.maximum(lam[K], s[f])
    return lam


def viscous_time_step(h, lam, nu, eps_t, p, D, eta, c_v, cfl):
    """cfl min_K 1 / (lambda_K s_K + c_v max(1, eta / (D + 1)) (nu_K + eps~_K) s_K^2), s_K = (p + 1)(p + D) / h_K
    (unit 7b, sections 6.3 and 7.6, with the diffusivity of section 7.2)."""
    s = (p + 1) * (p + D) / torch.as_tensor(h, dtype=DT)
    rate = torch.as_tensor(lam, dtype=DT) * s + c_v * max(1.0, eta / (D + 1)) * (
        torch.as_tensor(nu, dtype=DT) + torch.as_tensor(eps_t, dtype=DT)) * s * s
    return cfl * (1 / rate).min()


# ======================================================================================
# the exact Riemann solver of the Euler equations (Toro, chapter 4)
# ======================================================================================
class ExactRiemann:
    """The exact solution of the one-dimensional Riemann problem of an ideal gas, left (rho, u, p) for x < x0 and
    right for x > x0 at t = 0 (Toro 2009, sections 4.2 to 4.5: the pressure function, Newton's iteration from the
    PVRS guess, the velocity of the star region and the complete sampling of the wave pattern)."""

    def __init__(self, left, right, gamma=1.4):
        self.left = tuple(float(v) for v in left)
        self.right = tuple(float(v) for v in right)
        self.gamma = g = float(gamma)
        rL, uL, pL = self.left
        rR, uR, pR = self.right
        self.cL, self.cR = math.sqrt(g * pL / rL), math.sqrt(g * pR / rR)
        assert 2 * (self.cL + self.cR) / (g - 1) > uR - uL, "the data generate vacuum"
        self.p_star, self.u_star = self._solve()

    def _f(self, p, rho, pK, cK):
        g = self.gamma
        if p > pK:
            A, B = 2 / ((g + 1) * rho), (g - 1) / (g + 1) * pK
            q = math.sqrt(A / (p + B))
            return (p - pK) * q, q * (1 - (p - pK) / (2 * (B + p)))
        return (2 * cK / (g - 1) * ((p / pK) ** ((g - 1) / (2 * g)) - 1),
                (p / pK) ** (-(g + 1) / (2 * g)) / (rho * cK))

    def _solve(self):
        rL, uL, pL = self.left
        rR, uR, pR = self.right
        du = uR - uL
        p = max(1e-8, 0.5 * (pL + pR) - 0.125 * du * (rL + rR) * (self.cL + self.cR))
        for _ in range(100):
            fL, dL = self._f(p, rL, pL, self.cL)
            fR, dR = self._f(p, rR, pR, self.cR)
            new = max(1e-14, p - (fL + fR + du) / (dL + dR))
            change = 2 * abs(new - p) / (new + p)
            p = new
            if change < 1e-15:
                break
        fL, _ = self._f(p, rL, pL, self.cL)
        fR, _ = self._f(p, rR, pR, self.cR)
        return p, 0.5 * (uL + uR) + 0.5 * (fR - fL)

    def star_densities(self):
        """(rho*_L, rho*_R)."""
        g = self.gamma
        rL, _, pL = self.left
        rR, _, pR = self.right
        ps = self.p_star
        k = (g - 1) / (g + 1)
        dL = rL * (ps / pL + k) / (k * ps / pL + 1) if ps > pL else rL * (ps / pL) ** (1 / g)
        dR = rR * (ps / pR + k) / (k * ps / pR + 1) if ps > pR else rR * (ps / pR) ** (1 / g)
        return dL, dR

    def sample(self, S):
        """(rho, u, p) at the similarity coordinates S = (x - x0) / t (numpy arrays)."""
        g = self.gamma
        S = np.asarray(S, dtype=float)
        rL, uL, pL = self.left
        rR, uR, pR = self.right
        cL, cR = self.cL, self.cR
        ps, us = self.p_star, self.u_star
        dL, dR = self.star_densities()
        rho, u, p = np.empty_like(S), np.empty_like(S), np.empty_like(S)
        left = S <= us
        # left of the contact
        if ps > pL:                                                   # left shock
            SL = uL - cL * math.sqrt((g + 1) / (2 * g) * ps / pL + (g - 1) / (2 * g))
            pre = left & (S <= SL)
            post = left & (S > SL)
            rho[pre], u[pre], p[pre] = rL, uL, pL
            rho[post], u[post], p[post] = dL, us, ps
        else:                                                         # left rarefaction
            head, tail = uL - cL, us - cL * (ps / pL) ** ((g - 1) / (2 * g))
            pre, star = left & (S <= head), left & (S >= tail)
            fan = left & (S > head) & (S < tail)
            rho[pre], u[pre], p[pre] = rL, uL, pL
            rho[star], u[star], p[star] = dL, us, ps
            base = 2 / (g + 1) + (g - 1) / ((g + 1) * cL) * (uL - S[fan])
            rho[fan] = rL * base ** (2 / (g - 1))
            u[fan] = 2 / (g + 1) * (cL + (g - 1) / 2 * uL + S[fan])
            p[fan] = pL * base ** (2 * g / (g - 1))
        right = ~left
        if ps > pR:                                                   # right shock
            SR = uR + cR * math.sqrt((g + 1) / (2 * g) * ps / pR + (g - 1) / (2 * g))
            pre = right & (S >= SR)
            post = right & (S < SR)
            rho[pre], u[pre], p[pre] = rR, uR, pR
            rho[post], u[post], p[post] = dR, us, ps
        else:                                                         # right rarefaction
            head, tail = uR + cR, us + cR * (ps / pR) ** ((g - 1) / (2 * g))
            pre, star = right & (S >= head), right & (S <= tail)
            fan = right & (S < head) & (S > tail)
            rho[pre], u[pre], p[pre] = rR, uR, pR
            rho[star], u[star], p[star] = dR, us, ps
            base = 2 / (g + 1) - (g - 1) / ((g + 1) * cR) * (uR - S[fan])
            rho[fan] = rR * base ** (2 / (g - 1))
            u[fan] = 2 / (g + 1) * (-cR + (g - 1) / 2 * uR + S[fan])
            p[fan] = pR * base ** (2 * g / (g - 1))
        return rho, u, p

    def shock_speed_right(self):
        g = self.gamma
        _, uR, pR = self.right
        return uR + self.cR * math.sqrt((g + 1) / (2 * g) * self.p_star / pR + (g - 1) / (2 * g))


def star_by_shock_mach(left, right, gamma=1.4):
    """An independent computation of the star state of a problem with a left rarefaction and a right shock (Sod):
    bisection on the Mach number M of the right shock, with the normal-shock relations p*/p_R = 1 + 2 gamma /
    (gamma + 1) (M^2 - 1), u* = u_R + 2 c_R / (gamma + 1) (M - 1/M), rho*_R = rho_R (gamma + 1) M^2 / ((gamma - 1)
    M^2 + 2), and the isentropic left fan u* = u_L + 2 c_L / (gamma - 1) (1 - (p*/p_L)^((gamma - 1) / (2 gamma))),
    rho*_L = rho_L (p*/p_L)^(1/gamma). Returns dict(p, u, rho_L, rho_R, shock_speed)."""
    g = float(gamma)
    rL, uL, pL = (float(v) for v in left)
    rR, uR, pR = (float(v) for v in right)
    cL, cR = math.sqrt(g * pL / rL), math.sqrt(g * pR / rR)

    def state(M):
        ps = pR * (1 + 2 * g / (g + 1) * (M * M - 1))
        return ps, uR + 2 * cR / (g + 1) * (M - 1 / M), uL + 2 * cL / (g - 1) * (1 - (ps / pL) ** ((g - 1) / (2 * g)))

    lo, hi = 1.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        ps, u_shock, u_fan = state(mid)
        if u_shock > u_fan:
            hi = mid
        else:
            lo = mid
    M = 0.5 * (lo + hi)
    ps, us, _ = state(M)
    return dict(p=ps, u=us, rho_L=rL * (ps / pL) ** (1 / g), rho_R=rR * (g + 1) * M * M / ((g - 1) * M * M + 2),
                shock_speed=uR + cR * M)


def euler_1d_flux(rho, u, p, gamma=1.4):
    """(U, F(U)) of the one-dimensional Euler equations, numpy."""
    E = p / (gamma - 1) + 0.5 * rho * u * u
    return np.array([rho, rho * u, E]), np.array([rho * u, rho * u * u + p, (E + p) * u])


SOD_LEFT, SOD_RIGHT = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)


# ======================================================================================
# Burgers (my own law) and its exact solution
# ======================================================================================
_BUILT = {}


def burgers_class():
    """u_t + (u^2 / 2)_x = 0 written as a ConservationLaw: flux = (u^2 / 2) e_x, max_speed = |u n_x|, cell_speed
    = |u|, exterior states: a constant per group ("left", "right"), the interior state on the others."""
    if "Burgers" not in _BUILT:
        Base = G.dg("ConservationLaw")

        class VerifierBurgers(Base):
            components = 1

            def __post_init__(self, exterior):
                self._exterior = dict(exterior)

            def flux(self, u, x, t):
                F = 0.5 * u * u                                                     # [..., 1]
                zeros = torch.zeros_like(u).expand(*u.shape[:-1], x.shape[-1] - 1)
                return torch.cat([F, zeros], -1)[..., None, :]

            def max_speed(self, u, n, x, t):
                return (u[..., 0] * n[..., 0]).abs()

            def cell_speed(self, u, x, t):
                return u[..., 0].abs()

            def boundary_state(self, name, u, n, x, t):
                if name in self._exterior:
                    return torch.full_like(u, self._exterior[name])
                return u

        VerifierBurgers.__module__ = __name__
        globals()["VerifierBurgers"] = VerifierBurgers
        _BUILT["Burgers"] = VerifierBurgers
    return _BUILT["Burgers"]


def burgers_ramp(x, t, x0=0.0, width=0.2):
    """The entropy solution of u_t + (u^2/2)_x = 0 with u0 = 1 (x < x0), 1 - (x - x0)/width on [x0, x0 + width], 0
    beyond: the characteristics of the ramp meet at (x0 + width, t = width); before, u = 1 for x < x0 + t, the ramp
    (x0 + width - x) / (width - t) up to x0 + width, 0 beyond; after, a shock at x_s(t) = x0 + width/2 + t/2 (speed
    1/2 by Rankine-Hugoniot, the equal-area position)."""
    x = torch.as_tensor(x, dtype=DT)
    if t < width:
        a, b = x0 + t, x0 + width
        ramp_ = (b - x) / (width - t)
        return torch.where(x <= a, torch.ones_like(x), torch.where(x >= b, torch.zeros_like(x), ramp_))
    xs = burgers_shock_position(t, x0, width)
    return torch.where(x < xs, torch.ones_like(x), torch.zeros_like(x))


def burgers_shock_position(t, x0=0.0, width=0.2):
    assert t >= width
    return x0 + 0.5 * width + 0.5 * t


# ======================================================================================
# strips of triangles
# ======================================================================================
def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def strip_mesh(n, x0, x1, height=None, rows=1, angle=0.0, seed=0):
    """The strip [x0, x1] x [0, height] (default height: two cells' worth, rows of squares) as n x rows rectangles,
    two triangles each, rotated by ``angle`` about the origin; cells shuffled, local vertex orders covering every
    permutation, point ids scattered (R.grid_mesh). Returns (mesh, A, b) with x = A s + b for the grid coordinates
    s in [0, n] x [0, rows]."""
    dx = (x1 - x0) / n
    height = dx * rows if height is None else height
    Q = rotation(angle)
    A = Q @ np.diag([dx, height / rows])
    b = Q @ np.array([x0, 0.0])
    return R.grid_mesh(2, 1, seed, n=(n, rows), affine=(A, b)), A, b


def strip_groups(mesh, A, b, n, rows=1):
    """{"left", "right", "walls"}: facet ids of the boundary facets at grid coordinate s_0 = 0, s_0 = n and on the
    long sides (by the grid coordinates of the facet midpoints, with a tolerance)."""
    ent = mesh.entities
    bf = ent.boundary_facets.cpu()
    pts = mesh.points.detach().cpu().to(DT).numpy()
    mids = pts[ent.facets.cpu()[bf].numpy()].mean(1)
    s = (np.linalg.inv(A) @ (mids - b).T).T
    left = np.abs(s[:, 0]) < 1e-6
    right = np.abs(s[:, 0] - n) < 1e-6
    walls = ~(left | right)
    assert np.all(np.minimum(np.abs(s[walls, 1]), np.abs(s[walls, 1] - rows)) < 1e-6)
    return {"left": bf[torch.as_tensor(left)].clone(), "right": bf[torch.as_tensor(right)].clone(),
            "walls": bf[torch.as_tensor(walls)].clone()}


def along(x, angle):
    """The coordinate along the strip axis of points x [..., 2]."""
    return x[..., 0] * math.cos(angle) + x[..., 1] * math.sin(angle)


# ======================================================================================
# time stepping and errors
# ======================================================================================
def run(law, U, t_end, cfl=0.5, max_steps=100000, check=None, every=10):
    """SSPRK3 of tensormesh.ode with law.time_step(u, t, cfl), the last step shortened to end at t_end, without
    gradients; ``check(U, t)`` every ``every`` steps and at the end. Returns (U, steps, smallest dt)."""
    from tensormesh.ode import SSPRK3
    stepper = SSPRK3(lambda t, u: law.rhs(u, t))
    t, steps, smallest = 0.0, 0, math.inf
    with torch.no_grad():
        while t < t_end * (1 - 1e-12):
            dt = float(law.time_step(U, t, cfl))
            assert math.isfinite(dt) and dt > 0, "time_step %r at t = %.5f after %d steps" % (dt, t, steps)
            dt = min(dt, t_end - t)
            smallest = min(smallest, dt)
            U = stepper.step(t, U, dt)
            t += dt
            steps += 1
            assert steps <= max_steps, "too many steps"
            if check is not None and steps % every == 0:
                check(U, t)
        if check is not None:
            check(U, t)
    return U, steps, smallest


def run_fixed(law, U, t_end, dt):
    """My own SSPRK3 (Shu-Osher form) with n = ceil(t_end / dt) equal steps."""
    n = max(1, math.ceil(t_end / dt - 1e-12))
    dt, t = t_end / n, 0.0
    with torch.no_grad():
        for _ in range(n):
            U = G.ssprk3_shu_osher(lambda s, u: law.rhs(u, s), t, U, dt)
            t += dt
    return U, n


def strip_l1(mesh, degree, cell_dofs, U, exact, height, order=None):
    """int |q_h - q_exact| / height per quantity: U [n_dofs, C] mapped by ``exact(x [E, Q, D], uq [E, Q, C]) ->
    (numerical [E, Q, K], exact [E, Q, K])`` at the points of my own rule (default exact to 2p + 8)."""
    D = mesh.entities.dim
    rule = R.own_rule_for(D, 2 * degree + 8) if order is None else R.own_rule_for(D, order)
    T = R.tables(mesh, "DG", degree, rule)
    uq = G.cell_values(T, U, cell_dofs)
    num, ref = exact(T["x"], uq)
    return torch.einsum("eqk,eq->k", (num - ref).abs(), T["JxW"]) / height
