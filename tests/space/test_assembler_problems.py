"""New capability of ``SpaceAssembler`` against analytical references: tests 4 to 7 of section 5 of
the assembler design (draft 3), validation catalog tiers 2, 3 and 6 (validation-em.md, entries M-1,
G-1, G-2, M-5 / D-4; only entries marked [V] or derived here are used).

* 4 -- curl-curl + mass with E = (sin pi y, sin pi z, sin pi x) (and its 2-D analogue), tangential
  data through ``boundary_mask`` / ``interpolate`` and the Condenser: first order in L2 and for the
  curl, straight and curved.
* 5 -- Maxwell cavity eigenvalues of the square and the cube (rotated and shuffled, not sheared),
  converging from lowest-order N1curl at the rate h^2; exactly as many zero eigenvalues as interior
  vertices, also on sheared and curved meshes.
* 6 -- mixed Poisson RT x DG0: first order for both variables; local conservation per cell.
* 7 -- N1curl x P1 with a Lagrange multiplier: the discrete gradient block equals M_N1 G.

Errors and eigenvalues are measured with my own tables (``_reference.py``), not with the feature's
evaluators. Skipped while ``from tensormesh.space import SpaceAssembler`` raises ImportError.
"""
import math

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg
import torch

from tensormesh.operator import Condenser

from . import _reference as R
from ._reference import DT, close

pytestmark = R.needs_assembler


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def curl_curl_mass(self, curlE, curlF, E, F):
    return (curlE * curlF).sum() + (E * F).sum()


def source(self, F, f):
    return (f * F).sum()


# ======================================================================================
# test 4: manufactured curl-curl + mass
# ======================================================================================
def maxwell_errors(mesh):
    D = mesh.entities.dim
    V = FS(mesh, "N1curl", 1)
    sol = R.MaxwellSolution(D)
    asm = R.form_class([R.sfield("E", "F")], forward=curl_curl_mass, forward_vector=source).from_spaces({"E": V})
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    K = asm()
    b = asm.assemble_vector(quadrature_data={"f": sol.f(asm.x.reshape(-1, D)).reshape(E, Q, D)})
    lay = asm.layout
    cond = Condenser(lay.boundary_mask("E"), lay.cat({"E": V.interpolate(sol.E)}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    rule = R.own_rule(D, 5)
    e0 = R.error_norm(mesh, "N1curl", 1, V.cell_dofs, u, sol.E, rule, key="value")
    e1 = R.error_norm(mesh, "N1curl", 1, V.cell_dofs, u, sol.curl, rule, key="der")
    norm = R.error_norm(mesh, "N1curl", 1, V.cell_dofs, torch.zeros_like(u), sol.E, rule, key="value")
    return e0, e1, norm


# catches (test 4): a curl-curl or mass block that is wrong in any way that matters for the
# solution (missing JxW, wrong Piola map or determinant sign, transposed, misplaced DOFs), a vector
# inconsistent with the matrix, tangential data imposed on the wrong DOFs -- the method then does not
# converge at first order in L2 and in the curl (validation catalog M-1; lowest-order N1curl: rate 1
# in both, no Aubin-Nitsche gain). Straight sheared meshes, and smoothly warped P2 meshes (curved
# cells and boundary, asymptotically affine: R.warp)
@pytest.mark.parametrize("D, k, curved", [(2, 6, False), (2, 6, True), (3, 3, False), (3, 3, True)])
def test_curl_curl_mass_converges_at_first_order(D, k, curved):
    errors = []
    for level, kk in enumerate((k, 2 * k)):
        mesh = R.unit_grid(D, kk, seed=400 + 10 * D + level, kind="sheared", order=2 if curved else 1,
                           curved="warp" if curved else False)
        errors.append(maxwell_errors(mesh))
    (a0, a1, norm), (b0, b1, _) = errors
    r0, r1 = R.rate(a0, b0), R.rate(a1, b1)
    assert 0.8 < r0 < 1.35, "L2 rate %.3f (errors %.3e, %.3e)" % (r0, a0, b0)
    assert 0.8 < r1 < 1.35, "curl rate %.3f (errors %.3e, %.3e)" % (r1, a1, b1)
    assert b0 < 0.25 * norm, "L2 error %.3e of a field of norm %.3e" % (b0, norm)


# ======================================================================================
# test 5: cavity eigenvalues
# ======================================================================================
def curl_curl(self, curlE, curlF):
    return (curlE * curlF).sum()


def mass(self, E, F):
    return (E * F).sum()


def cavity(mesh):
    """Eigenvalues of K x = lambda M x on the interior DOFs (dense, generalized symmetric)."""
    V = FS(mesh, "N1curl", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=curl_curl).from_spaces({"E": V})
    K = R.dense(asm())
    M = R.dense(asm(func=lambda E, F: (E * F).sum()))
    free = ~asm.layout.boundary_mask("E").cpu()
    Kf, Mf = K[free][:, free].numpy(), M[free][:, free].numpy()
    assert np.allclose(Kf, Kf.T, rtol=1e-12, atol=1e-12) and np.allclose(Mf, Mf.T, rtol=1e-12, atol=1e-12)
    return np.sort(scipy.linalg.eigh(Kf, Mf, eigvals_only=True))


def zero_count(lam, scale):
    return int((np.abs(lam) < 1e-6 * scale).sum())


# catches (test 5): curl-curl or mass blocks with a wrong orientation of shared edges (spurious
# modes), a wrong Piola map, the transposed Jacobian, a missing JxW: the eigenvalues of the
# rotated, shuffled unit square / cube do not converge to (1, 1, 2, 4, 4, 5, 5, 8) / (2, 2, 2, 3, 3)
# pi^2 at the rate h^2 of lowest-order N1curl (validation catalog G-1, G-2), or the kernel of the
# curl is not exactly the gradients of interior vertices
@pytest.mark.parametrize("D, k", [(2, 6), (3, 3)])
def test_cavity_eigenvalues_converge(D, k):
    count = 8 if D == 2 else 5
    expected = np.array(R.cavity_eigenvalues(D, count), dtype=float)
    rel = []
    for level, kk in enumerate((k, 2 * k)):
        mesh = R.unit_grid(D, kk, seed=500 + 10 * D + level, kind="rotated")
        lam = cavity(mesh) / math.pi ** 2
        zeros = zero_count(lam, 1.0)
        assert zeros == R.interior_vertex_count(mesh) == (kk - 1) ** D, \
            "%d zero eigenvalues, %d interior vertices" % (zeros, R.interior_vertex_count(mesh))
        assert bool((lam[:zeros] > -1e-6).all())
        nonzero = lam[zeros:zeros + count]
        rel.append(np.abs(nonzero - expected) / expected)
    coarse, fine = rel[0][:5].max(), rel[1][:5].max()
    assert fine < (0.04 if D == 2 else 0.08), "relative eigenvalue errors %s" % (rel[1],)
    assert rel[1].max() < (0.06 if D == 2 else 0.08), rel[1]
    assert coarse / fine > 2.5, "eigenvalue errors %.3e -> %.3e: not the rate h^2" % (coarse, fine)


# catches (test 5): the kernel of the discrete curl not exactly the gradients of the interior
# vertices on sheared and on curved meshes (one wrongly oriented edge, a covariant map that does not
# commute with the gradient on curved cells)
@pytest.mark.parametrize("which", ["sheared-2", "sheared-3", "tri6c", "tet10c"])
def test_cavity_zero_eigenvalues_on_sheared_and_curved_meshes(which):
    if which.startswith("sheared"):
        D = int(which[-1])
        mesh = R.unit_grid(D, 5 if D == 2 else 3, seed=550 + D, kind="sheared")
    else:
        mesh = R.fixture(which)
    lam = cavity(mesh)
    positive = lam[lam > 1e-3]
    assert zero_count(lam, float(positive.min())) == R.interior_vertex_count(mesh) > 0
    assert len(positive) + R.interior_vertex_count(mesh) == len(lam), "eigenvalues neither zero nor positive"


# ======================================================================================
# test 6: mixed Poisson with RT x DG0
# ======================================================================================
def mixed_poisson(self, u, v, divu, divv, p, q):
    return (u * v).sum() - p * divv + divu * q


def mixed_source(self, q, f):
    return f * q


def solve_mixed(mesh, f_fn):
    D = mesh.entities.dim
    VU, VP = FS(mesh, "RT", 1), FS(mesh, "DG", 0)
    asm = R.form_class([R.sfield("u", "v"), R.sfield("p", "q")], forward=mixed_poisson,
                       forward_vector=mixed_source).from_spaces({"u": VU, "p": VP})
    assert asm.quadrature_order == 2
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    fq = f_fn(asm.x.reshape(-1, D)).reshape(E, Q)
    K = asm()
    b = asm.assemble_vector(quadrature_data={"f": fq})
    A = K.to_scipy_coo().tocsc()
    x = torch.tensor(scipy.sparse.linalg.spsolve(A, b.detach().cpu().numpy()), dtype=DT)
    assert float(torch.tensor(A @ x.numpy() - b.numpy()).abs().max()) < 1e-9 * max(1.0, float(b.abs().max()))
    parts = asm.layout.split(x)
    return VU, VP, parts["u"], parts["p"], asm


def conservation(mesh, VU, uh, f_fn, order):
    """Per cell: sum_q JxW div u_h and sum_q JxW f at the points of the library's rule (the rule of an
    assembler of that order), with my own geometry and RT tables."""
    D = mesh.entities.dim
    t = R.tables(mesh, "RT", 1, R.library_rule(D, order))
    div = R.field_tables(t["der"], uh, VU.cell_dofs)                              # [E, Q]
    f = f_fn(t["x"].reshape(-1, D)).reshape(div.shape)
    return div, (div * t["JxW"]).sum(1), (f * t["JxW"]).sum(1), t["JxW"].sum(1)


# catches (test 6): RT x DG0 blocks with a wrong sign or orientation convention (the outward-normal
# RT basis, a transposed divergence block), wrong offsets or a pruned zero (q, p) block (a singular
# or wrong system): no first-order convergence of u and p (validation catalog M-5, D-2), and the
# discrete divergence not the cell average of f on every cell (D-4)
@pytest.mark.parametrize("D, k", [(2, 6), (3, 3)])
def test_mixed_poisson_converges_and_conserves(D, k):
    sol = R.MixedPoissonSolution(D, kind="sheared")
    errors = []
    for level, kk in enumerate((k, 2 * k)):
        mesh = R.unit_grid(D, kk, seed=600 + 10 * D + level, kind="sheared")
        VU, VP, uh, ph, asm = solve_mixed(mesh, sol.f)
        rule = R.own_rule(D, 5)
        errors.append((R.error_norm(mesh, "RT", 1, VU.cell_dofs, uh, sol.u, rule),
                       R.error_norm(mesh, "DG", 0, VP.cell_dofs, ph, sol.p, rule)))
        div, int_div, int_f, vol = conservation(mesh, VU, uh, sol.f, asm.quadrature_order)
        close(int_div, int_f, rtol=1e-9, atol=1e-9, what="int_K div u_h = int_K f on every cell")
        close(div, (int_f / vol)[:, None].expand_as(div), rtol=1e-8, atol=1e-8,
              what="div u_h = the cell average of f (straight cells)")
    (u0, p0), (u1, p1) = errors
    assert 0.8 < R.rate(u0, u1) < 1.35, "flux rate %.3f (%.3e, %.3e)" % (R.rate(u0, u1), u0, u1)
    assert 0.8 < R.rate(p0, p1) < 1.35, "pressure rate %.3f (%.3e, %.3e)" % (R.rate(p0, p1), p0, p1)


# catches (test 6): local conservation lost on curved cells (the contravariant map and the DG0 test
# functions must give sum_q JxW div u_h = sum_q JxW f per cell with the assembler's rule)
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_mixed_poisson_conserves_on_curved_cells(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim

    def f_fn(x):
        return torch.sin(x[:, 0]) + x[:, 1] ** 2 - 0.3
    VU, VP, uh, ph, asm = solve_mixed(mesh, f_fn)
    _, int_div, int_f, _ = conservation(mesh, VU, uh, f_fn, asm.quadrature_order)
    close(int_div, int_f, rtol=1e-9, atol=1e-9, what="discrete conservation on curved cells")
    xi, w = R.library_rule(D, asm.quadrature_order)
    x, J = R.Geometry(mesh).map(xi)
    close(asm.x, x, what="control: asm.x")


# ======================================================================================
# test 7: N1curl x P1 with a Lagrange multiplier
# ======================================================================================
def multiplier(self, curlE, curlF, E, F, gradphi, gradpsi):
    return (curlE * curlF).sum() + (gradphi * F).sum() + (E * gradpsi).sum()


def incidence_in_dofs(mesh, VP):
    """G [n_edge, n_P1_dofs]: -1 at the lower, +1 at the higher vertex of every edge, columns in the
    DOF numbering of the P1 space (its vertex DOFs, entity_dofs(0))."""
    G, _ = R.incidence(mesh.entities)                                          # columns: vertices
    vd = VP.entity_dofs(0)[:, 0]
    out = torch.zeros(G.shape[0], VP.n_dofs, dtype=DT)
    out[:, vd] = G
    return out


# catches (test 7): the discrete gradient block of the multiplier form not M_N1 G (G the
# vertex-edge incidence matrix): edge orientations of N1curl and P1 inconsistent, the (F, phi) block
# transposed or placed at the (psi, E) offsets, the P1 corner numbering on a curved P2 mesh; M_N1
# against my reference; the (psi, phi) pair executed and stored with zero values
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c", "gen-tri"])
def test_multiplier_gradient_block_equals_mass_times_incidence(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    VE, VP = R.space(name, "N1curl", 1), R.space(name, "Lagrange", 1)
    asm = R.form_class([R.sfield("E", "F"), R.sfield("phi", "psi")], forward=multiplier).from_spaces(
        {"E": VE, "phi": VP})
    lay = asm.layout
    nE, nP = VE.n_dofs, VP.n_dofs
    assert lay.offsets == {"E": 0, "phi": nE}
    K = R.dense(asm())
    M = R.dense(asm(func=lambda E, F: (E * F).sum()))[:nE, :nE]
    t = R.tables(mesh, "N1curl", 1, R.library_rule(D, asm.quadrature_order))
    M_ref = R.place(torch.einsum("eq,eqid,eqjd->eij", t["JxW"], t["value"], t["value"]), VE.cell_dofs, VE.cell_dofs,
                    (nE, nE))
    close(M, M_ref, what="N1curl mass vs my reference", rtol=1e-12, atol=1e-12)
    G = incidence_in_dofs(mesh, VP)
    close(K[:nE, nE:], M_ref @ G, rtol=1e-11, atol=1e-11, what="(F, phi) block = M_N1 G")
    close(K[nE:, :nE], (M_ref @ G).T, rtol=1e-11, atol=1e-11, what="(psi, E) block = (M_N1 G)^T")
    assert float(K[nE:, nE:].abs().max()) == 0.0
    Kc = asm()
    stored = {(r - nE, c - nE) for r, c in zip(Kc.row_indices.tolist(), Kc.col_indices.tolist())
              if r >= nE and c >= nE}
    cd = VP.cell_dofs
    expected = {(int(a), int(b)) for row in cd.tolist() for a in row for b in row}
    assert stored == expected, "the executed (psi, phi) pair is stored with its zeros"
