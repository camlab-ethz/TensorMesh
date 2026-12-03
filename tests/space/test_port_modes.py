"""Tests of unit 8b, part 1: the numerical modes of a port (``port_modes``, ``PortModes``), em-ports-pml design,
8b only: sections 3, 9.2, 15, 16, 17 (precedence 17 > 16 > 15 > 9.2 > 3).

Every expected value comes from my own references, never from the feature (``_port_modes_reference.py``):

* homogeneous rectangles: the analytic TE / TM cut-offs (``_multimode_reference``), beta^2 = eps mu k0^2 - kc^2,
  rates 2k of the eigenvalues and k of the mode shapes (16.11), the identities of the reduction to 8a
  (g = gamma e with gamma = i beta / mu or i k0^2 eps / beta, r_k = gamma_k c_k, X^T T X diagonal: 15.2);
* the bottom-half-loaded guide (E-plane slab, 16.11): my own root-finding of the LSE^y / LSM^y relations (validated
  by my own 1-D finite elements), rates 2k; biorthogonality to round-off and genuine non-orthogonality (16.11);
* my own dense mode problem (``DenseModes``, degrees 1 and 2) for quantities fixed by the discrete problem
  (complex pairs, degeneracies, the eigenvalues to round-off);
* my own trace space of the port (``PortTrace``): the profiles lie in it, the columns are the functionals of the
  admittance profiles on the free DOFs (15.2), X^T R = N diagonal, at degrees 1 to 4 (face-interior DOFs, 16.11).

Meshes: Kuhn tetrahedra of tensor grids, one layer thick (the modes need only the port), from connectivity.

Tolerances: identities to round-off, stated with each check; measured quantities (rates, discretisation errors)
were measured with my mock of the feature at exactly these sizes (CPU jobs listed with each check; the
``[measure]`` lines print them). They are properties of the discrete problem, which any correct implementation
reproduces to round-off (the mock equals my independent dense reference to 1e-11), so the margins cover platform
round-off and each bound sits well inside the gap to the defect it targets.

Skipped with "feature not implemented yet: ..." while ``tensormesh.space`` lacks ``port_modes`` or
``PortModes``; once they exist every failure fails. The self-tests of my references run always.
"""
import math

import numpy as np
import pytest
import torch

from . import _loaded_mode_matching as LM
from . import _multimode_reference as MR
from . import _port_modes_cases as C
from . import _port_modes_reference as PM
from ._port_modes_cases import needs_8b
from ._reference import DT

C128 = torch.complex128


# ======================================================================================
# self-tests of my references (always run)
# ======================================================================================
def test_reference_dispersion_relations_match_my_1d_finite_elements():
    """My root-finding of the LSE^y / LSM^y relations against my own 1-D P2 finite elements of the two
    Sturm-Liouville problems (400 elements per layer, accurate to ~1e-9): the first 6 roots of each family, m = 0..2
    (job 4095726: agreement 2e-11 to 5e-9 relative)."""
    G, k0 = C.LOADED, C.LK0
    for fam, m in (("LSE", 0), ("LSE", 1), ("LSM", 1), ("LSE", 2), ("LSM", 2)):
        r = G.roots(fam, k0, m, 6)
        f = PM.fem_1d(G, fam, k0, m, n_el=400)[:6]
        scale = np.maximum(np.abs(f), k0 * k0)
        assert np.abs(r - f).max() / scale.min() <= 1e-7, (fam, m, r, f)
        assert np.abs(G.F(fam, r, k0, m)).max() <= 1e-6 * np.abs(G.F(fam, r * 0.9 + 1.0, k0, m)).max()
    # the homogeneous limit: eps1 = 1 gives ky = n pi / b
    H = PM.LoadedGuide(C.LA, C.LB, C.LD, 1.0)
    for m in (1, 2):
        kx2 = (m * math.pi / C.LA) ** 2
        lsm = H.roots("LSM", k0, m, 4)
        lse = H.roots("LSE", k0, m, 3)
        np.testing.assert_allclose(lsm, [k0 ** 2 - kx2 - (n * math.pi / C.LB) ** 2 for n in range(4)], rtol=1e-12,
                                   atol=1e-9 * k0 ** 2)
        np.testing.assert_allclose(lse, [k0 ** 2 - kx2 - (n * math.pi / C.LB) ** 2 for n in range(1, 4)],
                                   rtol=1e-12, atol=1e-9 * k0 ** 2)


def test_reference_mode_matching_is_reciprocal_lossless_and_converges():
    """My mode matching of the E-plane step: my modes biorthogonal (int e_i . g_j, relative off-diagonals below
    1e-10), the S-matrix of the two propagating modes reciprocal and unitary to round-off, the change between
    n_max = 40 and 80 below 1e-4 (job 4095726: 1.1e-5), and no reflection when the 'loaded' side is empty."""
    G, k0 = C.LOADED, C.LK0
    S40, i40 = LM.step_sparameters(G, k0, 0.015, 0.015, 40)
    S80, i80 = LM.step_sparameters(G, k0, 0.015, 0.015, 80)
    print("[measure] mode matching S11 %s S21 %s change 40 -> 80: %.2e, biorthogonality %s" % (
        S80[0, 0], S80[1, 0], np.abs(S80 - S40).max(), i80["offdiag"]))
    assert i80["left_labels"] == ["TE10"] and i80["right_labels"] == ["LSM10"]
    assert max(i80["offdiag"]) <= 1e-10
    assert abs(S80[0, 1] - S80[1, 0]) <= 1e-12
    assert PM.unitarity_defect(S80, [True, True]) <= 1e-12
    assert np.abs(S80 - S40).max() <= 1e-4
    E = PM.LoadedGuide(C.LA, C.LB, C.LD, 1.0)
    S, info = LM.step_sparameters(E, k0, 0.015, 0.015, 20)
    assert abs(S[0, 0]) <= 1e-10 and abs(abs(S[1, 0]) - 1) <= 1e-10


def test_reference_dense_modes_of_a_rectangle():
    """My dense mode problem on a homogeneous rectangle: TE / TM eigenvalues at rate 2 (degree 1)."""
    k0 = PM.k0_of(C.RF)
    exact = np.array([k0 ** 2 - kc ** 2 for _, _, _, kc in MR.my_modes(C.RA, C.RB, 3)])
    errs = []
    for n in (4, 8):
        mesh = C.rect_layer(n)
        ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1)
        errs.append(np.abs(ref.beta2[:3].real - exact) / np.abs(exact))
    rates = np.log2(errs[0] / errs[1])
    assert rates.min() >= 1.8, rates


# ======================================================================================
# homogeneous rectangles (3, 15.8, 16.11)
# ======================================================================================
#: degree, two meshes (2n x n cells): rates measured with the mock (job 4095780): degree 1 (4, 8): 2.00 2.00 2.04 and
#: TE11 / TM11 1.83 / 2.05; degree 2 (2, 4): 4.11 3.72 4.60; degree 3 (2, 3): 5.76 5.83 5.60 (n = 1 is pre-asymptotic
#: at degree 3). TM11 is compared at degree 1 only: at degrees 2 and 3 it is within 3e-3 and 4e-5 of TE11 (relative
#: beta^2), close enough that their eigenvectors are biorthogonal to 4e-11 and 4e-9 only, near or beyond the 1e-10
#: check of 15.2 (reported)
RECT_CASES = [(1, (4, 8)), (2, (2, 4)), (3, (2, 3))]
RECT_MODES = {1: 5, 2: 3, 3: 3}


@needs_8b
@pytest.mark.parametrize("k, ns", RECT_CASES)
def test_rectangle_eigenvalues_converge_at_rate_2k(k, ns):
    # catches (3, 16.11): a wrong form (mass, curl or the coupling B_tz), a wrong quadrature or reduction, eigenvalues
    # of the wrong pencil; TE10, TE01, TE20 (and TE11, TM11 at degree 1) of the 2 x 1.1 cm rectangle at 18 GHz
    k0 = PM.k0_of(C.RF)
    K = RECT_MODES[k]
    exact = np.array([k0 ** 2 - kc ** 2 for _, _, _, kc in MR.my_modes(C.RA, C.RB, K)])
    errs = []
    for n in ns:
        md = C.port_modes(C.rect_layer(n), "port1", k0, n_modes=K, degree=k)
        assert C.count(md) == K
        b2 = C.beta2(md).numpy()
        assert np.abs(b2.imag).max() <= 1e-10 * np.abs(b2).max()
        errs.append(np.abs(b2.real - exact) / np.abs(exact))
        if K == 5:
            assert list(md.kinds) == ["TE", "TE", "TE", "TE", "TM"]
    rates = np.log(errs[0] / errs[1]) / np.log(ns[1] / ns[0])
    print("[measure] rectangle degree %d: errors %s -> %s, rates %s" % (k, errs[0], errs[1], rates))
    assert rates.min() >= 2 * k - 0.5, rates
    assert errs[1].max() <= {1: 8e-2, 2: 2e-4, 3: 1e-5}[k]          # TM11 at degree 1: 6.0e-2


@needs_8b
@pytest.mark.parametrize("k, ns", RECT_CASES)
def test_rectangle_mode_shape_converges_at_rate_k(k, ns):
    # catches (16.11): a mode shape not converging at O(h^k) (a wrong DOF map, a wrong profile evaluation)
    k0 = PM.k0_of(C.RF)
    errs = []
    for n in ns:
        lp = C.LayerPort(C.rect_layer(n), "port1", k0, k=k, n_modes=1)
        e_h = lp.trace.tangential(lp.modes.profile(0)).to(C128)
        e = lp.trace.tangential(MR.te_profile(1, 0, (0.0, 0.0, 0.0), (C.RA, 0.0, 0.0), (0.0, C.RB, 0.0))(
            lp.trace.x)).to(C128)
        w = lp.trace.w
        s = ((e_h * e.conj()).sum(-1) * w).sum() / ((e * e.conj()).sum(-1) * w).sum()
        errs.append(C.l2(e_h - s * e, w) / C.l2(s * e, w))
    rate = math.log(errs[0] / errs[1]) / math.log(ns[1] / ns[0])
    print("[measure] rectangle TE10 shape degree %d: errors %.3e -> %.3e, rate %.2f" % (k, errs[0], errs[1], rate))
    assert rate >= k - 0.5


def _gamma_te_tm(beta, k0, eps, mu):
    return 1j * beta / mu, 1j * k0 * k0 * eps / beta


@needs_8b
@pytest.mark.parametrize("k", [1, 2])
def test_homogeneous_modes_reduce_to_8a(k):
    # catches (15.2, 16.1): e_z without its scaling (9.2's extra 1/lambda), r_k without its e_z part, g_k replaced by
    # e_k, a wrong admittance or kind; gram not diagonal; the material scaling: in a homogeneous medium the discrete
    # problem at (eps, mu, k0) is that of vacuum at k0 sqrt(eps mu), so beta^2 agrees to round-off
    eps, mu = 2.25, 1.5
    n = 4 if k == 1 else 2
    mesh = C.rect_layer(n)
    E = mesh.entities.n_cell
    k0 = PM.k0_of(12e9)
    lp = C.LayerPort(mesh, "port1", k0, k=k, eps=torch.full((E,), eps, dtype=DT),
                     mu=torch.full((E,), mu, dtype=DT), n_modes=5)
    md = lp.modes
    vac = C.port_modes(mesh, "port1", k0 * math.sqrt(eps * mu), n_modes=5, degree=k)
    b2, b2v = C.beta2(md), C.beta2(vac)
    assert C.count(md) == C.count(vac) == 5
    assert float((b2 - b2v).abs().max()) <= 1e-10 * float(b2.abs().max())
    R = lp.R()
    free = lp.free()
    beta = C.betas(md)
    gam = C.gammas(md)
    kinds = list(md.kinds)
    analytic = [kind for kind, _, _, _ in MR.my_modes(C.RA, C.RB, 5)]
    for j in range(5):
        e, g = lp.fields(j)
        g_te, g_tm = _gamma_te_tm(complex(beta[j]), k0, eps, mu)
        d_te = C.l2(g - g_te * e, lp.trace.w) / C.l2(g, lp.trace.w)
        d_tm = C.l2(g - g_tm * e, lp.trace.w) / C.l2(g, lp.trace.w)
        kind = "TE" if d_te < d_tm else "TM"
        print("[measure] mode %d %s: |g - gamma e| / |g| = %.1e" % (j, kinds[j], min(d_te, d_tm)))
        assert min(d_te, d_tm) <= 1e-9, (j, d_te, d_tm)
        assert kind == kinds[j] == analytic[j], (j, kind, kinds[j], analytic[j])
        gamma = g_te if kind == "TE" else g_tm
        assert abs(complex(gam[j]) - gamma) <= 1e-10 * abs(gamma)
        # r_k = gamma_k c_k on the free DOFs, zero on the port's Dirichlet DOFs
        c = lp.trace.functional(e)
        assert float((R[free, j] - gamma * c[free]).abs().max()) <= 1e-9 * float(R[:, j].abs().max())
        assert float(R[~free, j].abs().max()) <= 1e-14 * float(R[:, j].abs().max()) if (~free).any() else True
        # profiles: e real; g purely imaginary when propagating, real when evanescent (17.7)
        p = md.profile(j)
        assert not torch.as_tensor(p).is_complex() or float(torch.as_tensor(p).imag.abs().max()) == 0.0
        ga = torch.as_tensor(md.admittance_profile(j))
        if float(b2[j].real) > 0:
            assert float(ga.real.abs().max()) <= 1e-12 * float(ga.abs().max())
        else:
            assert not ga.is_complex() or float(ga.imag.abs().max()) <= 1e-12 * float(ga.abs().max())
    assert C.relative_offdiag(lp.port.gram) <= 1e-10
    G = lp.trace.gram(lp.X)
    assert C.relative_offdiag(G) <= 1e-10
    exact_b2 = np.array([eps * mu * k0 ** 2 - kc ** 2 for _, _, _, kc in MR.my_modes(C.RA, C.RB, 5)])
    np.testing.assert_array_equal(C.propagating(md).numpy(), exact_b2 > 0)


@needs_8b
def test_evanescent_homogeneous_modes():
    # catches (2.2, 16.3, 17.7): the branch of beta (Im beta <= 0), the signs of the evanescent admittances (TE real
    # positive, TM real negative), real profiles and admittance profiles below cut-off, propagating flags
    k0 = 0.8 * math.pi / C.RA                                      # below the TE10 cut-off: all modes evanescent
    lp = C.LayerPort(C.rect_layer(4), "port1", k0, k=1, n_modes=5)
    md = lp.modes
    beta, gam = C.betas(md), C.gammas(md)
    assert not bool(C.propagating(md).any())
    for j in range(5):
        b = complex(beta[j])
        assert b.imag < 0 and abs(b.real) <= 1e-12 * abs(b), b
        e, g = lp.fields(j)
        g_te, g_tm = _gamma_te_tm(b, k0, 1.0, 1.0)
        kind = md.kinds[j]
        gamma = g_te if kind == "TE" else g_tm
        assert C.l2(g - gamma * e, lp.trace.w) <= 1e-9 * C.l2(g, lp.trace.w)
        assert abs(complex(gam[j]) - gamma) <= 1e-10 * abs(gamma)
        assert abs(complex(gam[j]).imag) <= 1e-12 * abs(gamma)
        assert (complex(gam[j]).real > 0) == (kind == "TE")
        ga = torch.as_tensor(md.admittance_profile(j))
        assert not ga.is_complex() or float(ga.imag.abs().max()) <= 1e-12 * float(ga.abs().max())


@needs_8b
def test_a_degenerate_pair_is_listed_whole():
    # catches (15.5, 16.6): n_modes cutting a cluster (TE10 / TE01 of a square guide on my C4v-symmetric crisscross
    # mesh, degenerate to round-off: asserted with my dense reference; a Kuhn mesh has only the x <-> y symmetry and
    # splits them by 1.6 %); the cluster diagonalised (G diagonal, both TE, biorthogonal columns)
    mesh = C.crisscross_square(4)
    k0 = PM.k0_of(12e9)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1)
    b2 = ref.beta2.real
    assert abs(b2[0] - b2[1]) <= 1e-12 * k0 ** 2 and abs(b2[1] - b2[2]) > 1e-3 * k0 ** 2, "control: a pair"
    lp = C.LayerPort(mesh, "port1", k0, k=1, n_modes=1)
    md = lp.modes
    assert C.count(md) == 2
    assert list(md.kinds) == ["TE", "TE"]
    XR = lp.X.T @ lp.R()
    assert C.relative_offdiag(XR) <= 1e-12
    assert C.relative_offdiag(lp.port.gram) <= 1e-10
    for j in range(2):
        e, g = lp.fields(j)
        assert C.l2(g - complex(C.gammas(md)[j]) * e, lp.trace.w) <= 1e-10 * C.l2(g, lp.trace.w)
    # n_modes = 2 and 3 list the pair and the next mode
    assert C.count(C.port_modes(mesh, "port1", k0, n_modes=3)) == 3


@needs_8b
def test_a_lossy_degenerate_cluster():
    # catches (16.2, 17.2): a lossy (complex) cluster diagonalised by svd instead of Autonne-Takagi, or not at all;
    # lossy square guide eps = 1 - 0.1 i on my crisscross mesh: TE10 / TE01 degenerate; beta^2 = eps k0^2 - kc_h^2
    # with kc_h^2 of my lossless dense reference (homogeneous scaling); columns biorthogonal to round-off; g = gamma e
    mesh = C.crisscross_square(4)
    k0 = PM.k0_of(12e9)
    E = mesh.entities.n_cell
    eps = torch.full((E,), 1.0 - 0.1j, dtype=C128)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1)
    kc2 = k0 ** 2 - ref.beta2[0].real
    lp = C.LayerPort(mesh, "port1", k0, k=1, eps=eps, n_modes=1)
    md = lp.modes
    assert C.count(md) == 2
    expected = (1.0 - 0.1j) * k0 ** 2 - kc2
    b2 = C.beta2(md)
    assert float((b2 - expected).abs().max()) <= 1e-10 * abs(expected)
    XR = lp.X.T @ lp.R()
    print("[measure] lossy cluster: relative off-diagonal of X^T R %.1e" % C.relative_offdiag(XR))
    assert C.relative_offdiag(XR) <= 1e-12
    for j in range(2):
        e, g = lp.fields(j)
        gamma = 1j * complex(C.betas(md)[j])
        assert complex(C.betas(md)[j]).imag < 0                         # a decaying lossy mode
        assert C.l2(g - gamma * e, lp.trace.w) <= 1e-10 * C.l2(g, lp.trace.w)


# ======================================================================================
# the bottom-half-loaded guide (16.11): hybrid modes
# ======================================================================================
#: degree, meshes, compared modes: rates measured with the mock (job 4095726): degree 1 (8, 16): 1.96 1.93 3.98 (the
#: complex pair of the coarse meshes, modes 3 and 4, is left out); degree 2 (4, 8): 3.95 4.16 3.91 3.92 3.97
LOADED_CASES = [(1, (8, 16), 3), (2, (4, 8), 5)]


@needs_8b
@pytest.mark.parametrize("k, ns, K", LOADED_CASES)
def test_loaded_guide_matches_the_dispersion_relations_at_rate_2k(k, ns, K):
    # catches (3, 16.11): materials taken from the wrong cell, a wrong coupling of e_z (hybrid modes), eps on the
    # wrong form; the reference is my root-finding of the LSE^y / LSM^y relations
    exact = np.array([s[3] for s in C.LOADED.spectrum(C.LK0, K)])
    errs = []
    for n in ns:
        mesh, eps = C.loaded_layer(n)
        md = C.port_modes(mesh, "port1", C.LK0, eps=eps, n_modes=K, degree=k)
        b2 = C.beta2(md).numpy()[:K]
        assert np.abs(b2.imag).max() <= 1e-10 * C.LK0 ** 2
        errs.append(np.abs(b2.real - exact) / np.maximum(np.abs(exact), C.LK0 ** 2))
    rates = np.log(errs[0] / errs[1]) / np.log(ns[1] / ns[0])
    print("[measure] loaded guide degree %d: errors %s -> %s, rates %s" % (k, errs[0], errs[1], rates))
    assert rates.min() >= 2 * k - 0.5
    assert errs[1].max() <= {1: 3e-3, 2: 1e-3}[k]


@needs_8b
@pytest.mark.parametrize("k, n", [(1, 2), (2, 2)])
def test_loaded_modes_are_biorthogonal_and_genuinely_not_orthogonal(k, n):
    # catches (15.2, 16.11, 17.1): g_k -> gamma_k e_k (the Rayleigh admittance: X^T R = G Gamma, not diagonal),
    # r_k without its e_z part, 9.2's extra 1/lambda, Loewdin applied to the modes; the modes of one parity are
    # genuinely not orthogonal in L2 (relative off-diagonals of X^T T X above 0.05), so none of these is invisible
    mesh, eps = C.loaded_layer(n)
    lp = C.LayerPort(mesh, "port1", C.LK0, k=k, eps=eps, n_modes=5)
    md = lp.modes
    R = lp.R()
    XR = lp.X.T @ R
    eg = torch.stack([torch.stack([((lp.fields(i)[0] * lp.fields(j)[1]).sum(-1) * lp.trace.w).sum()
                                   for j in range(lp.K)]) for i in range(lp.K)])
    G = lp.port.gram
    print("[measure] loaded degree %d: biorthogonality X^T R %.1e, int e.g %.1e, non-orthogonality %.3f" % (
        k, C.relative_offdiag(XR), C.relative_offdiag(eg), C.relative_offdiag(G)))
    # job 4095826: 1.5e-14 (degree 1), 4.6e-13 (degree 2: the round-off of its eigenvectors)
    assert C.relative_offdiag(XR) <= {1: 1e-12, 2: 5e-12}[k]
    assert C.relative_offdiag(eg) <= {1: 1e-12, 2: 5e-12}[k]
    assert C.relative_offdiag(G) > 0.05
    assert C.relative_offdiag(lp.trace.gram(lp.X)) > 0.05
    # N_k = x_k^T r_k: the Rayleigh admittance gamma_k = N_k / x_k^T T x_k (15.7)
    Nk = torch.diagonal(XR)
    xTx = torch.diagonal(lp.trace.gram(lp.X))
    np.testing.assert_allclose(C.gammas(md).numpy(), (Nk / xTx).numpy(), rtol=1e-10)
    # the fundamental mode is hybrid: e_z != 0 and g not parallel to e
    assert md.kinds[0] == "hybrid"
    e, g = lp.fields(0)
    assert C.l2(g - complex(C.gammas(md)[0]) * e, lp.trace.w) >= 0.05 * C.l2(g, lp.trace.w)


@needs_8b
@pytest.mark.parametrize("k, n, K", [(1, 2, 7), (2, 2, 5)])
def test_loaded_modes_equal_my_dense_reference(k, n, K):
    # catches anything in the discrete mode problem itself (forms, constraints, reduction, sign of beta) through
    # quantities independent of the mode scaling: beta, the Rayleigh admittance, the direction of the columns
    mesh, eps = C.loaded_layer(n)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), C.LK0, degree=k, eps_cell=eps)
    lp = C.LayerPort(mesh, "port1", C.LK0, k=k, eps=eps, n_modes=K)
    md = lp.modes
    assert C.count(md) == K
    beta, gam, R = C.betas(md), C.gammas(md), lp.R()
    for j in range(K):
        m = ref.mode(j)
        assert abs(complex(beta[j]) - m["beta"]) <= 1e-9 * abs(m["beta"]), (j, beta[j], m["beta"])
        assert abs(complex(gam[j]) - m["gamma"]) <= 1e-9 * abs(m["gamma"]), (j, gam[j], m["gamma"])
        Rr = torch.from_numpy(m["R3"])
        i = int(Rr.abs().argmax())
        assert float((R[:, j] / R[i, j] - Rr / Rr[i]).abs().max()) <= 1e-9


@needs_8b
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_modes_live_in_the_trace_space_and_the_columns_are_their_g_functionals(k):
    # catches (15.1, 15.2, 16.11): a wrong 2-D -> 3-D DOF identification (a face-interior permutation at k >= 2, a
    # sign), columns that are not int g_k . F on the free DOFs (zero on the port's Dirichlet DOFs), N, X^T T X;
    # degree 4 checks the trace identification with 12 face-interior DOFs per triangle (16.11)
    n = 2 if k <= 2 else 1
    mesh, eps = C.loaded_layer(n)
    # at degree 4 one mode: the eigenvectors of the 2 x 1-cell degree-4 problem are biorthogonal to 1.6e-9 only, which
    # the 1e-10 check of 15.2 refuses (reported)
    lp = C.LayerPort(mesh, "port1", C.LK0, k=k, eps=eps, n_modes=1 if k == 4 else 3)
    R, X, free = lp.R(), lp.X, lp.free()
    for j in range(lp.K):
        e, g = lp.fields(j)
        c = lp.trace.functional(g)
        err = float((R[free, j] - c[free]).abs().max()) / float(c.abs().max())
        assert err <= 1e-11, (j, err)
        if (~free).any():
            assert float(R[~free, j].abs().max()) <= 1e-14 * float(c.abs().max())
    XR = X.T @ R
    assert C.relative_offdiag(XR) <= 1e-10
    t = lp.port.amplitudes(X.T.to(C128))
    assert float((t - torch.eye(lp.K, dtype=C128)).abs().max()) <= 1e-10
    G = lp.trace.gram(X)
    assert float((torch.as_tensor(lp.port.gram).to(C128) - G).abs().max()) <= 1e-12 * float(G.abs().max())


# ======================================================================================
# special cases (17.8)
# ======================================================================================
@needs_8b
def test_a_lossless_complex_conjugate_pair_is_never_split():
    # catches (16.2, 16.6, 17.3): a conjugate pair cut by n_modes; propagating flags of complex modes. The discrete
    # loaded guide of degree 1 on 8 x 4 cells has the complex pair beta^2 = (-0.29 -+ 0.16 i) k0^2 as modes 3 and 4
    # (asserted with my dense reference; it is far from real: |Im beta^2| > 0.1 k0^2; on finer meshes the pair
    # approaches the exceptional point where LSE11 and LSM11 meet, and disappears)
    mesh, eps = C.loaded_layer(4)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), C.LK0, degree=1, eps_cell=eps)
    b = ref.beta2
    k2 = C.LK0 ** 2
    assert abs(b[3].imag) > 0.1 * k2 and abs(b[4] - np.conj(b[3])) <= 1e-10 * k2, "control: a complex pair"
    assert np.abs(b[:3].imag).max() <= 1e-12 * k2 and abs(b[2].real - b[3].real) > 0.1 * k2
    for asked, got in ((3, 3), (4, 5), (5, 5)):
        md = C.port_modes(mesh, "port1", C.LK0, eps=eps, n_modes=asked)
        assert C.count(md) == got, (asked, C.count(md))
    md = C.port_modes(mesh, "port1", C.LK0, eps=eps, n_modes=4)
    b2 = C.beta2(md)
    assert abs(complex(b2[3]) - b[3]) <= 1e-9 * k2 and abs(complex(b2[4]) - b[4]) <= 1e-9 * k2
    prop = C.propagating(md)
    assert prop.tolist() == [True, True, True, False, False]
    gam = C.gammas(md)
    assert abs(complex(gam[4]) - complex(gam[3]).conjugate()) <= 1e-9 * abs(complex(gam[3]))


#: the rectangle a x b* with 6 x 3 cells (degree 1) on which the discrete TE20 and TM11 coincide: my dense reference
#: and brentq on b (job 4095737: relative split 5.7e-11, both TE20 and TM11 well apart from their neighbours); a
#: genuine TE / TM cluster at every k0 (the medium is homogeneous)
TE_TM_B = 0.013393689632917448


@needs_8b
@pytest.mark.parametrize("f", [30e9, 5e9])
def test_a_te_tm_cluster_is_separated(f):
    # catches (16.2, 17.2): a TE / TM cluster diagonalised without the metric U^T T U, by eigh on the complex H_U
    # (propagating: purely imaginary), or with Y (e_z) left unmixed by the cluster transform: the modes then mix TE
    # and TM (g not parallel to e, gram not diagonal, kinds hybrid); propagating (30 GHz) and evanescent (5 GHz)
    mesh = PM.layer_mesh(0.02, TE_TM_B, 6, 3)
    k0 = PM.k0_of(f)
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1)
    b = ref.beta2.real
    k2 = k0 ** 2
    assert abs(b[3] - b[4]) <= 1e-9 * max(abs(b[3]), k2), "control: TE20 and TM11 form a cluster"
    assert abs(b[2] - b[3]) >= 1e-2 * k2 and abs(b[4] - b[5]) >= 1e-2 * k2
    lp = C.LayerPort(mesh, "port1", k0, k=1, n_modes=4)
    md = lp.modes
    assert C.count(md) == 5
    assert sorted(md.kinds[3:5]) == ["TE", "TM"], md.kinds
    beta = C.betas(md)
    for j in (3, 4):
        e, g = lp.fields(j)
        g_te, g_tm = _gamma_te_tm(complex(beta[j]), k0, 1.0, 1.0)
        gamma = g_te if md.kinds[j] == "TE" else g_tm
        d = C.l2(g - gamma * e, lp.trace.w) / C.l2(g, lp.trace.w)
        print("[measure] TE/TM cluster at %.0f GHz: mode %d %s |g - gamma e| / |g| = %.1e" % (f / 1e9, j,
                                                                                           md.kinds[j], d))
        # job 4095826: 2.8e-11 (30 GHz), 1.0e-9 (5 GHz: the cluster's members differ by 2.7e-10 relative, which the
        # common beta of the cluster carries into e_z); a mixed or unscaled cluster gives O(1)
        assert d <= 1e-8
        p = torch.as_tensor(md.profile(j))
        assert not p.is_complex() or float(p.imag.abs().max()) <= 1e-12 * float(p.abs().max())
    assert C.relative_offdiag(lp.port.gram) <= 1e-10
    assert C.relative_offdiag(lp.X.T @ lp.R()) <= 1e-12


#: a square guide (2 cm, 12 x 12 cells, degree 1) with a centred square rod (6 x 6 cells, eps_r = 20) at
#: k0 = 0.6 pi / a: mode 4 is a simple real propagating backward wave (beta^2 = 0.78 k0^2; with beta > 0, Im x^T r < 0),
#: modes 1 and 2 a complex pair, modes 0 and 3 forward waves (my dense reference, job 4095737)
ROD = dict(a=0.02, n=12, cells=6, eps=20.0, kr=0.6)


def rod_layer(**kw):
    p = dict(ROD, **kw)
    a, n, s = p["a"], p["n"], p["cells"]
    xs = PM.grid(0, a, n)
    lo, hi = xs[(n - s) // 2], xs[(n - s) // 2 + s]
    mesh = PM.box(xs, xs, PM.grid(0, a / n, 1))
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: (x > lo) & (x < hi) & (y > lo) & (y < hi)), p["eps"],
                      1.0).to(DT)
    return mesh, eps, p["kr"] * math.pi / a


@needs_8b
def test_a_lossless_backward_wave_gets_im_n_positive():
    # catches (16.3, 17.3): the sign of beta of a real propagating mode not chosen so that Im N > 0 (outgoing power):
    # the backward wave keeps beta > 0 and Im N < 0, and a port with it is active
    mesh, eps, k0 = rod_layer()
    ref = PM.DenseModes(mesh, PM.side_facets(mesh, "port1"), k0, degree=1, eps_cell=eps)
    b = ref.beta2
    k2 = k0 ** 2
    assert abs(b[4].imag) <= 1e-12 * k2 and b[4].real > 0.5 * k2, "control: mode 4 real and propagating"
    assert abs(b[1].imag) > 0.1 * k2 and abs(b[2] - np.conj(b[1])) <= 1e-10 * k2, "control: modes 1, 2 a pair"
    m4 = ref.mode(4)
    assert m4["beta"].real < 0, "control: my reference flips the backward wave"
    lp = C.LayerPort(mesh, "port1", k0, k=1, eps=eps, n_modes=5)
    md = lp.modes
    assert C.count(md) == 5
    beta, gam = C.betas(md), C.gammas(md)
    assert C.propagating(md).tolist() == [True, False, False, True, True]
    N = torch.diagonal(lp.X.T @ lp.R())
    for j in (0, 3, 4):
        assert abs(complex(beta[j]).imag) <= 1e-12 * abs(complex(beta[j]))
        assert float(N[j].imag) > 0 and complex(gam[j]).imag > 0, (j, N[j], gam[j])
    assert complex(beta[4]).real < 0 < complex(beta[0]).real and complex(beta[3]).real > 0
    assert abs(complex(beta[4]) - m4["beta"]) <= 1e-9 * abs(m4["beta"])


@needs_8b
def test_argument_errors():
    # catches (3, 16.9, 16.10, 17.7): k0 not positive, n_modes outside 1 .. n_t, non-coplanar facets, negative-weight
    # facet rules (orders 3 and 7), max_dense exceeded, curved meshes, non-3-D meshes
    mesh = C.rect_layer(2)
    k0 = PM.k0_of(C.RF)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            C.port_modes(mesh, "port1", bad)
    with pytest.raises((ValueError, TypeError)):
        C.port_modes(mesh, "port1", k0, n_modes=0)
    with pytest.raises(ValueError):
        C.port_modes(mesh, "port1", k0, n_modes=10 ** 6)
    for order in (3, 7):
        with pytest.raises(ValueError):
            C.port_modes(mesh, "port1", k0, quadrature_order=order)
    with pytest.raises(NotImplementedError):
        C.port_modes(C.rect_layer(4), "port1", k0, max_dense=10)
    # facets that are not coplanar: port1 and port2 together
    ids = torch.cat([PM.side_facets(mesh, "port1"), PM.side_facets(mesh, "port2")])
    with pytest.raises(ValueError):
        C.port_modes(mesh, ids, k0)
    curved = PM.PR.Guide(PM.grid(0, C.RA, 2), PM.grid(0, C.RB, 1), PM.grid(0, 0.01, 1), order=2)
    with pytest.raises(NotImplementedError):
        C.port_modes(curved.mesh, "port1", k0)
    flat = PM.PR.plate(4, 2, 0.02, 0.01)
    with pytest.raises((ValueError, TypeError)):
        C.port_modes(flat, "port1", k0)
