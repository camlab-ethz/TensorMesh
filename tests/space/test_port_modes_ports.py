"""Tests of unit 8b, part 2: ``MultiModeWavePort`` on ``PortModes`` (the biorthogonal port term, the oblique
remainder) and the generalised ``PortSystem`` (per-port corner blocks, S-parameter norms N), em-ports-pml design,
8b only: sections 3, 9.2, 15, 16, 17 (precedence 17 > 16 > 15 > 9.2 > 3).

Expected values from my own references (``_port_modes_reference.py``, ``_loaded_mode_matching.py``):

* my projections X of the profiles onto my own trace space of the port; with the feature's columns R:
  N = diag(X^T R), the port term R N^-1 R^T (15.3), the oblique remainder gamma_r (I - Pi)^T T (I - Pi) + R N^-1 R^T,
  Pi = X N^-1 R^T, and its bordered form gamma_r T + B M B^T, B = [gamma_r C, R] with C = T X zero on the port's
  Dirichlet DOFs (15.4, 17.4);
* my own solve with explicit port operators on the port's DOFs (no border), S = (t - delta) sqrt(N_q) / sqrt(N_p)
  (``port_sparams``), 8a ports from my dense 8a reference (``_multimode_reference.PortRef``);
* my mode matching of the E-plane step (empty guide -> bottom-half-loaded guide, both LSE^y / LSM^y and TE / TM
  families, 17.8);
* the power identity of 16.4: 1 - sum |S_qp|^2 = sum_q Im(gamma_r,q) ||E_q - X_q t_q||_T^2 / (Im N_p |a_p|^2).

Tolerances: identities to round-off, stated with each check; discretisation errors measured with my mock at these
sizes (``[measure]`` lines). Skipped with "feature not implemented yet: ..." while ``port_modes`` / ``PortModes`` are
missing.
"""
import math

import numpy as np
import pytest
import torch

from . import _loaded_mode_matching as LM
from . import _multimode_reference as MR
from . import _port_modes_cases as C
from . import _port_modes_reference as PM
from . import _port_norm_reference as PR
from ._port_modes_cases import needs_8b
from ._reference import DT

C128 = torch.complex128


def _setup_loaded_port(k=2, n=2, K=3, **port_kwargs):
    mesh, eps = C.loaded_layer(n)
    return C.LayerPort(mesh, "port1", C.LK0, k=k, eps=eps, n_modes=K, port_kwargs=port_kwargs)


# ======================================================================================
# the port on PortModes: attributes and arguments (16.8, 17.6, 17.7)
# ======================================================================================
@needs_8b
def test_port_attributes_on_port_modes():
    # catches (16.8, 17.7): columns that are not R (complex, unconjugated, [N, K]), gram and profile_norms not
    # X^T T X and its diagonal, eps / mu not None, update_points accepted, explicit eps / mu / quadrature order /
    # another degree / other facets accepted with PortModes
    lp = _setup_loaded_port()
    port, md = lp.port, lp.modes
    assert port.modes is md and port.n_modes == C.count(md) == 3
    assert port.eps is None and port.mu is None
    cols = port.columns
    assert tuple(cols.shape) == (lp.V.n_dofs, 3) and cols.is_complex()
    G = torch.as_tensor(port.gram)
    assert G.is_complex() and tuple(G.shape) == (3, 3)
    np.testing.assert_allclose(torch.as_tensor(port.profile_norms).to(C128).numpy(),
                               torch.diagonal(G).to(C128).numpy(), rtol=1e-14)
    with pytest.raises(NotImplementedError):
        port.update_points(lp.mesh.points)
    for kwargs in (dict(eps=1.0), dict(mu=1.0), dict(eps=4.0), dict(quadrature_order=md.quadrature_order + 2)):
        with pytest.raises(ValueError):
            C.MMWP(lp.vol, "port1", md, **kwargs)
    vol1 = PR.volume(C.FS(lp.mesh, "N1curl", 1), None)[0]
    with pytest.raises(ValueError):
        C.MMWP(vol1, "port1", md)                                     # degree 1 field, degree 2 modes
    with pytest.raises(ValueError):
        C.MMWP(lp.vol, "port2", md)                                   # other facets
    # an 8a port keeps 8a's behaviour: eps / mu default 1 and accepted explicitly
    p8a = C.MMWP(lp.vol, "port1", C.api("rectangular_modes")((0, 0, 0), (C.LA, 0, 0), (0, C.LB, 0), 1), eps=1.0,
                 dirichlet="pec")
    assert p8a.n_modes == 1


@needs_8b
def test_dirichlet_is_adopted_and_compared_on_the_port_only():
    # catches (16.8, 17.6): rim inference instead of adopting modes.dirichlet (an interior PEC septum would be lost),
    # an explicit dirichlet compared globally (the walls of a "pec" side set or a Condenser mask refused), an explicit
    # mask that frees part of the rim accepted
    mesh = C.rect_layer(4)
    k0 = PM.k0_of(C.RF)
    md = C.port_modes(mesh, "port1", k0, n_modes=2)
    V = C.FS(mesh, "N1curl", 1)
    vol = PR.volume(V, None)[0]
    facets = PM.side_facets(mesh, "port1")
    rim = torch.as_tensor(PR.rim_edges(mesh, facets)).long().reshape(-1)
    expected = PR.edge_dofs(V, rim)                                  # every rim edge is PEC here
    port = C.MMWP(vol, "port1", md)
    np.testing.assert_array_equal(port.dirichlet.cpu().numpy(), expected.numpy())
    np.testing.assert_array_equal(torch.as_tensor(md.dirichlet).cpu().numpy(), expected.numpy())
    walls = vol.layout.boundary_mask("E", selector="pec").cpu()
    for given in ("pec", ["pec"], walls, walls | PR.port_dofs(V, PM.side_facets(mesh, "port2"))):
        p = C.MMWP(vol, "port1", md, dirichlet=given)
        np.testing.assert_array_equal(p.dirichlet.cpu().numpy(), expected.numpy())
    with pytest.raises(ValueError):
        C.MMWP(vol, "port1", md, dirichlet=False)
    partial = walls.clone()
    partial[V.entity_dofs(1)[rim[:1]].reshape(-1)] = False             # one rim edge freed
    with pytest.raises(ValueError):
        C.MMWP(vol, "port1", md, dirichlet=partial)


@needs_8b
def test_an_interior_pec_septum():
    # catches (3, 9.2, 15.1, 16.8): pec= on interior facets (their edges in the port plane constrained, with the
    # Lagrange DOFs on them), adopted by the port; a full-width septum at y = b/2 splits the guide into two a x b/2
    # guides (translates of each other on the Kuhn mesh: every mode an exact pair, listed whole), whose spectrum is
    # analytic (rate 2 at degree 1); without the septum the spectrum is that of the a x b guide
    a, b = 0.02, 0.012
    k0 = PM.k0_of(25e9)
    half = [k0 ** 2 - kc ** 2 for _, _, _, kc in MR.my_modes(a, b / 2, 2)]
    exact = np.array([half[0], half[0], half[1], half[1]])
    errs = []
    for n in (2, 4):
        mesh = PM.box(PM.grid(0, a, 3 * n), PM.grid(0, b, 2 * n), PM.grid(0, a / (3 * n), 1))
        septum = PM.plane_facet_ids(mesh, 1, b / 2, (0, b / 2, -1), (a, b / 2, 1))
        assert len(septum) > 0 and not bool(
            (mesh.entities.facet_cells.cpu()[septum, 1] < 0).any()), "control: interior facets"
        md = C.port_modes(mesh, "port1", k0, pec=septum, n_modes=3)
        assert C.count(md) == 4                                            # the TE20 pair listed whole
        b2 = C.beta2(md).real.numpy()[:4]
        errs.append(np.abs(b2 - exact) / np.abs(exact))
        V = C.FS(mesh, "N1curl", 1)
        port = C.MMWP(PR.volume(V, None)[0], "port1", md)
        facets = PM.side_facets(mesh, "port1")
        on_septum = PR.facet_edges(mesh, septum).reshape(-1)
        port_edges = PR.facet_edges(mesh, facets).reshape(-1)
        cut = torch.as_tensor(np.intersect1d(on_septum.numpy(), port_edges.numpy()))
        assert len(cut) == 3 * n
        assert bool(port.dirichlet.cpu()[V.entity_dofs(1)[cut].reshape(-1)].all())
        plain = C.port_modes(mesh, "port1", k0, n_modes=2)
        assert float(C.beta2(plain).real[1]) > half[1] + 0.05 * k0 ** 2     # TE01 of the a x b guide is not there
    rates = np.log2(errs[0] / errs[1])
    print("[measure] septum: errors %s -> %s, rates %s" % (errs[0], errs[1], rates))
    assert rates.min() >= 1.5


@needs_8b
@pytest.mark.parametrize("k", [1, 2])
def test_a_natural_wall_leaves_its_rim_free(k):
    # catches (3, 9.2): natural= ignored (the half guide would be the a/2 x b PEC guide) or its rim constrained; the
    # half guide [0, a/2] with a magnetic wall at x = a/2 has the modes of the full guide with odd m
    a, b = 0.02, 0.011
    k0 = PM.k0_of(25e9)
    full = [(kind, m, n, kc) for kind, m, n, kc in MR.my_modes(a, b, 12) if m % 2 == 1]
    exact = np.array([k0 ** 2 - kc ** 2 for _, _, _, kc in full[:2]])     # TE10, TE11 (TM11 not listed)
    errs = []
    for n in (2, 4):
        mesh = PM.layer_mesh(a / 2, b, 2 * n, 2 * n, natural_x_top=True)
        md = C.port_modes(mesh, "port1", k0, natural="xmax", n_modes=2, degree=k)
        errs.append(np.abs(C.beta2(md).real.numpy()[:2] - exact) / np.abs(exact))
        V = C.FS(mesh, "N1curl", k)
        port = C.MMWP(PR.volume(V, None)[0], "port1", md)
        facets = PM.side_facets(mesh, "port1")
        pe = PR.facet_edges(mesh, facets).reshape(-1)
        mag = PR.facet_edges(mesh, PM.side_facets(mesh, "xmax")).reshape(-1)
        free_edges = torch.as_tensor(np.intersect1d(pe.numpy(), mag.numpy()))
        assert len(free_edges) == 2 * n
        assert not bool(port.dirichlet.cpu()[V.entity_dofs(1)[free_edges].reshape(-1)].any())
        pec = C.port_modes(mesh, "port1", k0, n_modes=1, degree=k)
        assert float(C.beta2(pec).real[0]) < float(C.beta2(md).real[0]) - 0.2 * k0 ** 2
    rates = np.log2(errs[0] / errs[1])
    print("[measure] half guide degree %d: errors %s -> %s, rates %s" % (k, errs[0], errs[1], rates))
    assert rates.min() >= 2 * k - 0.5


# ======================================================================================
# k0 (16.8, 17.6)
# ======================================================================================
@needs_8b
def test_k0_must_match_the_modes_relatively():
    # catches (16.8, 17.6): a k0 check missing in one method (stale modes used silently), an absolute tolerance, a
    # comparison after the cast to a float32 port's dtype
    lp = _setup_loaded_port(k=1)
    port = lp.port
    S, M = PR.volume(lp.V, None)[1:]
    system = C.PS(S, [port])
    k0 = C.LK0
    A = S - k0 * k0 * M
    E = C.random_complex(3, lp.V.n_dofs)
    solve = C.scipy_solve(system.mask(torch.zeros(lp.V.n_dofs, dtype=torch.bool)))
    calls = [lambda q: port.gamma(q), lambda q: port.propagating(q), lambda q: port.remainder_gamma(q),
             lambda q: port.apply(E, q), lambda q: port.source(q), lambda q: system.matrix(A, q),
             lambda q: system.rhs(q, {port: [1, 0, 0]}), lambda q: system.propagating(q),
             lambda q: system.sparameters(A, q, solve)]
    for bad in (k0 * (1 + 1e-10), k0 * (1 - 1e-9), 2 * k0):
        for i, call in enumerate(calls):
            with pytest.raises(ValueError):
                call(bad)
    for ok in (k0 * (1 + 1e-14), torch.tensor(k0, dtype=DT)):
        for call in calls[:7]:
            call(ok)
    port32 = C.MMWP(lp.vol.float(), "port1", lp.modes)
    assert port32.dtype == torch.float32
    port32.gamma(k0)
    port32.source(k0)
    port32.gamma(torch.tensor(k0, dtype=torch.float32))
    with pytest.raises(ValueError):
        port32.gamma(k0 * (1 + 1e-5))


# ======================================================================================
# the port term (15.3, 15.4, 16.4, 17.4)
# ======================================================================================
def _my_port_matrix(lp, gamma_r):
    """My port term on the port's DOFs P (dense [p, p]) and its pieces: P = gamma_r T + B M B^T with C = T X zeroed
    on the port's Dirichlet DOFs (17.4), and the oblique form gamma_r (I - Pi)^T T (I - Pi) + R N^-1 R^T."""
    tr = lp.trace
    idx = tr.idx
    X = lp.X[idx]
    R = lp.R()[idx]
    Nk = torch.diagonal(X.T @ R)
    T = tr.T.to(C128)
    free = lp.free()[idx]
    Cf = (T @ X) * free[:, None]
    G = X.T @ T @ X
    Ni = torch.diag(1 / Nk)
    P0 = R @ Ni @ R.T
    if gamma_r == 0:
        return idx, P0, P0, Nk
    Bm = torch.cat([gamma_r * Cf, R], 1)
    K = len(Nk)
    Mm = torch.cat([torch.cat([torch.zeros(K, K, dtype=C128), -Ni], 1),
                    torch.cat([-Ni, Ni + gamma_r * Ni @ G @ Ni], 1)], 0)
    P = gamma_r * T + Bm @ Mm @ Bm.T
    Pi = X @ Ni @ R.T
    I = torch.eye(len(idx), dtype=C128)
    Pob = gamma_r * (I - Pi).T @ T @ (I - Pi) + P0
    return idx, P, Pob, Nk


@needs_8b
@pytest.mark.parametrize("remainder", [0.0, "first", 0.3 + 2.0j])
def test_apply_source_amplitudes_and_the_remainder(remainder):
    # catches (15.3, 15.4, 16.4, 17.4): a port term that is not R N^-1 R^T (+ the oblique remainder), a remainder
    # that does not vanish on the listed modes, C not zeroed on the port's Dirichlet DOFs in apply, "first" not the
    # Rayleigh admittance of mode 0, a source other than 2 R a, amplitudes other than N^-1 R^T E, a non-passive term
    lp = _setup_loaded_port(remainder=remainder)
    port, md = lp.port, lp.modes
    k0 = C.LK0
    gr = complex(port.remainder_gamma(k0))
    if remainder == "first":
        assert abs(gr - complex(C.gammas(md)[0])) <= 1e-12 * abs(gr)
        Nk0 = complex((lp.X[:, 0] @ lp.R()[:, 0]))
        assert abs(gr - Nk0 / complex(lp.trace.gram(lp.X)[0, 0])) <= 1e-10 * abs(gr)
    elif remainder != 0.0:
        assert gr == remainder
    idx, P, Pob, Nk = _my_port_matrix(lp, gr)
    E = C.random_complex(5, 2, lp.V.n_dofs)
    out = port.apply(E, k0)
    mine = torch.zeros_like(out)
    mine[:, idx] = E[:, idx].to(C128) @ P.T
    assert float((out - mine).abs().max()) <= 1e-11 * float(mine.abs().max())
    # on fields vanishing on the port's Dirichlet DOFs the bordered form is the oblique projection form
    free = lp.free()
    EF = E * free
    a1 = port.apply(EF, k0)[:, free]
    ob = torch.zeros_like(out)
    ob[:, idx] = EF[:, idx].to(C128) @ Pob.T
    assert float((a1 - ob[:, free]).abs().max()) <= 1e-11 * float(ob.abs().max())
    # the remainder vanishes on the listed modes: P x_k = r_k on the free DOFs
    Px = port.apply(lp.X.T.to(C128), k0)
    assert float((Px[:, free] - lp.R().T[:, free]).abs().max()) <= 1e-10 * float(lp.R().abs().max())
    # complex symmetric
    F = C.random_complex(6, lp.V.n_dofs)
    lhs = (E[0].to(C128) * port.apply(F, k0)).sum()
    rhs = (F.to(C128) * port.apply(E[0], k0)).sum()
    assert abs(complex(lhs - rhs)) <= 1e-11 * abs(complex(lhs))
    # passive on fields vanishing on the port's Dirichlet DOFs (lossless real modes, Im gamma_r >= 0: 16.4)
    for s in range(5):
        Es = C.random_complex(10 + s, lp.V.n_dofs) * free
        q = complex((Es.conj() * port.apply(Es, k0)).sum())
        assert q.imag >= -1e-12 * float((Es.abs() ** 2).sum()) * float(lp.R().abs().max()) ** 2 / abs(complex(Nk[0]))
    # source and amplitudes
    b = port.source(k0, torch.tensor([1.0, 0.5j, -2.0], dtype=C128))
    want = 2 * lp.R() @ torch.tensor([1.0, 0.5j, -2.0], dtype=C128)
    assert float((b - want).abs().max()) <= 1e-12 * float(want.abs().max())
    t = port.amplitudes(E)
    want_t = (E.to(C128)[:, free] @ lp.R()[free]) / Nk
    assert float((t - want_t).abs().max()) <= 1e-12 * float(want_t.abs().max())


# ======================================================================================
# PortSystem (16.7, 17.5)
# ======================================================================================
def _two_ports(vol, mesh, k0, eps, k, K, remainder=0.0, K2=None, facets=("port1", "port2")):
    m1 = C.port_modes(mesh, facets[0], k0, eps=eps, n_modes=K, degree=k)
    m2 = C.port_modes(mesh, facets[1], k0, eps=eps, n_modes=K if K2 is None else K2, degree=k)
    return (C.MMWP(vol, facets[0], m1, remainder=remainder), C.MMWP(vol, facets[1], m2, remainder=remainder), m1, m2)


def _my_sparams(st, ports_modes, k0, remainders=(0.0, 0.0)):
    """My explicit-operator solve for 8b ports given as (port, modes) with my projections."""
    entries, infos = [], []
    for (port, md), gr in zip(ports_modes, remainders):
        tr = PM.PortTrace(st.V, port.facets.cpu(), int(md.quadrature_order))
        X = C.mode_vectors(md, tr)
        R = port.columns.detach().cpu().to(C128)
        Nk = torch.diagonal(X.T @ R)
        entries.append(PM.port_8b_dict(X.numpy(), R.numpy(), Nk.numpy(), tr, complex(gr)))
        infos.append((tr, X, R, Nk))
    S, E = PM.port_sparams(st.S, st.M, k0, st.pec.numpy(), entries)
    return S, E, infos


@needs_8b
@pytest.mark.parametrize("k, n, K", [(1, 2, 7), (2, 2, 5)])
def test_straight_loaded_guide_is_reciprocal_and_lossless(k, n, K):
    # catches (15.3, 16.3, 16.7, 17.5): the bordered corner (-s^2 N), columns s r_k, sparameter norms (sqrt N, not
    # sqrt gamma), a split conjugate pair (degree 1 lists the complex pairs whole: K = 7), against my explicit solve;
    # reciprocity and unitarity of the propagating block to round-off (lossless)
    st = C.volume("straight-loaded-%d" % n, lambda: C.straight_loaded(n), k)
    p1, p2, m1, m2 = _two_ports(st.vol, st.mesh, C.LK0, st.eps, k, K)
    assert C.count(m1) == C.count(m2) == K
    system = C.PS(st.S, [p1, p2])
    assert system.n_border == 2 * K and len(system.border) == 2 * K
    Sp = system.sparameters(st.A(C.LK0), C.LK0, C.system_solve(system, st.pec)).detach().cpu().numpy()
    prop = system.propagating(C.LK0).cpu().numpy()
    assert prop.tolist() == C.propagating(m1).tolist() + C.propagating(m2).tolist()
    Sr, _, _ = _my_sparams(st, [(p1, m1), (p2, m2)], C.LK0)
    recip = np.abs(Sp - Sp.T).max()
    unit = PM.unitarity_defect(Sp, prop)
    s11 = np.abs(np.diag(Sp)[np.nonzero(prop)[0]]).max()
    print("[measure] straight loaded degree %d: |S - mine| %.1e, reciprocity %.1e, unitarity %.1e, max |S_ii| "
          "(propagating) %.2e" % (k, np.abs(Sp - Sr).max(), recip, unit, s11))
    assert np.abs(Sp - Sr).max() <= 1e-10
    assert recip <= 1e-12 and unit <= 1e-12
    assert s11 <= {1: 0.3, 2: 0.05}[k]


@needs_8b
def test_straight_rod_guide_with_a_backward_wave_is_lossless():
    # catches (16.3, 17.3): a backward wave terminated with Im N < 0 (an active port: the propagating block is not
    # unitary), a complex pair cut or mis-terminated; the rod guide of test_port_modes (modes 0, 3 forward, 4 backward,
    # 1-2 a complex pair), both ports listing modes 0..4
    from .test_port_modes import ROD
    a, n, s, eps_r = ROD["a"], ROD["n"], ROD["cells"], ROD["eps"]
    k0 = ROD["kr"] * math.pi / a
    xs = PM.grid(0, a, n)
    lo, hi = xs[(n - s) // 2], xs[(n - s) // 2 + s]

    def build():
        mesh = PM.box(xs, xs, PM.grid(0, 4 * a / n, 4))
        eps = torch.where(PM.cells_where(mesh, lambda x, y, z: (x > lo) & (x < hi) & (y > lo) & (y < hi)), eps_r,
                          1.0).to(DT)
        return mesh, eps
    st = C.volume("rod", build, 1)
    p1, p2, m1, m2 = _two_ports(st.vol, st.mesh, k0, st.eps, 1, 5)
    system = C.PS(st.S, [p1, p2])
    Sp = system.sparameters(st.A(k0), k0, C.system_solve(system, st.pec)).detach().cpu().numpy()
    prop = system.propagating(k0).cpu().numpy()
    assert prop.tolist() == [True, False, False, True, True] * 2
    unit = PM.unitarity_defect(Sp, prop)
    print("[measure] rod guide: reciprocity %.1e, unitarity %.1e, |S| max %.3f" % (
        np.abs(Sp - Sp.T).max(), unit, np.abs(Sp[np.ix_(prop, prop)]).max()))
    assert np.abs(Sp - Sp.T).max() <= 1e-11 and unit <= 1e-11


#: the E-plane step: port 1 on the empty side (TE10 only, 2 cm from the step: TE11 / TM11 decay by e^-5.6), port 2 on
#: the loaded side listing LSM10, LSE01, LSM20, LSE11, LSM11 (LSE11 and LSM11 are barely evanescent and must be
#: listed); degree 2 on 2n x n cells (degree-1 meshes put LSE11 / LSM11 into a complex pair near its exceptional
#: point, where the 1e-10 biorthogonality check of 15.2 fails: reported)
STEP = dict(L1=0.02, L2=0.015, K1=1, K2=5)


def _step_system(n, k=2, mixed=False):
    st = C.volume("step-%d" % n, lambda: C.step_guide(n, STEP["L1"], STEP["L2"]), k)
    m2 = C.port_modes(st.mesh, "port2", C.LK0, eps=st.eps, n_modes=STEP["K2"], degree=k)
    p2 = C.MMWP(st.vol, "port2", m2)
    if mixed:
        modes = C.api("rectangular_modes")((0.0, 0.0, -STEP["L1"]), (C.LA, 0.0, 0.0), (0.0, C.LB, 0.0), 1)
        p1 = C.MMWP(st.vol, "port1", modes, dirichlet="pec")
        m1 = None
    else:
        m1 = C.port_modes(st.mesh, "port1", C.LK0, eps=st.eps, n_modes=STEP["K1"], degree=k)
        p1 = C.MMWP(st.vol, "port1", m1)
    system = C.PS(st.S, [p1, p2])
    Sp = system.sparameters(st.A(C.LK0), C.LK0, C.system_solve(system, st.pec)).detach().cpu().numpy()
    prop = system.propagating(C.LK0).cpu().numpy()
    return st, system, Sp, prop, (p1, m1), (p2, m2)


@needs_8b
def test_the_e_plane_step_against_my_mode_matching():
    # catches (15.3, 16.11, 17.8): anything that makes the hybrid port term wrong at O(1) (g -> gamma e, r without
    # e_z, Loewdin on the modes, the extra 1/lambda in e_z, sqrt(gamma) norms): the step's S11 (TE10), S21 (TE10 ->
    # LSM10, up to the sign of the mode profiles) and S22 (LSM10) against my mode matching, converging with h;
    # reciprocity and unitarity to round-off
    Smm, info = LM.step_sparameters(C.LOADED, C.LK0, STEP["L1"], STEP["L2"], 160)
    assert info["left_labels"] == ["TE10"] and info["right_labels"] == ["LSM10"]
    errs = []
    for n in (2, 4):
        st, system, Sp, prop, (p1, _), (p2, m2) = _step_system(n)
        j = p1.n_modes
        e = [abs(Sp[0, 0] - Smm[0, 0]), min(abs(Sp[j, 0] - Smm[1, 0]), abs(Sp[j, 0] + Smm[1, 0])),
             abs(Sp[j, j] - Smm[1, 1])]
        errs.append(e)
        print("[measure] step degree 2 n %d: S11 %s S21 %s S22 %s | errors %s, reciprocity %.1e, unitarity %.1e" % (
            n, Sp[0, 0], Sp[j, 0], Sp[j, j], np.array2string(np.array(e), precision=3, floatmode="maxprec_equal",
                                                             formatter={"float": lambda v: "%.2e" % v}),
            np.abs(Sp - Sp.T).max(),
            PM.unitarity_defect(Sp, prop)))
        assert np.abs(Sp - Sp.T).max() <= 1e-11 and PM.unitarity_defect(Sp, prop) <= 1e-11
    errs = np.array(errs)
    # job 4095826: n = 2: 4.0e-3 1.5e-2 1.3e-2; n = 4: 5.9e-4 4.0e-4 4.0e-4 (my mode matching: 3e-6)
    assert (errs[1] < 0.5 * errs[0]).all()
    assert errs[1].max() <= 1.5e-3


@needs_8b
def test_mixed_8a_and_8b_ports():
    # catches (16.7, 17.5): per-port corner blocks and norms in one system (8a: diagonal corner, norms gamma; 8b:
    # norms N): reciprocity and unitarity to round-off, against my explicit solve with my 8a and 8b references, and
    # close to the all-8b system (the 8a port's TE10 is the projected analytic profile: O(h^{2k}) apart)
    st, system, Sp, prop, (p1, _), (p2, m2) = _step_system(2, mixed=True)
    print("[measure] mixed 8a / 8b: reciprocity %.1e, unitarity %.1e" % (np.abs(Sp - Sp.T).max(),
                                                                        PM.unitarity_defect(Sp, prop)))
    assert np.abs(Sp - Sp.T).max() <= 1e-11 and PM.unitarity_defect(Sp, prop) <= 1e-11
    f1 = PM.side_facets(st.mesh, "port1")
    ref8a = MR.PortRef(st.V, f1, [MR.te_profile(1, 0, (0.0, 0.0, -STEP["L1"]), (C.LA, 0.0, 0.0), (0.0, C.LB, 0.0))],
                       dirichlet=st.pec)
    g8a = [MR.gamma_of("TE", C.LK0, math.pi / C.LA)]
    tr2 = PM.PortTrace(st.V, p2.facets.cpu(), int(m2.quadrature_order))
    X2 = C.mode_vectors(m2, tr2)
    R2 = p2.columns.detach().cpu().to(C128)
    N2 = torch.diagonal(X2.T @ R2)
    Sr, _ = PM.port_sparams(st.S, st.M, C.LK0, st.pec.numpy(),
                            [PM.port_8a_dict(ref8a, g8a), PM.port_8b_dict(X2.numpy(), R2.numpy(), N2.numpy(), tr2)])
    assert np.abs(Sp - Sr).max() <= 1e-10
    _, _, S8b, _, _, _ = _step_system(2)
    j = 1
    d = max(abs(Sp[0, 0] - S8b[0, 0]), abs(abs(Sp[j, 0]) - abs(S8b[j, 0])), abs(Sp[j, j] - S8b[j, j]))
    print("[measure] mixed vs all-8b: %.2e" % d)
    assert d <= 1e-3                                                    # job 4095780: 6.7e-5


@needs_8b
@pytest.mark.parametrize("remainder", ["first", 0.3 + 2.0j])
def test_a_nonzero_remainder_in_the_system(remainder):
    # catches (15.4, 16.4, 17.4, 17.5): the 2K border (columns gamma_r C, R; corner [[N + gamma_r G, N], [N, 0]],
    # equilibrated), a diagonal corner instead of the block, border entries; against my explicit oblique-projection
    # solve; the passivity identity of 16.4 for lossless real modes
    k, n, K = 2, 2, 3
    st = C.volume("straight-loaded-%d" % n, lambda: C.straight_loaded(n), k)
    p1, p2, m1, m2 = _two_ports(st.vol, st.mesh, C.LK0, st.eps, k, K, remainder=remainder)
    system = C.PS(st.S, [p1, p2])
    assert system.n_border == 4 * K and len(system.border) == 4 * K
    for p in (0, 1):
        entries = [e for e in system.border if e[0] == p]
        assert len(entries) == 2 * K
        assert sorted(e[1] for e in entries) == sorted(list(range(K)) * 2)
        if all(len(e) > 2 for e in entries):
            assert sorted(e[2] for e in entries) == [0] * K + [1] * K
    Sp = system.sparameters(st.A(C.LK0), C.LK0, C.system_solve(system, st.pec)).detach().cpu().numpy()
    grs = [complex(p.remainder_gamma(C.LK0)) for p in (p1, p2)]
    Sr, E, infos = _my_sparams(st, [(p1, m1), (p2, m2)], C.LK0, grs)
    print("[measure] remainder %r: |S - mine| %.1e reciprocity %.1e" % (remainder, np.abs(Sp - Sr).max(),
                                                                      np.abs(Sp - Sp.T).max()))
    assert np.abs(Sp - Sr).max() <= 1e-10
    assert np.abs(Sp - Sp.T).max() <= 1e-11
    prop = system.propagating(C.LK0).cpu().numpy()
    assert prop.all()
    # 16.4: 1 - sum_q |S_qp|^2 = sum_q Im(gamma_r,q) ||E_q - X_q t_q||_T^2 / (Im N_p) for unit drive p
    for p in range(2 * K):
        loss = 1 - float((np.abs(Sp[:, p]) ** 2).sum())
        rhs = 0.0
        for q, (tr, X, R, Nk) in enumerate(infos):
            Eq = torch.from_numpy(E[:, p])
            t = (Eq[tr.idx] @ R[tr.idx]) / Nk
            d = Eq[tr.idx] - X[tr.idx] @ t
            rhs += grs[q].imag * float((d.conj() @ tr.T.to(C128) @ d).real)
        Np = infos[p // K][3][p % K]
        rhs /= float(Np.imag)
        assert loss >= -1e-12
        assert abs(loss - rhs) <= 1e-10, (p, loss, rhs)


@needs_8b
@pytest.mark.parametrize("remainder", ["first", 0.3 + 2.0j, "zero-tensor"])
def test_the_bordered_matrix_has_the_port_term_as_schur_complement(remainder):
    # catches (15.4, 16.4, 17.4, 17.5): a corner other than [[N + gamma_r G, N], [N, 0]] (diagonal G, a wrong
    # equilibration that breaks the identity), the corner singular at gamma_r = 0 (a 0-d tensor remainder 0 uses the
    # 2K form), apply not equal to the Schur complement of the bordered matrix
    k, n, K = 1, 2, 3
    st = C.volume("short-loaded-%d" % n, lambda: C.straight_loaded(n, length=0.005), k)
    rem = torch.tensor(0.0 + 0.0j, dtype=C128, requires_grad=True) if remainder == "zero-tensor" else remainder
    m1 = C.port_modes(st.mesh, "port1", C.LK0, eps=st.eps, n_modes=K, degree=k)
    p1 = C.MMWP(st.vol, "port1", m1, remainder=rem)
    system = C.PS(st.S, [p1])
    assert system.n_border == 2 * K
    A = C.dense_of(system.matrix(st.A(C.LK0), C.LK0))
    N = st.N
    Avv, Avb, Abv, Abb = A[:N, :N], A[:N, N:], A[N:, :N], A[N:, N:]
    schur = Avv - Avb @ np.linalg.solve(Abb, Abv)
    vol = C.dense_of(st.A(C.LK0))
    port_part = schur - vol
    eye = torch.eye(N, dtype=C128)
    applied = p1.apply(eye, C.LK0).detach().cpu().numpy().T                 # column j = P e_j
    print("[measure] Schur complement vs apply (%s): %.1e" % (remainder, np.abs(port_part - applied).max() /
                                                               np.abs(applied).max()))
    assert np.abs(port_part - applied).max() <= 1e-10 * np.abs(applied).max()
    assert np.abs(A - A.T).max() <= 1e-12 * np.abs(A).max()


# ======================================================================================
# sweeps: set_modes, the layout, a crossing at the truncation (15.7, 16.6, 16.8)
# ======================================================================================
@needs_8b
def test_a_sweep_with_set_modes_keeps_one_condenser():
    # catches (15.7, 16.7, 16.8): set_modes changing the border layout (a Condenser built at the first frequency
    # refuses later matrices), stale columns or norms after set_modes, a generation not bumped
    from tensormesh import Condenser
    k, n, K = 1, 2, 3
    st = C.volume("straight-loaded-%d" % n, lambda: C.straight_loaded(n), k)
    freqs = (10e9, 10.5e9, 11e9)
    p1, p2, m1, m2 = _two_ports(st.vol, st.mesh, PM.k0_of(freqs[0]), st.eps, k, K, remainder="first")
    system = C.PS(st.S, [p1, p2])
    cond = Condenser(system.mask(st.pec))

    def solve(A, B):
        A_, B_ = cond(A, B)
        return cond.recover(A_.solve(B_))
    for f in freqs:
        k0 = PM.k0_of(f)
        if f != freqs[0]:
            p1.set_modes(C.port_modes(st.mesh, "port1", k0, eps=st.eps, n_modes=K, degree=k))
            p2.set_modes(C.port_modes(st.mesh, "port2", k0, eps=st.eps, n_modes=K, degree=k))
        Sp = system.sparameters(st.A(k0), k0, solve).detach().cpu().numpy()
        q1, q2, _, _ = _two_ports(st.vol, st.mesh, k0, st.eps, k, K, remainder="first")
        fresh = C.PS(st.S, [q1, q2])
        Sf = fresh.sparameters(st.A(k0), k0, C.system_solve(fresh, st.pec)).detach().cpu().numpy()
        assert np.abs(Sp - Sf).max() <= 1e-9, f


#: the square guide (2 cm, 8 x 8 cells, degree 1) with a dielectric corner block eps_r = 4 in x, y < a/2 (symmetric
#: under x <-> y like the Kuhn mesh): modes 2 and 3 cross exactly at K0_CROSS (my dense reference: relative gap
#: 5.9e-11 there, 1.2e-3 at +-1 %, job 4095737); n_modes = 3 lands on the crossing
K0_CROSS = 438.6146258336667


def _cross_layer():
    a = 0.02
    mesh = C.square_layer(8)
    eps = torch.where(PM.cells_where(mesh, lambda x, y, z: (x < a / 2) & (y < a / 2)), 4.0, 1.0).to(DT)
    return mesh, eps


@needs_8b
def test_a_crossing_at_the_truncation_changes_the_count_and_set_modes_refuses():
    # catches (16.6): padding or silently cutting at a crossing, set_modes accepting another count, an error that
    # does not name the frequency (k0) and the remedy (n_modes); set_modes type errors and rollback
    mesh, eps = _cross_layer()
    facets = PM.side_facets(mesh, "port1")
    k_off = K0_CROSS * (1 - 1e-2)
    for kk, gap_min, gap_max in ((K0_CROSS, 0.0, 1e-9), (k_off, 1e-4, 1.0)):
        ref = PM.DenseModes(mesh, facets, kk, degree=1, eps_cell=eps)
        g = abs(ref.beta2[2] - ref.beta2[3]) / max(abs(ref.beta2[2]), kk ** 2)
        assert gap_min <= g <= gap_max, "control: the crossing (%.2e)" % g
    md_off = C.port_modes(mesh, "port1", k_off, eps=eps, n_modes=3)
    md_at = C.port_modes(mesh, "port1", K0_CROSS, eps=eps, n_modes=3)
    assert C.count(md_off) == 3 and C.count(md_at) == 4
    V = C.FS(mesh, "N1curl", 1)
    vol = PR.volume(V, None)[0]
    port = C.MMWP(vol, "port1", md_off)
    with pytest.raises(ValueError) as info:
        port.set_modes(md_at)
    message = str(info.value)
    assert "n_modes" in message and C.names_k0(message, K0_CROSS), message
    port.gamma(k_off)                                                       # rolled back
    port.set_modes(C.port_modes(mesh, "port1", K0_CROSS * (1 + 1e-2), eps=eps, n_modes=3))
    port.gamma(K0_CROSS * (1 + 1e-2))
    with pytest.raises(TypeError):
        port.set_modes([md_off])
    modes8a = C.api("rectangular_modes")((0, 0, 0), (0.02, 0, 0), (0, 0.02, 0), 1)
    p8a = C.MMWP(vol, "port1", modes8a, dirichlet="pec")
    with pytest.raises(TypeError):
        p8a.set_modes(md_off)
    with pytest.raises(ValueError):                                         # other facets
        port.set_modes(C.port_modes(mesh, "port2", K0_CROSS * (1 + 1e-2), eps=eps, n_modes=3))
    with pytest.raises(ValueError):                                         # other Dirichlet DOFs
        port.set_modes(C.port_modes(mesh, "port1", K0_CROSS * (1 + 1e-2), eps=eps, n_modes=3, natural="xmax"))
