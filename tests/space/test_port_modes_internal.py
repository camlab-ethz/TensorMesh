"""Tests of the numerical port modes of unit 8b: ``port_modes``, ``PortModes``, ``MultiModeWavePort`` on them and
``PortSystem`` with per-port corner blocks.

Small connectivity-built guides (``structured_box``, and criss-cross cross-sections extruded into tetrahedra for
D4-symmetric ports with exactly degenerate modes), float64 on the CPU. References: the analytic admittances of
``TE`` / ``TM`` / ``TEM`` modes (exact for the Rayleigh admittances of the discrete modes), the 8a port with analytic
profiles, dense Schur complements of the bordered matrix, and finite differences for the gradients.
"""
import itertools
import math
import warnings

import meshio
import numpy as np
import pytest
import scipy.sparse
import torch

import tensormesh.space.ports as ports_module
from tensormesh import Condenser, Mesh
from tensormesh.mesh import plane_facets, structured_box
from tensormesh.space import (CurlCurl, FunctionSpace, MultiModeWavePort, PortModes, PortSystem, TimeHarmonicMaxwell,
                              VectorMass, port_modes, rectangular_modes)
from tensormesh.space.port_modes import _Spectrum, _takagi

K0 = 250.0
WALLS = ["xmin", "xmax", "ymin", "ymax"]


# ---------------------------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------------------------
def criss_cross(nx, ny, a, b, hole=None):
    """2-D points and triangles: each cell of an ``nx x ny`` grid of ``[0, a] x [0, b]`` cut by both diagonals."""
    xs, ys = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1)
    index, points, triangles = {}, [], []
    for i, j in itertools.product(range(nx + 1), range(ny + 1)):
        index[i, j] = len(points)
        points.append((xs[i], ys[j]))
    for i, j in itertools.product(range(nx), range(ny)):
        if hole is not None and hole[0] <= i < hole[1] and hole[2] <= j < hole[3]:
            continue
        c = len(points)
        points.append(((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2))
        v00, v10, v11, v01 = index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]
        triangles += [(v00, v10, c), (v10, v11, c), (v11, v01, c), (v01, v00, c)]
    points, triangles = np.array(points), np.array(triangles)
    used = np.unique(triangles)
    renumber = np.full(points.shape[0], -1)
    renumber[used] = np.arange(used.size)
    return points[used], renumber[triangles]


def prism(points2, triangles, L, nz=1):
    """The 2-D mesh extruded along z into tetrahedra (3 per prism, split by the global vertex order).

    Side sets ``zmin``, ``zmax`` and ``walls`` (every other boundary facet).
    """
    n = points2.shape[0]
    P = np.concatenate([np.c_[points2, np.full(n, z)] for z in np.linspace(0, L, nz + 1)])
    tets = []
    for layer in range(nz):
        o0, o1 = layer * n, (layer + 1) * n
        for t in triangles:
            a, b, c = sorted(int(v) for v in t)
            tets += [(a + o0, b + o0, c + o0, c + o1), (a + o0, b + o0, b + o1, c + o1),
                     (a + o0, a + o1, b + o1, c + o1)]
    tets = np.array(tets, dtype=np.int64)
    X = P[tets]
    flip = np.einsum("ij,ij->i", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), X[:, 3] - X[:, 0]) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    mesh = Mesh(meshio.Mesh(points=P, cells=[("tetra", tets)]))
    ent = mesh.entities
    boundary = ent.boundary_facets
    z = mesh.points[:, 2][ent.facets[boundary]]
    low, high = (z.abs() <= 1e-12 * L).all(1), ((z - L).abs() <= 1e-12 * L).all(1)
    cells, local = ent.facet_cells[boundary, 0], ent.facet_local[boundary, 0]
    for name, chosen in (("zmin", low), ("zmax", high), ("walls", ~(low | high))):
        mesh.register_side_set(name, {"tetra": torch.stack([cells[chosen], local[chosen]], 1)})
    return mesh


def centroids(mesh):
    return mesh.points[mesh.elements()].mean(1)


def lower_half(mesh, b, value):
    return torch.where(centroids(mesh)[:, 1] < b / 2, value, 1.0)


def volume(mesh, eps=None, degree=1):
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", degree)})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, element_data={"c": torch.ones(mesh.elements().shape[0]) if eps is None else eps})
    pec = vol.layout.boundary_mask("E", selector=WALLS[0])
    for name in WALLS[1:]:
        pec = pec | vol.layout.boundary_mask("E", selector=name)
    return vol, S, M, pec


def solver(cond):
    def solve(A, B):
        A_, B_ = cond(A, B)
        return cond.recover(A_.solve(B_))
    return solve


def dense(A):
    v, r, c = A.values.detach().numpy(), A.row_indices.numpy(), A.col_indices.numpy()
    return scipy.sparse.coo_matrix((v, (r, c)), shape=tuple(A.shape)).toarray()


def biorthogonality(modes):
    X, R, N = modes.vectors, modes.functionals, modes.norms
    a = N.abs().sqrt()
    off = ((X.T @ R).abs() / (a[:, None] * a[None, :])).fill_diagonal_(0)
    return float(off.max())


def section_gram(modes):
    """``Xᵀ T X`` from the 2-D fields, normalised off-diagonal maximum."""
    ev = modes.space_t.evaluator(modes.quadrature_order)
    values = ev.value(modes.e_t)
    G = torch.einsum("eq,keqd,leqd->kl", ev.JxW.to(values.dtype), values, values)
    d = torch.diagonal(G).abs().sqrt()
    return G, float((G.abs() / (d[:, None] * d[None, :])).fill_diagonal_(0).max())


def unitarity(S, propagating):
    idx = torch.nonzero(propagating).reshape(-1)
    block = S[idx][:, idx]
    return float((block.conj().T @ block - torch.eye(len(idx), dtype=block.dtype)).abs().max())


_GUIDES = {}


def guide(a, b, L, cells):
    key = (a, b, L, cells)
    if key not in _GUIDES:
        _GUIDES[key] = structured_box((0, 0, 0), (a, b, L), cells=cells)
    return _GUIDES[key]


# ---------------------------------------------------------------------------------------------
# port_modes: modes of homogeneous and inhomogeneous cross-sections
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("degree, cells", [(1, (8, 4, 1)), (2, (4, 2, 1))])
def test_rectangle_rayleigh_admittances_are_exact(degree, cells):
    a, b = 0.02, 0.009
    modes = port_modes(guide(a, b, 0.004, cells), "zmin", K0, n_modes=5, degree=degree)
    assert isinstance(modes, PortModes) and modes.n_modes == 5 and modes.n_requested == 5
    assert modes.kinds == ("TE", "TE", "TE", "TE", "TM")                  # TE10, TE20, TE01, TE11, TM11
    beta = modes.beta
    for k, kind in enumerate(modes.kinds):
        exact = 1j * beta[k] if kind == "TE" else 1j * K0 ** 2 / beta[k]
        assert abs(complex(modes.gamma[k] - exact)) <= 1e-10 * abs(complex(exact))
    assert complex(beta[0]).real > 0 and complex(beta[0]).imag == 0     # TE10 propagates, beta > 0
    assert all(complex(v).real == 0 and complex(v).imag < 0 for v in beta[1:].tolist())   # evanescent: -i alpha
    assert modes.propagating.tolist() == [True, False, False, False, False]
    kc2 = [(math.pi / a) ** 2, (2 * math.pi / a) ** 2, (math.pi / b) ** 2]
    for k in range(3):                                                    # coarse meshes: within 6 % of k0²
        assert abs(complex(beta[k] ** 2) - (K0 ** 2 - kc2[k])) <= 6e-2 * K0 ** 2
    assert biorthogonality(modes) <= 1e-12
    assert section_gram(modes)[1] <= 1e-12                                 # TE/TM modes: Xᵀ T X diagonal
    assert modes.profile(0).dtype == torch.float64                        # real modes: real profiles


def test_rectangle_eigenvalue_rates():
    a, b = 0.02, 0.009
    exact = K0 ** 2 - (math.pi / a) ** 2
    for degree, coarse, fine, rate in ((1, (8, 4, 1), (16, 8, 1), 4.0), (2, (4, 2, 1), (8, 4, 1), 16.0)):
        errors = [abs(float(port_modes(guide(a, b, 0.004, cells), "zmin", K0, n_modes=1, degree=degree).beta[0].real
                            ** 2) - exact) for cells in (coarse, fine)]
        assert errors[0] / errors[1] == pytest.approx(rate, rel=0.25)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_trace_identification(degree):
    a, b = 0.02, 0.009
    mesh = guide(a, b, 0.004, (2, 1, 1))
    modes = port_modes(mesh, "zmin", K0, n_modes=3, degree=degree)
    trace = FunctionSpace(mesh, "N1curl", degree).trace(modes.facets, modes.quadrature_order)
    value = trace.value(modes.vectors.T, "minus")
    tangent = value - (value * trace.normal).sum(-1, keepdim=True) * trace.normal
    profiles = torch.stack([modes.profile(k).to(tangent.dtype) for k in range(3)])
    assert float((tangent - profiles).abs().max()) <= 1e-12 * float(profiles.abs().max())
    assert biorthogonality(modes) <= 1e-12
    dirichlet = modes.dirichlet
    assert not bool(dirichlet[modes.free_dofs].any())


def test_bottom_half_loaded_guide_is_hybrid_and_biorthogonal():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (8, 4, 1))
    modes = port_modes(mesh, "zmin", K0, eps=lower_half(mesh, b, 4.0), n_modes=4)
    assert modes.kinds[0] == "hybrid"
    assert biorthogonality(modes) <= 1e-12
    _, off = section_gram(modes)
    assert off > 0.05                                                     # genuinely not L²-orthogonal
    N = modes.norms
    assert bool((N.real.abs() <= 1e-12 * N.abs()).all()) and bool((N.imag > 0).all())   # lossless, forward
    g = modes.admittance_profile(0)
    assert g.is_complex() and float(g.real.abs().max()) == 0.0            # purely imaginary for beta² > 0
    e = modes.profile(0)
    ratio = (g.imag * e).sum(-1) / (e * e).sum(-1).clamp_min(1e-300)
    assert float(ratio.max() - ratio.min()) > 1e-2 * float(ratio.abs().max())    # g not parallel to e (hybrid)


def test_lossy_and_complex_dtype_lossless():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (8, 4, 1))
    real = port_modes(mesh, "zmin", K0, eps=lower_half(mesh, b, 4.0), n_modes=3)
    as_complex = port_modes(mesh, "zmin", K0, eps=lower_half(mesh, b, 4.0).to(torch.complex128), n_modes=3)
    assert torch.allclose(as_complex.beta, real.beta, rtol=1e-12, atol=0)
    assert as_complex.propagating.tolist() == real.propagating.tolist() == [True] * 3
    lossy = port_modes(mesh, "zmin", K0, eps=torch.where(centroids(mesh)[:, 1] < b / 2, 4.0 - 0.5j, 1.0 + 0j),
                       n_modes=3)
    assert bool((lossy.beta.imag < 0).all()) and bool((lossy.beta.real > 0).all())
    assert bool(lossy.propagating.all())                                 # Re β² > 0 (§18.5)
    assert biorthogonality(lossy) <= 1e-12
    assert lossy.profile(0).is_complex()


def test_d4_square_cluster_is_diagonalised():
    """Criss-cross square: TE10 and TE01 exactly degenerate; the real cluster pencil keeps them TE and T-orthogonal."""
    a = 0.02
    mesh = prism(*criss_cross(4, 4, a, a), 0.004)
    modes = port_modes(mesh, "zmin", K0, n_modes=1)                       # extended over the cluster
    assert modes.n_requested == 1 and modes.n_modes == 2 and modes.clusters == ((0, 1),)
    assert modes.kinds == ("TE", "TE")
    assert biorthogonality(modes) <= 1e-12
    assert section_gram(modes)[1] <= 1e-12
    assert abs(complex(modes.beta[0] - modes.beta[1])) == 0               # one beta for the cluster
    with pytest.raises(ValueError, match="degenerate clusters"):
        port_modes(mesh, "zmin", torch.tensor(K0, dtype=torch.float64, requires_grad=True), n_modes=1)


def test_lossless_cluster_in_a_complex_dtype_takes_the_real_path():
    """A cluster of real modes of lossless materials given in a complex dtype (eps = 1 + 0j) takes a real basis
    of span(Re U, Im U) and the real cluster pencil (§19.1): real, power-normalised modes, a unitary S (Takagi's
    complex basis gave 1.1e-5)."""
    a, L = 0.02, 0.012
    mesh = prism(*criss_cross(4, 4, a, a), L, nz=6)
    eps = torch.ones(mesh.elements().shape[0], dtype=torch.complex128)
    with torch.no_grad():
        m1, m2 = (port_modes(mesh, side, K0, eps=eps, n_modes=2) for side in ("zmin", "zmax"))
        real = port_modes(mesh, "zmin", K0, n_modes=2)
    assert m1.clusters == real.clusters == ((0, 1),) and m1.kinds == ("TE", "TE")
    assert m1.profile(0).is_complex() and real.profile(0).dtype == torch.float64     # complex dtype: complex outputs
    assert float(m1.vectors.imag.abs().max()) == 0.0                     # but a real basis of the cluster
    assert torch.allclose(m1.beta, real.beta, rtol=1e-12, atol=0) and m1.biorthogonality <= 1e-12
    assert float(m1.norms.real.abs().max()) <= 1e-12 * float(m1.norms.abs().max())   # N_k = iβ x_kᵀ B x_k
    assert bool((m1.norms.imag > 0).all()) and m1.propagating.tolist() == [True, True]
    assert section_gram(m1)[1] <= 1e-12
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, element_data={"c": torch.ones(mesh.elements().shape[0])})
    system = PortSystem(S, [MultiModeWavePort(vol, "zmin", m1), MultiModeWavePort(vol, "zmax", m2)])
    cond = Condenser(system.mask(vol.layout.boundary_mask("E", selector="walls")))
    Sp = system.sparameters(S - K0 ** 2 * M, K0, solver(cond))
    assert float((Sp - Sp.T).abs().max()) <= 1e-12
    assert unitarity(Sp, system.propagating(K0)) <= 1e-12


def test_te_tm_cluster_in_a_complex_dtype_is_separated():
    """The tuned rectangle of the verifier (TE20 and TM11 coincide) with eps = 1 + 0j: the real cluster path keeps
    TE and TM apart (Takagi alone mixed them: Gemini's finding 2)."""
    from ._port_modes_reference import k0_of, layer_mesh
    from .test_port_modes import TE_TM_B
    mesh = layer_mesh(0.02, TE_TM_B, 6, 3)
    eps = torch.ones(mesh.elements().shape[0], dtype=torch.complex128)
    k0 = k0_of(30e9)
    modes = port_modes(mesh, "port1", k0, eps=eps, n_modes=4)
    real = port_modes(mesh, "port1", k0, n_modes=4)
    assert modes.clusters == real.clusters == ((3, 4),)
    assert sorted(modes.kinds[3:5]) == ["TE", "TM"] and modes.kinds == real.kinds
    assert float(modes.vectors[:, 3:5].imag.abs().max()) == 0.0 and section_gram(modes)[1] <= 1e-10
    assert torch.allclose(modes.beta, real.beta, rtol=1e-12, atol=0)
    exact = [1j * complex(modes.beta[k]) if modes.kinds[k] == "TE" else 1j * k0 ** 2 / complex(modes.beta[k])
             for k in (3, 4)]
    assert all(abs(complex(modes.gamma[k]) - g) <= 1e-8 * abs(g) for k, g in zip((3, 4), exact))


def test_nearly_degenerate_modes_use_the_whole_h():
    """a = 2b at degree 2: TE20/TE01 split by ~1e-7, reported by biorthogonality; the port stays exact (§18.1)."""
    a, b, L = 0.02, 0.01, 0.015
    mesh = guide(a, b, L, (6, 3, 3))
    modes = port_modes(mesh, "zmin", K0, n_modes=6, degree=2)
    assert abs(modes.biorthogonality - biorthogonality(modes)) <= 1e-12 and modes.biorthogonality <= 1e-6
    vol, S, M, pec = volume(mesh, degree=2)
    ports = [MultiModeWavePort(vol, side, port_modes(mesh, side, K0, n_modes=6, degree=2)) for side in ("zmin", "zmax")]
    system = PortSystem(S, ports)
    Sp = system.sparameters(S - K0 ** 2 * M, K0, solver(Condenser(system.mask(pec))))
    assert float((Sp - Sp.T).abs().max()) <= 1e-12
    assert unitarity(Sp, system.propagating(K0)) <= 1e-12
    E = torch.randn(system.n_dofs, dtype=torch.complex128, generator=torch.Generator().manual_seed(2))
    E[pec] = 0
    A = dense(system.matrix(S - K0 ** 2 * M, K0))
    n = system.n_dofs
    lhs = (A[:n, :n] - A[:n, n:] @ np.linalg.solve(A[n:, n:], A[n:, :n]) - dense(S - K0 ** 2 * M)) @ E.numpy()
    rhs = (ports[0].apply(E, K0) + ports[1].apply(E, K0)).numpy()
    assert np.abs(lhs - rhs).max() <= 1e-12 * np.abs(rhs).max()          # the dense corner −S H S
    x = torch.zeros(n, dtype=torch.complex128)
    x[:ports[0].modes.vectors.shape[0]] = ports[0].modes.vectors[:, 2]
    assert torch.allclose(ports[0].amplitudes(x), torch.eye(6, dtype=torch.complex128)[2], atol=1e-12)


def test_real_cluster_pencil_separates_te_and_tm():
    """A mixed basis of TE11 and TM11 (treated as one real cluster) is unmixed by the T-weighted symmetric pencil."""
    from tensormesh.space.port_modes import _diagonalise, _Pencil
    mesh = guide(0.02, 0.009, 0.004, (8, 4, 1))
    modes = port_modes(mesh, "zmin", K0, n_modes=5)
    assert modes.kinds[3:] == ("TE", "TM")
    one = torch.tensor(1.0, dtype=torch.float64)
    pencil = _Pencil(modes._section, modes._p2, torch.tensor(K0, dtype=torch.float64), one, one, False)
    _, Xz = pencil.reduced()
    pure = modes._X[:, 3:5].real.numpy()
    lam = -(modes.beta[3:5] ** 2).real.numpy()
    P = np.array([[1.0, 0.9], [0.3, 1.0]])
    lam_block = np.linalg.inv(P) @ np.diag(lam) @ P                       # X_t (pure P) = (pure P) lam_block
    T = pencil.T.numpy()
    X, _ = _diagonalise("real", (pure @ P).astype(np.complex128), lam_block.astype(np.complex128), Xz.numpy(),
                        pencil.Btt.numpy(), pencil.Btz.numpy(), T)
    X = X.real
    G = X.T @ T @ X
    assert abs(G[0, 1]) <= 1e-12 * math.sqrt(abs(G[0, 0] * G[1, 1]))
    cosine = np.abs(pure.T @ T @ X) / np.sqrt(np.outer(np.diag(pure.T @ T @ pure), np.diag(G)))
    assert np.sort(cosine.max(0)).tolist() == pytest.approx([1.0, 1.0], abs=1e-10)   # each a pure TE or TM mode


def test_magnetic_material_float32_and_inference_mode():
    a, b = 0.02, 0.009
    mesh = guide(a, b, 0.004, (8, 4, 1))
    modes = port_modes(mesh, "zmin", K0, mu=2.0, n_modes=5)
    for k, kind in enumerate(modes.kinds):
        beta = complex(modes.beta[k])
        exact = 1j * beta / 2.0 if kind == "TE" else 1j * K0 ** 2 / beta
        assert abs(complex(modes.gamma[k]) - exact) <= 1e-10 * abs(exact)
    single = structured_box((0, 0, 0), (a, b, 0.004), cells=(8, 4, 1)).to(torch.float32)
    low = port_modes(single, "zmin", K0, n_modes=2)
    assert low.beta.dtype == torch.complex64 and low.profile(0).dtype == torch.float32
    assert torch.allclose(low.beta.to(torch.complex128), port_modes(mesh, "zmin", K0, n_modes=2).beta, rtol=1e-5)
    with torch.inference_mode():
        frozen = port_modes(mesh, "zmin", K0, eps=lower_half(mesh, b, 4.0), n_modes=2)
    vol, S, M, pec = volume(mesh, lower_half(mesh, b, 4.0))
    k0 = torch.tensor(K0, dtype=torch.float64, requires_grad=True)
    port = MultiModeWavePort(vol, "zmin", frozen, remainder=lambda k: 1j * k)
    b_ = port.source(K0)
    assert b_.is_complex() and not b_.is_inference()
    port.remainder_gamma(k0).abs().backward()                             # other gradients still flow
    assert float(k0.grad) == pytest.approx(1.0)


def test_takagi_with_repeated_singular_values():
    gen = torch.Generator().manual_seed(3)
    Z = torch.randn(4, 4, dtype=torch.complex128, generator=gen)
    W0, _ = torch.linalg.qr(Z)
    s = torch.tensor([2.0, 2.0, 1.0, 1.0], dtype=torch.complex128)
    H = (W0 * s) @ W0.T
    W, sigma = _takagi(H.numpy())
    W = torch.from_numpy(W)
    assert float(((W * torch.from_numpy(sigma).to(W.dtype)) @ W.T - H).abs().max()) <= 1e-13
    assert float((W.conj().T @ W - torch.eye(4, dtype=W.dtype)).abs().max()) <= 1e-13
    V = W.conj()
    D = V.T @ H @ V
    assert float((D - torch.diag(torch.diagonal(D))).abs().max()) <= 1e-13


def test_listing_extends_over_clusters_and_conjugate_pairs():
    k2 = 1.0
    lam = -np.array([3.0, 2.0, 2.0 * (1 + 1e-12), 1.0 + 0.5j, 1.0 - 0.5j, -1.0], dtype=np.complex128)
    spectrum = _Spectrum(lam, True, k2, 2)                               # lands inside the cluster {1, 2}
    assert sorted(spectrum.listed) == [0, 1, 2]
    spectrum = _Spectrum(lam, True, k2, 4)                               # lands on a conjugate pair
    assert sorted(spectrum.listed) == [0, 1, 2, 3, 4]
    assert [len(unit) for unit in spectrum.units] == [1, 2, 1, 1]


def test_conjugate_pairs_near_the_real_axis_stay_pairs():
    """Gemini's finding 5: a conjugate pair with 1e-10 < |Im β²| / scale <= 5e-9 (within the cluster tolerance of
    each other) stays a pair of complex modes, never a real cluster; a double eigenvalue that LAPACK splits into a
    nearly real pair still is one. A cluster of a complex matrix is real for lossless materials only (§19.1)."""
    pair = _Spectrum(-np.array([1.0 + 2e-9j, 1.0 - 2e-9j]), True, 1.0, 2)
    assert pair.is_real.tolist() == [False, False]
    assert sorted(map(tuple, pair.units)) == [(0,), (1,)]
    assert [pair.kind(u) for u in pair.units] == ["simple", "simple"]
    assert pair.partner_unit(pair.units[0]) == 1 and pair.partner_unit(pair.units[1]) == 0
    split = _Spectrum(-np.array([1.0 + 2e-11j, 1.0 - 2e-11j]), True, 1.0, 2)
    assert split.units == [[0, 1]] and split.kind([0, 1]) == "real"
    mixed = _Spectrum(-np.array([1.0, 1.0 + 3e-9, 1.0 + 2e-9j, 1.0 - 2e-9j]), True, 1.0, 4)
    assert sorted(len(u) for u in mixed.units) == [1, 1, 2]              # the real pair a cluster, not the complex
    assert [mixed.kind(u) for u in mixed.units if len(u) == 2] == ["real"]
    lam = -np.array([1.0 + 1e-17j, 1.0 + 3e-9 - 1e-17j])
    assert _Spectrum(lam, False, 1.0, 2, lossless=True).kind([0, 1]) == "real"
    assert _Spectrum(lam, False, 1.0, 2, lossless=False).kind([0, 1]) == "complex"


def test_lossy_modes_in_one_half_plane_cluster():
    """Gemini's second round, finding 2: for lossy materials REAL_RTOL no longer cuts through modes below the real
    axis (job 4096440, before the fix: TE10/TE01 of a square at Im β² = −0.73e-10 and −1.10e-10 k0², 3.8e-11 k0²
    apart, were split, n_modes = 1 cut them, and gradients were not refused). Real materials keep the side rule."""
    lossy = _Spectrum(-np.array([0.5 - 0.9e-10j, 0.5 - 1.1e-10j]), False, 1.0, 1, lossless=False)
    assert lossy.is_real.tolist() == [True, False]
    assert lossy.units == [[0, 1]] and lossy.kind([0, 1]) == "complex"
    pair = _Spectrum(-np.array([1.0 + 2e-9j, 1.0 - 2e-9j]), False, 1.0, 2, lossless=True)
    assert sorted(map(tuple, pair.units)) == [(0,), (1,)]
    a = 0.02
    mesh = prism(*criss_cross(4, 4, a, a), 0.004)
    middle = (centroids(mesh)[:, 0] - a / 2).abs() < a / 4
    eps = torch.where(middle, torch.tensor(1.0 - 0.5e-10j, dtype=torch.complex128),
                      torch.tensor(1.0 - 1.7e-10j, dtype=torch.complex128))
    modes = port_modes(mesh, "zmin", K0, eps=eps, n_modes=1)
    assert modes.n_modes == 2 and modes.clusters == ((0, 1),)
    b2 = modes.beta ** 2 / K0 ** 2
    assert float(b2[0].imag) < 0 and float(b2[1].imag) < 0 and float((b2[0] - b2[1]).abs()) <= 1e-8
    with pytest.raises(ValueError, match="degenerate clusters"):
        port_modes(mesh, "zmin", K0, eps=eps.clone().requires_grad_(True), n_modes=1)


def test_real_span_refuses_a_defective_cluster():
    """Gemini's second round, finding 1: in a complex dtype the orthonormal basis of span(Re V, Im V) hid nearly
    dependent eigenvectors (an exceptional point); V itself is now checked as the real path checks its basis. Job
    4096440, before the fix: V = [u, u e^{0.7i}] passed, and the normal form below gave x = [1, ∓1] / √2 with eigen-
    residuals of 71 % in a complex dtype, while the real dtype raised."""
    from tensormesh.space.port_modes import _diagonalise, _real_span, _ritz
    u = np.random.default_rng(0).standard_normal((6, 1))
    u /= np.linalg.norm(u)
    with pytest.raises(ValueError, match="defective"):
        _real_span(np.concatenate([u, u * np.exp(0.7j)], 1).astype(np.complex128), np.diag(np.arange(1.0, 7.0)),
                   np.eye(6))
    # the normal form of an exceptional point: X_t = B0⁻¹ A, eigenvalues −1 ± 1e-9 (one cluster), nearly parallel
    # eigenvectors; n_z = 0 and T = I
    B0, A = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[1e-18, -1.0], [-1.0, 1.0]])
    Xt = np.linalg.solve(B0, A)
    lam, vec = np.linalg.eig(Xt)
    lam = lam.astype(np.complex128)
    Xz, Btz, Bzz = np.zeros((0, 2)), np.zeros((2, 0)), np.zeros((0, 0))
    for real_input, phases in ((True, [0.0, 0.0]), (False, [0.3, 1.9])):
        V = vec.astype(np.complex128) * np.exp(1j * np.array(phases))[None, :]
        spectrum = _Spectrum(lam, real_input, 1.0, 2, lossless=True)
        assert [spectrum.kind(unit) for unit in spectrum.units] == ["real"]
        theta, ritz = _ritz(spectrum, lam, V, Xz, A, B0, Btz, Bzz)
        unit = _Spectrum(theta, real_input, 1.0, 2, lossless=True).units[0]
        with pytest.raises(ValueError, match="defective"):
            if real_input:
                _diagonalise("real", ritz[:, unit].real.astype(np.complex128),
                             np.diag(theta[unit].real).astype(np.complex128), Xz, B0, Btz, np.eye(2))
            else:
                _real_span(ritz[:, unit], Xt, np.eye(2))


def test_power_decides_the_backward_flip_of_a_complex_cluster(monkeypatch):
    """Gemini's second round, finding 3: the backward-wave flip of a nearly real mode follows the power Im x_kᴴ r_k,
    which the complex scaling of x_k by its largest DOF leaves alone, not Im N_k = Im x_kᵀ r_k, which it rotates. The
    verifier's TE20/TM11 cluster with a tiny loss (eps = 1 − 1e-11j: a Takagi cluster on the forward branch), its
    Takagi basis turned by a complex orthogonal Q(z), as valid a basis as LAPACK's. Job 4096443, before the fix:
    mode 4 came out as β = −550.0 + 3.6e-9i (growing, its power −5.0e3) for z = 0.1 + 2i and z = 1.4 + 2i."""
    import importlib
    from ._port_modes_reference import k0_of, layer_mesh
    from .test_port_modes import TE_TM_B
    module = importlib.import_module("tensormesh.space.port_modes")       # the package attribute is the function
    original = module._takagi

    def turned(H):
        W, s = original(H)
        if W.shape[0] == 2:
            z = 0.1 + 2.0j
            W = W @ np.array([[np.cos(z), -np.sin(z)], [np.sin(z), np.cos(z)]])
        return W, s

    monkeypatch.setattr(module, "_takagi", turned)
    mesh = layer_mesh(0.02, TE_TM_B, 6, 3)
    eps = torch.full((mesh.elements().shape[0],), 1.0 - 1e-11j, dtype=torch.complex128)
    modes = port_modes(mesh, "port1", k0_of(30e9), eps=eps, n_modes=4)
    assert modes.clusters == ((3, 4),)
    assert bool((modes.beta.real > 0).all()) and bool((modes.beta.imag < 0).all())     # forward, decaying
    assert bool(((modes.vectors.conj() * modes.functionals).sum(0).imag > 0).all())  # power into the domain
    assert modes.propagating.tolist() == [True] * 5                                    # lossy: Re β² > 0


def test_square_coax_tem_and_degenerate_unlisted_modes():
    a = 0.02
    mesh = prism(*criss_cross(6, 6, a, a, hole=(2, 4, 2, 4)), 0.004)
    with torch.no_grad():
        modes = port_modes(mesh, "zmin", K0, n_modes=3)
    assert modes.kinds[0] == "TEM" and abs(complex(modes.beta[0]) - K0) <= 1e-9 * K0
    assert abs(complex(modes.gamma[0]) - 1j * K0) <= 1e-9 * K0
    assert modes.clusters == ((1, 2),)                                    # the next pair is degenerate
    # gradients of the simple TEM mode while the unlisted pair is degenerate
    k0 = torch.tensor(K0, dtype=torch.float64, requires_grad=True)
    tem = port_modes(mesh, "zmin", k0, n_modes=1)
    (tem.beta.real.sum() + 1e-2 * tem.functionals.abs().sum()).backward()

    def f(k):
        m = port_modes(mesh, "zmin", k, n_modes=1)
        return float(m.beta.real.sum() + 1e-2 * m.functionals.abs().sum())
    fd = (f(K0 + 1e-3) - f(K0 - 1e-3)) / 2e-3
    assert math.isfinite(float(k0.grad)) and float(k0.grad) == pytest.approx(fd, rel=1e-6)


def test_interior_pec_strip_and_natural_wall():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (8, 4, 1))
    strip = plane_facets(mesh, 1, b / 2, bounds=((a / 4, b / 2 - 1e-9, -1), (3 * a / 4, b / 2 + 1e-9, 1)))
    modes = port_modes(mesh, "zmin", K0, pec=strip, n_modes=2)
    assert modes.kinds[0] == "TEM" and abs(complex(modes.beta[0]) - K0) <= 1e-9 * K0
    assert int(modes.dirichlet.sum()) > int(port_modes(mesh, "zmin", K0, n_modes=2).dirichlet.sum())
    half = guide(a / 2, 0.009, 0.004, (4, 4, 1))                          # a magnetic wall at x = a/2
    natural = port_modes(half, "zmin", K0, natural="xmax", n_modes=1)
    exact = K0 ** 2 - (math.pi / a) ** 2                                  # the TE10 of the full guide
    assert natural.kinds == ("TE",) and abs(complex(natural.beta[0] ** 2) - exact) <= 1e-2 * K0 ** 2
    assert complex(port_modes(half, "zmin", K0, n_modes=1).beta[0] ** 2).real < 0      # all PEC: no TE10
    with pytest.raises(ValueError, match="natural"):
        port_modes(half, "zmin", K0, natural="zmin")


def test_complex_modes_of_a_lossless_guide_come_in_pairs():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (8, 8, 1))
    eps = lower_half(mesh, b, 10.0)
    with torch.no_grad():
        modes = port_modes(mesh, "zmin", K0, eps=eps, n_modes=24)
    beta2 = modes.beta ** 2
    pairs = [k for k in range(modes.n_modes) if abs(complex(beta2[k]).imag) > 1e-6 * K0 ** 2]
    assert len(pairs) == 2 and pairs[1] == pairs[0] + 1
    k, l = pairs
    assert complex(beta2[l]) == pytest.approx(complex(beta2[k]).conjugate(), rel=1e-12)
    assert complex(modes.beta[l]) == pytest.approx(-complex(modes.beta[k]).conjugate(), rel=1e-12)
    assert complex(modes.norms[l]) == pytest.approx(complex(modes.norms[k]).conjugate(), rel=1e-12)
    assert torch.allclose(modes.vectors[:, l], modes.vectors[:, k].conj(), atol=1e-14)
    assert not bool(modes.propagating[k]) and biorthogonality(modes) <= 1e-12
    cut = port_modes(mesh, "zmin", K0, eps=eps, n_modes=k + 1)            # lands on the pair: never split
    assert cut.n_modes == k + 2


def test_backward_waves_and_complex_clusters():
    """A square guide with a centred eps = 20 rod (D4): backward waves (beta < 0) and degenerate complex clusters."""
    a = 0.02
    mesh = prism(*criss_cross(9, 9, a, a), 0.004)
    c = centroids(mesh)
    eps = torch.where(((c[:, 0] - a / 2).abs() < 0.3 * a) & ((c[:, 1] - a / 2).abs() < 0.3 * a), 20.0, 1.0)
    with torch.no_grad():
        backward = port_modes(mesh, "zmin", 90.0, eps=eps, n_modes=5)
        complex_ = port_modes(mesh, "zmin", 70.0, eps=eps, n_modes=5)
    beta = backward.beta
    back = [k for k in range(backward.n_modes) if bool(backward.propagating[k]) and complex(beta[k]).real < 0]
    assert len(back) == 2 and tuple(back) in backward.clusters             # a degenerate backward pair
    assert bool((backward.norms[backward.propagating].imag > 0).all())    # power flows into the domain
    assert complex_.clusters[:2] == ((1, 2), (3, 4))                      # a complex cluster and its conjugate
    assert torch.allclose(complex_.beta[3:5], -complex_.beta[1:3].conj(), rtol=1e-12)
    # Round-off of the cluster diagonalisations near degeneracies; it depends on the BLAS summation
    # order (1.28e-12 with one thread per worker on the CI runners), far below the 1e-8 cluster rule.
    assert biorthogonality(backward) <= 1e-10 and biorthogonality(complex_) <= 1e-10
    for modes in (backward, complex_):                                    # §19.4: real materials, real β² > 0
        b2 = modes.beta ** 2
        expected = (b2.real > 0) & (b2.imag.abs() <= 1e-10 * torch.clamp(b2.abs(), min=modes.k0 ** 2))
        assert modes.propagating.tolist() == expected.tolist()
    assert not bool(complex_.propagating[1:5].any())                      # complex modes of a lossless guide


def test_port_modes_errors():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (4, 2, 1))
    for bad, error in [(dict(k0=0.0), ValueError), (dict(k0=True), TypeError), (dict(k0=torch.tensor(1j)), TypeError),
                       (dict(n_modes=0), ValueError), (dict(n_modes=2.0), TypeError), (dict(degree=5), ValueError),
                       (dict(quadrature_order=3), ValueError), (dict(eps=0.0), ValueError),
                       (dict(eps=torch.ones(3)), ValueError), (dict(eps=torch.ones(1, dtype=torch.bool)), TypeError),
                       (dict(max_dense=4), NotImplementedError), (dict(n_modes=10 ** 6), ValueError)]:
        kwargs = dict(k0=K0)
        kwargs.update(bad)
        k0 = kwargs.pop("k0")
        with pytest.raises(error):
            port_modes(mesh, "zmin", k0, **kwargs)
    two_faces = torch.cat([mesh.entities.side_set_facets("zmin"), mesh.entities.side_set_facets("xmin")])
    with pytest.raises(ValueError, match="coplanar"):
        port_modes(mesh, two_faces, K0)
    with pytest.raises(KeyError):
        port_modes(mesh, "nope", K0)
    with pytest.raises(TypeError):
        port_modes("mesh", "zmin", K0)


def test_cutoff_and_defective_clusters_raise_value_error(monkeypatch):
    """Gemini's finding 8: an exact cut-off (λ = 0) and a defective real cluster raise ValueError, not NumPy's
    LinAlgError (from the inverses of the eigenvalue blocks and the Cholesky factor of the cluster's Gram matrix)."""
    from tensormesh.space.port_modes import _diagonalise, _inverse, _Pencil, _ritz
    for singular in (np.zeros((1, 1)), np.diag([2.0, 0.0])):
        with pytest.raises(ValueError, match="cut-off"):
            _inverse(singular)
    mesh = guide(0.02, 0.009, 0.004, (8, 4, 1))
    modes = port_modes(mesh, "zmin", K0, n_modes=5)
    one = torch.tensor(1.0, dtype=torch.float64)
    pencil = _Pencil(modes._section, modes._p2, torch.tensor(K0, dtype=torch.float64), one, one, False)
    _, Xz = pencil.reduced()
    dense_ = [m.numpy() for m in (Xz, pencil.Btt, pencil.Btz, pencil.T)]
    u = modes._X[:, 3:4].real.numpy()
    lam = float(-(modes.beta[3] ** 2).real)
    with pytest.raises(ValueError, match="defective"):                   # U = [u, u]: an exact exceptional point
        _diagonalise("real", np.concatenate([u, u], 1).astype(np.complex128),
                     np.diag([lam, lam]).astype(np.complex128), *dense_)
    spectrum = _Spectrum(np.array([0.0, lam], dtype=np.complex128), True, K0 ** 2, 2)
    with pytest.raises(ValueError, match="cut-off"):
        _ritz(spectrum, np.array([0.0, lam], dtype=np.complex128), modes._X[:, :2].numpy(), Xz.numpy(),
              pencil.Att.numpy(), pencil.Btt.numpy(), pencil.Btz.numpy(), pencil.Bzz.numpy())
    # the public path: a port with one free transverse DOF whose reduced matrix is exactly singular
    box = structured_box((0, 0, 0), (1.0, 1.0, 1.0), cells=(1, 1, 1))
    reduced = _Pencil.reduced
    monkeypatch.setattr(_Pencil, "reduced", lambda self: tuple(0 * m for m in reduced(self)))
    with pytest.raises(ValueError, match="cut-off"):
        port_modes(box, "zmin", 1.0, n_modes=1)


def test_trace_check_allows_the_planarity_defect():
    """§19.2: a port planar to 1e-10 (one vertex 2e-12 off a 2 cm port) passes the trace check, whose tolerance is
    max(1e-12, 100 δ); its facets are tilted by about 1e-9 (Gemini's finding 4: a RuntimeError at 1e-12)."""
    flat = structured_box((0, 0, 0), (0.02, 0.01, 0.004), cells=(8, 4, 1))
    tilted = structured_box((0, 0, 0), (0.02, 0.01, 0.004), cells=(8, 4, 1))
    p = tilted.points
    i = int(torch.argmin(((p - torch.tensor([0.01, 0.005, 0.0], dtype=p.dtype)) ** 2).sum(1)))
    with torch.no_grad():
        tilted.points[i, 2] = 2e-12
    reference = port_modes(flat, "zmin", K0, n_modes=3)
    modes = port_modes(tilted, "zmin", K0, n_modes=3)
    assert modes._section.planarity == pytest.approx(2e-12 * (1 - 1 / 45) / math.hypot(0.02, 0.01), rel=1e-3)
    assert torch.allclose(modes.beta, reference.beta, rtol=1e-8, atol=0)


# ---------------------------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------------------------
def test_gradients_against_finite_differences():
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (6, 4, 1))
    lower = (centroids(mesh)[:, 1] < b / 2).double()

    def loss(eps_low, k0=K0, dtype=torch.float64):
        eps = (1.0 + (eps_low - 1.0) * lower).to(dtype)
        modes = port_modes(mesh, "zmin", k0, eps=eps, n_modes=3)
        return (modes.beta.real.sum() + modes.beta.imag.sum() + 1e-3 * modes.norms.real.sum()
                + 1e-2 * modes.functionals.abs().sum() + 0.1 * modes.vectors.real.sum())

    def real(value, grad=False):
        return torch.tensor(value, dtype=torch.float64, requires_grad=grad)

    def cplx(value, grad=False):
        return torch.tensor(value, dtype=torch.complex128, requires_grad=grad)

    e = real(4.0, True)
    loss(e).backward()
    fd = (float(loss(real(4.0 + 1e-6))) - float(loss(real(4.0 - 1e-6)))) / 2e-6
    assert float(e.grad) == pytest.approx(fd, rel=1e-6)
    k0 = real(K0, True)
    loss(real(4.0), k0).backward()
    fd = (float(loss(real(4.0), K0 + 1e-4)) - float(loss(real(4.0), K0 - 1e-4))) / 2e-4
    assert float(k0.grad) == pytest.approx(fd, rel=1e-6)
    # complex eps: d/d Re and d/d Im, at a lossy point and at a lossless point of a complex dtype. At the lossless
    # point Im εr > 0 is an active medium, where the decay branch Im β <= 0 takes the other root of a forward mode:
    # the derivative in Im εr is one-sided there (the passive side), checked by a one-sided difference
    for point, rtol in ((4.0 - 0.5j, 1e-6), (4.0 + 0j, 1e-4)):
        ec = cplx(point, True)
        loss(ec, dtype=torch.complex128).backward()
        h = 1e-6
        fr = (float(loss(cplx(point + h), dtype=torch.complex128))
              - float(loss(cplx(point - h), dtype=torch.complex128))) / (2 * h)
        if point.imag < 0:
            fi = (float(loss(cplx(point + 1j * h), dtype=torch.complex128))
                  - float(loss(cplx(point - 1j * h), dtype=torch.complex128))) / (2 * h)
        else:
            fi = (float(loss(cplx(point), dtype=torch.complex128))
                  - float(loss(cplx(point - 1j * h), dtype=torch.complex128))) / h
        assert complex(ec.grad).real == pytest.approx(fr, rel=1e-6)
        assert complex(ec.grad).imag == pytest.approx(fi, rel=rtol, abs=1e-6 * abs(fr))


def test_gradient_points_in_plane_and_normal_shift():
    a, b = 0.02, 0.01
    mesh = structured_box((0, 0, 0), (a, b, 0.004), cells=(6, 4, 1))
    eps = lower_half(mesh, b, 4.0)
    p0 = mesh.points.clone()
    inner = (p0[:, 2].abs() < 1e-12) & (p0[:, 0] > 1e-9) & (p0[:, 0] < a - 1e-9) & (p0[:, 1] > 1e-9) & \
        (p0[:, 1] < b - 1e-9)
    gen = torch.Generator().manual_seed(1)
    in_plane = torch.zeros_like(p0)
    in_plane[inner, :2] = 1e-4 * torch.randn(int(inner.sum()), 2, generator=gen, dtype=torch.float64)
    normal = torch.zeros_like(p0)
    normal[p0[:, 2].abs() < 1e-12, 2] = 1e-4                               # a rigid shift of the port plane

    def loss(s, direction):
        mesh.points = p0 + s * direction
        modes = port_modes(mesh, "zmin", K0, eps=eps, n_modes=2)
        return modes.beta.real.sum() + 1e-3 * modes.norms.imag.sum()

    try:
        for direction, zero in ((in_plane, False), (normal, True)):
            s = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
            loss(s, direction).backward()
            plus, minus = (torch.tensor(v, dtype=torch.float64) for v in (1e-3, -1e-3))
            fd = (float(loss(plus, direction)) - float(loss(minus, direction))) / 2e-3
            if zero:
                assert abs(float(s.grad)) <= 1e-9 and abs(fd) <= 1e-6
            else:
                assert float(s.grad) == pytest.approx(fd, rel=1e-6)
    finally:
        mesh.points = p0


def test_gradient_backward_is_differentiable():
    # the backward of the eigenpairs is itself differentiable: d2 beta / d k0^2 by a double backward equals central
    # finite differences of the gradient (it raised "differentiable once" before)
    mesh = guide(0.02, 0.01, 0.004, (4, 2, 1))

    def gradient(value, create_graph):
        k0 = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        beta = port_modes(mesh, "zmin", k0, n_modes=1).beta[0].real
        (g,) = torch.autograd.grad(beta, k0, create_graph=create_graph)
        return k0, g
    k0, g = gradient(K0, True)
    (second,) = torch.autograd.grad(g, k0)
    h = 1e-5 * K0
    fd = (float(gradient(K0 + h, False)[1]) - float(gradient(K0 - h, False)[1])) / (2 * h)
    assert math.isfinite(float(second)) and float(second) < 0          # beta = sqrt(k0^2 - kc^2): concave in k0
    assert float(second) == pytest.approx(fd, rel=1e-6)


# ---------------------------------------------------------------------------------------------
# MultiModeWavePort on PortModes and PortSystem
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("degree, coarse, fine, rate", [(1, (8, 4, 6), (16, 8, 12), 4.0), (2, (4, 2, 3), (8, 4, 6), 16.0)])
def test_homogeneous_port_reduces_to_8a(degree, coarse, fine, rate):
    a, b, L = 0.02, 0.009, 0.03
    differences = []
    for cells in (coarse, fine):
        mesh = guide(a, b, L, cells)
        vol, S, M, pec = volume(mesh, degree=degree)
        ports = [MultiModeWavePort(vol, side, port_modes(mesh, side, K0, n_modes=3, degree=degree))
                 for side in ("zmin", "zmax")]
        system = PortSystem(S, ports)
        S8b = system.sparameters(S - K0 ** 2 * M, K0, solver(Condenser(system.mask(pec))))
        analytic = rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 3, kinds=("TE",))
        reference = PortSystem(S, [MultiModeWavePort(vol, side, analytic, dirichlet=WALLS) for side in ("zmin", "zmax")])
        S8a = reference.sparameters(S - K0 ** 2 * M, K0, solver(Condenser(reference.mask(pec))))
        assert float((S8b - S8b.T).abs().max()) <= 1e-12
        assert unitarity(S8b, system.propagating(K0)) <= 1e-12
        differences.append(abs(complex(S8b[0, 0] - S8a[0, 0])))
        assert ports[0].modes.kinds == ("TE", "TE", "TE")
    assert differences[0] / differences[1] >= 0.6 * rate                  # O(h^{2k}): the mode-shape error


def test_loaded_guide_reciprocity_unitarity_and_attributes():
    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    m1, m2 = (port_modes(mesh, side, K0, eps=eps, n_modes=4) for side in ("zmin", "zmax"))
    p1, p2 = MultiModeWavePort(vol, "zmin", m1), MultiModeWavePort(vol, "zmax", m2)
    assert p1.modes is m1 and p1.eps is None and p1.mu is None and p1.n_modes == 4
    assert p1.columns.is_complex() and p1.gram.is_complex() and p1.profile_norms.shape == (4,)
    assert torch.equal(p1.dirichlet, MultiModeWavePort(vol, "zmin", m1, dirichlet=pec).dirichlet)
    assert torch.allclose(p1.gamma(K0), m1.gamma, rtol=1e-12, atol=0)
    system = PortSystem(S, [p1, p2])
    assert system.border == tuple((p, k, 0) for p in range(2) for k in range(4)) and system.n_border == 8
    Sp = system.sparameters(S - K0 ** 2 * M, K0, solver(Condenser(system.mask(pec))))
    assert float((Sp - Sp.T).abs().max()) <= 1e-12
    assert unitarity(Sp, system.propagating(K0)) <= 1e-12
    # apply equals the Schur complement of the bordered matrix; amplitudes read the launched modes
    E = torch.randn(system.n_dofs, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))
    E[pec] = 0
    A = dense(system.matrix(S - K0 ** 2 * M, K0))
    n = system.n_dofs
    schur = A[:n, :n] - A[:n, n:] @ np.linalg.solve(A[n:, n:], A[n:, :n])
    lhs = (schur - dense(S - K0 ** 2 * M)) @ E.numpy()
    rhs = (p1.apply(E, K0) + p2.apply(E, K0)).numpy()
    assert np.abs(lhs - rhs).max() <= 1e-12 * np.abs(rhs).max()
    x = torch.zeros(n, dtype=torch.complex128)
    x[:m1.vectors.shape[0]] = m1.vectors[:, 2]
    assert torch.allclose(p1.amplitudes(x), torch.eye(4, dtype=torch.complex128)[2], atol=1e-12)


@pytest.mark.parametrize("remainder", ["first", 150j])
def test_remainder_vanishes_on_listed_modes_and_is_passive(remainder):
    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                   # mode 0 propagates: no warning
        p1 = MultiModeWavePort(vol, "zmin", port_modes(mesh, "zmin", K0, eps=eps, n_modes=3), remainder=remainder)
        p2 = MultiModeWavePort(vol, "zmax", port_modes(mesh, "zmax", K0, eps=eps, n_modes=3), remainder=remainder)
    system = PortSystem(S, [p1, p2])
    assert system.n_border == 12 and system.border[:6] == tuple((0, k, block) for block in (0, 1) for k in range(3))
    A = dense(system.matrix(S - K0 ** 2 * M, K0))
    assert np.abs(A - A.T).max() <= 1e-14 * np.abs(A).max()
    n = system.n_dofs
    x = torch.zeros(n, dtype=torch.complex128)
    x[:p1.modes.vectors.shape[0]] = p1.modes.vectors[:, 1]
    residual = (p1.apply(x, K0) - p1.columns[:, 1])[p1._free_ids]
    assert float(residual.abs().max()) <= 1e-12 * float(p1.columns[:, 1].abs().max())
    gen = torch.Generator().manual_seed(1)
    for _ in range(5):                                                    # lossless real modes: Im(Eᴴ P E) >= 0
        E = torch.randn(n, dtype=torch.complex128, generator=gen)
        E[pec] = 0
        assert float((E.conj() @ p1.apply(E, K0)).imag) >= 0
    E = torch.randn(n, dtype=torch.complex128, generator=gen)
    E[pec] = 0
    schur = A[:n, :n] - A[:n, n:] @ np.linalg.solve(A[n:, n:], A[n:, :n])
    lhs = (schur - dense(S - K0 ** 2 * M)) @ E.numpy()
    rhs = (p1.apply(E, K0) + p2.apply(E, K0)).numpy()
    free = ~pec.numpy()
    assert np.abs(lhs - rhs)[free].max() <= 1e-12 * np.abs(rhs[free]).max()
    corner = A[n:, n:]
    assert np.abs(corner[3:6, 3:6]).max() == 0                            # the zero block of the 2K corner
    if remainder == "first":
        assert complex(p1.remainder_gamma(K0)) == pytest.approx(complex(p1.gamma(K0)[0]), rel=1e-14)


def test_sweep_with_set_modes_one_condenser():
    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    sweep = (230.0, 250.0, 270.0)
    p1, p2 = (MultiModeWavePort(vol, side, port_modes(mesh, side, sweep[0], eps=eps, n_modes=3))
              for side in ("zmin", "zmax"))
    system = PortSystem(S, [p1, p2])
    cond = Condenser(system.mask(pec))
    for k0 in sweep:
        if k0 != sweep[0]:
            for port, side in ((p1, "zmin"), (p2, "zmax")):
                port.set_modes(port_modes(mesh, side, k0, eps=eps, n_modes=3))
        Sp = system.sparameters(S - k0 ** 2 * M, k0, solver(cond))
        fresh = PortSystem(S, [MultiModeWavePort(vol, side, port_modes(mesh, side, k0, eps=eps, n_modes=3))
                               for side in ("zmin", "zmax")])
        reference = fresh.sparameters(S - k0 ** 2 * M, k0, solver(Condenser(fresh.mask(pec))))
        assert float((Sp - reference).abs().max()) <= 1e-12
    with pytest.raises(ValueError, match="differs from the k0"):
        p1.source(250.0)
    with pytest.raises(ValueError, match="count"):
        p1.set_modes(port_modes(mesh, "zmin", 270.0, eps=eps, n_modes=4))
    with pytest.raises(NotImplementedError):
        p1.update_points()


def test_mixed_analytic_and_numerical_ports():
    a, b, L = 0.02, 0.01, 0.03
    mesh = guide(a, b, L, (8, 4, 6))
    c = centroids(mesh)
    eps = torch.where((c[:, 1] < b / 2) & (c[:, 2] > L / 2), 4.0, 1.0)
    vol, S, M, pec = volume(mesh, eps)
    q1 = MultiModeWavePort(vol, "zmin", rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 3, kinds=("TE",)),
                           dirichlet=WALLS)
    p2 = MultiModeWavePort(vol, "zmax", port_modes(mesh, "zmax", K0, eps=eps, n_modes=3))
    system = PortSystem(S, [q1, p2])
    assert system.border == tuple((p, k, 0) for p in range(2) for k in range(3))
    Sp = system.sparameters(S - K0 ** 2 * M, K0, solver(Condenser(system.mask(pec))))
    assert float((Sp - Sp.T).abs().max()) <= 1e-12
    assert unitarity(Sp, system.propagating(K0)) <= 1e-12


def test_numerical_port_errors():
    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    modes = port_modes(mesh, "zmin", K0, eps=eps, n_modes=3)
    for kwargs, error in [(dict(eps=1.0), ValueError), (dict(mu=1.0), ValueError),
                          (dict(quadrature_order=4), ValueError), (dict(dirichlet=False), ValueError)]:
        with pytest.raises(error):
            MultiModeWavePort(vol, "zmin", modes, **kwargs)
    with pytest.raises(ValueError, match="other facets"):
        MultiModeWavePort(vol, "zmax", modes)
    vol2 = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 2)})
    with pytest.raises(ValueError, match="degree"):
        MultiModeWavePort(vol2, "zmin", modes)
    analytic = MultiModeWavePort(vol, "zmin", rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 2), dirichlet=WALLS)
    with pytest.raises(TypeError):
        analytic.set_modes(modes)
    with pytest.raises(TypeError):
        MultiModeWavePort(vol, "zmin", modes).set_modes(rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 3))
    with pytest.raises(TypeError):                                        # 8a unchanged: eps=None is refused
        MultiModeWavePort(vol, "zmin", rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), 2), eps=None)


def test_first_refuses_mode_0_in_a_cluster():
    """§19.3: remainder="first" with mode 0 in a degenerate cluster (an arbitrary basis) raises ValueError, at
    construction and in set_modes (which then keeps the port's modes and points); a number is accepted."""
    a = 0.02
    square = prism(*criss_cross(4, 4, a, a), 0.004)
    oblong = prism(*criss_cross(4, 4, a, 0.012), 0.004)                  # the same topology, a simple TE10
    clustered = port_modes(square, "zmin", K0, n_modes=2)
    assert clustered.clusters == ((0, 1),)
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(square, "N1curl", 1)})
    with pytest.raises(ValueError, match="degenerate cluster"):
        MultiModeWavePort(vol, "zmin", clustered, remainder="first")
    MultiModeWavePort(vol, "zmin", clustered, remainder=150j)
    simple = port_modes(oblong, "zmin", K0, n_modes=2)
    assert simple.clusters == () and bool(simple.propagating[0])
    port = MultiModeWavePort(TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(oblong, "N1curl", 1)}), "zmin",
                             simple, remainder="first")
    held = port._asm._evaluators[0].points.clone()
    gamma_r = port.remainder_gamma(K0)
    with pytest.raises(ValueError, match="degenerate cluster"):
        port.set_modes(clustered)
    assert port.modes is simple and torch.equal(port._asm._evaluators[0].points, held)
    assert torch.equal(port.remainder_gamma(K0), gamma_r)


def test_corner_congruence_gives_the_same_s(monkeypatch):
    """Gemini's finding 6: the optional congruence of the 2K corner (CORNER_CONGRUENCE) runs and leaves S as it is."""
    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    ports = [MultiModeWavePort(vol, side, port_modes(mesh, side, K0, eps=eps, n_modes=3), remainder=150j)
             for side in ("zmin", "zmax")]
    system = PortSystem(S, ports)
    solve = solver(Condenser(system.mask(pec)))
    plain = system.sparameters(S - K0 ** 2 * M, K0, solve)
    monkeypatch.setattr(ports_module, "CORNER_CONGRUENCE", True)
    congruent = system.sparameters(S - K0 ** 2 * M, K0, solve)
    assert float((plain - congruent).abs().max()) <= 1e-12


def test_checks_of_the_listed_modes():
    """Cut-off, vanishing norm and singular H raise (exercised on synthetic data: they need exceptional points)."""
    from tensormesh.space.port_modes import _check_modes
    X = torch.eye(3, 2, dtype=torch.complex128)
    R = torch.tensor([[1j, 0], [0, 2j], [0, 0]], dtype=torch.complex128)
    H = X.T @ R
    _check_modes(torch.tensor([1.0, 2.0], dtype=torch.complex128), X, R, H, 1.0, 1.0)          # fine
    with pytest.raises(ValueError, match="cut-off"):
        _check_modes(torch.tensor([1e-14, 2.0], dtype=torch.complex128), X, R, H, 1.0, 1.0)
    with pytest.raises(ValueError, match="vanishing norm"):
        Rz = R.clone()
        Rz[2, 1] = 1.0                                                    # r_1 off x_1: N_1 = 1e-13 relative
        Rz[1, 1] = 1e-13
        _check_modes(torch.tensor([1.0, 2.0], dtype=torch.complex128), X, Rz, X.T @ Rz, 1.0, 1.0)
    with pytest.raises(ValueError, match="singular"):
        Hs = torch.tensor([[1.0, 1.0 - 1e-14], [1.0 - 1e-14, 1.0]], dtype=torch.complex128)
        _check_modes(torch.tensor([1.0, 2.0], dtype=torch.complex128), X, R, Hs, 1.0, 1.0)


def test_first_warning_rayleigh_nan_and_periodic_rejection():
    a, b, L = 0.02, 0.009, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    vol, S, M, pec = volume(mesh)
    k0 = 100.0                                                            # below the TE10 cut-off: all evanescent
    modes = port_modes(mesh, "zmin", k0, n_modes=2)
    assert not bool(modes.propagating.any())
    with pytest.warns(UserWarning, match="evanescent mode 0"):
        port = MultiModeWavePort(vol, "zmin", modes, remainder="first")
    assert complex(port.remainder_gamma(k0)).imag == 0
    # the Rayleigh admittance is nan where |x_kᵀ T x_k| <= 1e-8 x_kᴴ T x_k (white-box: a complex mode's G)
    port = MultiModeWavePort(vol, "zmin", modes)
    port._gram = torch.diag(torch.tensor([1e-9 + 0j, 1.0 + 0j], dtype=torch.complex128))
    port._hermitian = torch.tensor([1.0, 1.0], dtype=torch.float64)
    gamma = port.gamma(k0)
    assert math.isnan(complex(gamma[0]).real) and not math.isnan(complex(gamma[1]).real)
    periodic = structured_box((0, 0, 0), (a, b, L), cells=(4, 4, 4))
    periodic.make_periodic((a, 0.0, 0.0))
    with pytest.raises(NotImplementedError, match="periodic"):
        port_modes(periodic, "zmin", K0, n_modes=1)


def test_set_modes_follows_new_mesh_points():
    a, b, L = 0.02, 0.01, 0.02
    mesh = structured_box((0, 0, 0), (a, b, L), cells=(8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    vol, S, M, pec = volume(mesh, eps)
    port = MultiModeWavePort(vol, "zmin", port_modes(mesh, "zmin", K0, eps=eps, n_modes=2))
    generation = port._generation
    p0 = mesh.points.clone()
    moved = p0.clone()
    inner = (p0[:, 2].abs() < 1e-12) & (p0[:, 0] > 1e-9) & (p0[:, 0] < a - 1e-9) & (p0[:, 1] > 1e-9) & \
        (p0[:, 1] < b - 1e-9)
    moved[inner, 0] += 2e-4                                               # an in-plane move of the port's vertices
    mesh.points = moved
    try:
        port.set_modes(port_modes(mesh, "zmin", K0, eps=eps, n_modes=2))
        assert port._generation == generation + 1
        assert torch.equal(port._asm._evaluators[0].points, moved)
        fresh_vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
        fresh = MultiModeWavePort(fresh_vol, "zmin", port_modes(mesh, "zmin", K0, eps=eps, n_modes=2))
        assert torch.allclose(port.gram, fresh.gram, rtol=1e-12, atol=0)
        assert torch.allclose(port.x, fresh.x, rtol=0, atol=1e-15)
    finally:
        mesh.points = p0


def test_modes_computed_before_an_in_place_change_are_refused():
    # catches: PortModes kept mesh.points by reference, and the port compared its points with that same tensor, so
    # after mesh.points[:, 0] *= 1.25 (in place) a port took the old modes (beta 1.9558 for 2.1642 at the new points)
    # and returned gamma = 1.5791i for 2.1642i
    mesh = structured_box((0, 0, 0), (2, 1, 0.5), cells=(4, 2, 1))
    old = port_modes(mesh, "zmin", 2.5, n_modes=1)
    with torch.no_grad():
        mesh.points[:, 0] *= 1.25
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    with pytest.raises(ValueError, match="changed in place after port_modes.*compute the modes again"):
        MultiModeWavePort(vol, "zmin", old)
    new = port_modes(mesh, "zmin", 2.5, n_modes=1)
    assert float(old.beta[0].real) == pytest.approx(1.9558340842, rel=1e-9)
    assert float(new.beta[0].real) == pytest.approx(2.1642327816, rel=1e-9)
    port = MultiModeWavePort(vol, "zmin", new)
    assert complex(port.gamma(2.5)[0]) == pytest.approx(1j * complex(new.beta[0]), rel=1e-12)


def test_numerical_port_after_an_in_place_change_of_its_points():
    # catches: set_modes did not compare points at all (it adopted modes computed before an in-place change of their
    # points: gamma 1.6811i for 2.2790i), and a port whose points (mesh.points) were changed in place kept serving
    # the modes of the old points; a change that leaves the port's vertices where they were is accepted
    mesh = structured_box((0, 0, 0), (2, 1, 0.5), cells=(4, 2, 1))
    vol, S, M, pec = volume(mesh)
    port = MultiModeWavePort(vol, "zmin", port_modes(mesh, "zmin", 2.5, n_modes=1))
    assert port._asm._evaluators[0].points is mesh.points
    system = PortSystem(S, [port])
    gamma = port.gamma(2.5)
    behind = int(torch.nonzero((mesh.points[:, 2] == 0.5) & (mesh.points[:, 0] == 1.0) & (mesh.points[:, 1] == 0.5))[0])
    with torch.no_grad():
        mesh.points[behind, 0] += 0.1                                     # a vertex of the zmax side, not of zmin
    assert torch.equal(port.gamma(2.5), gamma)
    other, modes = port_modes(mesh, "zmin", 2.6, n_modes=1), port.modes
    with torch.no_grad():
        mesh.points[:, 0] *= 1.25
    with pytest.raises(ValueError, match="changed in place after port_modes"):
        port.set_modes(other)
    assert port.modes is modes
    E = torch.zeros(port.n_dofs, dtype=torch.complex128)
    for read in (lambda: port.gamma(2.5), lambda: port.propagating(2.5), lambda: port.columns, lambda: port.gram,
                 lambda: port.source(2.5), lambda: port.amplitudes(E), lambda: port.apply(E, 2.5),
                 lambda: system.matrix(S - 2.5 ** 2 * M, 2.5)):
        with pytest.raises(ValueError, match="changed in place after its modes.*set_modes"):
            read()
    port.set_modes(port_modes(mesh, "zmin", 2.6, n_modes=1))
    fresh = MultiModeWavePort(volume(mesh)[0], "zmin", port_modes(mesh, "zmin", 2.6, n_modes=1))
    assert complex(port.gamma(2.6)[0]) == pytest.approx(2.2790137194j, rel=1e-9)
    assert torch.allclose(port.gamma(2.6), fresh.gamma(2.6), rtol=1e-12, atol=0)
    assert torch.allclose(port.gram, fresh.gram, rtol=1e-12, atol=0)


def test_numerical_port_on_a_field_at_an_offset():
    from tensormesh.space import SpaceAssembler, SpaceField

    class Pair(SpaceAssembler):
        fields = [SpaceField(trial="p", test="q"), SpaceField(trial="E", test="F")]

    a, b, L = 0.02, 0.01, 0.02
    mesh = guide(a, b, L, (8, 4, 4))
    eps = lower_half(mesh, b, 4.0)
    modes = port_modes(mesh, "zmin", K0, eps=eps, n_modes=2)
    single = MultiModeWavePort(volume(mesh, eps)[0], "zmin", modes)
    pair = Pair.from_spaces({"p": FunctionSpace(mesh, "Lagrange", 1), "E": FunctionSpace(mesh, "N1curl", 1)})
    port = MultiModeWavePort(pair, "zmin", modes, field="E", dirichlet=["xmin", "xmax", "ymin", "ymax"])
    offset = pair.layout.offsets["E"]
    assert offset > 0 and port.n_dofs == single.n_dofs + offset
    assert torch.equal(port.columns[offset:], single.columns) and not bool(port.columns[:offset].abs().any())
    assert torch.allclose(port.gram, single.gram, rtol=1e-14, atol=0)
    assert torch.equal(port.dirichlet[offset:], single.dirichlet)


def test_set_modes_under_inference_mode_keeps_ordinary_points():
    """Gemini's finding 7, measured in job 4096191: set_modes under torch.inference_mode() that converts the points
    (a float32 port on float64 modes) left inference points in the port's assembler. Later gradients in k0 were still
    right there (T_p is assembled outside inference mode), but by §14.2 a port keeps no inference tensor for later
    calls: the converted points keep the kind of their source, ordinary."""
    a, b = 0.02, 0.01
    mesh = guide(a, b, 0.004, (8, 4, 1))
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}).float()
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, element_data={"c": torch.ones(mesh.elements().shape[0])})

    def build():
        port = MultiModeWavePort(vol, "zmin", port_modes(mesh, "zmin", K0, n_modes=2), remainder=lambda k: 1j * k)
        return port, PortSystem(S, [port])

    def k0_gradient(system):
        k0 = torch.tensor(260.0, dtype=torch.float32, requires_grad=True)
        system.matrix(S - k0 ** 2 * M, k0).values.abs().sum().backward()
        return float(k0.grad)

    port, system = build()
    port.set_modes(port_modes(mesh, "zmin", 260.0, n_modes=2))
    reference = k0_gradient(system)
    port, system = build()
    with torch.inference_mode():
        port.set_modes(port_modes(mesh, "zmin", 260.0, n_modes=2))
    points = port._asm._evaluators[0].points
    assert points.dtype == torch.float32 and not points.is_inference()
    assert k0_gradient(system) == pytest.approx(reference, rel=1e-12)


def direct_solver(cond):
    """A direct solve on any device: cuDSS on CUDA when torch-sla has it, else SciPy on the CPU.

    Without cuDSS torch-sla falls back on CUDA to Jacobi-preconditioned BiCGStab, which does not converge on these
    indefinite complex systems (job 4096191: residuals 4e-5 to 2.5e-2, S off by up to 0.16).
    """
    from torch_sla.backends import is_cudss_available

    def solve(A, B):
        A_, B_ = cond(A, B)
        if A_.values.device.type != "cuda":
            x = A_.solve(B_)
        elif is_cudss_available():
            x = A_.solve(B_, backend="cudss", method="lu")
        else:
            x = A_.cpu().solve(B_.cpu()).to(B_.device)
        return cond.recover(x)
    return solve


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_numerical_port_on_cuda():
    a, b, L = 0.02, 0.01, 0.02
    results = []
    for device in ("cpu", "cuda"):
        mesh = structured_box((0, 0, 0), (a, b, L), cells=(8, 4, 4)).to(device)
        eps = lower_half(mesh, b, 4.0)
        vol, S, M, pec = volume(mesh, eps)
        pec = pec.to(device)
        modes = [port_modes(mesh, side, K0, eps=eps, n_modes=3) for side in ("zmin", "zmax")]
        assert modes[0].beta.device.type == device
        ports = [MultiModeWavePort(vol, side, m, remainder="first") for side, m in zip(("zmin", "zmax"), modes)]
        system = PortSystem(S, ports)
        solve = direct_solver(Condenser(system.mask(pec)))
        results.append(system.sparameters(S - K0 ** 2 * M, K0, solve).cpu())
    assert float((results[0] - results[1]).abs().max()) <= 1e-10
    # modes of a CPU mesh for the CUDA port, set under inference mode: ordinary points on CUDA (Gemini's finding 7)
    cpu_mesh = structured_box((0, 0, 0), (a, b, L), cells=(8, 4, 4))
    with torch.inference_mode():
        ports[0].set_modes(port_modes(cpu_mesh, "zmin", K0, eps=lower_half(cpu_mesh, b, 4.0), n_modes=3))
    points = ports[0]._asm._evaluators[0].points
    assert points.device.type == "cuda" and not points.is_inference()
    again = system.sparameters(S - K0 ** 2 * M, K0, solve).cpu()
    assert float((again - results[1]).abs().max()) <= 1e-12
