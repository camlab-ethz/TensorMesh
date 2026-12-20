"""Tests of the multi-mode wave ports of unit 8a: ``rectangular_modes``, ``MultiModeWavePort`` and ``PortSystem``.

Small structured guides (``structured_box``, degree 1), float64 on the CPU. The references are dense: the port's
face matrix ``T_FF`` and columns ``C_F`` assembled by the port itself (checked against ``WavePort`` per mode), dense
Schur complements of the bordered matrix, a tensor Gauss rule on the rectangle for the profiles, and finite
differences for the gradients.
"""
import dataclasses
import math
import pickle

import numpy as np
import pytest
import scipy.sparse
import torch

from tensormesh import Condenser
from tensormesh.mesh import structured_box
from tensormesh.sparse import SparseMatrix
from tensormesh.space import (CurlCurl, FunctionSpace, MultiModeWavePort, PortMode, PortSystem, TimeHarmonicMaxwell,
                              VectorMass, WavePort, rectangular_modes, rectangular_te)
from tensormesh.space.ports import _InverseSqrt

C0 = 299_792_458.0
WR90 = (22.86e-3, 10.16e-3)
WALLS = ["xmin", "xmax", "ymin", "ymax"]


def k0_of(f):
    return 2 * math.pi * f / C0


_GUIDES = {}


def guide(a, b, L, cells):
    """A guide [0, a] x [0, b] x [0, L], degree 1: (vol, S, M, the PEC mask), cached."""
    key = (a, b, L, cells)
    if key not in _GUIDES:
        mesh = structured_box((0, 0, 0), (a, b, L), cells=cells)
        vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
        S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
        M = vol(func=VectorMass.forward, scalar_data={"c": 1.0})
        pec = torch.zeros(vol.layout.n_dofs, dtype=torch.bool)
        for name in WALLS:
            pec |= vol.layout.boundary_mask("E", selector=name)
        _GUIDES[key] = (vol, S, M, pec)
    return _GUIDES[key]


def small():
    return guide(0.02, 0.01, 0.03, (6, 3, 4))


def modes_of(a, b, n, kinds=("TE", "TM")):
    return rectangular_modes((0, 0, 0), (a, 0, 0), (0, b, 0), n, kinds=kinds)


def dense(A):
    v, r, c = A.values.detach().numpy(), A.row_indices.numpy(), A.col_indices.numpy()
    return scipy.sparse.coo_matrix((v, (r, c)), shape=tuple(A.shape)).toarray()


def face(port):
    """Dense ``T_FF`` and ``C_F`` of the port on its free DOFs."""
    profiles, weights, normal = port._profile_stage()[:3]
    values, C = port._face_quantities(profiles, weights, normal)
    n = int(port._free_ids.numel())
    T = scipy.sparse.coo_matrix((values.detach().numpy(), (port._rows.numpy(), port._cols.numpy())),
                                shape=(n, n)).toarray()
    return T, C.detach().numpy()


def solver(cond):
    def solve(A, B):
        A_, B_ = cond(A, B)
        return cond.recover(A_.solve(B_))
    return solve


# ---------------------------------------------------------------------------------------------
# rectangular_modes
# ---------------------------------------------------------------------------------------------
def test_rectangular_modes_order():
    names = [m.name for m in modes_of(*WR90, 8)]
    assert names == ["TE10", "TE20", "TE01", "TE11", "TM11", "TE30", "TE21", "TM21"]
    square = [m.name for m in rectangular_modes((0, 0, 0), (1, 0, 0), (0, 1, 0), 8)]
    assert square == ["TE01", "TE10", "TE11", "TM11", "TE02", "TE20", "TE12", "TE21"]      # ties: TE, then (m, n)
    assert [m.name for m in modes_of(0.02, 0.01, 5)] == ["TE10", "TE01", "TE20", "TE11", "TM11"]
    assert [m.name for m in modes_of(*WR90, 3, kinds=["TM"])] == ["TM11", "TM21", "TM31"]
    mode = modes_of(*WR90, 1)[0]
    assert isinstance(mode, PortMode) and mode.kind == "TE" and mode.index == (1, 0) and mode.name == "TE10"
    with pytest.raises(AttributeError):
        mode.kc = 1.0
    copy = pickle.loads(pickle.dumps(mode))
    assert copy.index == mode.index and copy.kc == mode.kc
    assert dataclasses.replace(mode, kc=2.0).kc == 2.0 and mode._replace(kc=3.0).kc == 3.0
    assert PortMode("TE", (10, 2), 1.0, mode.profile, 1.0).name == "TE(10, 2)"
    assert mode.kc == pytest.approx(math.pi / WR90[0], rel=1e-15)
    assert mode.norm_hint == pytest.approx(WR90[1] / (2 * WR90[0]), rel=1e-15)


def test_rectangular_modes_profiles():
    corner = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    u = torch.tensor([1.2, 1.6, 0.0], dtype=torch.float64)
    v = torch.tensor([-0.72, 0.54, 0.0], dtype=torch.float64)
    modes = rectangular_modes(corner, u, v, 12)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    s = torch.tensor((nodes + 1) / 2, dtype=torch.float64)
    w = torch.tensor(weights / 2, dtype=torch.float64)
    x = corner + s[:, None, None] * u + s[None, :, None] * v
    area = float(torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v))
    E = torch.stack([m.profile(x) for m in modes])
    G = torch.einsum("ij,kijd,lijd->kl", (w[:, None] * w[None, :]) * area, E, E)
    hints = torch.tensor([m.norm_hint for m in modes], dtype=torch.float64)
    assert float((G - torch.diag(torch.diagonal(G))).abs().max()) < 1e-13 * float(hints.max())
    assert torch.allclose(torch.diagonal(G), hints, rtol=1e-12, atol=0)
    assert float((E @ torch.linalg.cross(u, v)).abs().max()) < 1e-12              # in the plane
    for m in modes:
        if m.kind == "TE":
            profile, kc = rectangular_te(*m.index, corner, u, v)
            assert torch.equal(m.profile(x), profile(x)) and m.kc == kc
    tm11 = next(m for m in modes if m.name == "TM11")
    assert tm11.profile(x).dtype == torch.float64
    assert tm11.profile(x.float()).dtype == torch.float32


def test_rectangular_modes_errors():
    for kinds in ("TE", 1, None):
        with pytest.raises(TypeError):
            modes_of(*WR90, 3, kinds=kinds)
    for kinds in ((), ("TE", "TE"), ("TEM",)):
        with pytest.raises(ValueError):
            modes_of(*WR90, 3, kinds=kinds)
    for n in (2.0, True):
        with pytest.raises(TypeError):
            modes_of(*WR90, n)
    with pytest.raises(ValueError):
        modes_of(*WR90, 0)
    with pytest.raises(ValueError):
        rectangular_modes((0, 0, 0), (1, 0, 0), (1, 1, 0), 2)


# ---------------------------------------------------------------------------------------------
# MultiModeWavePort
# ---------------------------------------------------------------------------------------------
def test_orthonormal_discrete_modes():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 5)
    port = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    T, C = face(port)
    W = port.columns.numpy()
    F = port._free_ids.numpy()
    assert np.abs(np.delete(W, F, axis=0)).max() == 0
    WF = W[F]
    assert np.abs(WF.T @ np.linalg.solve(T, WF) - np.eye(5)).max() < 1e-12
    G = C.T @ np.linalg.solve(T, C)
    assert np.allclose(port.gram.numpy(), G, rtol=1e-12, atol=1e-15 * np.abs(G).max())
    assert np.abs(G - np.diag(np.diag(G))).max() > 1e-8 * np.diag(G).min()      # G is not diagonal here
    for k, mode in enumerate(modes):                                               # diag(G) = WavePort.norm
        single = WavePort(vol, "zmin", mode.profile, dirichlet=WALLS)
        assert float(port.gram[k, k]) == pytest.approx(float(single.norm), rel=1e-12)
        assert float(port.profile_norms[k]) == pytest.approx(float(single.profile_norm), rel=1e-12)
    inferred = MultiModeWavePort(vol, "zmin", modes)
    assert torch.equal(inferred.dirichlet, port.dirichlet)
    assert port.n_modes == 5 and port.modes == tuple(modes) and port.remainder == 0.0


def test_scale_and_order_invariance():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 5)
    port = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    scaled = [dataclasses.replace(m, profile=(lambda f, c: (lambda x: c * f(x)))(m.profile, 2.0 ** k))
              for k, m in enumerate(modes)]
    assert torch.allclose(MultiModeWavePort(vol, "zmin", scaled, dirichlet=WALLS).columns, port.columns,
                          rtol=1e-11, atol=1e-14)
    order = [3, 1, 4, 0, 2]
    permuted = MultiModeWavePort(vol, "zmin", [modes[k] for k in order], dirichlet=WALLS)
    assert torch.allclose(permuted.columns, port.columns[:, order], rtol=1e-11, atol=1e-14)


def test_single_mode_first_equals_wave_port():
    vol, S, M, pec = small()
    te10 = modes_of(0.02, 0.01, 1)[0]
    k0 = k0_of(10e9)
    mp1 = MultiModeWavePort(vol, "zmin", [te10], remainder="first", dirichlet=WALLS)
    mp2 = MultiModeWavePort(vol, "zmax", [te10], remainder="first", dirichlet=WALLS)
    wp1 = WavePort(vol, "zmin", te10.profile, dirichlet=WALLS)
    wp2 = WavePort(vol, "zmax", te10.profile, dirichlet=WALLS)
    gamma = 1j * math.sqrt(k0 ** 2 - te10.kc ** 2)
    assert complex(mp1.gamma(k0)[0]) == pytest.approx(gamma, rel=1e-14)
    a = 0.7 - 0.2j
    m_P = float(wp1.norm)
    expected = wp1.source(gamma, a / math.sqrt(m_P)).masked_fill(wp1.dirichlet, 0)
    assert torch.allclose(mp1.source(k0, [a]), expected, rtol=1e-12, atol=1e-14 * float(expected.abs().max()))
    E = torch.randn(vol.layout.n_dofs, dtype=torch.complex128)
    assert complex(mp1.amplitudes(E)[0]) == pytest.approx(complex(math.sqrt(m_P) * wp1.amplitude(E)), rel=1e-12)
    system = PortSystem(S, [mp1, mp2])
    assert system.n_border == 0 and system.shape == tuple(S.shape)
    A_vol = S - k0 ** 2 * M
    A = system.matrix(A_vol, k0)
    T = wp1.operator(like=S) + wp2.operator(like=S)
    assert A.row_indices is S.row_indices
    assert torch.allclose(A.values, (A_vol + gamma * T).values.to(torch.complex128), rtol=1e-13, atol=1e-18)
    S_par = system.sparameters(A_vol, k0, solver(Condenser(system.mask(pec))))
    cond = Condenser(pec)
    A_, b_ = cond(A_vol + gamma * T, wp1.source(gamma))
    E = cond.recover(A_.solve(b_))
    S11 = complex(wp1.amplitude(E) - 1)
    S21 = complex(wp2.amplitude(E) * torch.sqrt(wp2.norm / wp1.norm))
    assert complex(S_par[0, 0]) == pytest.approx(S11, abs=1e-11)
    assert complex(S_par[1, 0]) == pytest.approx(S21, abs=1e-11)
    assert complex(S_par[0, 1]) == pytest.approx(complex(S_par[1, 0]), abs=1e-12)


@pytest.mark.parametrize("remainder", [0.0, "first", 0.3 + 0.8j])
def test_apply_equals_the_dense_port_term(remainder):
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 4)
    port = MultiModeWavePort(vol, "zmin", modes, remainder=remainder, dirichlet=WALLS)
    k0 = k0_of(12e9)
    gamma = port.gamma(k0).numpy()
    gamma_r = complex(port.remainder_gamma(k0))
    W = port.columns.numpy()
    P = gamma_r * dense(port.operator(like=S)) + W @ np.diag(gamma - gamma_r) @ W.T
    E = torch.randn(2, vol.layout.n_dofs, dtype=torch.complex128)
    got = port.apply(E, k0).numpy()
    assert np.abs(got - (P @ E.numpy().T).T).max() < 1e-12 * np.abs(got).max()


def test_admittances():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 5)                              # TE10, TE01, TE20, TE11, TM11
    port = MultiModeWavePort(vol, "zmin", modes, eps=2.0, dirichlet=WALLS)
    k0 = k0_of(9e9)                                              # in eps = 2 only TE10 propagates
    gamma = port.gamma(k0)
    beta = [math.sqrt(2 * k0 ** 2 - m.kc ** 2) if 2 * k0 ** 2 > m.kc ** 2 else -1j * math.sqrt(m.kc ** 2 - 2 * k0 ** 2)
            for m in modes]
    expected = [1j * b if m.kind == "TE" else 1j * k0 ** 2 * 2.0 / b for m, b in zip(modes, beta)]
    assert np.allclose(gamma.numpy(), expected, rtol=1e-13)
    assert port.propagating(k0).tolist() == [True, False, False, False, False]
    assert float(gamma[0].imag) > 0 and float(gamma[0].real) == 0
    assert float(gamma[1].real) > 0 and float(gamma[4].real) < 0                  # evanescent TE, TM
    assert abs(float(gamma[1].imag)) == 0 and abs(float(gamma[4].imag)) == 0
    k0t = torch.tensor(k0, dtype=torch.float64, requires_grad=True)
    port.gamma(k0t).real.sum().backward()
    assert torch.isfinite(k0t.grad)
    tm = MultiModeWavePort(vol, "zmin", [modes[4]], dirichlet=WALLS)
    with pytest.raises(ValueError, match="cut-off"):
        tm.gamma(modes[4].kc)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            port.gamma(bad)
    for bad in (True, 1j, torch.tensor(1.0 + 0j), torch.tensor(3)):
        with pytest.raises(TypeError):
            port.gamma(bad)
    first = MultiModeWavePort(vol, "zmin", modes, remainder="first", eps=2.0, dirichlet=WALLS)
    assert complex(first.remainder_gamma(k0)) == complex(gamma[0])
    assert complex(port.remainder_gamma(k0)) == 0
    assert complex(MultiModeWavePort(vol, "zmin", modes, remainder=lambda k: 2j * k, dirichlet=WALLS)
                   .remainder_gamma(k0)) == pytest.approx(2j * k0, rel=1e-15)


def test_errors():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 2)
    with pytest.raises(TypeError):
        MultiModeWavePort(vol, "zmin", modes[0])
    with pytest.raises(TypeError):
        MultiModeWavePort(vol, "zmin", [modes[0].profile])
    with pytest.raises(ValueError):
        MultiModeWavePort(vol, "zmin", [])
    with pytest.raises(ValueError, match="next"):
        MultiModeWavePort(vol, "zmin", modes, remainder="next")
    with pytest.raises(TypeError):
        MultiModeWavePort(vol, "zmin", modes, remainder=True)
    with pytest.raises(ValueError):
        MultiModeWavePort(vol, "zmin", modes, eps=0.0)
    with pytest.raises(TypeError):
        MultiModeWavePort(vol, "zmin", modes, mu=True)
    port = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    with pytest.raises(TypeError):
        PortSystem(S, [WavePort(vol, "zmin", modes[0].profile, dirichlet=WALLS)])
    with pytest.raises(ValueError):
        PortSystem(S, [port, port])
    system = PortSystem(S, port)
    k0 = k0_of(10e9)
    with pytest.raises(ValueError):                        # not on the index tensors of S
        system.matrix(SparseMatrix(S.values.clone(), S.row_indices.clone(), S.col_indices.clone(), tuple(S.shape)), k0)
    with pytest.raises(ValueError):
        port.source(k0, [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        port.amplitudes(torch.zeros(3))


def test_vanishing_and_aliased_modes_are_named():
    vol1 = guide(0.02, 0.01, 0.01, (1, 2, 2))[0]
    vol2 = guide(0.02, 0.01, 0.01, (2, 2, 2))[0]
    te = {m.name: m for m in modes_of(0.02, 0.01, 30, kinds=("TE",))}
    with pytest.raises(ValueError, match=r"vanishes.*TE20") as info:
        MultiModeWavePort(vol1, "zmin", [te["TE10"], te["TE20"]], dirichlet=WALLS)
    assert "TE10" not in str(info.value)
    with pytest.raises(ValueError, match=r"nearly dependent.*TE10.*TE30|nearly dependent.*TE30.*TE10"):
        MultiModeWavePort(vol1, "zmin", [te["TE10"], te["TE30"]], dirichlet=WALLS)
    with pytest.raises(ValueError, match=r"nearly dependent") as info:                   # TE50 is resolved apart
        MultiModeWavePort(vol2, "zmin", [te["TE20"], te["TE60"], te["TE10"]], dirichlet=WALLS)
    assert "TE20" in str(info.value) and "TE60" in str(info.value) and "TE10" not in str(info.value)
    with pytest.raises(ValueError, match=r"nearly dependent.*TE20.*TE60|nearly dependent.*TE60.*TE20"):
        MultiModeWavePort(vol2, "zmin", [te["TE20"], te["TE60"]], dirichlet=WALLS)
    MultiModeWavePort(vol2, "zmin", [te["TE10"], te["TE30"]], dirichlet=WALLS)          # not aliased on two cells
    with pytest.raises(ValueError, match="TE40"):
        MultiModeWavePort(vol2, "zmin", [te["TE20"], te["TE40"]], dirichlet=WALLS)
    with pytest.raises(ValueError, match="nearly dependent"):
        MultiModeWavePort(vol2, "zmin", [te["TE10"], te["TE10"]], dirichlet=WALLS)


def test_rim_is_inferred_from_every_mode():
    a, b = 0.02, 0.01
    mesh = structured_box((0, 0, 0), (a / 2, b, 0.01), cells=(4, 4, 2))      # a magnetic wall at x = a / 2 (xmax)
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    te = {m.name: m for m in modes_of(a, b, 3, kinds=("TE",))}
    te10, te20 = te["TE10"], te["TE20"]
    port_dofs = vol.layout.boundary_mask("E", selector="zmin")
    pec = torch.zeros_like(port_dofs)
    for name in ("xmin", "ymin", "ymax"):
        pec |= vol.layout.boundary_mask("E", selector=name)
    for modes in ([te20, te10], [te10, te20], [te10]):
        assert torch.equal(MultiModeWavePort(vol, "zmin", modes).dirichlet, pec & port_dofs)
    everything = pec | vol.layout.boundary_mask("E", selector="xmax")
    assert torch.equal(MultiModeWavePort(vol, "zmin", [te20]).dirichlet, everything & port_dofs)


def test_update_points_and_gradients_with_respect_to_the_points():
    a = 0.01
    mesh = structured_box((0, 0, 0), (a, a, 0.005), cells=(3, 3, 1))
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    pair = [m for m in rectangular_modes((0, 0, 0), (a, 0, 0), (0, a, 0), 4) if m.index == (1, 1)]
    port = MultiModeWavePort(vol, "zmin", pair, dirichlet=WALLS)
    G = port.gram
    assert abs(float(G[0, 1])) < 1e-12 * float(G[0, 0])                       # G-hat = I: a degenerate eigenvalue
    points0 = mesh.points.detach().clone()
    generator = torch.Generator().manual_seed(0)
    direction = torch.randn(points0.shape, generator=generator, dtype=torch.float64) * 1e-3
    direction[:, 2] = 0
    weight = torch.randn(vol.layout.n_dofs, 2, generator=generator, dtype=torch.float64)

    def objective(points):
        port.update_points(points)
        return (port.columns * weight).sum() + (port.gram ** 2).sum() * 1e3

    points = points0.clone().requires_grad_(True)
    objective(points).backward()
    assert bool(torch.isfinite(points.grad).all())
    analytic = float((points.grad * direction).sum())
    with torch.no_grad():
        h = 1e-6
        numeric = (float(objective(points0 + h * direction)) - float(objective(points0 - h * direction))) / (2 * h)
    assert analytic == pytest.approx(numeric, rel=1e-6)
    port.update_points(points0)
    columns = port.columns
    with pytest.raises(ValueError):                                            # all or nothing
        port.update_points(points0[:5])
    flat = points0.clone()
    flat[:, 0] = 0                                                             # a degenerate port: the face check fails
    with pytest.raises(ValueError):
        port.update_points(flat)
    assert torch.equal(port._asm._evaluators[0].points, points0) and torch.equal(port.columns, columns)


def test_inverse_square_root():
    torch.manual_seed(0)
    X = torch.randn(4, 4, dtype=torch.float64)
    for A in (X @ X.T + 4 * torch.eye(4, dtype=torch.float64), torch.eye(3, dtype=torch.float64),
              torch.diag(torch.tensor([2.0, 2.0, 0.5], dtype=torch.float64))):
        assert torch.autograd.gradcheck(_InverseSqrt.apply, (A.clone().requires_grad_(True),))
        Y = _InverseSqrt.apply(A)
        assert torch.allclose(Y @ A @ Y, torch.eye(A.shape[0], dtype=torch.float64), atol=1e-13)
    with pytest.raises(ValueError):
        _InverseSqrt.apply(torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64)))
    A = torch.eye(2, dtype=torch.float64, requires_grad=True)
    Y = _InverseSqrt.apply(A)
    grad, = torch.autograd.grad(Y.sum(), A, create_graph=False)
    assert torch.isfinite(grad).all()
    with pytest.raises(RuntimeError):
        torch.autograd.grad(_InverseSqrt.apply(A).sum(), A, create_graph=True)


# ---------------------------------------------------------------------------------------------
# PortSystem
# ---------------------------------------------------------------------------------------------
def two_port(vol, S, modes, remainder=0.0, eps=1.0):
    p1 = MultiModeWavePort(vol, "zmin", modes, remainder=remainder, eps=eps, dirichlet=WALLS)
    p2 = MultiModeWavePort(vol, "zmax", modes, remainder=remainder, eps=eps, dirichlet=WALLS)
    return p1, p2, PortSystem(S, [p1, p2])


def test_bordered_matrix_schur_complement_and_layout():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 3)
    p1, p2, system = two_port(vol, S, modes, remainder="first")
    assert system.border == ((0, 1, 0), (0, 2, 0), (1, 1, 0), (1, 2, 0)) and system.n_border == 4
    k0 = k0_of(11e9)
    A_vol = S - k0 ** 2 * M
    A = system.matrix(A_vol, k0)
    Ad = dense(A)
    N = system.n_dofs
    assert np.abs(Ad - Ad.T).max() < 1e-15 * np.abs(Ad).max()
    assert np.allclose(np.abs(np.diag(Ad[N:, N:])), 1, rtol=1e-14)
    Schur = Ad[:N, :N] - Ad[:N, N:] @ np.linalg.solve(Ad[N:, N:], Ad[N:, :N])
    expected = dense(A_vol).astype(complex)
    for p in (p1, p2):
        gamma, gamma_r = p.gamma(k0).numpy(), complex(p.remainder_gamma(k0))
        W = p.columns.numpy()
        expected += gamma_r * dense(p.operator(like=S)) + W @ np.diag(gamma - gamma_r) @ W.T
    assert np.abs(Schur - expected).max() < 1e-12 * np.abs(expected).max()
    cond = Condenser(system.mask(pec))
    for f in (8e9, 11e9, 14e9):
        k = k0_of(f)
        cond(system.matrix(S - k ** 2 * M, k), torch.zeros(system.shape[0], dtype=torch.complex128))
    mask = system.mask(pec)
    assert mask.shape == (N + 4,) and not bool(mask[N:].any())
    x = torch.arange(N + 4, dtype=torch.float64)[:, None].expand(N + 4, 3)
    E, lam = system.split(x)
    assert E.shape == (N, 3) and lam.shape == (4, 3)


def test_sparameters_reciprocal_and_unitary():
    a, b = WR90
    vol, S, M, pec = guide(a, b, 0.02, (6, 3, 5))
    modes = modes_of(a, b, 5)
    p1, p2, system = two_port(vol, S, modes)
    k0 = k0_of(17e9)                                             # five propagating modes
    cond = Condenser(system.mask(pec))
    S_par = system.sparameters(S - k0 ** 2 * M, k0, solver(cond)).numpy()
    assert S_par.shape == (10, 10) and system.mode_slices == [slice(0, 5), slice(5, 10)]
    prop = system.propagating(k0).numpy()
    assert prop.all()
    assert np.abs(S_par - S_par.T).max() < 1e-11
    assert np.abs(S_par.conj().T @ S_par - np.eye(10)).max() < 1e-11
    assert abs(S_par[5, 0]) > 0.95 and abs(S_par[0, 0]) < 0.1     # TE10 transmitted
    # by hand with rhs and split: the TE10 column
    A = system.matrix(S - k0 ** 2 * M, k0)
    E, lam = system.split(solver(cond)(A, system.rhs(k0, {0: [1, 0, 0, 0, 0]})))
    root = np.sqrt(np.concatenate([p1.gamma(k0).numpy(), p2.gamma(k0).numpy()]) + 0j)
    t = np.concatenate([p1.amplitudes(E).numpy() - np.eye(5)[0], p2.amplitudes(E).numpy()])
    assert np.allclose(t * root / root[0], S_par[:, 0], rtol=1e-10, atol=1e-12)
    # an evanescent mode: entries still symmetric
    k0 = k0_of(14e9)
    S_par = system.sparameters(S - k0 ** 2 * M, k0, solver(cond)).numpy()
    assert not system.propagating(k0).numpy().all()
    assert np.abs(S_par - S_par.T).max() < 1e-11


def test_gradients_through_the_bordered_system():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))               # TE10 propagates at 10 GHz, TE01 does not
    generator = torch.Generator().manual_seed(1)
    weight = torch.randn(4, 4, generator=generator, dtype=torch.complex128)

    def loss(k0, eps=1.0, remainder=0.0):
        p1, p2, system = two_port(vol, S, modes, remainder=remainder, eps=eps)
        cond = Condenser(system.mask(pec))
        S_par = system.sparameters(S - k0 ** 2 * M, k0, solver(cond))
        return (weight * S_par).sum().real + (S_par.abs() ** 2).sum()

    k0v = k0_of(10e9)
    k0 = torch.tensor(k0v, dtype=torch.float64, requires_grad=True)
    loss(k0).backward()
    h = 1e-6 * k0v
    assert float(k0.grad) == pytest.approx((float(loss(k0v + h)) - float(loss(k0v - h))) / (2 * h), rel=1e-5)
    eps = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    loss(k0v, eps=eps).backward()
    numeric = (float(loss(k0v, eps=1.2 + 1e-6)) - float(loss(k0v, eps=1.2 - 1e-6))) / 2e-6
    assert float(eps.grad) == pytest.approx(numeric, rel=1e-5)
    # an exact d_k = 0 (the remainder equals the admittance of TE01): finite, the mode left unterminated
    probe = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    k0 = torch.tensor(k0v, dtype=torch.float64, requires_grad=True)
    value = loss(k0, remainder=lambda k: probe.gamma(k)[1])
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(k0.grad)


def test_system_cache_follows_update_points():
    vol, S, M, pec = small()
    mesh = vol.layout.space("E").mesh
    te10 = modes_of(0.02, 0.01, 1)[0]
    p1 = MultiModeWavePort(vol, "zmin", [te10], remainder="first", dirichlet=WALLS)
    system = PortSystem(S, [p1])
    k0 = k0_of(10e9)
    A_vol = S - k0 ** 2 * M
    before = system.matrix(A_vol, k0).values.clone()
    moved = mesh.points.detach().clone()
    moved[:, 0] *= 1.01
    p1.update_points(moved)
    after = system.matrix(A_vol, k0).values
    assert not torch.allclose(before, after)
    fresh = MultiModeWavePort(vol, "zmin", [te10], remainder="first", dirichlet=WALLS)
    fresh.update_points(moved)
    expected = A_vol.values.to(torch.complex128) + fresh.gamma(k0)[0] * fresh.operator(like=S).values
    assert torch.allclose(after, expected, rtol=1e-13, atol=1e-18)
    p1.update_points(mesh.points.detach().clone())


def test_in_place_change_of_the_points_needs_update_points():
    # catches: columns, gram and profile_norms (and source, amplitudes, apply) kept their values after an in-place
    # change of the points the port aliases (mesh.points), and PortSystem served its cached T_p (keyed by the port's
    # generation only) for the old points: with one mode and remainder="first" the bordered matrix was that of the old
    # points without an error. They raise until update_points() recomputes them
    mesh = structured_box((0, 0, 0), (0.02, 0.01, 0.03), cells=(6, 3, 4))
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, scalar_data={"c": 1.0})
    k0 = k0_of(10e9)
    A_vol = S - k0 ** 2 * M
    te10 = modes_of(0.02, 0.01, 1)[0]
    port = MultiModeWavePort(vol, "zmin", [te10], remainder="first", dirichlet=WALLS)
    assert port._asm._evaluators[0].points is mesh.points
    system = PortSystem(S, [port])
    system.matrix(A_vol, k0)                                                # T_p kept
    with torch.no_grad():
        mesh.points[:, 0] *= 1.01
    E = torch.zeros(port.n_dofs, dtype=torch.complex128)
    for read in (lambda: port.columns, lambda: port.gram, lambda: port.profile_norms, lambda: port.source(k0),
                 lambda: port.amplitudes(E), lambda: port.apply(E, k0), lambda: system.matrix(A_vol, k0)):
        with pytest.raises(ValueError, match="changed in place.*update_points"):
            read()
    port.update_points()
    after = system.matrix(A_vol, k0).values
    fresh = MultiModeWavePort(vol, "zmin", [te10], remainder="first", dirichlet=WALLS)
    expected = A_vol.values.to(torch.complex128) + fresh.gamma(k0)[0] * fresh.operator(like=S).values
    assert torch.allclose(after, expected, rtol=1e-13, atol=1e-18)
    assert torch.allclose(port.gram, fresh.gram, rtol=1e-13, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_port_and_system_on_cuda():
    vol, S, M, pec = small()
    modes = modes_of(0.02, 0.01, 3)
    k0 = k0_of(11e9)
    cpu = [MultiModeWavePort(vol, side, modes, dirichlet=WALLS) for side in ("zmin", "zmax")]
    mesh = vol.layout.space("E").mesh
    vol_cuda = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}).to("cuda")
    S_cuda = vol_cuda(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M_cuda = vol_cuda(func=VectorMass.forward, scalar_data={"c": 1.0})
    cuda = [MultiModeWavePort(vol_cuda, side, modes, dirichlet=WALLS) for side in ("zmin", "zmax")]
    for a, b in zip(cpu, cuda):
        assert b.columns.device.type == "cuda"
        assert torch.allclose(b.columns.cpu(), a.columns, rtol=1e-10, atol=1e-13)
        assert torch.allclose(b.gamma(k0).cpu(), a.gamma(k0), rtol=1e-14)
    # the system on the CPU pattern with the ports on CUDA, and entirely on CUDA
    reference = PortSystem(S, cpu).sparameters(S - k0 ** 2 * M, k0, solver(Condenser(PortSystem(S, cpu).mask(pec))))
    mixed = PortSystem(S, cuda)
    got = mixed.sparameters(S - k0 ** 2 * M, k0, solver(Condenser(mixed.mask(pec))))
    assert got.device.type == "cpu" and torch.allclose(got, reference, atol=1e-10)
    system = PortSystem(S_cuda, cuda)
    A = system.matrix(S_cuda - k0 ** 2 * M_cuda, k0)
    assert A.values.device.type == "cuda" and A.row_indices.device.type == "cuda"
    A_cpu = SparseMatrix(A.values.cpu(), A.row_indices.cpu(), A.col_indices.cpu(), tuple(A.shape))
    expected = PortSystem(S, cpu).matrix(S - k0 ** 2 * M, k0)
    assert np.allclose(dense(A_cpu), dense(expected), rtol=1e-10, atol=1e-12 * np.abs(dense(expected)).max())
    # moving a system: the volume matrices go on system.volume_indices
    moved = PortSystem(S, cuda).to("cuda")
    rows, cols = moved.volume_indices
    assert rows.device.type == "cuda" and moved.device.type == "cuda"
    A_vol = SparseMatrix((S - k0 ** 2 * M).values.cuda(), rows, cols, tuple(S.shape))
    B = moved.matrix(A_vol, k0)
    assert np.allclose(dense(B.cpu()), dense(expected), rtol=1e-10, atol=1e-12 * np.abs(dense(expected)).max())
    with pytest.raises(ValueError):
        moved.matrix(S_cuda - k0 ** 2 * M_cuda, k0)                              # other index tensors


# ---------------------------------------------------------------------------------------------
# design section 14: caches, inference mode, devices, dtypes
# ---------------------------------------------------------------------------------------------
def fresh_guide(dtype=torch.float64):
    mesh = structured_box((0, 0, 0), (0.02, 0.01, 0.03), cells=(6, 3, 4))
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}).to(dtype)
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, scalar_data={"c": 1.0})
    return mesh, vol, S, M


@pytest.mark.parametrize("which", ["k0", "remainder", "eps"])
def test_the_operator_cache_never_keeps_inference_tensors(which):
    mesh, vol, S, M = fresh_guide()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))
    k0v = k0_of(10e9)

    def build():
        remainder = torch.tensor(0.3 + 0.8j, dtype=torch.complex128, requires_grad=True) if which == "remainder" \
            else "first"
        eps = torch.tensor(1.2, dtype=torch.float64, requires_grad=True) if which == "eps" else 1.0
        port = MultiModeWavePort(vol, "zmin", modes, remainder=remainder, eps=eps, dirichlet=WALLS)
        return PortSystem(S, [port]), {"remainder": remainder, "eps": eps}

    def gradient(system, leaves):
        k0 = torch.tensor(k0v, dtype=torch.float64, requires_grad=True) if which == "k0" else k0v
        A = system.matrix(S - (k0 ** 2) * M, k0)
        target = k0 if which == "k0" else leaves[which]
        return torch.autograd.grad((A.values.abs() ** 2).sum(), target)[0]

    system, leaves = build()
    with torch.inference_mode():
        system.matrix(S - k0v ** 2 * M, k0v)
    assert all(not entry[1].is_inference() for entry in system._operators.values())
    fresh, fresh_leaves = build()
    assert torch.allclose(gradient(system, leaves), gradient(fresh, fresh_leaves), rtol=1e-12)


def test_the_operator_cache_made_without_grad_does_not_serve_gradients_of_the_points():
    mesh, vol, S, M = fresh_guide()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))
    A_vol = S - k0_of(10e9) ** 2 * M

    def gradient(warm_up):
        port = MultiModeWavePort(vol, "zmin", modes, remainder="first", dirichlet=WALLS)
        points = mesh.points.detach().clone().requires_grad_(True)
        port.update_points(points)
        system = PortSystem(S, [port])
        if warm_up:
            with torch.no_grad():
                system.matrix(A_vol, k0_of(10e9))
        A = system.matrix(A_vol, k0_of(10e9))
        return torch.autograd.grad((A.values.abs() ** 2).sum(), points)[0]

    assert torch.allclose(gradient(True), gradient(False), rtol=1e-12, atol=0)


def test_a_port_built_under_inference_mode_can_be_differentiated():
    mesh, vol, S, M = fresh_guide()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))
    with torch.inference_mode():
        port = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    reference = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    E = torch.randn(vol.layout.n_dofs, dtype=torch.float64, requires_grad=True)     # real: no cast copies W
    g, = torch.autograd.grad(port.amplitudes(E).sum(), E)
    h, = torch.autograd.grad(reference.amplitudes(E).sum(), E)
    assert torch.allclose(g, h, rtol=1e-13, atol=0)
    k0 = torch.tensor(k0_of(10e9), dtype=torch.float64, requires_grad=True)
    g, = torch.autograd.grad(port.source(k0).abs().sum(), k0)
    h, = torch.autograd.grad(reference.source(k0).abs().sum(), k0)
    assert torch.allclose(g, h, rtol=1e-13)


def test_amplitudes_given_as_python_numbers_take_the_port_dtype():
    mesh, vol, S, M = fresh_guide(torch.float32)
    port = MultiModeWavePort(vol, "zmin", modes_of(0.02, 0.01, 2, kinds=("TE",)), dirichlet=WALLS)
    system = PortSystem(S, [port])
    k0 = k0_of(10e9)
    assert system.matrix(S - k0 ** 2 * M, k0).values.dtype == torch.complex64
    for given in ([1, 0], [1.0, 0.0], [1.0 + 0.5j, 0.0], np.array([1.0, 0.0]), [[1.0, 0.0], [0.0, 1.0]]):
        assert port.source(k0, given).dtype == torch.complex64
        assert system.rhs(k0, {port: given}).dtype == torch.complex64
    assert port.source(k0, torch.tensor([1.0, 0.0])).dtype == torch.complex64
    assert port.source(k0, torch.tensor([1.0, 0.0], dtype=torch.float64)).dtype == torch.complex128   # promoted
    assert torch.allclose(port.source(k0, [1.0, 0.0]), port.source(k0), rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_moving_a_system_resolves_the_device_and_leaves_inference_mode():
    mesh, vol, S, M = fresh_guide()
    pec = torch.zeros(vol.layout.n_dofs, dtype=torch.bool)
    for name in WALLS:
        pec |= vol.layout.boundary_mask("E", selector=name).cpu()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))
    vol_cuda = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}).to("cuda")
    S_cuda = vol_cuda(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M_cuda = vol_cuda(func=VectorMass.forward, scalar_data={"c": 1.0})
    port = MultiModeWavePort(vol_cuda, "zmin", modes, dirichlet=WALLS)
    k0 = k0_of(10e9)
    system = PortSystem(S_cuda, [port])                                         # on cuda:0
    cond = Condenser(system.mask(pec.cuda()))
    rhs = system.rhs(k0, {port: [1, 0]})
    cond(system.matrix(S_cuda - k0 ** 2 * M_cuda, k0), rhs)
    rows_b, cols_b = system._rows_b, system._cols_b
    for device in ("cuda", torch.device("cuda"), torch.device("cuda", torch.cuda.current_device())):
        assert system.to(device) is system
        assert system._rows_b is rows_b and system._cols_b is cols_b
    cond(system.matrix(S_cuda - k0 ** 2 * M_cuda, k0), rhs)                      # the bound Condenser still works
    moving = PortSystem(S, [port])                                               # on the CPU
    with torch.inference_mode():
        moving.to("cuda")
    rows, cols = moving.volume_indices
    assert rows.device.type == "cuda" and not rows.is_inference() and not moving._rows_b.is_inference()
    A_vol = SparseMatrix((S - k0 ** 2 * M).values.cuda(), rows, cols, tuple(S.shape))
    expected = PortSystem(S, [port]).matrix(S - k0 ** 2 * M, k0)
    assert np.allclose(dense(moving.matrix(A_vol, k0).cpu()), dense(expected), rtol=1e-10,
                       atol=1e-12 * np.abs(dense(expected)).max())


def test_the_operator_cache_follows_points_that_start_requiring_grad_in_place():
    mesh = structured_box((0, 0, 0), (0.02, 0.01, 0.03), cells=(6, 3, 4))
    points = mesh.points.detach().clone()
    vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)})
    vol.update_points(points)
    S = vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
    M = vol(func=VectorMass.forward, scalar_data={"c": 1.0})
    A_vol = SparseMatrix((S - k0_of(10e9) ** 2 * M).values.detach(), S.row_indices, S.col_indices, tuple(S.shape))
    port = MultiModeWavePort(vol, "zmin", modes_of(0.02, 0.01, 1, kinds=("TE",)), remainder="first",
                             dirichlet=WALLS)
    assert port._asm._evaluators[0].points is points                       # the port aliases the points
    system = PortSystem(S, [port])                                          # K' = 0: the points enter through T_p
    system.matrix(A_vol, k0_of(10e9))                                       # kept, without a graph
    points.requires_grad_(True)                                             # in place, no update_points
    A = system.matrix(A_vol, k0_of(10e9))
    assert A.values.requires_grad
    fresh = PortSystem(S, [port]).matrix(A_vol, k0_of(10e9))
    g, = torch.autograd.grad((A.values.abs() ** 2).sum(), points)
    h, = torch.autograd.grad((fresh.values.abs() ** 2).sum(), points)
    assert float(h.norm()) > 0 and torch.allclose(g, h, rtol=1e-12, atol=0)


def test_gram_and_profile_norms_of_a_port_built_under_inference_mode_can_be_differentiated():
    mesh, vol, S, M = fresh_guide()
    modes = modes_of(0.02, 0.01, 2, kinds=("TE",))
    with torch.inference_mode():
        port = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
        assert port.gram.is_inference()                                     # inside: the state itself
    reference = MultiModeWavePort(vol, "zmin", modes, dirichlet=WALLS)
    for name in ("gram", "profile_norms"):
        value = getattr(port, name)
        assert not value.is_inference() and torch.allclose(value, getattr(reference, name), rtol=1e-13, atol=0)
        alpha = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        (alpha * value).sum().backward()
        assert float(alpha.grad) == pytest.approx(float(value.sum()), rel=1e-15)


def test_moving_a_system_to_none_moves_nothing():
    mesh, vol, S, M = fresh_guide()
    port = MultiModeWavePort(vol, "zmin", modes_of(0.02, 0.01, 2, kinds=("TE",)), dirichlet=WALLS)
    system = PortSystem(S, [port])
    rows_b = system._rows_b
    assert system.to(None) is system and system._rows_b is rows_b and system.device.type == "cpu"
    if torch.cuda.is_available():                                           # where None would have meant the CPU
        vol_cuda = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", 1)}).to("cuda")
        S_cuda = vol_cuda(func=CurlCurl.forward, scalar_data={"nu": 1.0})
        on_cuda = PortSystem(S_cuda, [MultiModeWavePort(vol_cuda, "zmin", modes_of(0.02, 0.01, 2, kinds=("TE",)),
                                                         dirichlet=WALLS)])
        rows_b = on_cuda._rows_b
        assert on_cuda.to(None) is on_cuda and on_cuda.device.type == "cuda" and on_cuda._rows_b is rows_b
