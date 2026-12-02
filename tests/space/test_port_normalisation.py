"""Tests of unit 8.0: ``WavePort`` read-out normalised by the discrete mode it launches (em-port-normalisation design,
draft 1, 2026-12-02; section 7 normative over sections 1 to 6; the test plan of sections 5 and 7.6).

Every expected value comes from my own references (``_port_norm_reference.py``), never from the port:

* the port's DOFs P, its dense operator T over P, its vector c and analytic norm m from my facet geometry and my
  mapped N1curl basis at the library's facet rule, and m_P = c_F^T T_FF^{-1} c_F by a dense float64 solve on the free
  DOFs F = P minus the Dirichlet DOFs of my own rim classification (7.3);
* an independent second m_P on planar ports from my own 2-D Nedelec basis on the port's triangles (degrees 1 and 2,
  constrained on the edges of the PEC planes), and on 2-D ports the L2 projection onto P_{k-1} on every port edge;
* a sparse bordered rank-one reference (port terms gamma c_F c_F^T / m_P, solved by SciPy's LU) and the energy
  identity of 7.1.2 written with my c_F, T_FF and m_P;
* the analytic S-parameters of the example (``analytic``) and e^{-i beta L};
* finite differences of the port itself for the gradients.

Meshes: integer-ratio short guides built from connectivity (a = 2 cm, b = 1 cm, L = 3 cm; degree 1 at n = 4, 8 and
degree 2 at n = 2, 4 cells along a), side sets port1, port2, pec (and pec_x / pec_y; the half guide x in [0, a/2]
with pec and a natural wall "magnetic"), 2-D parallel plates; frequencies 9, 10 and 11 GHz.

Tolerances: identities to round-off (stated with each check); the measured quantities (rates, the distance to the
rank-one reference, the plug's error) were measured with my mock of the feature at exactly these sizes (CPU jobs
4092307 and 4092443; the ``[measure]`` lines print them) and carry a margin of at least 3 unless stated otherwise.
Every measured quantity is fixed by the discrete system and m_P (the volume matrices, the port operator and source
are today's), so any correct implementation reproduces it to round-off. The suite runs in about 20 s on one CPU.

Skipped with "feature not implemented yet: ..." while ``WavePort`` has neither a ``dirichlet`` argument nor a
``profile_norm`` (``inspect.signature``). The self-tests of my references at the end of the file always run.
"""
import inspect
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from . import _port_norm_reference as PR
from . import _reference as R
from ._reference import DT


def close(actual, expected, **kwargs):
    """``_reference.close`` with Python numbers kept in double precision (``torch.as_tensor`` of a Python float or
    complex gives float32 / complex64, which would round the reference before the comparison)."""
    def double(value):
        if isinstance(value, complex):
            return torch.tensor(value, dtype=torch.complex128)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return torch.tensor(value, dtype=DT)
        return value
    R.close(double(actual), double(expected), **kwargs)


def _new_interface():
    try:
        from tensormesh.space import WavePort
    except ImportError:
        return False
    try:
        params = inspect.signature(WavePort).parameters
    except (TypeError, ValueError):
        params = {}
    return "dirichlet" in params or hasattr(WavePort, "profile_norm")


HAVE_8_0 = _new_interface()
needs_8_0 = pytest.mark.skipif(
    not HAVE_8_0, reason="feature not implemented yet: WavePort has no dirichlet= argument and no profile_norm "
                         "(unit 8.0, em-port-normalisation design)")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = [(1, 4), (1, 8), (2, 2), (2, 4)]
IDS = ["k1-n4", "k1-n8", "k2-n2", "k2-n4"]
C128 = torch.complex128
TIGHT = dict(rtol=1e-11, atol=1e-13)
#: the energy identity of 7.1.2 holds to round-off (measured 3.7e-14 over 27 solves, em-port-power-loss-measurement)
IDENTITY_ATOL = 1e-11


def WP(*args, **kwargs):
    from tensormesh.space import WavePort
    return WavePort(*args, **kwargs)


def FS(mesh, k, family="N1curl"):
    return R.api("FunctionSpace")(mesh, family=family, degree=k)


class Setup:
    """A guide with its N1curl space of degree k, the volume assembler and S, M (hand-made integrands), the pec mask
    of the Condenser (the side set ``pec``)."""

    def __init__(self, g, k, eps_cell=None):
        self.g, self.mesh, self.k = g, g.mesh, k
        self.V = FS(g.mesh, k)
        self.vol, self.S, self.M = PR.volume(self.V, eps_cell)
        self.N = self.V.n_dofs
        self.pec = self.vol.layout.boundary_mask("E", selector="pec").cpu()

    def facets(self, name):
        return self.g.facets(name)


_SETUPS = {}


def setup(n, k, kind="empty"):
    """Cached (read-only) setups: the empty guide, the half guide, the graded guide, the guide with the plug."""
    key = (kind, n, k)
    if key not in _SETUPS:
        if kind == "empty":
            _SETUPS[key] = Setup(PR.guide(n), k)
        elif kind == "half":
            _SETUPS[key] = Setup(PR.guide(n, half=True), k)
        elif kind == "graded":
            _SETUPS[key] = Setup(PR.guide(n, warp=PR.graded_warp(), seed=800 + n), k)
        elif kind == "plug":
            g = PR.guide(n, planes=PR.PLUG)
            inside = PR.plug_cells(g.mesh, *PR.PLUG)
            _SETUPS[key] = Setup(g, k, eps_cell=1.0 + (PR.PLUG_EPS - 1.0) * inside.to(DT))
        else:
            raise KeyError(kind)
    return _SETUPS[key]


def rim_mask(st, name, mode, eps=PR.EPS64, points=None):
    """(D [N], classification): the DOFs of the rim edges that my classification calls Dirichlet."""
    cls = PR.classify_rim(st.mesh, st.facets(name), mode, st.k, 2 * st.k, eps, points=points)
    return PR.edge_dofs(st.V, cls["edges"][cls["dirichlet"]], N=st.N), cls


def solve(st, ports, f, drive=0, gammas=None):
    """E [N] complex128: (S - k0^2 M + sum_p gamma_p port_p.matrix) E = port_drive.source(gamma), E = 0 on pec."""
    k0 = PR.k0_of(f)
    if gammas is None:
        gammas = [1j * PR.beta_of(f)] * len(ports)
    A = st.S - (k0 * k0) * st.M
    for port, g in zip(ports, gammas):
        A = A + port.matrix(g, like=st.S)
    return PR.condensed_solve(A, ports[drive].source(gammas[drive]), st.pec)


def complex_vector(seed, *shape):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=DT) + 1j * torch.randn(*shape, generator=gen, dtype=DT)


def delta_of(port):
    return 1.0 - float(port.norm) / float(port.profile_norm)


# ======================================================================================
# test 1 (5.1, 7.1.1, 3.1): norm = m_P, profile_norm = m, dirichlet, delta rates
# ======================================================================================
# catches (2.1, 3.1, 7.1.1, 7.2.2, 5.1): a norm that is not c_F^T T_FF^{-1} c_F on F = P minus the PEC rim -- the
# analytic m (today's norm), the unconstrained projection over all port DOFs P (m_full; planted error 2), the rim
# not removed; profile_norm that is not m; norm > profile_norm; dirichlet that is not the port's own rim DOFs D & P
# (a bool [N] on the port's device); a vector zeroed at the Dirichlet DOFs (vector stays c, 6.2); both ports of the
# guide, degrees 1 and 2, against my dense reference with my rim classification and my independent face reference
@needs_8_0
@pytest.mark.parametrize("k, n", CASES, ids=IDS)
def test_norm_is_the_norm_of_the_launched_mode(k, n):
    st = setup(n, k)
    mode = PR.te10()
    nx, ny = len(st.g.xs) - 1, len(st.g.ys) - 1
    for name in ("port1", "port2"):
        f = st.facets(name)
        port = WP(st.vol, name, mode)
        ref = PR.dense_port(st.V, f, mode)
        D, cls = rim_mask(st, name, mode)
        assert len(cls["edges"]) == 2 * (nx + ny), "control: the rim is the perimeter of the cross-section"
        assert bool(cls["dirichlet"].all()) and float(cls["ratio"].max()) < 1e-13, \
            "control: TE10 has no tangential part on any PEC rim edge (%s)" % float(cls["ratio"].max())
        assert torch.equal(D, PR.port_dofs(st.V, f) & st.pec), "control: my rim DOFs are the port's DOFs on pec"
        m_P, F, _ = PR.projection(ref, D)
        m_full = PR.projection(ref)[0]
        face = PR.face_projection(st.mesh, f, mode, k, 2 * k, PR.on_planes(*PR.PEC_PLANES))
        close(face["m_P"], m_P, rtol=1e-11, what="control: my two references of m_P")
        print("[measure] %s k=%d n=%d: m %.6e, delta %.4e, (m_full - m_P)/m %.4e" % (
            name, k, n, ref["m"], 1 - m_P / ref["m"], (m_full - m_P) / ref["m"]))
        assert (m_full - m_P) / ref["m"] > 1e-9, "control: the rim matters at the tolerance of this test"
        for attr in ("norm", "profile_norm"):
            value = getattr(port, attr)
            assert isinstance(value, torch.Tensor) and value.dim() == 0, attr
            assert value.dtype == DT and value.device == port.device, attr
        close(port.norm, m_P, what="norm = c_F^T T_FF^-1 c_F", **TIGHT)
        close(port.profile_norm, ref["m"], what="profile_norm = sum FxW |n x e|^2", **TIGHT)
        assert float(port.norm) <= float(port.profile_norm)
        d = port.dirichlet
        assert isinstance(d, torch.Tensor) and d.dtype == torch.bool and tuple(d.shape) == (st.N,)
        assert d.device == port.device
        assert torch.equal(d.cpu(), D), "dirichlet: %d DOFs, my rim has %d" % (int(d.sum()), int(D.sum()))
        close(port.vector, ref["c"], what="vector = c (not zeroed on D)", **TIGHT)
        assert float(ref["c"][D].abs().max()) > 1e-3 * float(ref["c"].abs().max()), "control: c has entries on D"


# catches (5.1): delta = 1 - norm / profile_norm that does not fall at rate 2 k between two meshes (a norm of the
# wrong space, the analytic m: delta = 0) or that differs from my independent face reference (degree 1 at n = 4, 8;
# degree 2 at n = 2, 4; measured: delta 4.93e-2 -> 1.27e-2, rate 1.96; 2.90e-3 -> 1.76e-4, rate 4.05)
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_delta_falls_at_rate_2k(k):
    ns = (4, 8) if k == 1 else (2, 4)
    mode = PR.te10()
    deltas = []
    for n in ns:
        st = setup(n, k)
        port = WP(st.vol, "port1", mode)
        face = PR.face_projection(st.mesh, st.facets("port1"), mode, k, 2 * k, PR.on_planes(*PR.PEC_PLANES))
        delta = delta_of(port)
        close(delta, 1 - face["m_P"] / face["m"], rtol=1e-8, atol=0, what="delta against my face reference")
        deltas.append(delta)
    rate = R.rate(deltas[0], deltas[1])
    print("[measure] delta, k=%d, n=%s: %s, rate %.3f" % (k, ns, deltas, rate))
    lo, hi = (1.8, 2.4) if k == 1 else (3.4, 4.8)
    assert lo <= rate <= hi, "delta rate %.3f outside [%s, %s] (%s)" % (rate, lo, hi, deltas)


# ======================================================================================
# test 2 (5.2, 7.1.2): the power balance of the empty guide
# ======================================================================================
# catches (2.2, 7.1.2, 7.1.3, test 2): an amplitude normalised by anything but m_P (the analytic m: planted error 1),
# a read-out vector other than c_F, a norm of another space (planted error 2): 1 - |S11|^2 - |S21|^2 from the port's
# amplitudes must equal sum_p ||E_t - t_p P_h e_p||^2_T / m_P of my references to round-off, and the amplitudes
# must equal my t_p; degrees 1 and 2, three frequencies
@needs_8_0
@pytest.mark.parametrize("k, n", CASES, ids=IDS)
def test_power_balance_identity(k, n):
    st = setup(n, k)
    mode = PR.te10()
    ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
    refs = [PR.dense_port(st.V, st.facets(name), mode) for name in ("port1", "port2")]
    masks = [rim_mask(st, name, mode)[0] for name in ("port1", "port2")]
    worst = 0.0
    for f in PR.FREQS:
        g = 1j * PR.beta_of(f)
        E = solve(st, ports, f)
        t1, t2 = complex(ports[0].amplitude(E)), complex(ports[1].amplitude(E))
        S11 = t1 - 1
        S21 = math.sqrt(float(ports[1].norm) / float(ports[0].norm)) * t2
        lost = 1 - abs(S11) ** 2 - abs(S21) ** 2
        lost_ref, rhs, S_ref = PR.energy_identity(E, refs, masks, [g, g])
        print("[measure] power k=%d n=%d f=%.0e: lost %.4e, rhs %.4e, |lost - rhs| %.2e, |S11| %.3e" % (
            k, n, f, lost, rhs, abs(lost - rhs), abs(S11)))
        close(S11, S_ref[0], rtol=1e-9, atol=1e-12, what="S11 = amplitude - 1 against my t_1 - 1")
        close(S21, S_ref[1], rtol=1e-9, atol=1e-12, what="S21 against my sqrt(m_P2 / m_P1) t_2")
        assert abs(lost - rhs) <= IDENTITY_ATOL, "energy identity: lost %.6e, rhs %.6e" % (lost, rhs)
        assert rhs >= 0
        worst = max(worst, abs(lost - rhs))
    print("[measure] power identity k=%d n=%d: worst %.2e" % (k, n, worst))


# catches (test 2, 7.6): a lost power that does not fall at rate about 4 at degree 1 (with the analytic m it falls
# at rate 2: the control, computed by me from the same solutions); n = 4 and 8, the maximum over the frequencies
# (measured: 5.00e-3 -> 4.49e-4, rate 3.48, still pre-asymptotic; with m 1.01e-1 -> 2.56e-2, rate 1.97)
@needs_8_0
def test_lost_power_falls_at_rate_4_at_degree_1():
    mode = PR.te10()
    lost, old = [], []
    for n in (4, 8):
        st = setup(n, 1)
        ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
        worst, worst_old = 0.0, 0.0
        for f in PR.FREQS:
            E = solve(st, ports, f)
            t = [complex(p.amplitude(E)) for p in ports]
            worst = max(worst, 1 - abs(t[0] - 1) ** 2 - abs(t[1]) ** 2)
            s = [float(p.norm) / float(p.profile_norm) for p in ports]          # the read-out with m instead
            worst_old = max(worst_old, 1 - abs(t[0] * s[0] - 1) ** 2 - abs(t[1] * s[1]) ** 2)
        lost.append(worst)
        old.append(worst_old)
    rate, rate_old = R.rate(*lost), R.rate(*old)
    print("[measure] lost power, k=1, n=4, 8: %s (rate %.3f); with m: %s (rate %.3f)" % (lost, rate, old, rate_old))
    assert rate_old <= 2.6, "control: the analytic read-out loses power at rate 2"
    assert rate >= 3.0, "lost power rate %.3f (%s)" % (rate, lost)


# ======================================================================================
# test 3 (5.3, 7.6): S11 against the sparse bordered rank-one reference; 1 - |S21| = O(h^4)
# ======================================================================================
# catches (2.2, 7.6 test 3): an S11 biased by delta (the analytic m in amplitude: planted error 1, or a norm of the
# wrong space) -- the complex S11 of the port's full-trace system read with amplitude must lie within the measured
# distance of the rank-one reference (port terms gamma c_F c_F^T / m_P, mine): the two differ by the absorption of
# the non-mode part of the trace, O(h^4). At degree 1 that is far below delta (an S11 biased by delta fails); at
# degree 2 it is of the order of delta itself (both O(h^4), 0.6 to 0.8 delta here, as the measurement found for
# the lost power), so there the check is the level and the rate >= 3 between n = 2 and 4, and the bias is caught by
# the power identity instead. The rank-one reference conserves power to round-off (its own check).
@needs_8_0
@pytest.mark.parametrize("k, n", CASES, ids=IDS)
def test_s11_against_the_rank_one_reference(k, n):
    worst, delta = rank_one_distance(k, n)
    tol = TOL_RANK_ONE[k, n]
    assert worst <= tol, "|S11 - S11_rank-one| %.3e > %.3e (delta %.3e)" % (worst, tol, delta)
    if k == 1:
        assert tol <= 0.2 * delta, "control: at degree 1 the tolerance is far below delta"
    else:
        coarse, fine = rank_one_distance(2, 2)[0], rank_one_distance(2, 4)[0]
        assert R.rate(coarse, fine) >= 3.0, "degree 2: |S11 - S11_rank-one| rate %.2f" % R.rate(coarse, fine)


#: |S11 - S11_rank-one|, maximum over 9, 10, 11 GHz: tolerance, 3 times the value measured with my mock (job
#: 4092307: 1.52e-3, 1.39e-4 at degree 1, n = 4, 8; 2.26e-3, 1.04e-4 at degree 2, n = 2, 4)
TOL_RANK_ONE = {(1, 4): 5e-3, (1, 8): 4.5e-4, (2, 2): 7e-3, (2, 4): 3.5e-4}
_RANK_ONE = {}


def rank_one_distance(k, n):
    """(max over the frequencies of |S11 - S11_rank-one|, delta) of the empty guide, computed once per process."""
    if (k, n) not in _RANK_ONE:
        st = setup(n, k)
        mode = PR.te10()
        ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
        refs = [PR.dense_port(st.V, st.facets(name), mode) for name in ("port1", "port2")]
        mps = [PR.projection(ref, rim_mask(st, name, mode)[0])[0] for ref, name in zip(refs, ("port1", "port2"))]
        delta = 1 - mps[0] / refs[0]["m"]
        worst = 0.0
        for f in PR.FREQS:
            g = 1j * PR.beta_of(f)
            E = solve(st, ports, f)
            S11 = complex(ports[0].amplitude(E)) - 1
            S21 = complex(ports[1].amplitude(E))
            lam, _ = PR.bordered_rank_one(st.S, st.M, PR.k0_of(f), st.pec, [(r["c"], m) for r, m in zip(refs, mps)],
                                          [g, g])
            R11, R21 = complex(lam[0]) - 1, complex(lam[1])
            assert abs(1 - abs(R11) ** 2 - abs(R21) ** 2) <= 1e-11, "control: the rank-one reference conserves power"
            err = abs(S11 - R11)
            worst = max(worst, err)
            print("[measure] rank-one k=%d n=%d f=%.1f GHz: |S11| %.3e, |S11_ref| %.3e, |S11 - S11_ref| %.3e, "
                  "|S21 - S21_ref| %.3e, delta %.3e" % (k, n, f / 1e9, abs(S11), abs(R11), err, abs(S21 - R21),
                                                        delta))
        _RANK_ONE[k, n] = (worst, delta)
    return _RANK_ONE[k, n]


# catches (7.6 test 3): 1 - |S21| of the empty guide that is not O(h^4) at degree 1 -- with the analytic m it is
# about delta = O(h^2): 1 - |S21| must be below delta / 5 on both meshes (measured 0.058 and 0.019 delta) and fall
# at rate >= 3 (measured 3.55; n = 4, 8)
@needs_8_0
def test_one_minus_s21_is_order_h4_at_degree_1():
    mode = PR.te10()
    gaps, deltas = [], []
    for n in (4, 8):
        st = setup(n, 1)
        ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
        worst = 0.0
        for f in PR.FREQS:
            E = solve(st, ports, f)
            worst = max(worst, 1 - abs(complex(ports[1].amplitude(E))))
        gaps.append(worst)
        deltas.append(delta_of(ports[0]))
    rate = R.rate(*gaps)
    print("[measure] 1 - |S21|, k=1, n=4, 8: %s (rate %.3f), delta %s" % (gaps, rate, deltas))
    for gap, delta in zip(gaps, deltas):
        assert 0 <= gap <= delta / 5, "1 - |S21| = %.3e is not far below delta = %.3e" % (gap, delta)
    assert rate >= 3.0, "1 - |S21| rate %.3f" % rate


# ======================================================================================
# test 4 (5.4, 7.6): the dielectric plug against the example's analytic values
# ======================================================================================
# catches (test 4, 7.6): S-parameters of the plug (eps_r = 1.5 in 5 mm < z < 15 mm) off the analytic values by more
# than the volume error and a fraction of delta -- the complex error of the read-out with m_P must be at most 5 times
# the empty guide's phase error |S21 - e^{-i beta L}| on the same mesh plus delta / 4 (measured with my mock, job
# 4092307: error / phase error 1.88, 1.58 at degree 1, n = 4, 8; 0.85, 1.34 at degree 2, n = 2, 4); at degree 1 also
# ||S21| - |S21_analytic|| <= delta / 2 (measured 0.36 delta at n = 4 and 8; the analytic m gives 0.81 and 0.79
# delta: the control. The margins are 1.4 and 1.6 only, but the quantity is fixed by the discrete system, see the
# module docstring); the example's solve_sweep on the same mesh equals the port pipeline (it reads with port.norm,
# now m_P)
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_plug_against_the_analytic_values(k):
    ex = R.example()
    mode = PR.te10()
    freqs = torch.tensor(PR.FREQS, dtype=DT)
    S11_ref, S21_ref = ex.analytic(PR.A, PR.L, freqs, eps_r=PR.PLUG_EPS, plug=PR.PLUG)
    for n in ((4, 8) if k == 1 else (2, 4)):
        st = setup(n, k, "plug")
        ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
        S11, S21, O11, O21 = [], [], [], []
        for f in PR.FREQS:
            E = solve(st, ports, f)
            t = [complex(p.amplitude(E)) for p in ports]
            S11.append(t[0] - 1)
            S21.append(t[1])
            s = [float(p.norm) / float(p.profile_norm) for p in ports]
            O11.append(t[0] * s[0] - 1)
            O21.append(t[1] * s[1])
        S11, S21 = torch.tensor(S11, dtype=C128), torch.tensor(S21, dtype=C128)
        O11, O21 = torch.tensor(O11, dtype=C128), torch.tensor(O21, dtype=C128)
        err = max(float((S11 - S11_ref).abs().max()), float((S21 - S21_ref).abs().max()))
        err_old = max(float((O11 - S11_ref).abs().max()), float((O21 - S21_ref).abs().max()))
        mag = float((S21.abs() - S21_ref.abs()).abs().max())
        mag_old = float((O21.abs() - S21_ref.abs()).abs().max())
        empty = setup(n, k)
        eports = [WP(empty.vol, name, mode) for name in ("port1", "port2")]
        vol_err = 0.0
        for f in PR.FREQS:
            E = solve(empty, eports, f)
            vol_err = max(vol_err, abs(complex(eports[1].amplitude(E)) - complex(np.exp(-1j * PR.beta_of(f) * PR.L))))
        delta = delta_of(ports[0])
        X11, X21 = ex.solve_sweep(st.mesh, PR.A, PR.B, PR.L, freqs, eps_r=PR.PLUG_EPS, plug=PR.PLUG, degree=k)
        print("[measure] plug k=%d n=%d: error %.3e (with m %.3e), empty-guide phase error %.3e, delta %.3e, "
              "||S21| - |S21_ref|| %.3e (with m %.3e), solve_sweep vs port pipeline %.2e" % (
                  k, n, err, err_old, vol_err, delta, mag, mag_old,
                  float(torch.stack([X11 - S11, X21 - S21]).abs().max())))
        close(torch.stack([X11, X21]), torch.stack([S11, S21]), rtol=1e-8, atol=1e-10,
              what="the example's solve_sweep against the port pipeline on the same mesh")
        assert err <= 5 * vol_err + delta / 4, "plug error %.3e > 5 x %.3e + %.3e / 4" % (err, vol_err, delta)
        if k == 1:
            assert mag_old > delta / 2, "control: the analytic m lowers |S21| by about delta"
            assert mag <= delta / 2, "||S21| - |S21_analytic|| %.3e > delta / 2 = %.3e" % (mag, delta / 2)


# ======================================================================================
# test 5 (3.2, 7.2, 7.3, 5.5, 7.6): the forms of dirichlet, the inference, the errors
# ======================================================================================
# catches (7.2.1, 7.2.2, 3.2): a form of dirichlet not honoured -- the Condenser's mask, a side-set name (planted
# error 3 when combined with the partial selection below), a list and a tuple of names, a partial selection (the
# walls x = const only: exact on those rim DOFs), False (no Dirichlet DOFs: m_full), None and the default (the
# inferred PEC rim); dirichlet that is not D & P (planted error 15: the given mask), not a copy (planted error 11);
# degrees 1 and 2
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_dirichlet_forms_on_a_pec_guide(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    f = st.facets("port1")
    ref = PR.dense_port(st.V, f, mode)
    D_all, cls = rim_mask(st, "port1", mode)
    ends = PR.edge_ends(st.mesh, cls["edges"])
    on_x = ((ends[:, :, 0].abs() < 1e-12) | ((ends[:, :, 0] - PR.A).abs() < 1e-12)).all(1)
    D_x = PR.edge_dofs(st.V, cls["edges"][on_x], N=st.N)
    D_y = PR.edge_dofs(st.V, cls["edges"][~on_x], N=st.N)
    m_P, m_x, m_y, m_full = (PR.projection(ref, D)[0] for D in (D_all, D_x, D_y, None))
    print("[measure] forms k=%d: m_P %.10e, x walls only %.10e, y walls only %.10e, m_full %.10e" % (
        k, m_P, m_x, m_y, m_full))
    values = [m_P, m_x, m_y, m_full]
    assert min(abs(a - b) for i, a in enumerate(values) for b in values[i + 1:]) > 1e-9 * m_P, \
        "control: the four Dirichlet sets give different norms"
    mask = st.vol.layout.boundary_mask("E", selector="pec")
    assert int(mask.sum()) > int(D_all.sum()), "control: the Condenser's mask holds more than the port's rim"
    expected = {"default": (D_all, m_P), "None": (D_all, m_P), "mask": (D_all, m_P), "name": (D_all, m_P),
                "list": (D_all, m_P), "tuple of two": (D_all, m_P), "x walls": (D_x, m_x), "y walls": (D_y, m_y),
                "False": (torch.zeros_like(D_all), m_full)}
    given = {"None": None, "mask": mask, "name": "pec", "list": ["pec"], "tuple of two": ("pec_y", "pec_x"),
             "x walls": "pec_x", "y walls": ["pec_y"], "False": False}
    for label, (D, m) in expected.items():
        port = WP(st.vol, "port1", mode) if label == "default" else WP(st.vol, "port1", mode, dirichlet=given[label])
        assert torch.equal(port.dirichlet.cpu(), D), "dirichlet=%s: %d DOFs, expected %d" % (
            label, int(port.dirichlet.sum()), int(D.sum()))
        close(port.norm, m, what="norm with dirichlet=%s" % label, **TIGHT)
        close(port.profile_norm, ref["m"], what="profile_norm with dirichlet=%s" % label, **TIGHT)
    port = WP(st.vol, "port1", mode, dirichlet="pec")
    copy = port.dirichlet
    copy[:] = ~copy
    assert torch.equal(port.dirichlet.cpu(), D_all), "port.dirichlet must be a copy"
    close(port.norm, m_P, what="norm after the copy was changed", **TIGHT)


# catches (3.2, 7.3, 5.5): a partly Dirichlet rim -- the half guide x in [0, a/2] with PEC on x = 0, y = 0, y = b
# and a natural wall at x = a/2 (where TE10 is tangential: e . t = 1/a): the default must infer exactly the PEC part
# (marking the natural edges Dirichlet costs O(h): planted error 12, control printed), an explicit mask and the name
# give the same, False gives m_full; my two references agree; the power balance of the half guide holds to
# round-off with the port's amplitudes
@needs_8_0
@pytest.mark.parametrize("k, n", [(1, 4), (2, 2)], ids=["k1-n4", "k2-n2"])
def test_partly_dirichlet_rim_of_a_half_guide(k, n):
    st = setup(n, k, "half")
    mode = PR.te10()
    f = st.facets("port1")
    ref = PR.dense_port(st.V, f, mode)
    D, cls = rim_mask(st, "port1", mode)
    natural = ~cls["dirichlet"]
    ends = PR.edge_ends(st.mesh, cls["edges"])
    on_magnetic = ((ends[:, :, 0] - PR.A / 2).abs() < 1e-12).all(1)
    assert torch.equal(natural, on_magnetic), "control: exactly the edges on x = a/2 are natural"
    assert float(cls["ratio"][natural].min()) > 0.5 and float(cls["ratio"][~natural].max()) < 1e-13
    D_all = PR.edge_dofs(st.V, cls["edges"], N=st.N)
    m_P, m_all, m_full = (PR.projection(ref, X)[0] for X in (D, D_all, None))
    face = PR.face_projection(st.mesh, f, mode, k, 2 * k, PR.on_planes((0, 0.0), (1, 0.0), (1, PR.B)))
    close(face["m_P"], m_P, rtol=1e-11, what="control: my two references of m_P (half guide)")
    print("[measure] half guide k=%d n=%d: (m_allrim - m_P)/m %.3e, (m_full - m_P)/m %.3e, delta %.3e" % (
        k, n, (m_all - m_P) / ref["m"], (m_full - m_P) / ref["m"], 1 - m_P / ref["m"]))
    assert (m_P - m_all) / ref["m"] > 1e-3, "control: calling the natural edges Dirichlet costs O(h)"
    for label, kwargs in (("default", {}), ("mask", {"dirichlet": st.pec}), ("name", {"dirichlet": "pec"})):
        port = WP(st.vol, "port1", mode, **kwargs)
        assert torch.equal(port.dirichlet.cpu(), D), "dirichlet (%s)" % label
        close(port.norm, m_P, what="norm (%s), half guide" % label, **TIGHT)
    free = WP(st.vol, "port1", mode, dirichlet=False)
    assert not bool(free.dirichlet.any())
    close(free.norm, m_full, what="norm with dirichlet=False, half guide", **TIGHT)
    ports = [WP(st.vol, name, mode) for name in ("port1", "port2")]
    refs = [ref, PR.dense_port(st.V, st.facets("port2"), mode)]
    masks = [D, rim_mask(st, "port2", mode)[0]]
    f0 = PR.FREQS[1]
    g = 1j * PR.beta_of(f0)
    E = solve(st, ports, f0)
    S11, S21 = complex(ports[0].amplitude(E)) - 1, complex(ports[1].amplitude(E))
    lost = 1 - abs(S11) ** 2 - abs(S21) ** 2
    _, rhs, _ = PR.energy_identity(E, refs, masks, [g, g])
    print("[measure] half guide k=%d n=%d power: lost %.4e, rhs %.4e" % (k, n, lost, rhs))
    assert abs(lost - rhs) <= IDENTITY_ATOL


def _wall_profile(x):
    """A smooth profile whose tangential part vanishes on no wall: e . y^ = 1 + 0.5 sin(pi x / a) on x = 0, a and
    e . x^ = 0.4 +- 0.2 on y = 0, b."""
    out = torch.zeros_like(x)
    out[..., 0] = 0.4 + 0.2 * torch.cos(math.pi * x[..., 1] / PR.B)
    out[..., 1] = 1.0 + 0.5 * torch.sin(math.pi * x[..., 0] / PR.A)
    return out


# catches (3.2, 7.6 test 5, planted error 3): a profile whose tangential part does not vanish on the rim gives no
# Dirichlet rim by default (m_full), while dirichlet="pec" constrains the whole rim -- the side-set name must not be
# ignored (falling back to the inference would give m_full); a mask gives the same as the name
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_a_profile_with_a_tangential_part_on_the_rim(k):
    st = setup(4 if k == 1 else 2, k)
    f = st.facets("port1")
    ref = PR.dense_port(st.V, f, _wall_profile)
    _, cls = rim_mask(st, "port1", _wall_profile)
    assert float(cls["ratio"].min()) > 1e-2, "control: e . t vanishes on no rim edge"
    D_all = PR.edge_dofs(st.V, cls["edges"], N=st.N)
    m_P, m_full = PR.projection(ref, D_all)[0], PR.projection(ref)[0]
    assert (m_full - m_P) > 1e-6 * m_full, "control: the rim matters"
    port = WP(st.vol, "port1", _wall_profile)
    assert not bool(port.dirichlet.any()), "default: no Dirichlet rim when e . t vanishes nowhere on it"
    close(port.norm, m_full, what="default norm = m_full", **TIGHT)
    for label, given in (("'pec'", "pec"), ("['pec']", ["pec"]), ("the mask", st.pec)):
        port = WP(st.vol, "port1", _wall_profile, dirichlet=given)
        assert torch.equal(port.dirichlet.cpu(), D_all), "dirichlet=%s ignored" % label
        close(port.norm, m_P, what="norm with the whole rim constrained (%s)" % label, **TIGHT)


# catches (7.3.4, 7.2.4, 7.6 test 5, planted errors 3 and 14): a tensor profile on a 3-D port with rim edges and no
# dirichlet must raise ValueError (no silent fallback); with dirichlet="pec", a mask or False it works and equals
# the callable's port with the same set
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_a_tensor_profile_needs_dirichlet(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    f = st.facets("port1")
    geo = R.facet_geometry(st.mesh, f, R.library_facet_rule(3, 2 * k))
    values = mode(geo["x"])
    with pytest.raises(ValueError):
        WP(st.vol, "port1", values)
    with pytest.raises(ValueError):
        WP(st.vol, "port1", values, dirichlet=None)
    callable_port = WP(st.vol, "port1", mode)
    ref = PR.dense_port(st.V, f, values)
    for given in ("pec", st.pec, ("pec_x", "pec_y")):
        port = WP(st.vol, "port1", values, dirichlet=given)
        assert torch.equal(port.dirichlet.cpu(), callable_port.dirichlet.cpu())
        close(port.norm, callable_port.norm, what="tensor profile with dirichlet", **TIGHT)
    port = WP(st.vol, "port1", values, dirichlet=False)
    close(port.norm, PR.projection(ref)[0], what="tensor profile, dirichlet=False: m_full", **TIGHT)


# catches (7.3.2, 7.6, planted error 5): a classification that depends on the normal part of the profile -- the rim
# threshold normalised by max |e| instead of max |n x e|: e and e + s n (s = 1e4 max |e|, the normal of the port)
# must give the same Dirichlet set and norm; on a full guide with TE10 shifted by 1e-6 a (e . t ~ 3e-6 max |n x e| on
# the walls x = const: free; 0 on y = const: Dirichlet) and on the half guide (natural wall), both ports
@needs_8_0
@pytest.mark.parametrize("case", ["shifted-te10", "half-guide"])
def test_e_and_e_plus_s_n_classify_alike(case):
    st = setup(4, 1, "empty" if case == "shifted-te10" else "half")
    mode = PR.te10(corner=(-1e-6 * PR.A, 0.0, 0.0)) if case == "shifted-te10" else PR.te10()
    for name, n0 in (("port1", (0.0, 0.0, -1.0)), ("port2", (0.0, 0.0, 1.0))):
        D, cls = rim_mask(st, name, mode)
        assert bool(cls["dirichlet"].any()) and bool((~cls["dirichlet"]).any()), "control: both kinds of edges"
        top = float(cls["ratio"].max())
        s = 1e4 / PR.A
        if case == "shifted-te10":
            free = cls["ratio"][~cls["dirichlet"]]
            assert float(free.max()) < 1e-4 and float(free.min()) > 1e-6, \
                "control: the free edges lie below sqrt(eps) max|e| / max|n x e| (%s)" % free.tolist()
        normal = torch.tensor(n0, dtype=DT)

        def with_normal(x, _mode=mode, _n=normal, _s=s):
            return _mode(x) + _s * _n.to(x)
        p, pn = WP(st.vol, name, mode), WP(st.vol, name, with_normal)
        ref = PR.dense_port(st.V, st.facets(name), mode)
        m_P = PR.projection(ref, D)[0]
        print("[measure] e + s n (%s, %s): ratios %.2e .. %.2e, %d Dirichlet edges of %d" % (
            case, name, float(cls["ratio"].min()), top, int(cls["dirichlet"].sum()), len(cls["edges"])))
        assert torch.equal(p.dirichlet.cpu(), D) and torch.equal(pn.dirichlet.cpu(), D), \
            "the normal part changed the classification (%d, %d, mine %d)" % (
                int(p.dirichlet.sum()), int(pn.dirichlet.sum()), int(D.sum()))
        close(p.norm, m_P, what="norm of e", **TIGHT)
        close(pn.norm, m_P, what="norm of e + s n", **TIGHT)


# catches (7.3.2, 7.6, planted error 8): eps of the port's dtype only -- a float32 callable on a float64 port (TE10
# evaluated in float32: e . t ~ 1e-7 max |n x e| on the wall x = a, above sqrt(eps64) and below sqrt(eps32)) must
# be classified with eps = max(eps(port), eps(profile)): the whole PEC rim; norm against my dense reference with
# the float32-rounded values
@needs_8_0
def test_a_float32_callable_on_a_float64_port():
    st = setup(4, 1)
    te = PR.te10()

    def mode32(x):
        return te(x.to(torch.float32))
    f = st.facets("port1")
    _, cls64 = rim_mask(st, "port1", mode32, eps=PR.EPS64)
    D32, cls32 = rim_mask(st, "port1", mode32, eps=PR.EPS32)
    print("[measure] float32 callable: rim ratios %s" % sorted(set("%.1e" % v for v in cls32["ratio"].tolist())))
    assert bool(cls32["dirichlet"].all()), "control: with eps32 the whole rim is Dirichlet"
    assert not bool(cls64["dirichlet"].all()), "control: with eps64 some rim edges would be free"
    port = WP(st.vol, "port1", mode32)
    assert port.dtype == DT and port.norm.dtype == DT
    assert torch.equal(port.dirichlet.cpu(), D32)
    ref = PR.dense_port(st.V, f, mode32)
    close(port.norm, PR.projection(ref, D32)[0], what="norm, float32 callable", **TIGHT)


# catches (3.3, 7.2.1, 7.2.4): the errors of the dirichlet argument and their order -- True, numbers and other types
# (TypeError), an unknown side set alone or in a sequence (KeyError), a boolean mask of the wrong shape and a facet
# mask (ValueError), an integer or floating tensor (facet ids: TypeError or ValueError), a mask that covers every port
# DOF (F empty: ValueError); the profile is checked before the argument (a complex or wrong-shape tensor profile with
# an unknown name raises the profile's error), the argument before the inference (a tensor profile with an unknown
# name raises KeyError, with a number TypeError)
@needs_8_0
def test_dirichlet_errors():
    st = setup(4, 1)
    mode = PR.te10()
    N = st.N
    for bad in (True, 1, 0, 1.0, 2.5j, object(), {"pec": True}, ["pec", 3], [3], (None,)):
        with pytest.raises(TypeError):
            WP(st.vol, "port1", mode, dirichlet=bad)
    with pytest.raises((TypeError, ValueError)):                 # a NumPy True: not a mask [N] in any reading
        WP(st.vol, "port1", mode, dirichlet=np.bool_(True))
    for bad in ("nope", ["pec", "nope"], ("nope",)):
        with pytest.raises(KeyError):
            WP(st.vol, "port1", mode, dirichlet=bad)
    n_facet = st.mesh.entities.n_facet
    assert n_facet != N, "control: a facet mask cannot pass for a DOF mask here"
    for bad in (torch.zeros(N + 1, dtype=torch.bool), torch.zeros(n_facet, dtype=torch.bool),
                torch.zeros(N, 1, dtype=torch.bool), torch.zeros(0, dtype=torch.bool)):
        with pytest.raises(ValueError):
            WP(st.vol, "port1", mode, dirichlet=bad)
    for bad in (torch.zeros(N), torch.arange(3), st.facets("pec"), torch.zeros(N, dtype=torch.long)):
        with pytest.raises((TypeError, ValueError)):
            WP(st.vol, "port1", mode, dirichlet=bad)
    P = PR.port_dofs(st.V, st.facets("port1"))
    for bad in (P, torch.ones(N, dtype=torch.bool)):
        with pytest.raises(ValueError):
            WP(st.vol, "port1", mode, dirichlet=bad)
    geo = R.facet_geometry(st.mesh, st.facets("port1"), R.library_facet_rule(3, 2))
    values = mode(geo["x"])
    with pytest.raises(TypeError):
        WP(st.vol, "port1", values.to(C128), dirichlet="nope")
    with pytest.raises(TypeError):
        WP(st.vol, "port1", lambda x: mode(x).to(C128), dirichlet="nope")
    with pytest.raises(ValueError):
        WP(st.vol, "port1", values[:, :1], dirichlet="nope")
    with pytest.raises(KeyError):
        WP(st.vol, "port1", values, dirichlet="nope")
    with pytest.raises(TypeError):
        WP(st.vol, "port1", values, dirichlet=1.5)


#: 7.1.1: the ValueError of a vanishing m_P names the vanishing projection
VANISHING = r"(?i)vanish|zero"


# catches (3.3, 7.1.1, planted error 9): a projection that vanishes must raise ValueError -- TE20 on a box one cell
# wide (the only free DOF, the diagonal, is orthogonal to TE20 by symmetry: my reference agrees), with the default
# and with dirichlet="pec", and a tensor profile built by me to be T-orthogonal to every free trace function of a
# regular guide; the same profiles with dirichlet=False work (m_full > 0)
@needs_8_0
def test_a_vanishing_projection_raises():
    g = PR.Guide([0.0, PR.A], [0.0, PR.B], PR.axis(0.0, PR.L, (), PR.A))
    st = Setup(g, 1)
    te20 = PR.te(2, 0)
    ref = PR.dense_port(st.V, st.facets("port1"), te20)
    D, cls = rim_mask(st, "port1", te20)
    assert bool(cls["dirichlet"].all()) and len(cls["edges"]) == 4
    m_P, m_full = PR.projection(ref, D)[0], PR.projection(ref)[0]
    print("[measure] TE20 on a one-cell box: m %.3e, m_P %.3e, m_full %.3e" % (ref["m"], m_P, m_full))
    assert m_P <= 1e-20 * ref["m"] and m_full > 1e-3 * ref["m"], "control: my m_P vanishes, m_full does not"
    with pytest.raises(ValueError, match=VANISHING):
        WP(st.vol, "port1", te20)
    with pytest.raises(ValueError, match=VANISHING):
        WP(st.vol, "port1", te20, dirichlet="pec")
    close(WP(st.vol, "port1", te20, dirichlet=False).norm, m_full, what="TE20, dirichlet=False", **TIGHT)
    assert float(WP(st.vol, "port1", PR.te10()).norm) > 0
    # a tensor profile orthogonal to the free trace space of a regular guide
    st = setup(4, 1)
    f = st.facets("port1")
    ref = PR.dense_port(st.V, f, PR.te10())
    D, _ = rim_mask(st, "port1", PR.te10())
    idx = ref["idx"]
    onD = D[idx]
    gen = torch.Generator().manual_seed(811)
    a = torch.zeros(len(idx), dtype=DT)
    a[onD] = torch.randn(int(onD.sum()), generator=gen, dtype=DT)
    T = ref["T"]
    a[~onD] = -torch.linalg.solve(T[~onD][:, ~onD], T[~onD][:, onD] @ a[onD])
    loc = torch.full((st.N,), -1, dtype=torch.long)
    loc[idx] = torch.arange(len(idx))
    coeff = torch.where(loc[ref["dofs"]] >= 0, a[loc[ref["dofs"]].clamp(min=0)], torch.zeros((), dtype=DT))
    psi = torch.einsum("fi,fqid->fqd", coeff, ref["value"])
    check = PR.dense_port(st.V, f, psi)
    assert float(check["c"][idx][~onD].abs().max()) <= 1e-12 * float(check["c"].abs().max()), "control: c_F = 0"
    with pytest.raises(ValueError, match=VANISHING):
        WP(st.vol, "port1", psi, dirichlet="pec")
    close(WP(st.vol, "port1", psi, dirichlet=False).norm, PR.projection(check)[0], what="psi, dirichlet=False",
          **TIGHT)


# catches (7.1.1): a T_FF that is not positive definite must raise ValueError -- degree 2 with the one-point facet
# rule (quadrature_order = 1 < 2 k): my T_FF with that rule is singular (control); with the default rule it works
@needs_8_0
def test_a_facet_rule_too_low_for_the_trace_space_raises():
    st = setup(2, 2)
    mode = PR.te10()
    f = st.facets("port1")
    ref = PR.dense_port(st.V, f, mode, order=1)
    D, _ = rim_mask(st, "port1", mode)
    keep = ~D[ref["idx"]]
    ev = torch.linalg.eigvalsh(ref["T"][keep][:, keep])
    print("[measure] order-1 rule at degree 2: eigenvalues of T_FF %.2e .. %.2e, %d of %d below 1e-12 max" % (
        float(ev.min()), float(ev.max()), int((ev < 1e-12 * ev.max()).sum()), len(ev)))
    assert float(ev.min()) <= 1e-12 * float(ev.max()), "control: T_FF is singular with the one-point rule"
    with pytest.raises(ValueError, match=r"quadrature[ _]order"):           # 7.1.1: the message names it
        WP(st.vol, "port1", mode, quadrature_order=1)
    assert float(WP(st.vol, "port1", mode).norm) > 0


# catches (7.2.5, 7.3.2): a callable profile evaluated anywhere but at the port's quadrature points and, for the
# inference, on the rim edges (the inference reading the profile at the facet points only, or on chords of other
# edges): every point the callable receives is a point of port.x or lies on a rim edge, and every rim edge carries
# at least 2 k + 2 distinct points inside it; the callable sees arrays [..., 3]
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_the_profile_is_evaluated_at_the_port_points_and_on_the_rim_edges(k):
    st = setup(4 if k == 1 else 2, k)
    te = PR.te10()
    calls = []

    def mode(x):
        assert x.shape[-1] == 3
        calls.append(x.detach().cpu().to(DT).reshape(-1, 3).clone())
        return te(x)
    port = WP(st.vol, "port1", mode)
    f = st.facets("port1")
    xq = port.x.detach().cpu().to(DT).reshape(-1, 3)
    ends = PR.edge_ends(st.mesh, PR.rim_edges(st.mesh, f))                         # [R, 2, 3]
    pts = torch.cat(calls)
    a, s = ends[:, 0], ends[:, 1] - ends[:, 0]
    rel = pts[:, None, :] - a[None]                                                # [M, R, 3]
    tpar = (rel * s[None]).sum(-1) / (s * s).sum(-1)[None]
    dist = (rel - tpar.clamp(0, 1)[..., None] * s[None]).norm(dim=-1)              # [M, R]
    tol = 1e-12 * PR.L
    at_port = (pts[:, None, :] - xq[None]).norm(dim=-1).min(1).values <= tol    # not cdist: its mm mode rounds
    on_rim = dist.min(1).values <= tol
    assert bool((at_port | on_rim).all()), "%d evaluation points neither at port.x nor on a rim edge" % int(
        (~(at_port | on_rim)).sum())
    inside = (dist <= tol) & (tpar > 1e-9) & (tpar < 1 - 1e-9)
    for r in range(len(ends)):
        distinct = torch.unique((tpar[inside[:, r], r] * 1e9).round())
        assert len(distinct) >= 2 * k + 2, "rim edge %d: %d distinct evaluation points" % (r, len(distinct))


# catches (7.3.1, 7.6 curved cells, planted error 19): the inference and m_P on tetra10 meshes -- (interior) curved
# interior cells, flat ports: the same Dirichlet set and norm as on the straight mesh and my face reference;
# (port-in-plane) the port's interior mid-edge nodes moved within the port plane: curved facets, the rim straight
# on the walls; (rim-bulge) one rim edge on x = 0 bulged into the guide: e . t = O(h) along its curve, so it is free
# (its chord lies on the wall: a classification on chords marks it Dirichlet); against my dense reference with my
# classification on the edges' own curves
@needs_8_0
@pytest.mark.parametrize("variant", ["interior", "port-in-plane", "rim-bulge"])
def test_tetra10_cells(variant):
    n, k = 4, 1
    h = PR.A / n
    rng = np.random.default_rng(812)
    top = (n, n // 2, 6)

    def on_boundary(gu, gv):
        return any((gu[d] == gv[d]) and gu[d] in (0, top[d]) for d in range(3))

    def curve(gu, gv, position):
        if variant == "rim-bulge":
            if gu[0] == gv[0] == 0 and gu[2] == gv[2] == 0 and sorted((gu[1], gv[1])) == [0, 1]:
                return (0.15 * h, 0.0, 0.0)
            return None
        if not on_boundary(gu, gv):
            d = rng.normal(size=3)
            return 0.08 * h * d / np.linalg.norm(d)
        if variant == "port-in-plane" and gu[2] == gv[2] == 0:
            walls = [(d, v) for d in (0, 1) for v in (0, top[d]) if gu[d] == gv[d] == v]
            if not walls:
                d = rng.normal(size=2)
                return tuple(0.08 * h * np.concatenate([d / np.linalg.norm(d), [0.0]]))
        return None
    g = PR.guide(n, order=2, curve=curve, seed=813)
    st = Setup(g, k)
    assert st.mesh.default_element_type == "tetra10"
    mode = PR.te10()
    f = st.facets("port1")
    D, cls = rim_mask(st, "port1", mode)
    chord = PR.classify_rim(st.mesh, f, mode, k, 2 * k, PR.EPS64, chord=True)
    if variant == "rim-bulge":
        assert int((~cls["dirichlet"]).sum()) == 1 and float(cls["ratio"].max()) > 1e-3, \
            "control: exactly the bulged edge is free on its curve"
        assert bool(chord["dirichlet"].all()), "control: on its chord it would be Dirichlet"
    else:
        assert bool(cls["dirichlet"].all()) and float(cls["ratio"].max()) < 1e-12
    ref = PR.dense_port(st.V, f, mode)
    m_P = PR.projection(ref, D)[0]
    port = WP(st.vol, "port1", mode)
    assert torch.equal(port.dirichlet.cpu(), D), "tetra10 (%s): dirichlet" % variant
    close(port.norm, m_P, rtol=1e-10, atol=1e-13, what="tetra10 (%s): norm" % variant)
    close(port.profile_norm, ref["m"], rtol=1e-10, atol=1e-13, what="tetra10 (%s): profile_norm" % variant)
    if variant == "interior":
        straight = WP(setup(n, k).vol, "port1", mode)
        close(port.norm, straight.norm, rtol=1e-10, atol=1e-13, what="flat ports: the norm of the straight mesh")
        face = PR.face_projection(st.mesh, f, mode, k, 2 * k, PR.on_planes(*PR.PEC_PLANES))
        close(port.norm, face["m_P"], rtol=1e-10, atol=1e-13, what="flat ports: my face reference")


# ======================================================================================
# 7.2.3: the set is frozen; update_points all or nothing
# ======================================================================================
# catches (7.2.3, planted error 6): update_points that infers the Dirichlet set again -- after a translation by
# a / 10 along x the profile no longer vanishes on the walls x = const (my classification at the moved points frees
# them), yet dirichlet stays and vector, profile_norm and norm are those of my reference at the moved points with
# the frozen set; explicit forms likewise; back at the original points the original values
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_update_points_keeps_the_dirichlet_set(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    f = st.facets("port1")
    p0 = st.mesh.points.detach().clone().to(DT)
    moved = p0 + torch.tensor([0.1 * PR.A, 0.0, 0.0], dtype=DT)
    D0, _ = rim_mask(st, "port1", mode)
    D1, _ = rim_mask(st, "port1", mode, points=moved)
    assert int(D1.sum()) < int(D0.sum()), "control: inferred again at the moved points, the set would shrink"
    ref1 = PR.dense_port(st.V, f, mode, points=moved)
    m_P1 = PR.projection(ref1, D0)[0]
    assert abs(PR.projection(ref1, D1)[0] - m_P1) > 1e-9 * m_P1, "control: the set matters at the moved points"
    for kwargs in ({}, {"dirichlet": "pec"}, {"dirichlet": st.pec}):
        port = WP(st.vol, "port1", mode, **kwargs)
        n0 = float(port.norm)
        port.update_points(moved)
        assert torch.equal(port.dirichlet.cpu(), D0), "update_points changed the Dirichlet set (%s)" % kwargs
        close(port.norm, m_P1, what="norm at the moved points, frozen set", **TIGHT)
        close(port.profile_norm, ref1["m"], what="profile_norm at the moved points", **TIGHT)
        close(port.vector, ref1["c"], what="vector at the moved points", **TIGHT)
        port.update_points(p0)
        close(port.norm, torch.tensor(n0, dtype=DT), what="norm back at the original points", **TIGHT)


# catches (7.2.3, 3.1, planted error 10): update_points that is not all or nothing -- a profile that fails at the
# new points (wrong shape), and a profile whose projection vanishes at the new points (TE20 on the box one cell
# wide after a shift along z) raise, and x, vector, profile_norm, norm, dirichlet and amplitude stay as before
@needs_8_0
@pytest.mark.parametrize("case", ["profile-fails", "projection-vanishes"])
def test_update_points_is_all_or_nothing(case):
    if case == "profile-fails":
        st = setup(4, 1)
        te = PR.te10()

        def mode(x):
            e = te(x)
            return e[..., :2] if float(x[..., 2].max()) > 1.5 * PR.L else e
    else:
        g = PR.Guide([0.0, PR.A], [0.0, PR.B], PR.axis(0.0, PR.L, (), PR.A))
        st = Setup(g, 1)
        te, te20 = PR.te10(), PR.te(2, 0)

        def mode(x):
            return te20(x) if float(x[..., 2].max()) > 1.5 * PR.L else te(x)
    port = WP(st.vol, "port1", mode)
    E = complex_vector(814, st.N)
    before = {"x": port.x.clone(), "vector": port.vector.clone(), "norm": port.norm.clone(),
              "profile_norm": port.profile_norm.clone(), "dirichlet": port.dirichlet.clone(),
              "amplitude": port.amplitude(E).clone()}
    shifted = st.mesh.points.detach().clone().to(DT) + torch.tensor([0.0, 0.0, 2 * PR.L], dtype=DT)
    with pytest.raises(ValueError):
        port.update_points(shifted)
    after = {"x": port.x, "vector": port.vector, "norm": port.norm, "profile_norm": port.profile_norm,
             "dirichlet": port.dirichlet, "amplitude": port.amplitude(E)}
    for key, value in before.items():
        if key == "dirichlet":
            assert torch.equal(after[key], value)
        else:
            close(after[key], value, rtol=0, atol=0, what="%s after a failed update_points (%s)" % (key, case))


# ======================================================================================
# 7.1.3: the read-out masks the Dirichlet DOFs
# ======================================================================================
# catches (7.1.3, planted error 7): amplitude that reads with c instead of c_F -- for any E, also with E_D != 0,
# amplitude(E) = (E_F . c_F) / m_P, without conjugation, batched, real and complex; vector and source keep c (6.2)
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_amplitude_reads_with_c_zeroed_on_the_dirichlet_dofs(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    f = st.facets("port1")
    port = WP(st.vol, "port1", mode)
    ref = PR.dense_port(st.V, f, mode)
    D, _ = rim_mask(st, "port1", mode)
    m_P = PR.projection(ref, D)[0]
    E = complex_vector(815, 3, st.N)
    t, _, _ = PR.readout(ref, D, E)
    close(port.amplitude(E), t, what="amplitude = (E_F . c_F) / m_P", **TIGHT)
    unmasked = (E @ ref["c"].to(C128)) / m_P
    assert float((unmasked - t).abs().min()) > 1e-6 * float(t.abs().max()), "control: E_D . c_D matters"
    Er = E.real.contiguous()
    tr, _, _ = PR.readout(ref, D, Er)
    out = port.amplitude(Er)
    assert out.dtype == DT and tuple(out.shape) == (3,)
    close(out, tr.real, what="amplitude of a real E", **TIGHT)
    close(port.vector, ref["c"], what="vector keeps c", **TIGHT)
    close(port.source(2j, 0.5), 2j * ref["c"].to(C128), what="source = 2 gamma a c", **TIGHT)


# ======================================================================================
# 7.1.2, 7.6: non-congruent ports, different profiles; reciprocity
# ======================================================================================
# catches (7.1.2, 7.6): S-parameters of ports with different m_P (a graded mesh: port2's grid differs from port1's)
# -- with S_q1 = sqrt(m_P,q / m_P,1) t_q / a_1 (equal beta) the energy identity holds to round-off for a drive at
# either port, and S12 = S21 to round-off (an amplitude with the analytic m breaks both at the level of
# delta_1 - delta_2, control)
@needs_8_0
@pytest.mark.parametrize("k, n", [(1, 4), (2, 2)], ids=["k1-n4", "k2-n2"])
def test_non_congruent_ports_power_balance_and_reciprocity(k, n):
    st = setup(n, k, "graded")
    mode = PR.te10()
    names = ("port1", "port2")
    ports = [WP(st.vol, name, mode) for name in names]
    refs = [PR.dense_port(st.V, st.facets(name), mode) for name in names]
    masks = [rim_mask(st, name, mode)[0] for name in names]
    for port, ref, mask in zip(ports, refs, masks):
        close(port.norm, PR.projection(ref, mask)[0], what="norm on a graded port", **TIGHT)
    d1, d2 = delta_of(ports[0]), delta_of(ports[1])
    print("[measure] graded guide k=%d n=%d: delta1 %.4e, delta2 %.4e, m_P1 %.6e, m_P2 %.6e" % (
        k, n, d1, d2, float(ports[0].norm), float(ports[1].norm)))
    assert abs(d1 - d2) > 1e-4 * max(d1, d2) and abs(d1 - d2) > 1e-8, "control: the port meshes differ"
    for f in PR.FREQS[:2]:
        g = 1j * PR.beta_of(f)
        S = [[None, None], [None, None]]
        for drive in (0, 1):
            E = solve(st, ports, f, drive=drive)
            other = 1 - drive
            t = [complex(p.amplitude(E)) for p in ports]
            S[drive][drive] = t[drive] - 1
            S[other][drive] = math.sqrt(float(ports[other].norm) / float(ports[drive].norm)) * t[other]
            lost = 1 - abs(S[drive][drive]) ** 2 - abs(S[other][drive]) ** 2
            _, rhs, S_ref = PR.energy_identity(E, refs, masks, [g, g], drive=drive)
            assert abs(lost - rhs) <= IDENTITY_ATOL, "identity, drive %d: %.6e vs %.6e" % (drive, lost, rhs)
            close(S[other][drive], S_ref[other], rtol=1e-9, atol=1e-12, what="S_%d%d" % (other + 1, drive + 1))
        print("[measure] graded k=%d n=%d f=%.0e: |S21 - S12| %.2e, |S11| %.3e, |S22| %.3e" % (
            k, n, f, abs(S[1][0] - S[0][1]), abs(S[0][0]), abs(S[1][1])))
        assert abs(S[1][0] - S[0][1]) <= 1e-10, "reciprocity: S21 %r, S12 %r" % (S[1][0], S[0][1])
    # different gamma at the two ports (a mismatched termination): the identity with the weights Im(gamma_p)
    f = PR.FREQS[0]
    gammas = [1j * PR.beta_of(f), 1.3j * PR.beta_of(f)]
    E = solve(st, ports, f, gammas=gammas)
    t = [complex(p.amplitude(E)) for p in ports]
    S11 = t[0] - 1
    S21 = math.sqrt(1.3 * float(ports[1].norm) / float(ports[0].norm)) * t[1]
    _, rhs, _ = PR.energy_identity(E, refs, masks, gammas)
    print("[measure] graded k=%d n=%d, gamma2 = 1.3 gamma1: |S11| %.3e, lost %.4e, rhs %.4e" % (
        k, n, abs(S11), 1 - abs(S11) ** 2 - abs(S21) ** 2, rhs))
    assert abs(1 - abs(S11) ** 2 - abs(S21) ** 2 - rhs) <= IDENTITY_ATOL


# catches (2.3, 7.1.2): S-parameters that depend on the scale or the sign convention of a profile -- port2 with
# -2.5 e: norm and profile_norm scale by 6.25, the Dirichlet set and the operator stay, and S21 by the general formula
# changes sign only
@needs_8_0
def test_the_s_parameters_do_not_depend_on_the_scale_of_a_profile():
    st = setup(4, 1)
    mode = PR.te10()
    p1, p2 = WP(st.vol, "port1", mode), WP(st.vol, "port2", mode)
    p2s = WP(st.vol, "port2", lambda x: -2.5 * mode(x))
    close(p2s.norm, 6.25 * p2.norm, what="norm of a scaled profile", **TIGHT)
    close(p2s.profile_norm, 6.25 * p2.profile_norm, what="profile_norm of a scaled profile", **TIGHT)
    assert torch.equal(p2s.dirichlet, p2.dirichlet)
    f = PR.FREQS[0]
    E = solve(st, (p1, p2), f)
    S21 = math.sqrt(float(p2.norm) / float(p1.norm)) * complex(p2.amplitude(E))
    S21s = math.sqrt(float(p2s.norm) / float(p1.norm)) * complex(p2s.amplitude(E))
    close(S21s, -S21, rtol=1e-12, atol=1e-14, what="S21 with -2.5 e at port 2")


# ======================================================================================
# 7.3.1, 7.6: 2-D ports
# ======================================================================================
def _tm1(width):
    def e(x):
        out = torch.zeros_like(x)
        out[..., 1] = torch.cos(math.pi * x[..., 1] / width)
        return out
    return e


# catches (7.3.1, 7.6): 2-D ports -- no rim (the port's DOFs are on its edges only): dirichlet empty by default and
# with "pec" or the Condenser's mask; norm = the L2 projection of n x e onto P_{k-1} on every port edge (my line
# reference) for the TM1 profile cos(pi y / w) of a parallel-plate guide; an explicit mask is honoured (the DOFs
# of one port edge: that edge drops out); a mask of every port DOF raises; a tensor profile needs no dirichlet; the
# power balance with the port's amplitudes holds to round-off (gamma = i k0^2 / beta of TM1)
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_2d_ports(k):
    length, width = 0.03, 0.01
    mesh = PR.plate(9 if k == 1 else 6, 3 if k == 1 else 2, length, width, seed=816 + k)
    V = FS(mesh, k)
    vol, S, M = PR.volume(V)
    N = V.n_dofs
    mode = _tm1(width)
    f1 = mesh.entities.side_set_facets("port1").cpu()
    m, m_P, _ = PR.line_projection(mesh, f1, mode, k, 2 * k)
    assert m_P < (1 - 1e-6) * m, "control: delta > 0"
    pec = vol.layout.boundary_mask("E", selector="pec")
    for kwargs in ({}, {"dirichlet": "pec"}, {"dirichlet": pec}, {"dirichlet": False}):
        port = WP(vol, "port1", mode, **kwargs)
        assert not bool(port.dirichlet.any()), "2-D: no rim (%s)" % kwargs
        close(port.norm, m_P, what="2-D norm (%s)" % kwargs, **TIGHT)
        close(port.profile_norm, m, what="2-D profile_norm", **TIGHT)
    first = int(f1[0])
    mask = torch.zeros(N, dtype=torch.bool)
    mask[V.entity_dofs(1)[first]] = True
    port = WP(vol, "port1", mode, dirichlet=mask)
    assert torch.equal(port.dirichlet.cpu(), mask)
    close(port.norm, PR.line_projection(mesh, f1, mode, k, 2 * k, excluded=(first,))[1],
          what="2-D norm without the masked edge", **TIGHT)
    with pytest.raises(ValueError):
        WP(vol, "port1", mode, dirichlet=PR.port_dofs(V, f1))
    geo = R.facet_geometry(mesh, f1, R.library_facet_rule(2, 2 * k))
    tensor_port = WP(vol, "port1", mode(geo["x"]))
    close(tensor_port.norm, m_P, what="2-D tensor profile without dirichlet", **TIGHT)
    ports = [WP(vol, name, mode) for name in ("port1", "port2")]
    refs = [PR.dense_port(V, mesh.entities.side_set_facets(name).cpu(), mode) for name in ("port1", "port2")]
    none = torch.zeros(N, dtype=torch.bool)
    freq = 20e9
    k0 = PR.k0_of(freq)
    beta = math.sqrt(k0 ** 2 - (math.pi / width) ** 2)
    g = 1j * k0 ** 2 / beta
    A = S - (k0 * k0) * M + ports[0].matrix(g, like=S) + ports[1].matrix(g, like=S)
    E = PR.condensed_solve(A, ports[0].source(g), pec.cpu())
    S11, S21 = complex(ports[0].amplitude(E)) - 1, complex(ports[1].amplitude(E))
    lost = 1 - abs(S11) ** 2 - abs(S21) ** 2
    _, rhs, _ = PR.energy_identity(E, refs, [none, none], [g, g])
    print("[measure] 2-D k=%d: delta %.3e, lost %.4e, rhs %.4e, |S11| %.3e, |S21 - e^-ibL| %.3e" % (
        k, 1 - m_P / m, lost, rhs, abs(S11), abs(S21 - complex(np.exp(-1j * beta * length)))))
    assert abs(lost - rhs) <= IDENTITY_ATOL


# ======================================================================================
# 7.4, 7.6: float32, multi-field assemblers
# ======================================================================================
# catches (7.4, 7.6): a float32 port -- norm and profile_norm in float32 (the face solve in float64, cast), equal to
# the float64 port's to float32 accuracy; the same Dirichlet set (eps32 threshold); amplitude in the promoted dtype
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_a_float32_port(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    p64 = WP(st.vol, "port1", mode)
    vol32 = PR.volume(st.V)[0].float()
    p32 = WP(vol32, "port1", mode)
    assert p32.dtype == torch.float32
    for attr in ("norm", "profile_norm", "vector"):
        assert getattr(p32, attr).dtype == torch.float32, attr
    print("[measure] float32 port k=%d: norm %.3e, profile_norm %.3e relative to the float64 port" % (
        k, abs(float(p32.norm) / float(p64.norm) - 1), abs(float(p32.profile_norm) / float(p64.profile_norm) - 1)))
    close(p32.norm, p64.norm, rtol=2e-5, atol=0, what="float32 norm")
    close(p32.profile_norm, p64.profile_norm, rtol=2e-5, atol=0, what="float32 profile_norm")
    close(p32.vector, p64.vector, rtol=1e-4, atol=1e-5, what="float32 vector")
    assert torch.equal(p32.dirichlet.cpu(), p64.dirichlet.cpu())
    E = complex_vector(817, st.N)
    out = p32.amplitude(E)
    assert out.dtype == C128
    close(out, p64.amplitude(E), rtol=1e-4, atol=1e-6, what="float32 amplitude")
    assert p32.amplitude(E.to(torch.complex64)).dtype == torch.complex64


# catches (7.2.1, 7.2.2, 7.6): a port on an assembler with two fields (a Lagrange field first, so the port's field
# sits at an offset) and a global mask that also marks DOFs of the other field: dirichlet = D & P of the port's
# field only, norm, profile_norm and amplitude equal to the single-field port's; the name form too
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_a_port_on_a_multi_field_assembler(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    single = WP(st.vol, "port1", mode)
    Vp = FS(st.mesh, 1, family="Lagrange")
    vol2 = R.form_class([R.sfield("p", "q"), R.sfield("E", "F")],
                        forward=lambda self, p, q, E, F: (p * q).sum() + (E * F).sum()).from_spaces({"p": Vp,
                                                                                                    "E": st.V})
    off, N2 = vol2.layout.offsets["E"], vol2.layout.n_dofs
    assert off > 0 and N2 == off + st.N
    mask = vol2.layout.boundary_mask("E", selector="pec") | vol2.layout.boundary_mask("p")
    assert bool(mask[:off].any()), "control: the mask marks DOFs of the other field"
    expected = torch.zeros(N2, dtype=torch.bool)
    expected[off:] = single.dirichlet.cpu()
    E2 = complex_vector(818, N2)
    for kwargs in ({}, {"dirichlet": mask}, {"dirichlet": "pec"}):
        port = WP(vol2, "port1", mode, field="E", **kwargs)
        assert torch.equal(port.dirichlet.cpu(), expected), "multi-field dirichlet (%s)" % list(kwargs)
        close(port.norm, single.norm, what="multi-field norm", **TIGHT)
        close(port.profile_norm, single.profile_norm, what="multi-field profile_norm", **TIGHT)
        close(port.amplitude(E2), single.amplitude(E2[off:]), what="multi-field amplitude", **TIGHT)


# ======================================================================================
# 2.4, 7.4: gradients; a first use under inference_mode
# ======================================================================================
# catches (2.4, 7.4, test 6, planted errors 4 and 6): norm and amplitude(E) not differentiable in the points or with
# a wrong gradient -- T_FF detached in m_P (the term -u^T dT u is a sizeable part of the derivative: control), the
# Dirichlet set inferred again at perturbed points (the norm jumps) -- against central differences of the port
# itself (update_points at p +- h d, h = 1e-7 m), on PEC guides (a non-empty inferred rim), degrees 1 and 2
@needs_8_0
@pytest.mark.parametrize("k", [1, 2])
def test_gradients_of_norm_and_amplitude(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    f = st.facets("port1")
    port = WP(st.vol, "port1", mode)
    D0 = port.dirichlet.cpu().clone()
    assert bool(D0.any()), "control: a non-empty rim"
    gen = torch.Generator().manual_seed(819)
    p0 = st.mesh.points.detach().clone().to(DT)
    d = torch.randn(p0.shape, generator=gen, dtype=DT)
    E = complex_vector(820, st.N)
    p = p0.clone().requires_grad_(True)
    port.update_points(p)
    gn, = torch.autograd.grad(port.norm, p, retain_graph=True)
    amp = port.amplitude(E)
    gr, = torch.autograd.grad(amp.real, p, retain_graph=True)
    gi, = torch.autograd.grad(amp.imag, p)
    h = 1e-7

    def at(q):
        port.update_points(q)
        return float(port.norm), complex(port.amplitude(E))
    (n_p, a_p), (n_m, a_m) = at(p0 + h * d), at(p0 - h * d)
    fd_n, fd_a = (n_p - n_m) / (2 * h), (a_p - a_m) / (2 * h)
    # control: the part -u^T dT u of the derivative, from my dense reference (u frozen at p0)
    ref0 = PR.dense_port(st.V, f, mode)
    _, _, u = PR.projection(ref0, D0)
    uP = u[ref0["idx"]]
    Tp, Tm = (PR.dense_port(st.V, f, mode, points=p0 + s * h * d)["T"] for s in (1, -1))
    t_part = -float(uP @ ((Tp - Tm) / (2 * h)) @ uP)
    print("[measure] gradients k=%d: d norm %.6e (fd %.6e, T part %.3e), d amp %s (fd %s)" % (
        k, float((gn * d).sum()), fd_n, t_part, complex(float((gr * d).sum()), float((gi * d).sum())), fd_a))
    assert abs(t_part) > 1e-2 * abs(fd_n), "control: the T part of the derivative matters"
    close((gn * d).sum(), torch.tensor(fd_n, dtype=DT), rtol=1e-6, atol=1e-9, what="d norm / d points")
    close((gr * d).sum(), torch.tensor(fd_a.real, dtype=DT), rtol=1e-6, atol=1e-9 * abs(fd_a),
          what="d Re amplitude / d points")
    close((gi * d).sum(), torch.tensor(fd_a.imag, dtype=DT), rtol=1e-6, atol=1e-9 * abs(fd_a),
          what="d Im amplitude / d points")


_INFERENCE_SCRIPT = r'''
import json, sys, torch
from tests.space import _port_norm_reference as PR
from tensormesh.space import FunctionSpace, WavePort
mode = PR.te10()
out = {}


def gradient(port, mesh, n_dofs):
    """(norm, d(norm + amplitude(E)) / d points) after update_points(points that require grad); an error fails."""
    p = mesh.points.detach().clone().to(torch.float64).requires_grad_(True)
    port.update_points(p)
    E = torch.linspace(-1, 1, n_dofs, dtype=torch.float64)
    grad, = torch.autograd.grad(port.norm + port.amplitude(E), p)
    return float(port.norm), grad.reshape(-1).tolist()


if sys.argv[1] == "inference":
    with torch.inference_mode():                     # the first use of everything in this process
        g0 = PR.guide(4)
        V0 = FunctionSpace(g0.mesh, "N1curl", 1)
        port0 = WavePort(PR.volume(V0)[0], "port1", mode)
        out["norm under inference mode"] = float(port0.norm)
        out["amplitude under inference mode"] = float(port0.amplitude(torch.ones(V0.n_dofs, dtype=torch.float64)))
    # the port built under inference mode, differentiated afterwards: its own state (cached index tensors, masks)
    # was created there and must not poison autograd
    out["norm built under inference mode"], out["grad built under inference mode"] = gradient(port0, g0.mesh,
                                                                                              V0.n_dofs)
g = PR.guide(4)
V = FunctionSpace(g.mesh, "N1curl", 1)
out["norm"], out["grad"] = gradient(WavePort(PR.volume(V)[0], "port1", mode), g.mesh, V.n_dofs)
print("RESULT " + json.dumps(out))
'''


def _run_script(mode):
    run = subprocess.run([sys.executable, "-c", _INFERENCE_SCRIPT, mode], cwd=ROOT, capture_output=True, text=True,
                         timeout=900, env=dict(os.environ))
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    assert run.returncode == 0 and lines, "the subprocess (%s) failed:\n%s\n%s" % (mode, run.stdout[-3000:],
                                                                                 run.stderr[-3000:])
    return json.loads(lines[-1][len("RESULT "):])


# catches (7.6, planted error 20): state of the new code poisoned by a first use under torch.inference_mode -- in a
# fresh process the first port of the process is built and read under inference mode (its own cached tensors and
# any process-wide caches created there); afterwards (1) that same port and (2) a port on new objects built outside
# inference mode are differentiated in the points: update_points with points that require grad must not raise, and
# both gradients of norm + amplitude(E) are finite and equal the one of a control process without the prelude (the
# same mesh and numbering)
@needs_8_0
def test_first_use_under_inference_mode_then_autograd():
    first, control = _run_script("inference"), _run_script("control")
    ref = torch.tensor(control.pop("grad"), dtype=DT)
    assert bool(torch.isfinite(ref).all()) and float(ref.abs().max()) > 0
    for key, norm in (("grad built under inference mode", "norm built under inference mode"), ("grad", "norm")):
        grad = torch.tensor(first.pop(key), dtype=DT)
        print("[measure] %s: |grad - control| %.2e of %.2e" % (key, float((grad - ref).abs().max()),
                                                             float(ref.abs().max())))
        assert bool(torch.isfinite(grad).all()), key
        close(grad, ref, rtol=1e-10, atol=1e-12, what="%s, against the control process" % key)
        close(first[norm], control["norm"], rtol=1e-13, atol=0, what=norm)
    print("[measure] inference mode first: %s; control: %s" % (first, control))


# ======================================================================================
# test 7 (5.7, 7.6 test 7): CUDA
# ======================================================================================
# catches (5.7, 7.6 test 7, 7.2.1, planted error 16): a CUDA port whose vector, norm, profile_norm, dirichlet or
# amplitude differ from the CPU port's or are not on CUDA; a CPU mask on a CUDA port (moved to the port's device);
# test 1 (norm = my m_P) and test 2 (the energy identity, the system solved on the CPU, the amplitudes on CUDA)
@needs_cuda
@needs_8_0                                  # applied first: without the feature, its reason is the one reported
@pytest.mark.parametrize("k", [1, 2])
def test_cuda_ports(k):
    st = setup(4 if k == 1 else 2, k)
    mode = PR.te10()
    names = ("port1", "port2")
    cpu = [WP(st.vol, name, mode) for name in names]
    volg = PR.volume(st.V)[0].to("cuda")
    gpu = [WP(volg, name, mode) for name in names]
    refs = [PR.dense_port(st.V, st.facets(name), mode) for name in names]
    masks = [rim_mask(st, name, mode)[0] for name in names]
    for pc, pg, ref, mask in zip(cpu, gpu, refs, masks):
        for attr in ("vector", "norm", "profile_norm", "dirichlet"):
            value = getattr(pg, attr)
            assert value.device.type == "cuda", attr
        assert torch.equal(pg.dirichlet.cpu(), mask)
        close(pg.norm, PR.projection(ref, mask)[0], what="CUDA norm against my m_P", **TIGHT)
        close(pg.norm, pc.norm, what="CUDA norm", **TIGHT)
        close(pg.profile_norm, pc.profile_norm, what="CUDA profile_norm", **TIGHT)
        close(pg.vector, pc.vector, what="CUDA vector", **TIGHT)
    for given in (st.pec, "pec", False):
        pg = WP(volg, "port1", mode, dirichlet=given)
        pc = WP(st.vol, "port1", mode, dirichlet=given)
        assert pg.dirichlet.device.type == "cuda" and torch.equal(pg.dirichlet.cpu(), pc.dirichlet.cpu())
        close(pg.norm, pc.norm, what="CUDA norm with dirichlet=%s" % (given if not isinstance(given, torch.Tensor)
                                                                       else "a CPU mask"), **TIGHT)
    f = PR.FREQS[1]
    g = 1j * PR.beta_of(f)
    E = solve(st, cpu, f)
    amps = [pg.amplitude(E) for pg in gpu]
    assert all(a.device.type == "cuda" for a in amps)
    for a, pc in zip(amps, cpu):
        close(a, pc.amplitude(E), what="CUDA amplitude", **TIGHT)
    S11, S21 = complex(amps[0]) - 1, complex(amps[1])
    _, rhs, _ = PR.energy_identity(E, refs, masks, [g, g])
    assert abs(1 - abs(S11) ** 2 - abs(S21) ** 2 - rhs) <= IDENTITY_ATOL


# ======================================================================================
# self-tests of my references (they run without the feature)
# ======================================================================================
# my face reference reproduces a profile of its own space: m_full = m for the lowest-order Whitney fields (constant
# plus rotation) at degree 1 and for linear fields at degree 2, on a shuffled guide
@pytest.mark.parametrize("k", [1, 2])
def test_reference_face_projection_reproduces_its_space(k):
    g = PR.guide(4 if k == 1 else 2, seed=821)

    def whitney(x):
        out = torch.zeros_like(x)
        out[..., 0] = 0.3 - 2.0 * x[..., 1]
        out[..., 1] = -0.7 + 2.0 * x[..., 0]
        out[..., 2] = 5.0                                       # a normal part
        return out

    def linear(x):
        out = torch.zeros_like(x)
        out[..., 0] = 0.3 + 40.0 * x[..., 0] - 25.0 * x[..., 1]
        out[..., 1] = -0.7 + 10.0 * x[..., 0] + 60.0 * x[..., 1]
        return out
    for name in ("port1", "port2"):
        face = PR.face_projection(g.mesh, g.facets(name), whitney if k == 1 else linear, k, 2 * k,
                                  PR.on_planes(*PR.PEC_PLANES))
        close(face["m_full"], face["m"], rtol=1e-12, atol=0, what="m_full = m for a field of the trace space")
        assert face["m_P"] < (1 - 1e-6) * face["m"], "control: the constraint removes part of it"


# my two references of m_P agree (dense on the library numbering with my rim classification; my own 2-D basis on
# the port's triangles), on full, half and graded guides, shuffled, degrees 1 and 2; and m_full likewise
@pytest.mark.parametrize("k, n, kind", [(1, 4, "full"), (2, 2, "full"), (1, 4, "half"), (2, 2, "graded")])
def test_reference_dense_and_face_projections_agree(k, n, kind):
    if kind == "full":
        g, planes = PR.guide(n, seed=822), PR.PEC_PLANES
    elif kind == "half":
        g, planes = PR.guide(n, half=True, seed=823), ((0, 0.0), (1, 0.0), (1, PR.B))
    else:
        g, planes = PR.guide(n, warp=PR.graded_warp(), seed=824), PR.PEC_PLANES
    V = FS(g.mesh, k)
    mode = PR.te10()
    for name in ("port1", "port2"):
        f = g.facets(name)
        ref = PR.dense_port(V, f, mode)
        cls = PR.classify_rim(g.mesh, f, mode, k, 2 * k, PR.EPS64)
        D = PR.edge_dofs(V, cls["edges"][cls["dirichlet"]])
        m_P, _, _ = PR.projection(ref, D)
        face = PR.face_projection(g.mesh, f, mode, k, 2 * k, PR.on_planes(*planes))
        close(face["m"], ref["m"], rtol=1e-12, atol=0, what="m")
        close(face["m_P"], m_P, rtol=1e-11, atol=0, what="m_P (%s)" % kind)
        close(face["m_full"], PR.projection(ref)[0], rtol=1e-11, atol=0, what="m_full (%s)" % kind)


# my energy identity holds for a full-trace system built from my own T and c (independent of WavePort), and my
# bordered rank-one reference conserves power, on the plain and the graded guide
@pytest.mark.parametrize("kind", ["plain", "graded"])
def test_reference_energy_identity_and_rank_one(kind):
    g = PR.guide(4) if kind == "plain" else PR.guide(4, warp=PR.graded_warp(), seed=825)
    V = FS(g.mesh, 1)
    vol, S, M = PR.volume(V)
    pec = vol.layout.boundary_mask("E", selector="pec").cpu()
    mode = PR.te10()
    refs, masks, mps = [], [], []
    for name in ("port1", "port2"):
        f = g.facets(name)
        refs.append(PR.dense_port(V, f, mode))
        cls = PR.classify_rim(g.mesh, f, mode, 1, 2, PR.EPS64)
        masks.append(PR.edge_dofs(V, cls["edges"][cls["dirichlet"]]))
        mps.append(PR.projection(refs[-1], masks[-1])[0])
    import scipy.sparse as sp
    N = V.n_dofs
    T = sp.csr_matrix((N, N))
    for ref in refs:
        idx = ref["idx"].numpy()
        rows, cols = np.meshgrid(idx, idx, indexing="ij")
        T = T + sp.csr_matrix((ref["T"].numpy().reshape(-1), (rows.reshape(-1), cols.reshape(-1))), shape=(N, N))
    f0 = PR.FREQS[0]
    k0, gam = PR.k0_of(f0), 1j * PR.beta_of(f0)
    K = PR.to_scipy(S) - k0 ** 2 * PR.to_scipy(M) + gam * T
    free = ~pec.numpy()
    E = np.zeros(N, dtype=np.complex128)
    import scipy.sparse.linalg as spla
    E[free] = spla.splu(K.tocsc()[free][:, free].tocsc()).solve((2 * gam * refs[0]["c"].numpy())[free])
    lost, rhs, S_ = PR.energy_identity(torch.from_numpy(E), refs, masks, [gam, gam])
    assert abs(lost - rhs) <= 1e-12 and rhs > 0
    lam, _ = PR.bordered_rank_one(S, M, k0, pec, [(r["c"], m) for r, m in zip(refs, mps)], [gam, gam])
    R11, R21 = complex(lam[0]) - 1, complex(lam[1]) * math.sqrt(mps[1] / mps[0])
    assert abs(1 - abs(R11) ** 2 - abs(R21) ** 2) <= 1e-12
    print("[measure] reference (%s): lost %.4e, rhs %.4e, |S11| full trace %.3e, rank-one %.3e" % (
        kind, lost, rhs, abs(S_[0]), abs(R11)))
