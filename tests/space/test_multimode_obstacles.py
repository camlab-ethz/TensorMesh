"""Tests of unit 8a with obstacles (em-ports-pml design 2.5.4, 2.5.5 and 9.1.7): a thick symmetric inductive iris
in WR-90 and an asymmetric H-plane step, against my own mode matching (``_mode_matching.py``).

References:

* ``_mode_matching.py`` (mine): the Galerkin aperture formulation of 9.1.7 with closed-form overlaps, the thick iris
  both by even / odd bisection (stub admittances gamma tanh, gamma coth, written without overflow) and by cascading
  two junctions (the two agree to 1e-16), the step with the same junction. It converges as P^-4/3 in the number P
  of aperture modes (M = 10 P guide modes, M >> (a / W) P; the 90-degree corners), not P^-7/3: the reference is the
  Richardson extrapolation of P = 40 and 80 at that rate, checked against the extrapolation of P = 80 and 160
  (self-tests at the end of this file).
* ``_multimode_reference.py`` (mine): the meshes (my own Kuhn box minus the iris jaws or the step's corner, built
  from connectivity), the unitarity defect.

Configuration: WR-90 (a = 22.86 mm, b = 10.16 mm), iris aperture W = a / 2 centred (w = a / 4 per jaw), thickness
t = a / 8 (0.125 a), the ports at d = a / 8 (close: the evanescent TE30 decays by e^{-2 alpha d} ~ 0.2 over the round
trip) or a / 2 from the iris faces, 10 GHz. The listed modes are the odd TE_m0 (a symmetric obstacle driven by TE10
excites no even mode), resolved by the meshes (at least two cells per half wavelength across a, 9.1.7).

What the measurement with my mock showed (job 4094210) and the tests rely on: at degree 1 the discretization error
of the iris (its corners: O(h^4/3)) is 5.5e-2 at 16 cells across a, larger than the port truncation error, so the
gain of the multi-mode port is checked at degree 2: on 8 cells the single-mode port at d = a / 8 is off the mode
matching by 5.5e-2 while two or three odd modes reach the error of ports far away (2.7e-2, d = a / 2); on 16 cells
the single-mode port stays at 6.2e-2 while two modes fall to 1.05e-2 (job 4094241). The
single-mode port's dissipation 1 - |S11|^2 - |S21|^2 is 0.10 at d = a / 8 on 8 and 16 cells (it does not fall with
h) and 3e-4 to 1e-3 at d = a / 2; multi-mode ports with a zero or real remainder conserve power to 1e-13.

The step: a1 = 0.625 a2 (narrow, port 1) to a2 = a (wide, port 2), height b / 2 (an H-plane problem: the TE_m0
S-parameters do not depend on b), the ports a2 / 2 from the junction, 15 GHz (TE10 and TE20 propagate in the wide
guide, TE10 only in the narrow one); degree 1 on 8 and 16 cells across a2.

Tolerances: identities to round-off; distances to the mode matching are the values measured with my mock (fixed by
the discrete problem, which any correct implementation reproduces to round-off: my mock equals my own dense
reference to 1e-13) times 1.3.
"""
import functools

import numpy as np

from . import _mode_matching as MM
from . import _multimode_reference as MR
from .test_multimode_ports import MMWP, Setup, feature_sparams, modes_of, needs_8a, pick

A, B = MR.WR90_A, MR.WR90_B
W_JAW, THICK = A / 4, A / 8
IRIS_F = 10e9
ODD = ("TE10", "TE30", "TE50", "TE70")
_IRIS = {}


def iris(nx, d, k):
    """The iris guide on nx cells across a at degree k, the ports d before and behind the iris faces."""
    key = (nx, d, k)
    if key not in _IRIS:
        h = A / nx
        xs = np.linspace(0.0, A, nx + 1)
        ys = MR.layers([0.0, B], h)
        zs = MR.layers([0.0, d, d + THICK, 2 * d + THICK], h)
        jaws = [((-1.0, -1.0, d), (W_JAW, B + 1.0, d + THICK)), ((A - W_JAW, -1.0, d), (A + 1.0, B + 1.0, d + THICK))]
        _IRIS[key] = (Setup(MR.cut_guide(xs, ys, zs, cutouts=jaws), k), 2 * d + THICK)
    return _IRIS[key]


def iris_fem(nx, d, k, K, remainder, f=IRIS_F):
    """(S11, S21) of TE10 and the dissipation 1 - |S11|^2 - |S21|^2 with the first K odd modes at each port."""
    st, L = iris(nx, d, k)
    m1 = pick(modes_of(A, B, 40), *ODD[:K])
    m2 = pick(modes_of(A, B, 40, corner=(0.0, 0.0, L)), *ODD[:K])
    ports = [MMWP(st.vol, "port1", m1, remainder=remainder), MMWP(st.vol, "port2", m2, remainder=remainder)]
    S_par, _ = feature_sparams(st, ports, MR.k0_of(f))
    s11, s21 = S_par[0, 0], S_par[K, 0]
    return s11, s21, 1 - abs(s11) ** 2 - abs(s21) ** 2


@functools.lru_cache(maxsize=None)
def iris_reference(d, f=IRIS_F):
    k0 = MR.k0_of(f)
    S = MM.extrapolated(lambda P: MM.iris_sparameters(A, W_JAW, THICK, k0, d, d, 10 * P, P), 40)
    return S[0, 0], S[1, 0]


def iris_error(nx, d, k, K, remainder):
    s11, s21, _ = iris_fem(nx, d, k, K, remainder)
    r11, r21 = iris_reference(d)
    return max(abs(s11 - r11), abs(s21 - r21))


# ======================================================================================
# 2.5.4, 9.1.7: the single-mode port dissipates, multi-mode ports with a zero or real remainder do not
# ======================================================================================
#: the single-mode port's dissipation at d = a / 8, 10 GHz (measured 0.100 and 0.098 on 8 and 16 cells, degree 1)
ONE_MODE_LOSS_MIN = 0.07


# catches (2.5.4, 9.1.7): the claim that the single-mode port (K = 1, remainder "first", WavePort's term) dissipates
# spuriously when the obstacle is close (d = a / 8: about 0.1, more than ten times the value at d = a / 2) and that
# this port-model error does not fall with h (8 and 16 cells), while multi-mode ports with remainder 0.0 or a real
# remainder conserve power to round-off (K = 1, 2, 3 odd modes)
@needs_8a
def test_iris_dissipation_of_the_single_mode_port():
    lost = {}
    for nx in (8, 16):
        lost[nx] = iris_fem(nx, A / 8, 1, 1, "first")[2]
        for K, rem in ((1, 0.0), (2, 0.0), (3 if nx == 16 else 2, 0.0)) + (((2, -30.0),) if nx == 8 else ()):
            loss = iris_fem(nx, A / 8, 1, K, rem)[2]
            assert abs(loss) <= 1e-11, "K = %d, remainder %s, nx = %d: 1 - |S11|^2 - |S21|^2 = %.2e" % (
                K, rem, nx, loss)
    far = iris_fem(8, A / 2, 1, 1, "first")[2]
    print("[measure] single-mode port dissipation at d = a/8: nx 8 %.3e, nx 16 %.3e; at d = a/2: %.3e" % (
        lost[8], lost[16], far))
    assert lost[8] > ONE_MODE_LOSS_MIN and lost[16] > ONE_MODE_LOSS_MIN, "the single-mode port dissipates"
    assert lost[8] > 10 * far, "the dissipation grows as the iris nears the port"
    assert lost[16] >= 0.8 * lost[8], "the port-model error does not fall with h"


# ======================================================================================
# 2.5.4, 9.1.7: S11 and S21 converge to my mode matching as K and 1 / h grow
# ======================================================================================
#: |S - S_mm| (max over S11, S21 of TE10, 10 GHz), measured with my mock (job 4094241): (k, nx, d, K) -> value
IRIS_MEASURED = {(2, 8, "a/8", 1): 5.54e-2, (2, 8, "a/8", 2): 2.66e-2, (2, 8, "a/8", 3): 2.70e-2,
                 (2, 8, "a/2", 2): 2.76e-2, (1, 8, "a/8", 2): 1.23e-1, (1, 16, "a/8", 2): 5.26e-2,
                 (2, 16, "a/8", 1): 6.20e-2, (2, 16, "a/8", 2): 1.05e-2}


# catches (2.5.4, 9.1.7): S of the iris close to the ports that does not approach my mode matching as odd modes are
# added and h falls -- at degree 2 the single-mode port keeps a port-model error that does not fall with h (5.5e-2 on
# 8 cells, 6.2e-2 on 16), more than 1.5 times the error of two or three modes, while two or three modes at d = a / 8
# are as close to the reference as ports at d = a / 2 (within 20 %) and their error falls with h (2.7e-2 -> 1.05e-2,
# about h^4/3: the iris corners); degree 1 likewise (1.23e-1 -> 5.3e-2); every value within 1.3 times the measured
# one
@needs_8a
def test_iris_against_mode_matching():
    err = {}
    for (k, nx, d, K), measured in IRIS_MEASURED.items():
        err[k, nx, d, K] = iris_error(nx, A / 8 if d == "a/8" else A / 2, k, K, "first" if K == 1 else 0.0)
    print("[measure] iris |S - S_mm|: %s" % {key: "%.3e" % v for key, v in err.items()})
    for key, measured in IRIS_MEASURED.items():
        assert err[key] <= 1.3 * measured, "%s: |S - S_mm| %.3e > 1.3 x %.3e" % (key, err[key], measured)
    one, two, three, far = (err[2, 8, "a/8", 1], err[2, 8, "a/8", 2], err[2, 8, "a/8", 3], err[2, 8, "a/2", 2])
    assert one > 1.5 * max(two, three), "the multi-mode port removes the port-model error"
    assert max(two, three) <= 1.2 * far, "two or three modes at a / 8 are as good as ports at a / 2"
    assert err[1, 16, "a/8", 2] < 0.6 * err[1, 8, "a/8", 2], "a finer mesh, a smaller error"
    assert err[2, 16, "a/8", 2] < 0.5 * err[2, 8, "a/8", 2], "a finer mesh, a smaller error"
    assert err[2, 16, "a/8", 1] > 0.9 * err[2, 8, "a/8", 1], "the single-mode port's error does not fall with h"


# ======================================================================================
# 2.5.5, 9.1.7: the asymmetric H-plane step
# ======================================================================================
STEP_A2, STEP_A1, STEP_B, STEP_F = A, 0.625 * A, B / 2, 15e9
#: |S - S_mm| over the propagating block (narrow TE10, wide TE10 and TE20), measured with my mock at 15 GHz (job
#: 4094241)
STEP_MEASURED = {8: 3.17e-2, 16: 8.33e-3}
_STEP = {}


def step(nx):
    if nx not in _STEP:
        h = STEP_A2 / nx
        d = STEP_A2 / 2
        xs = MR.layers([0.0, STEP_A1, STEP_A2], h)
        ys = MR.layers([0.0, STEP_B], h)
        zs = MR.layers([0.0, d, 2 * d], h)
        corner = ((STEP_A1, -1.0, -1.0), (STEP_A2 + 1.0, STEP_B + 1.0, d))
        _STEP[nx] = (Setup(MR.cut_guide(xs, ys, zs, cutouts=[corner]), 1), d)
    return _STEP[nx]


@functools.lru_cache(maxsize=None)
def step_reference(d, f=STEP_F):
    k0 = MR.k0_of(f)
    return MM.extrapolated(lambda P: MM.step_sparameters(STEP_A1, STEP_A2, k0, d, d, 10 * P, P, (1,), (1, 2)), 40)


# catches (2.5.5, 9.1.7): the H-plane step's TE10 -> TE20 conversion and its propagating S-parameters (narrow TE10,
# wide TE10 and TE20) far from my mode matching, or a full S that is not reciprocal and whose propagating block is
# not unitary to round-off (remainder 0.0); TE_m0 modes of each port's own width, three in the narrow guide and six
# in the wide one; the error falls with h
@needs_8a
def test_h_plane_step_against_mode_matching():
    k0 = MR.k0_of(STEP_F)
    err = {}
    for nx in (8, 16):
        st, d = step(nx)
        m1 = pick(modes_of(STEP_A1, STEP_B, 40), "TE10", "TE20", "TE30")
        m2 = pick(modes_of(STEP_A2, STEP_B, 40, corner=(0.0, 0.0, 2 * d)), "TE10", "TE20", "TE30", "TE40", "TE50",
                  "TE60")
        ports = [MMWP(st.vol, "port1", m1), MMWP(st.vol, "port2", m2)]
        S_par, system = feature_sparams(st, ports, k0)
        prop = system.propagating(k0).numpy()
        assert prop.tolist() == [True, False, False, True, True, False, False, False, False], prop
        u, r = MR.unitarity_defect(S_par, prop), np.abs(S_par - S_par.T).max()
        assert u <= 1e-11 and r <= 1e-11, "unitarity %.1e, reciprocity %.1e" % (u, r)
        ref = step_reference(d)
        Sp = S_par[np.ix_([0, 3, 4], [0, 3, 4])]
        err[nx] = np.abs(Sp - ref).max()
        print("[measure] step nx=%d: |S - S_mm| %.3e; |S| %s; |S_mm| %s" % (
            nx, err[nx], np.round(np.abs(Sp), 4).tolist(), np.round(np.abs(ref), 4).tolist()))
        assert abs(ref[2, 0]) > 0.3, "control: the step converts TE10 into TE20"
        assert err[nx] <= 1.3 * STEP_MEASURED[nx], "nx %d: |S - S_mm| %.3e" % (nx, err[nx])
    assert err[16] < 0.5 * err[8], "a finer mesh, a smaller error"


# ======================================================================================
# self-tests of my mode matching (always run)
# ======================================================================================
def test_mode_matching_overlaps_in_closed_form():
    for args in ((A, A / 4, A / 2), (A, 0.0, 0.625 * A), (1.0, 0.13, 0.41)):
        J = MM.overlap(*args, 30, 12)
        Jq = MM.overlap_quadrature(*args, 30, 12)
        assert np.abs(J - Jq).max() <= 1e-12, args


def test_mode_matching_iris_bisection_equals_cascade():
    for f in (8e9, 10e9, 12e9):
        k0 = MR.k0_of(f)
        LL, LR, RL, RR = MM.iris_cascade(A, W_JAW, THICK, k0, 200, 20)
        S11, S21 = MM.iris_bisection(A, W_JAW, THICK, k0, 200, 20)
        assert np.abs(LL - S11).max() <= 1e-12 and np.abs(RL - S21).max() <= 1e-12
        assert np.abs(LR - RL).max() <= 1e-12 and np.abs(LL - RR).max() <= 1e-12, "a symmetric iris"


# the successive changes for P = 20 -> 40 -> 80 (M = 10 P) were 1.0e-3 to 1.4e-3 and 4.1e-4 to 5.9e-4 on the iris,
# 4.4e-4 to 5.3e-4 and 1.7e-4 to 2.1e-4 on the step (job 4094210): rate 4/3; the extrapolations from (20, 40) and
# (40, 80) agree to EXTRAPOLATION_AGREEMENT
EXTRAPOLATION_AGREEMENT = 1e-4


def test_mode_matching_converges_by_doubling():
    cases = [("iris", f, lambda P, k0: MM.iris_sparameters(A, W_JAW, THICK, k0, 0.0, 0.0, 10 * P, P))
             for f in (8e9, 10e9, 12e9)]
    cases += [("step", STEP_F, lambda P, k0: MM.step_sparameters(STEP_A1, STEP_A2, k0, 0.0, 0.0, 10 * P, P, (1,),
                                                                 (1, 2)))]
    for name, f, fun in cases:
        k0 = MR.k0_of(f)
        S = {P: fun(P, k0) for P in (20, 40, 80)}
        for P, s in S.items():
            assert np.abs(s.conj().T @ s - np.eye(len(s))).max() <= 1e-12 and np.abs(s - s.T).max() <= 1e-12, \
                "%s: lossless and reciprocal at every truncation" % name
        c1, c2 = np.abs(S[40] - S[20]).max(), np.abs(S[80] - S[40]).max()
        assert c1 <= 2e-3 and c2 <= 8e-4 and 2.0 <= c1 / c2 <= 3.0, (name, f, c1, c2)
        r = 2 ** MM.RATE - 1
        e1, e2 = S[40] + (S[40] - S[20]) / r, S[80] + (S[80] - S[40]) / r
        assert np.abs(e2 - e1).max() <= EXTRAPOLATION_AGREEMENT, (name, f, np.abs(e2 - e1).max())
