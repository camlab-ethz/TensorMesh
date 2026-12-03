"""My own 1-D mode matching (in y) of the E-plane step of unit 8b's tests: the empty guide (z < 0) meets the
bottom-half-loaded guide (eps1 in 0 < y < d, z > 0) in the plane z = 0; PEC walls x = 0, a, y = 0, b.

Physics (design 16.11, 17.8; derivation mine). The structure is invariant in x, so a TE10 incident field couples
only the modes whose x-dependence is that of m = 1: e_x, g_x ~ cos(pi x / a), e_y, e_z, g_y ~ sin(pi x / a). On the
empty side these are TE_1n (n >= 0) and TM_1n (n >= 1), on the loaded side LSM^y_1n (n >= 0) and LSE^y_1n (n >= 1)
(both families on both sides: LSM^y_10 has an E_x that excites LSE^y and TM fields). Every mode is described as the
finite elements describe it: e_t real for real beta^2, e_z, and g = mu^-1 (i beta e_t + grad_t e_z) (proportional to
n x H_t), so the reciprocity form int e_i . g_j is the one of the design (N = int e . g, biorthogonal within a side).

Junction (Galerkin on the full cross-section). With incoming amplitudes a+ (empty side, travelling +z) and b- (loaded
side, travelling -z) and outgoing a-, b+, continuity of e_t tested with g of the empty side and continuity of g
(backward waves carry -g) tested with e of the loaded side give

    N_A (a+ + a-) = P^T (b+ + b-),     P (a+ - a-) = N_B (b+ - b-),     P[b, a] = int e_b^B . g_a^A,

N_A, N_B the (diagonal) N of each side; solved for (a-, b+). The x-integrals give a / 2 for every product; the
y-integrals are Gauss-Legendre rules on each layer (the loaded fields are smooth on each layer). Amplitudes are moved
to the ports by e^{-i beta d} and normalised as the design's S-parameters: S_ij = S_amp_ij sqrt(N_i) / sqrt(N_j),
principal roots of N + 0j. The truncation keeps n_max + 1 modes of the TE / LSM type and n_max of the TM / LSE type
on each side (balanced: the cross-sections are equal).
"""
import math

import numpy as np

from ._port_modes_reference import LoadedGuide, empty_fields, principal_sqrt


def y_rule(b, d, n):
    """(y, w): n Gauss-Legendre points on [0, d] and on [d, b]."""
    g, gw = np.polynomial.legendre.leggauss(n)
    y1, w1 = d * (g + 1) / 2, d * gw / 2
    y2, w2 = d + (b - d) * (g + 1) / 2, (b - d) * gw / 2
    return np.concatenate([y1, y2]), np.concatenate([w1, w2])


def _scaled(f):
    s = max(float(np.abs(f["ex"]).max()), float(np.abs(f["ey"]).max()), 1e-300)
    out = {k: (v / s if k in ("ex", "ey", "ez", "gx", "gy") else v) for k, v in f.items()}
    return out


def empty_side(guide, k0, n_max, y):
    """The m = 1 modes of the empty guide (TE_10 .. TE_1n_max, TM_11 .. TM_1n_max), sorted by beta^2 descending."""
    modes = []
    for n in range(0, n_max + 1):
        f = empty_fields("TE", n, k0, guide.a, guide.b, 1, y)
        modes.append(dict(_scaled(f), label="TE1%d" % n, beta2=f["beta2"]))
    for n in range(1, n_max + 1):
        f = empty_fields("TM", n, k0, guide.a, guide.b, 1, y)
        modes.append(dict(_scaled(f), label="TM1%d" % n, beta2=f["beta2"]))
    modes.sort(key=lambda m: -m["beta2"])
    return modes


def loaded_side(guide, k0, n_max, y):
    """The m = 1 modes of the loaded guide (LSM^y_1n, n = 0 .. n_max; LSE^y_1n, n = 1 .. n_max), sorted."""
    modes = []
    for n, b2 in enumerate(guide.roots("LSM", k0, 1, n_max + 1)):
        f = guide.fields("LSM", float(b2), k0, 1, y)
        modes.append(dict(_scaled(f), label="LSM1%d" % n, beta2=float(b2)))
    for n, b2 in enumerate(guide.roots("LSE", k0, 1, n_max)):
        f = guide.fields("LSE", float(b2), k0, 1, y)
        modes.append(dict(_scaled(f), label="LSE1%d" % (n + 1), beta2=float(b2)))
    modes.sort(key=lambda m: -m["beta2"])
    return modes


def cross(e, g, w, a):
    """int e . g over the cross-section (a / 2 from the x-integrals)."""
    return (a / 2) * np.sum(w * (e["ex"] * g["gx"] + e["ey"] * g["gy"]))


def junction(A, B, w, a):
    """GSM blocks (S_AA, S_AB, S_BA, S_BB) of the junction, the N of both sides and the largest relative
    off-diagonal entries of their Gram matrices int e_i . g_j (the biorthogonality of my modes)."""
    nA, nB = len(A), len(B)
    GA = np.array([[cross(ei, gj, w, a) for gj in A] for ei in A])
    GB = np.array([[cross(ei, gj, w, a) for gj in B] for ei in B])
    NA, NB = np.diag(GA).copy(), np.diag(GB).copy()

    def off(G):
        d = np.sqrt(np.abs(np.diag(G)))
        M = np.abs(G) / np.outer(d, d)
        np.fill_diagonal(M, 0)
        return float(M.max()) if M.size else 0.0
    P = np.array([[cross(eb, ga, w, a) for ga in A] for eb in B])          # [nB, nA]
    L = np.block([[np.diag(NA), -P.T], [P, np.diag(NB)]])
    Rm = np.block([[-np.diag(NA), P.T], [P, np.diag(NB)]])
    S = np.linalg.solve(L, Rm)
    return (S[:nA, :nA], S[:nA, nA:], S[nA:, :nA], S[nA:, nA:]), NA, NB, (off(GA), off(GB))


def step_sparameters(guide, k0, d1, d2, n_max, left=(0,), right=(0,), nquad=None):
    """S at the ports (port 1 on the empty side d1 before the junction, port 2 on the loaded side d2 behind it),
    normalised by sqrt(N): rows / columns the listed modes of the left side, then of the right side (indices in the
    sorted mode lists). Returns (S, info) with info = dict(left_labels, right_labels, betas, offdiag)."""
    nquad = max(64, 3 * n_max + 32) if nquad is None else nquad
    y, w = y_rule(guide.b, guide.d, nquad)
    A = empty_side(guide, k0, n_max, y)
    B = loaded_side(guide, k0, n_max, y)
    (SAA, SAB, SBA, SBB), NA, NB, offs = junction(A, B, w, guide.a)
    entries = [(0, i) for i in left] + [(1, j) for j in right]
    blocks = {(0, 0): SAA, (0, 1): SAB, (1, 0): SBA, (1, 1): SBB}
    sides = (A, B)
    norms = (NA, NB)
    dist = (d1, d2)
    K = len(entries)
    S = np.zeros((K, K), dtype=complex)
    for p, (si, i) in enumerate(entries):
        bi = sides[si][i]["beta"]
        for q, (sj, j) in enumerate(entries):
            bj = sides[sj][j]["beta"]
            amp = blocks[si, sj][i, j] * np.exp(-1j * bi * dist[si]) * np.exp(-1j * bj * dist[sj])
            S[p, q] = amp * principal_sqrt(norms[si][i]) / principal_sqrt(norms[sj][j])
    info = dict(left_labels=[A[i]["label"] for i in left], right_labels=[B[j]["label"] for j in right],
                betas=[sides[s][i]["beta"] for s, i in entries], offdiag=offs,
                left_beta2=[A[i]["beta2"] for i in left], right_beta2=[B[j]["beta2"] for j in right])
    return S, info
