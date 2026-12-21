"""My own mode-matching reference for H-plane discontinuities of a rectangular guide (a thick symmetric inductive iris,
an asymmetric H-plane step) for the multi-mode port tests: the classical mode-matching method (A. Wexler, Solution of
waveguide discontinuities by modal analysis, IEEE Trans. Microwave Theory Tech. 15 (1967) 508-517), derived here.
Nothing in this module uses TensorMesh.

Physics. A y-invariant obstacle in a vacuum guide 0 < x < A driven by TE_m0 modes couples only TE_m0 modes:
E = E_y(x, z) y^, time convention e^{+i omega t}. In a uniform section the guide modes are the orthonormal
phi_m(x) = sqrt(2/A) sin(k_m x), k_m = m pi / A, with beta_m = sqrt(k0^2 - k_m^2) on the branch Im beta <= 0 and
the TE admittance written as gamma_m = i beta_m (propagating: i beta, evanescent: alpha > 0); the common factor
1 / (i omega mu0) of the true admittances cancels everywhere. A forward amplitude A_m and a backward B_m give
E_y = sum (A_m e^{-i beta z} + B_m e^{i beta z}) phi_m and H_x proportional to -gamma_m (A_m - B_m) phi_m.

Junction (Galerkin aperture formulation). A narrow guide x0 < x < x0 + W (modes psi_p, p <= P) meets a wide guide
0 < x < A (modes phi_m, m <= M) in one plane; the wall of the wide guide outside the aperture is metal. The
aperture field is expanded in psi_p with coefficients c; E continuity gives the wide-side amplitudes J c with the
closed-form overlaps J_mp = int phi_m psi_p, H continuity tested with psi_q gives

    Z c = rhs,   Z = diag(gamma_n) + J^T diag(gamma_w) J   (P x P, complex symmetric),

with rhs = 2 gamma_n,p0 e_p0 for the narrow mode p0 incident and 2 gamma_w,m0 J[m0, :]^T for the wide mode m0
incident. Hence the junction's generalised scattering matrix (amplitudes of the orthonormal modes at the
junction plane, outgoing = S incoming):

    S_nn = 2 Z^-1 diag(gamma_n) - I          S_nw = 2 Z^-1 J^T diag(gamma_w)
    S_wn = 2 J Z^-1 diag(gamma_n)            S_ww = 2 J Z^-1 J^T diag(gamma_w) - I.

The guide sums converge absolutely without relative convergence when M >> (A / W) P.

Thick symmetric iris (aperture [w, A - w], thickness t), two independent ways:
* bisection: even (PMC) and odd (PEC) half problems, the aperture modes terminated by the stub admittances
  gamma tanh(gamma t / 2) and gamma coth(gamma t / 2) (written with e^{-2 z} so that nothing overflows for large
  alpha t), Gamma = 2 J Z^-1 J^T diag(gamma_w) - I, S11 = (Gamma_e + Gamma_o) / 2, S21 = (Gamma_e - Gamma_o) / 2;
* cascade: junction, aperture section of length t (e^{-gamma t}), mirrored junction, Redheffer star products.
The two agree to round-off for the same (P, M) (self-test), which checks the overlaps, the junction and the stubs.

Asymmetric H-plane step: the junction with x0 = 0, W = a1, A = a2.

Port planes: amplitudes are moved from the junction planes to the ports by e^{-gamma_m d} on each side, and the
S-parameters are normalised as in PortSystem: S_ij = S_ij^amp sqrt(gamma_i) / sqrt(gamma_j), principal
roots of gamma + 0j, which is the power normalisation for propagating modes (the finite-element ports use
T-orthonormal discrete modes; my phi_m are L2-orthonormal, and a 2-D cross-section of height b scales every mode of
every port alike, so the two normalisations agree).
"""
import cmath
import math

import numpy as np


def betas(k0, kx):
    """beta = sqrt(k0^2 - kx^2) on the branch Im beta <= 0 (real kx, real k0 > 0): complex [n]."""
    z = k0 * k0 - np.asarray(kx, dtype=float) ** 2
    return np.where(z >= 0, np.sqrt(np.abs(z)) + 0j, -1j * np.sqrt(np.abs(z)))


def gammas(k0, kx):
    """TE admittances gamma = i beta (vacuum, mu = 1): i beta propagating, alpha > 0 evanescent."""
    return 1j * betas(k0, kx)


def wavenumbers(width, n):
    return np.arange(1, n + 1) * math.pi / width


def overlap(A, x0, W, M, P):
    """J [M, P] = int_{x0}^{x0 + W} phi_m psi_p dx in closed form, phi_m = sqrt(2/A) sin(k_m x),
    psi_p = sqrt(2/W) sin(q_p (x - x0)): 2 q_p [(-1)^p sin(k_m (x0 + W)) - sin(k_m x0)] / (sqrt(A W) (k_m^2 - q_p^2))
    for k_m != q_p, and sqrt(W / A) cos(k_m x0) for k_m = q_p (relative 1e-9)."""
    k = wavenumbers(A, M)[:, None]
    q = wavenumbers(W, P)[None, :]
    p = np.arange(1, P + 1)[None, :]
    equal = np.abs(k - q) <= 1e-9 * np.maximum(k, q)
    denom = np.where(equal, 1.0, k * k - q * q)
    general = 2 * q * (((-1.0) ** p) * np.sin(k * (x0 + W)) - np.sin(k * x0)) / (math.sqrt(A * W) * denom)
    same = math.sqrt(W / A) * np.cos(k * x0) * np.ones_like(q)
    return np.where(equal, same, general)


def overlap_quadrature(A, x0, W, M, P, n=4000):
    """The same overlaps by a composite Gauss rule (self-test of the closed form)."""
    xg, wg = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(x0, x0 + W, n // 16 + 1)
    xs = ((edges[:-1, None] + edges[1:, None]) / 2 + (edges[1:, None] - edges[:-1, None]) / 2 * xg).reshape(-1)
    ws = ((edges[1:, None] - edges[:-1, None]) / 2 * wg).reshape(-1)
    phi = math.sqrt(2 / A) * np.sin(wavenumbers(A, M)[:, None] * xs[None, :])
    psi = math.sqrt(2 / W) * np.sin(wavenumbers(W, P)[:, None] * (xs[None, :] - x0))
    return (phi * ws) @ psi.T


def junction(A, x0, W, k0, M, P):
    """GSM blocks (S_ww, S_wn, S_nw, S_nn) of a junction wide [0, A] (M modes) / narrow [x0, x0 + W] (P modes)."""
    J = overlap(A, x0, W, M, P)
    gw = gammas(k0, wavenumbers(A, M))
    gn = gammas(k0, wavenumbers(W, P))
    Z = np.diag(gn) + J.T @ (gw[:, None] * J)
    Zi_n = np.linalg.solve(Z, np.diag(gn))                     # Z^-1 diag(gamma_n)
    Zi_w = np.linalg.solve(Z, J.T * gw[None, :])               # Z^-1 J^T diag(gamma_w)
    S_nn = 2 * Zi_n - np.eye(P)
    S_wn = 2 * J @ Zi_n
    S_nw = 2 * Zi_w
    S_ww = 2 * J @ Zi_w - np.eye(M)
    return S_ww, S_wn, S_nw, S_nn


def star(a, b):
    """Redheffer star product of two-port GSMs a = (LL, LR, RL, RR) then b (a's R side meets b's L side)."""
    aLL, aLR, aRL, aRR = a
    bLL, bLR, bRL, bRR = b
    n = aRR.shape[0]
    X = np.linalg.inv(np.eye(n) - bLL @ aRR)
    Y = np.linalg.inv(np.eye(n) - aRR @ bLL)
    return (aLL + aLR @ X @ bLL @ aRL, aLR @ X @ bLR, bRL @ Y @ aRL, bRR + bRL @ Y @ aRR @ bLR)


def _tanh(z):
    """tanh(z) for Re z >= 0 without overflow."""
    e = np.exp(-2 * z)
    return (1 - e) / (1 + e)


def iris_bisection(A, w, t, k0, M, P):
    """(S_LL, S_RL) [M, M] of the thick symmetric iris (aperture [w, A - w], thickness t) at its two faces, by
    even / odd bisection."""
    W = A - 2 * w
    J = overlap(A, w, W, M, P)
    gw = gammas(k0, wavenumbers(A, M))
    gn = gammas(k0, wavenumbers(W, P))
    th = _tanh(gn * t / 2)
    out = []
    for stub in (gn * th, gn / th):
        Z = np.diag(stub) + J.T @ (gw[:, None] * J)
        out.append(2 * J @ np.linalg.solve(Z, J.T * gw[None, :]) - np.eye(M))
    even, odd = out
    return (even + odd) / 2, (even - odd) / 2


def iris_cascade(A, w, t, k0, M, P):
    """The full GSM (LL, LR, RL, RR) [M, M] of the thick symmetric iris at its two faces, by cascading."""
    W = A - 2 * w
    S_ww, S_wn, S_nw, S_nn = junction(A, w, W, k0, M, P)
    D = np.exp(-gammas(k0, wavenumbers(W, P)) * t)
    first = (S_ww, S_wn * D[None, :], D[:, None] * S_nw, D[:, None] * S_nn * D[None, :])
    second = (S_nn, S_nw, S_wn, S_ww)
    return star(first, second)


def step_gsm(a1, a2, k0, M, P):
    """GSM (LL, LR, RL, RR) of the asymmetric H-plane step: narrow [0, a1] (P modes) on the left, wide [0, a2]
    (M modes) on the right, aligned at x = 0."""
    S_ww, S_wn, S_nw, S_nn = junction(a2, 0.0, a1, k0, M, P)
    return S_nn, S_nw, S_wn, S_ww


def to_ports(gsm, k0, widths, distances, modes):
    """S [K, K] at the port planes for the listed modes, normalised by sqrt(gamma_i) / sqrt(gamma_j).

    gsm = (LL, LR, RL, RR) with amplitudes at the junction / face planes; widths = (A_left, A_right) of the guides
    at the two ports, distances = (d_left, d_right) from the ports to the planes of the GSM, modes = (list of m on
    the left port, list of m on the right port) (1-based TE_m0 indices). Row / column order: the left port's modes,
    then the right port's."""
    LL, LR, RL, RR = gsm
    blocks = {(0, 0): LL, (0, 1): LR, (1, 0): RL, (1, 1): RR}
    entries = [(side, m) for side in (0, 1) for m in modes[side]]
    g = [complex(gammas(k0, [m * math.pi / widths[side]])[0]) for side, m in entries]
    K = len(entries)
    S = np.zeros((K, K), dtype=complex)
    for i, (si, mi) in enumerate(entries):
        for j, (sj, mj) in enumerate(entries):
            amp = blocks[si, sj][mi - 1, mj - 1]
            amp = amp * cmath.exp(-g[i] * distances[si]) * cmath.exp(-g[j] * distances[sj])
            S[i, j] = amp * cmath.sqrt(g[i] + 0j) / cmath.sqrt(g[j] + 0j)
    return S


def iris_sparameters(A, w, t, k0, d1, d2, M, P, modes=(1,)):
    """S [2K, 2K] of the iris at ports d1 before its front face and d2 behind its back face, listed odd modes."""
    return to_ports(iris_cascade(A, w, t, k0, M, P), k0, (A, A), (d1, d2), (list(modes), list(modes)))


def step_sparameters(a1, a2, k0, d1, d2, M, P, modes1=(1,), modes2=(1, 2)):
    """S of the step with the narrow port d1 before the junction and the wide port d2 behind it."""
    return to_ports(step_gsm(a1, a2, k0, M, P), k0, (a1, a2), (d1, d2), (list(modes1), list(modes2)))


#: the observed rate of the Galerkin aperture formulation in the aperture mode count P (M = 10 P): the field of a
#: 90-degree metal corner is singular as r^-1/3, so the error falls as P^-4/3 (measured: successive changes 2.5e-3,
#: 1.0e-3, 4.1e-4 for P = 10 -> 20 -> 40 -> 80 on the iris at 8 GHz, ratio 2.5 = 2^(4/3))
RATE = 4.0 / 3.0


def extrapolated(fun, P):
    """Richardson extrapolation of fun(P) and fun(2 P) for an error proportional to P^-RATE."""
    S1, S2 = fun(P), fun(2 * P)
    return S2 + (S2 - S1) / (2 ** RATE - 1)
