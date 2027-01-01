r"""Shared pieces of the implicit-explicit examples: the exact solution, the laws, the time loops, the references.

Advection–diffusion ``∂_t u + a·∇u = ν Δu`` on the unit square, ``a = (1, 0.5)``,
with the travelling, decaying wave

    u(x, t) = exp(−ν |k|² t) sin(k·(x − a t)),    k = 2π (1, 1),

an exact solution without a source. On the periodic square it is the solution
of the periodic problem; with ``dirichlet=True`` the square has the wave itself
as its (time-dependent) Dirichlet data, which is also the inflow state of the
upwind flux. The mesh is ``structured_box`` with ``n × n`` squares of two
triangles each, the space ``"DG"`` of degree ``p``.

The exact solution of the *semidiscrete* system ``u' = L u + g(t)`` (the
reference of the temporal errors, free of the spatial error) is the matrix
exponential of ``L`` (``rhs`` probed with the unit vectors), augmented by two
rows for the boundary data: ``g(t) = e^{−σt} (cos(ωt) g₁ − sin(ωt) g₂)`` with
``σ = ν|k|²``, ``ω = k·a`` and ``g₁``, ``g₂`` the right-hand sides at the zero
state of the laws whose Dirichlet data are ``sin(k·x)`` and ``cos(k·x)``
(the residual is linear in the data).

Run ``python common.py --check`` on the CPU to check conservation, spatial
refinement and the energy derivative with respect to diffusion. It uses the
periodic wave above and a wave travelling along x, both with a unit mean.
"""
import argparse
import math
import os
import sys
import time

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from tensormesh.dg import ImplicitDiffusion, LinearAdvection  # noqa: E402
from tensormesh.mesh import structured_box                         # noqa: E402
from tensormesh.ode import ARK324L2SA, ARS222, ARS232, SSPRK3      # noqa: E402
from tensormesh.space import FunctionSpace                         # noqa: E402

SCHEMES = {"ARS222": ARS222, "ARS232": ARS232, "ARK324L2SA": ARK324L2SA}
VELOCITY = (1.0, 0.5)
WAVENUMBER = (2 * math.pi, 2 * math.pi)
SIGMA_PER_NU = sum(k * k for k in WAVENUMBER)                     # σ = ν |k|²
OMEGA = sum(k * a for k, a in zip(WAVENUMBER, VELOCITY))           # ω = k · a


def phase(x):
    return sum(k * x[..., i] for i, k in enumerate(WAVENUMBER))


def wave(nu):
    """``u(x, t) = exp(−ν|k|² t) sin(k·x − ωt)``."""
    def fn(x, t=0.0):
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        return torch.exp(-nu * SIGMA_PER_NU * t) * torch.sin(phase(x) - OMEGA * t)
    return fn


def make_law(n, degree, nu, dirichlet=False, device="cpu", inflow=None):
    """``LinearAdvection`` with diffusion ``ν`` on ``n × n`` squares: periodic, or the wave as Dirichlet data."""
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(n, n))
    if not dirichlet:
        mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    if inflow is None:
        inflow = (lambda x, t: wave(nu)(x, t)) if dirichlet else 0.0
    law = LinearAdvection.from_space(FunctionSpace(mesh, "DG", degree), velocity=list(VELOCITY), inflow=inflow,
                                     diffusion=nu)
    return law.to(torch.device(device))


def norm(law, v):
    """The ``L²`` norm of the DG function ``v``."""
    return float(law.error(v, lambda x: torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)))


def error(law, u, nu, t):
    """The ``L²`` error of ``u`` against the exact wave at ``t``."""
    return float(law.error(u, lambda x: wave(nu)(x, t)))


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def imex(law, scheme, implicit, u0, t_end, steps):
    """``steps`` steps of the IMEX ``scheme`` from ``t = 0`` to ``t_end`` (``dt = t_end / steps``)."""
    stepper = scheme(lambda t, v: law.convective_rhs(v, t), implicit)
    dt, u = t_end / steps, u0
    for i in range(steps):
        u = stepper.step(i * dt, u, dt)
    return u


def ssprk3(law, u0, t_end, steps, blow_up=None):
    """``steps`` steps of SSPRK3 on the full right-hand side; with ``blow_up``, stop once ``max |u|`` exceeds it."""
    stepper = SSPRK3(lambda t, v: law.rhs(v, t))
    dt, u = t_end / steps, u0
    for i in range(steps):
        u = stepper.step(i * dt, u, dt)
        if blow_up is not None and not float(u.abs().max()) <= blow_up:
            return u, i + 1
    return u, steps


def operator(law, t=0.0, chunk=256):
    """``L`` and ``g(t)`` of ``rhs(u, t) = L u + g(t)`` (scalar law, float64), by probing with the unit vectors."""
    n = law.n_dofs
    zero = torch.zeros(n, 1, dtype=law.dtype, device=law.device)
    g = law.rhs(zero, t)[:, 0]
    rows = []
    for start in range(0, n, chunk):
        k = min(chunk, n - start)
        probes = torch.zeros(k, n, 1, dtype=law.dtype, device=law.device)
        probes[torch.arange(k), start + torch.arange(k), 0] = 1.0
        rows.append(law.rhs(probes, t)[..., 0] - g)                     # [k, n]: the columns of L
    return torch.cat(rows).T.contiguous(), g


def semidiscrete(law, u0, t_end, nu, dirichlet):
    """The exact solution of the semidiscrete system at ``t_end`` from ``u0`` at 0 (float64, on the law's device)."""
    L, _ = operator(law)
    n = law.n_dofs
    if not dirichlet:
        return (torch.linalg.matrix_exp(t_end * L) @ u0[:, 0])[:, None]
    laws = [LinearAdvection.from_space(law.space, velocity=list(VELOCITY), diffusion=nu,
                                       inflow=lambda x, t, f=f: f(phase(x))).to(law.device)
            for f in (torch.sin, torch.cos)]
    zero = torch.zeros(n, 1, dtype=law.dtype, device=law.device)
    g1, g2 = (other.rhs(zero, 0.0)[:, 0] for other in laws)
    sigma = nu * SIGMA_PER_NU
    for t in (0.0, 0.37 * t_end):                                         # the decomposition of g(t), checked
        expected = math.exp(-sigma * t) * (math.cos(OMEGA * t) * g1 - math.sin(OMEGA * t) * g2)
        got = law.rhs(zero, t)[:, 0]
        assert float((got - expected).abs().max()) <= 1e-12 * float(got.abs().max()), "g(t) is not decomposed"
    B = torch.zeros(n + 2, n + 2, dtype=law.dtype, device=law.device)
    B[:n, :n] = L
    B[:n, n], B[:n, n + 1] = g1, -g2
    B[n:, n:] = torch.tensor([[-sigma, -OMEGA], [OMEGA, -sigma]], dtype=law.dtype)
    y0 = torch.cat([u0[:, 0], torch.tensor([1.0, 0.0], dtype=law.dtype, device=law.device)])
    return (torch.linalg.matrix_exp(t_end * B) @ y0)[:n, None]


def rate(errors, steps):
    """The observed orders between consecutive step counts."""
    return [math.log(errors[i] / errors[i + 1]) / math.log(steps[i + 1] / steps[i])
            if errors[i] > 0 and errors[i + 1] > 0 else float("nan") for i in range(len(errors) - 1)]


def timed(fn, device):
    """``(result, seconds)`` of ``fn()``, the device synchronised."""
    synchronize(device)
    start = time.perf_counter()
    out = fn()
    synchronize(device)
    return out, time.perf_counter() - start


def x_wave(nu):
    """The wave with k = 2π (1, 0) travels at unit speed along x."""

    def fn(x, t=0.0):
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        return torch.exp(-nu * 4 * math.pi**2 * t) * torch.sin(2 * math.pi * (x[..., 0] - t))

    return fn


def wave_energy(n, nu, t_end, steps, profile=wave):
    """Return the energy ∫(u − 1)², the law and the initial and final states of the periodic wave."""
    law = make_law(n, 2, nu)
    u0 = law.project(lambda x: 1.0 + profile(nu)(x))
    # The factors depend on nu. Reuse them over time, but rebuild them for each perturbation.
    u = imex(law, ARS232, ImplicitDiffusion(law), u0, t_end, steps)
    energy = law.error(u, lambda x: torch.ones_like(x[..., 0])).square()[0]
    return energy, law, u0, u


def _check_wave(profile, k_squared, prefix=""):
    results = []

    def report(ok, message):
        print("PASS" if ok else "FAIL", prefix + message)
        results.append(ok)

    def refinement(label, errors):
        coarse, fine = errors
        ratio = f"{coarse / fine:.6f}" if fine else "undefined (zero fine error)"
        report(
            all(map(math.isfinite, errors)) and fine <= coarse / 4,
            f"{label} n=6 {coarse:.6e}, n=12 {fine:.6e}, ratio {ratio} (required >= 4)",
        )

    nu = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    steps, dt = 10, 0.001
    t_end = steps * dt
    exact = profile(nu.item())
    # The sine has mean square 1/2 and its amplitude decays at rate nu |k|².
    decay = 2 * k_squared * t_end
    exact_energy = math.exp(-decay * nu.item()) / 2
    exact_derivative = -decay * exact_energy
    errors, derivative_errors = [], []
    for n in (6, 12):
        energy, law, u0, u = wave_energy(n, nu, t_end, steps, profile)
        drift = (law.integral(u) - law.integral(u0)).abs().item()
        report(drift < 1e-11, f"n={n} mass drift {drift:.6e} < 1e-11")
        errors.append(law.error(u, lambda x: 1.0 + exact(x, t_end)).item())

        grad = None
        if energy.requires_grad:
            grad = torch.autograd.grad(energy, nu, allow_unused=True)[0]
        if grad is None:
            report(False, f"n={n} missing dE/dnu, autograd cannot trace E to nu")
            continue
        ad = grad.item()
        derivative_errors.append(abs(ad - exact_derivative))
        report(
            math.isfinite(energy.item()) and math.isfinite(ad) and ad < 0,
            f"n={n} E={energy.item():.10f}, dE/dnu (AD) {ad:.12f} < 0",
        )
        for h in (1e-6, 5e-7):
            plus = wave_energy(n, nu.detach() + h, t_end, steps, profile)[0]
            minus = wave_energy(n, nu.detach() - h, t_end, steps, profile)[0]
            fd = (plus - minus).item() / (2 * h)
            tol = 1e-6 * max(1.0, abs(fd))
            report(
                math.isfinite(fd) and abs(fd) > 1e-5 and abs(ad - fd) <= tol,
                f"n={n} h={h:g} FD={fd:.12f}, |FD| > 1e-5, |AD-FD| {abs(ad - fd):.6e} <= {tol:.6e}",
            )

    refinement("L2 error", errors)
    if len(derivative_errors) == 2:
        refinement(f"dE/dnu error (exact derivative {exact_derivative:.10f})", derivative_errors)
    return all(results)


def check():
    """Require a fourfold reduction in each wave's L² and energy derivative errors.

    On these grids, changing only the solver velocity by ±0.011 along x or
    ±0.056 along y passed. Changes of ±0.012 along x or ±0.058 along y failed.
    Scaling either the solver diffusivity or final time by 0.99972 or 1.00030
    passed, while factors of 0.99971 and 1.00031 failed.

    For symmetric diffusion, the waves measure Dxx and Dxx + 2 Dxy + Dyy.
    Changes in Dxy and Dyy can therefore cancel.
    """
    diagonal_ok = _check_wave(wave, SIGMA_PER_NU)
    x_ok = _check_wave(x_wave, 4 * math.pi**2, "x wave ")
    print("These smooth waves do not test derivatives at a shock or separate Dxy from Dyy.")
    return diagonal_ok and x_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="check both waves and their sensitivities on CPU"
    )
    if parser.parse_args().check:
        raise SystemExit(0 if check() else 1)
