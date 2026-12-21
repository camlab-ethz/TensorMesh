r"""Fingerprints of the explicit paths of the DG laws and the explicit Runge–Kutta schemes, to compare two commits.

Prints the SHA-256 digest of the bytes of each result, and one digest of all of
them: ``rhs``, ``residual`` and ``time_step`` (default ``cfl`` and
``cfl = 0.3``) of six laws, and the state after a few unhooked steps of
:class:`~tensormesh.ode.ExplicitEuler`, :class:`~tensormesh.ode.SSPRK3`,
:class:`~tensormesh.ode.RK4` and an :class:`~tensormesh.ode.ExplicitRungeKutta`
of Heun's tableau (a batch of two states):

* advection (inviscid), advection–diffusion with time-dependent Dirichlet data
  and a ``float32`` copy of it,
* the Euler equations with HLLC, and with the artificial viscosity of shock
  capturing,
* the compressible Navier–Stokes equations,

on ``structured_box`` meshes (built from connectivity, identical on every
platform), on the CPU with one thread. It uses only what existed before the
implicit-explicit schemes, so it runs on both commits; equal digests mean the
explicit paths are bitwise identical.

Usage::

    PYTHONPATH=<checkout A> python explicit_fingerprint.py > a.txt
    PYTHONPATH=<checkout B> python explicit_fingerprint.py > b.txt
    diff a.txt b.txt
"""
import hashlib
import math
import warnings

import torch

import tensormesh
from tensormesh.dg import ArtificialViscosity, CompressibleEuler, CompressibleNavierStokes, LinearAdvection
from tensormesh.mesh import structured_box
from tensormesh.ode import RK4, SSPRK3, ExplicitEuler, ExplicitRungeKutta
from tensormesh.space import FunctionSpace


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def box(n, periodic):
    mesh = structured_box((0.0, 0.0), (1.0, 1.0), cells=(n, n))
    if periodic:
        mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    return mesh


def laws():
    def gas(x):
        rho = 1.0 + 0.2 * torch.sin(2 * math.pi * x[..., 0]) + 0.5 * (x[..., 1] > 0.53).to(x)
        v = torch.stack([0.3 + 0.1 * torch.cos(2 * math.pi * x[..., 1]), -0.2 + 0 * x[..., 0]], -1)
        return CompressibleEuler.conservative(rho, v, 1.0 + 0.1 * torch.cos(2 * math.pi * x[..., 0]))

    def scalar(x):
        return torch.cos(3 * x[..., 0] - x[..., 1]) + torch.exp(-20 * ((x - 0.4) ** 2).sum(-1))

    def dirichlet(x, t):
        return torch.sin(x[..., 0] + 2 * t)

    out = {
        "advection": LinearAdvection.from_space(FunctionSpace(box(6, True), "DG", 3), velocity=[1.0, 0.5]),
        "advection-diffusion": LinearAdvection.from_space(FunctionSpace(box(5, False), "DG", 2), velocity=[1.0, 0.5],
                                                          inflow=dirichlet, diffusion=0.05),
        "euler-hllc": CompressibleEuler.from_space(FunctionSpace(box(5, True), "DG", 2), riemann="hllc"),
        "euler-shock-capturing": CompressibleEuler.from_space(FunctionSpace(box(5, True), "DG", 2), riemann="hllc",
                                                              shock_capturing=ArtificialViscosity(strength=1.0)),
        "navier-stokes": CompressibleNavierStokes.from_space(FunctionSpace(box(4, True), "DG", 2), mu=0.05),
    }
    states = {name: law.project(scalar if isinstance(law, LinearAdvection) else gas) for name, law in out.items()}
    single = LinearAdvection.from_space(FunctionSpace(box(5, False), "DG", 2), velocity=[1.0, 0.5], inflow=dirichlet,
                                        diffusion=0.05).to(torch.float32)
    out["advection-diffusion-float32"] = single
    states["advection-diffusion-float32"] = single.project(scalar)
    return out, states


def heun(f):
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    b = torch.tensor([0.5, 0.5], dtype=torch.float64)
    scheme = ExplicitRungeKutta(a, b)
    scheme.forward = f
    return scheme


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    print(f"# tensormesh {getattr(tensormesh, '__version__', '?')}, torch {torch.__version__}")
    results = {}
    built, states = laws()
    for name, law in built.items():
        u = states[name]
        results[f"{name}: state"] = u
        results[f"{name}: rhs"] = law.rhs(u, 0.3)
        results[f"{name}: residual"] = law.residual(u, 0.3)
        results[f"{name}: time_step"] = law.time_step(u, 0.3)
        results[f"{name}: time_step(cfl=0.3)"] = law.time_step(u, 0.3, cfl=0.3)
        batch = torch.stack([u, 0.9 * u + 0.1 * u.mean()])
        dt = 0.5 * float(law.time_step(batch, 0.0))
        for scheme in (ExplicitEuler, SSPRK3, RK4, heun):
            stepper = scheme(lambda t, v, law=law: law.rhs(v, t))
            v = batch
            for i in range(3):
                v = stepper.step(i * dt, v, dt)
            results[f"{name}: {getattr(scheme, '__name__', 'heun')} x3"] = v
    for key, value in results.items():
        print(f"{key:55s} {digest(value)}")
    print(f"{'all':55s} {hashlib.sha256(''.join(digest(v) for v in results.values()).encode()).hexdigest()}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
