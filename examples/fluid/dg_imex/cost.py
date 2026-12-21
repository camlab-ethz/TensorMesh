r"""Cost: the wall time to reach a fixed error, IMEX against SSPRK3 at its own stable step.

Advection–diffusion with the exact travelling wave on the periodic unit square
(see ``common.py``), ``t_end = 0.1``, for every ``ν``, mesh ``n`` and degree
``p`` of the command line:

1. SSPRK3 on ``law.rhs`` at its stable step ``law.time_step(u0)``
   (``cfl = 0.5``): its error against the exact wave, ``E``, is the accuracy
   of the discretisation (its temporal error is negligible), and the target is
   ``1.1 E``;
2. every IMEX scheme on the ladder of step counts ``s₀ · 1.25ᵏ`` from the
   convective bound ``s₀ = ⌈t_end / law.convective_time_step(u0)⌉``: the first
   (largest) step whose error is at most the target. That run is timed again
   from scratch: the assembly of :class:`~tensormesh.dg.ImplicitDiffusion` (by
   probing; printed separately), the factorisation (one: the schemes have one
   diagonal entry, and every step has the same size) and the steps.

The ratio of the wall times is the speed-up of IMEX (below 1: IMEX does not
pay off). Every run is timed once after a warm-up run of a few steps; the
device is synchronised around it.

Usage::

    python cost.py                                   # CPU, nu 0.01 and 0.05, n 16 and 32, p 1 and 3
    python cost.py --device cuda
    python cost.py --nu 0.01 --meshes 16 --degrees 1 3 --threads 16
"""
import argparse
import math
import warnings

import torch

import common as C


def explicit_run(law, u0, nu, t_end, device):
    dt_e = float(law.time_step(u0))
    steps = math.ceil(t_end / dt_e)
    C.ssprk3(law, u0, t_end / steps * 3, 3)                                 # warm-up
    (u, _), seconds = C.timed(lambda: C.ssprk3(law, u0, t_end, steps), device)
    return dict(steps=steps, dt=t_end / steps, error=C.error(law, u, nu, t_end), seconds=seconds)


def imex_run(law, scheme, u0, nu, t_end, steps, device):
    """A timed run from scratch: the assembly, the factorisation, the steps."""
    implicit, assembly = C.timed(lambda: C.ImplicitDiffusion(law), device)
    u, seconds = C.timed(lambda: C.imex(law, scheme, implicit, u0, t_end, steps), device)
    return dict(steps=steps, dt=t_end / steps, error=C.error(law, u, nu, t_end), assembly=assembly,
                seconds=seconds, colours=implicit.colours, backend=_backend(implicit))


def _backend(implicit):
    law = implicit.law
    if law.device.type == "cpu":
        return "SuperLU (CPU)"
    import torch_sla
    if implicit.backend == "scipy" or (implicit.backend == "auto" and not torch_sla.is_cudss_available()):
        return "SuperLU (host)"
    return "cuDSS"


def case(nu, n, degree, t_end, device, factor=1.25, max_rungs=40):
    law = C.make_law(n, degree, nu, device=device)
    u0 = law.project(C.wave(nu))
    explicit = explicit_run(law, u0, nu, t_end, device)
    target = 1.1 * explicit["error"]
    s0 = math.ceil(t_end / float(law.convective_time_step(u0)))
    probe = C.ImplicitDiffusion(law)
    C.imex(law, C.ARS232, probe, u0, t_end / s0 * 2, 2)                     # warm-up
    results = {}
    for name, scheme in C.SCHEMES.items():
        steps, found = s0, None
        for _ in range(max_rungs):
            u = C.imex(law, scheme, probe, u0, t_end, steps)
            e = C.error(law, u, nu, t_end)
            if math.isfinite(e) and e <= target:
                found = steps
                break
            steps = math.ceil(steps * factor)
        results[name] = imex_run(law, scheme, u0, nu, t_end, found, device) if found else None
    return dict(n_dofs=law.n_dofs, explicit=explicit, target=target, s0=s0, imex=results)


def main(nus=(0.01, 0.05), meshes=(16, 32), degrees=(1, 3), t_end=0.1, device="cpu"):
    torch.set_default_dtype(torch.float64)
    print(f"device {device}" + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else
                                f" ({torch.get_num_threads()} threads)"))
    for nu in nus:
        for n in meshes:
            for degree in degrees:
                out = case(nu, n, degree, t_end, device)
                ex = out["explicit"]
                print(f"\n== nu = {nu}, n = {n}, p = {degree}: {out['n_dofs']} DOFs; SSPRK3: {ex['steps']} steps of "
                      f"{ex['dt']:.3e}, error {ex['error']:.3e}, {ex['seconds']:.2f} s; target {out['target']:.3e}; "
                      f"convective bound: {out['s0']} steps")
                for name, r in out["imex"].items():
                    if r is None:
                        print(f"   {name:10s} no step of the ladder reaches the target")
                        continue
                    total = r["assembly"] + r["seconds"]
                    print(f"   {name:10s} {r['steps']:6d} steps of {r['dt']:.3e} ({r['dt'] / ex['dt']:.1f} x the "
                          f"explicit step), error {r['error']:.3e}; assembly {r['assembly']:.2f} s ({r['colours']} "
                          f"colours), steps {r['seconds']:.2f} s ({r['backend']}), total {total:.2f} s: "
                          f"speed-up {ex['seconds'] / total:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nu", type=float, nargs="+", default=[0.01, 0.05])
    parser.add_argument("--meshes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--t-end", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    warnings.simplefilter("ignore", UserWarning)
    main(args.nu, args.meshes, args.degrees, args.t_end, args.device)
