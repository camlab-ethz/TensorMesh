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
pay off). Every timed run follows a warm-up run of a few steps and is
repeated, each IMEX run from scratch: at least ``--min-runs`` times (3), then
until ``--min-seconds`` (10 s) are spent, at most ``--max-runs`` times (15).
The ratio is that of the medians; the range of the runs is printed too. The
device is synchronised around every run.

Usage::

    python cost.py                                   # CPU, nu 0.01 and 0.05, n 16 and 32, p 1 and 3
    python cost.py --device cuda
    python cost.py --nu 0.01 --meshes 16 --degrees 1 3 --threads 16
"""
import argparse
import math
import statistics
import warnings

import torch

import common as C

#: how often every run is timed: at least min_runs times, then until min_seconds are spent, at most max_runs times
REPEATS = dict(min_runs=3, min_seconds=10.0, max_runs=15)


def repeated(fn, device, min_runs, min_seconds, max_runs):
    """``(result of the last run, median seconds, fastest, slowest, runs)`` of repeated runs of ``fn``."""
    times, out = [], None
    while len(times) < min_runs or (sum(times) < min_seconds and len(times) < max_runs):
        out, seconds = C.timed(fn, device)
        times.append(seconds)
    return out, statistics.median(times), min(times), max(times), len(times)


def explicit_run(law, u0, nu, t_end, device, repeats):
    dt_e = float(law.time_step(u0))
    steps = math.ceil(t_end / dt_e)
    C.ssprk3(law, u0, t_end / steps * 3, 3)                                 # warm-up
    (u, _), seconds, fastest, slowest, runs = repeated(lambda: C.ssprk3(law, u0, t_end, steps), device, **repeats)
    return dict(steps=steps, dt=t_end / steps, error=C.error(law, u, nu, t_end), seconds=seconds,
                fastest=fastest, slowest=slowest, runs=runs)


def imex_run(law, scheme, u0, nu, t_end, steps, device, repeats):
    """Timed runs from scratch: the assembly, the factorisation, the steps."""
    assemblies = []

    def run():
        implicit, assembly = C.timed(lambda: C.ImplicitDiffusion(law), device)
        assemblies.append(assembly)
        return implicit, C.imex(law, scheme, implicit, u0, t_end, steps)

    (implicit, u), seconds, fastest, slowest, runs = repeated(run, device, **repeats)
    return dict(steps=steps, dt=t_end / steps, error=C.error(law, u, nu, t_end),
                assembly=statistics.median(assemblies), seconds=seconds, fastest=fastest, slowest=slowest,
                runs=runs, colours=implicit.colours, backend=_backend(implicit))


def _backend(implicit):
    law = implicit.law
    if law.device.type == "cpu":
        return "SuperLU (CPU)"
    import torch_sla
    if implicit.backend == "scipy" or (implicit.backend == "auto" and not torch_sla.is_cudss_available()):
        return "SuperLU (host)"
    return "cuDSS"


def case(nu, n, degree, t_end, device, repeats=REPEATS, factor=1.25, max_rungs=40):
    law = C.make_law(n, degree, nu, device=device)
    u0 = law.project(C.wave(nu))
    explicit = explicit_run(law, u0, nu, t_end, device, repeats)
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
        results[name] = imex_run(law, scheme, u0, nu, t_end, found, device, repeats) if found else None
    return dict(n_dofs=law.n_dofs, explicit=explicit, target=target, s0=s0, imex=results)


def _runs(r):
    return f"median of {r['runs']}, {r['fastest']:.2f} to {r['slowest']:.2f} s"


def main(nus=(0.01, 0.05), meshes=(16, 32), degrees=(1, 3), t_end=0.1, device="cpu", repeats=REPEATS):
    torch.set_default_dtype(torch.float64)
    print(f"device {device}" + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else
                                f" ({torch.get_num_threads()} threads)"))
    for nu in nus:
        for n in meshes:
            for degree in degrees:
                out = case(nu, n, degree, t_end, device, repeats)
                ex = out["explicit"]
                print(f"\n== nu = {nu}, n = {n}, p = {degree}: {out['n_dofs']} DOFs; SSPRK3: {ex['steps']} steps of "
                      f"{ex['dt']:.3e}, error {ex['error']:.3e}, {ex['seconds']:.2f} s ({_runs(ex)}); target "
                      f"{out['target']:.3e}; convective bound: {out['s0']} steps")
                for name, r in out["imex"].items():
                    if r is None:
                        print(f"   {name:10s} no step of the ladder reaches the target")
                        continue
                    print(f"   {name:10s} {r['steps']:6d} steps of {r['dt']:.3e} ({r['dt'] / ex['dt']:.1f} x the "
                          f"explicit step), error {r['error']:.3e}; assembly {r['assembly']:.2f} s ({r['colours']} "
                          f"colours), total {r['seconds']:.2f} s ({_runs(r)}; {r['backend']}): "
                          f"speed-up {ex['seconds'] / r['seconds']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nu", type=float, nargs="+", default=[0.01, 0.05])
    parser.add_argument("--meshes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--t-end", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--min-runs", type=int, default=REPEATS["min_runs"])
    parser.add_argument("--min-seconds", type=float, default=REPEATS["min_seconds"])
    parser.add_argument("--max-runs", type=int, default=REPEATS["max_runs"])
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    warnings.simplefilter("ignore", UserWarning)
    main(args.nu, args.meshes, args.degrees, args.t_end, args.device,
         dict(min_runs=args.min_runs, min_seconds=args.min_seconds, max_runs=max(args.max_runs, args.min_runs)))
