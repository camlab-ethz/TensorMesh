r"""Steps far above the explicit diffusive limit: the IMEX schemes at the convective bound against SSPRK3.

Advection–diffusion with the exact travelling wave on the periodic unit square
(see ``common.py``). For each case ``(n, p, ν)``:

* the explicit step ``dt_e = law.time_step(u0)`` (``cfl = 0.5``, every term
  explicit: the diffusive bound dominates) and the IMEX step
  ``dt = law.convective_time_step(u0, cfl=0.5)``, and their ratio;
* the error at ``t_end`` against the exact wave of every IMEX scheme at ``dt``
  and of SSPRK3 at its own step ``dt_e`` (the accuracy of the discretisation:
  the temporal error of SSPRK3 is negligible there);
* SSPRK3 at the IMEX step ``dt``: the step at which ``max |u|`` exceeds
  ``1e6`` (``|u(0)| <= 1``), or its error if it stays bounded.

Usage::

    python stiff.py
    python stiff.py --device cuda
"""
import argparse
import math
import warnings

import torch

import common as C

#: (n, p, ν, t_end): finely resolved at moderate diffusion, and diffusion-dominated
CASES = [(16, 3, 0.05, 0.1), (32, 2, 0.05, 0.1), (8, 4, 0.5, 0.05)]


def case(n, degree, nu, t_end, device="cpu"):
    law = C.make_law(n, degree, nu, device=device)
    u0 = law.project(C.wave(nu))
    dt_e, dt = float(law.time_step(u0)), float(law.convective_time_step(u0))
    steps_e, steps = math.ceil(t_end / dt_e), math.ceil(t_end / dt)
    out = dict(n_dofs=law.n_dofs, explicit=t_end / steps_e, imex=t_end / steps, steps_explicit=steps_e,
               steps_imex=steps, norm=C.norm(law, law.project(lambda x: C.wave(nu)(x, t_end))))
    implicit = C.ImplicitDiffusion(law)
    out["errors"] = {name: C.error(law, C.imex(law, scheme, implicit, u0, t_end, steps), nu, t_end)
                     for name, scheme in C.SCHEMES.items()}
    u, _ = C.ssprk3(law, u0, t_end, steps_e)
    out["ssprk3"] = C.error(law, u, nu, t_end)
    u, taken = C.ssprk3(law, u0, t_end, steps, blow_up=1e6)
    out["ssprk3_at_imex_step"] = (taken, float(u.abs().max()), C.error(law, u, nu, t_end) if taken == steps else None)
    return out


def main(cases=CASES, device="cpu"):
    torch.set_default_dtype(torch.float64)
    for n, degree, nu, t_end in cases:
        out = case(n, degree, nu, t_end, device)
        ratio = out["imex"] / out["explicit"]
        print(f"\n== n = {n}, p = {degree}, nu = {nu}, t_end = {t_end}: {out['n_dofs']} DOFs, |u(t_end)| = "
              f"{out['norm']:.3e}")
        print(f"   explicit step {out['explicit']:.3e} ({out['steps_explicit']} steps), IMEX step {out['imex']:.3e} "
              f"({out['steps_imex']} steps): ratio {ratio:.1f}")
        print(f"   SSPRK3 at its own step: error {out['ssprk3']:.3e}")
        for name, e in out["errors"].items():
            print(f"   {name:10s} at the IMEX step: error {e:.3e} ({e / out['ssprk3']:.3f} times the SSPRK3 error)")
        taken, peak, e = out["ssprk3_at_imex_step"]
        if e is None:
            print(f"   SSPRK3 at the IMEX step: max |u| = {peak:.2e} > 1e6 after {taken} of {out['steps_imex']} steps")
        else:
            print(f"   SSPRK3 at the IMEX step: bounded, max |u| = {peak:.2e}, error {e:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)
    main(device=args.device)
