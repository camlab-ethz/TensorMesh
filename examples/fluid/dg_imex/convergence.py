r"""Temporal convergence of the IMEX schemes on advection–diffusion, periodic and with time-dependent Dirichlet data.

For each scheme (:class:`~tensormesh.ode.ARS222`, :class:`~tensormesh.ode.ARS232`,
:class:`~tensormesh.ode.ARK324L2SA`; the explicit part ``law.convective_rhs``,
the implicit part :class:`~tensormesh.dg.ImplicitDiffusion`) and a ladder of
step counts, the error at ``t_end`` against

* the exact solution of the semidiscrete system (the temporal error alone; the
  matrix exponential, see ``common.py``), with the observed orders, and
* the exact wave (the temporal and the spatial error); the spatial error, the
  error of the exact semidiscrete solution, is printed first.

The steps are given relative to the explicit step ``law.time_step(u0)``
(``cfl = 0.5``, every term explicit) and to the convective bound
``law.convective_time_step(u0)`` (``cfl = 0.5``).

Two discretisations, each periodic and with the wave as Dirichlet data:

* ``stiff``: ``n = 8``, ``p = 5``, ``ν = 0.05``, ``t_end = 0.5``; every step
  of the ladder is far above the explicit limit (the regime the schemes are
  for);
* ``moderate``: ``n = 4``, ``p = 2``, ``ν = 0.05``, ``t_end = 0.2``; the steps
  go from about 14 times to a tenth of the explicit limit (the transition to
  the non-stiff regime).

Usage::

    python convergence.py                                  # both cases, both boundaries
    python convergence.py --case stiff --boundary dirichlet
"""
import argparse
import warnings

import torch

import common as C

CASES = {
    "stiff": dict(n=8, degree=5, nu=0.05, t_end=0.5, steps=[2 ** k for k in range(3, 12)]),
    "moderate": dict(n=4, degree=2, nu=0.05, t_end=0.2, steps=[2 ** k for k in range(4, 12)]),
}


def study(n, degree, nu, t_end, steps, dirichlet, schemes=tuple(C.SCHEMES)):
    """The table of one case: ``{scheme: [(steps, dt, temporal error, total error), ...]}`` and the header data."""
    law = C.make_law(n, degree, nu, dirichlet)
    u0 = law.project(C.wave(nu))
    reference = C.semidiscrete(law, u0, t_end, nu, dirichlet)
    head = dict(n_dofs=law.n_dofs, spatial=C.error(law, reference, nu, t_end),
                norm=C.norm(law, law.project(lambda x: C.wave(nu)(x, t_end))),
                explicit=float(law.time_step(u0)), convective=float(law.convective_time_step(u0)))
    implicit = C.ImplicitDiffusion(law)
    rows = {}
    for name in schemes:
        rows[name] = []
        for s in steps:
            u = C.imex(law, C.SCHEMES[name], implicit, u0, t_end, s)
            rows[name].append((s, t_end / s, C.norm(law, u - reference), C.error(law, u, nu, t_end)))
    return head, rows


def report(case, dirichlet, head, rows):
    print(f"\n== {case}, {'Dirichlet data (the wave, time-dependent)' if dirichlet else 'periodic'}: "
          f"{head['n_dofs']} DOFs, |u(t_end)| = {head['norm']:.3e}, spatial error {head['spatial']:.3e}, "
          f"explicit step {head['explicit']:.3e}, convective bound {head['convective']:.3e}")
    for name, table in rows.items():
        temporal = [r[2] for r in table]
        orders = [float("nan")] + C.rate(temporal, [r[0] for r in table])
        print(f"  {name}")
        print("    steps        dt   dt/explicit   dt/convective   temporal error   order   total error")
        for (s, dt, e, total), order in zip(table, orders):
            print(f"    {s:5d}  {dt:.3e}   {dt / head['explicit']:11.2f}   {dt / head['convective']:13.3f}"
                  f"   {e:14.3e}   {order:5.2f}   {total:11.3e}")


def main(cases=tuple(CASES), boundaries=("periodic", "dirichlet")):
    torch.set_default_dtype(torch.float64)
    for case in cases:
        for boundary in boundaries:
            dirichlet = boundary == "dirichlet"
            head, rows = study(**CASES[case], dirichlet=dirichlet)
            report(case, dirichlet, head, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--boundary", choices=["periodic", "dirichlet"], nargs="+", default=["periodic", "dirichlet"])
    args = parser.parse_args()
    warnings.simplefilter("ignore", UserWarning)        # torch-sla's note on the sparse invariant checks
    main(args.case, args.boundary)
