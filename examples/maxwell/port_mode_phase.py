"""Continuous S-parameters along a sweep: the phase reference of numerical port modes.

The numerical modes of a wave port (``port_modes``) are eigenvectors, each
fixed up to a factor: by default the largest transverse DOF of every mode is
1. That choice is deterministic but not continuous. The S-parameters are
those of the modes ``x_k / sqrt(N_k)``, so a factor changes them by signs
only; but where the largest DOF of a mode ties in magnitude with another of
the opposite sign (mirror images in a symmetric cross-section), an
arbitrarily small change of a parameter moves the normalisation to the other
DOF and flips the sign of the mode, and with it the sign of its S-parameters
to every other mode. Where two modes cross in ``Re β²``, the listing
(descending ``Re β²``) swaps them, and with them two rows and columns of S.
Given the modes of the previous point of a sweep as ``reference=``,
``port_modes`` lists the modes in the order of the reference and fixes the
sign of each so that it follows it: the S-parameters are continuous along the
sweep, with the moduli, symmetry and unitarity of the default ones.

Two sweeps of the guide ``[0, 2] × [0, 1] × [0, 0.5]`` (``structured_box``,
4 × 2 × 2 cells), perfectly conducting side walls, five modes on each of the
ports ``z = 0`` and ``z = 0.5`` (the zero remainder of
``MultiModeWavePort``), ``μ = 1``:

* parameter: ``k0 = 4.75`` and ``ε = 1 + δ ((x − 1) + 0.4 (y − 0.5))`` in
  the cells with ``z < 0.25`` (by centroid), ``δ`` from ``+1e-7`` to
  ``−1e-7``. At ``δ = 0`` the guide is empty and its cross-section is
  symmetric under the half-turn ``(x, y) → (2 − x, 1 − y)``, which maps every
  DOF of a port to one of the same magnitude: the default signs of modes 2, 4
  and 5 of the port ``z = 0`` differ between ``δ > 0`` and ``δ < 0``, and
  their transmissions change sign;
* frequency: ``ε = 4`` in the cells with ``|x − 1| < 0.5`` (a load symmetric
  under the half-turn), ``k0`` from 2.9 to 4.5, where the five modes listed
  propagate: the largest DOFs of the modes tie at every ``k0`` and the
  default signs follow the round-off of the eigensolver; at degree 1, modes
  2 and 3 (of opposite symmetry) cross in ``Re β²`` near ``k0 = 3.6``.

For each sweep, with the default modes and with the modes of every point
aligned to those of the previous point, the example reports the largest
change of S between neighbouring points, the steps where an entry of S
changes sign (it turns by more than about 150 degrees in one step, from a
modulus of at least 0.01), the steps where the default listing changes order
(against the aligned one), the largest difference of ``|S|`` from the
default (reordered as the aligned listing), and the largest ``|S − Sᵀ|``
(reciprocity) and ``|Sᴴ S − I|`` over the propagating modes (unitarity: the
guide is lossless). Every sweep runs at a number of points and again with
the step halved, ``refinements − 1`` times; then one step of the finest
sweep is itself swept, at 3, 5, 9, ..., 257 points: with the default modes
the step of the largest change where an entry changes sign, which stays (a
jump), with the aligned modes the step of the largest change, which halves
with the step (S is continuous). The modes beyond the five listed
see the zero remainder, so those that propagate are trapped between the
ports: S varies fast near their resonances, and where one of them reaches
its cut-off, so that there an entry of the aligned S can turn by more than
150 degrees in a coarse step.

Run::

    python examples/maxwell/port_mode_phase.py
    python examples/maxwell/port_mode_phase.py --degrees 1 --delta-points 41 --freq-points 65 --refinements 2
"""
from __future__ import annotations

import argparse
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tensormesh import Condenser, Mesh
from tensormesh.mesh import structured_box
from tensormesh.space import (CurlCurl, FunctionSpace, MultiModeWavePort, PortModes, PortSystem,
                              TimeHarmonicMaxwell, VectorMass, port_modes)

DT = torch.float64
#: the perfectly conducting side walls and the two ports of the guide (side sets of structured_box)
WALLS, PORTS = ("xmin", "xmax", "ymin", "ymax"), ("zmin", "zmax")
#: the modes listed on each port
N_MODES = 5
#: the wavenumber of the parameter sweep and the largest |delta|
K0, DELTA = 4.75, 1e-7
#: the first and last wavenumber of the frequency sweep
K0_RANGE = (2.9, 4.5)
#: an entry of S changes sign in a step when |S_j + S_j-1| <= FLIP |S_j - S_j-1| and |S_j-1| >= FLOOR
FLIP, FLOOR = 0.25, 1e-2


def guide_mesh() -> Mesh:
    """The guide [0, 2] × [0, 1] × [0, 0.5] in 4 × 2 × 2 cells, with the side sets of ``structured_box``."""
    return structured_box((0.0, 0.0, 0.0), (2.0, 1.0, 0.5), cells=(4, 2, 2))


def _centroids(mesh: Mesh) -> torch.Tensor:
    return mesh.points[mesh.elements()].mean(1)


def slope_eps(mesh: Mesh, delta: float) -> torch.Tensor:
    """``[E]``: ``1 + delta ((x − 1) + 0.4 (y − 0.5))`` in the cells with ``z < 0.25``, 1 elsewhere (by centroid)."""
    c = _centroids(mesh)
    return 1 + delta * ((c[:, 0] - 1) + 0.4 * (c[:, 1] - 0.5)) * (c[:, 2] < 0.25)


def loaded_eps(mesh: Mesh) -> torch.Tensor:
    """``[E]``: 4 in the cells with ``|x − 1| < 0.5``, 1 elsewhere (by centroid)."""
    c = _centroids(mesh)
    return torch.where((c[:, 0] - 1).abs() < 0.5, 4.0, 1.0).to(DT)


class Guide:
    """The guide at one degree of the Nédélec elements: its curl-curl matrix and walls, and its S-parameters."""

    def __init__(self, mesh: Mesh, degree: int):
        self.mesh, self.degree = mesh, degree
        self.vol = TimeHarmonicMaxwell.from_spaces({"E": FunctionSpace(mesh, "N1curl", degree)})
        self.S = self.vol(func=CurlCurl.forward, scalar_data={"nu": 1.0})
        pec = self.vol.layout.boundary_mask("E", selector=WALLS[0])
        for wall in WALLS[1:]:
            pec = pec | self.vol.layout.boundary_mask("E", selector=wall)
        self.pec = pec

    def sparameters(self, k0: float, eps: torch.Tensor,
                    references: Optional[Sequence[PortModes]] = None
                    ) -> Tuple[List[PortModes], torch.Tensor, torch.Tensor]:
        """The modes of both ports (aligned to ``references`` when given), S ``[2K, 2K]`` and its propagating modes."""
        modes = [port_modes(self.mesh, side, k0, eps=eps, n_modes=N_MODES, degree=self.degree,
                            reference=None if references is None else references[i])
                 for i, side in enumerate(PORTS)]
        system = PortSystem(self.S, [MultiModeWavePort(self.vol, side, m) for side, m in zip(PORTS, modes)])
        M = self.vol(func=VectorMass.forward, element_data={"c": eps})
        condenser = Condenser(system.mask(self.pec))

        def solve(A, B):
            A_, B_ = condenser(A, B)
            return condenser.recover(A_.solve(B_, method="lu"))
        return modes, system.sparameters(self.S - k0 ** 2 * M, k0, solve), system.propagating(k0)


def sweep(guide: Guide, points: Sequence[Tuple[float, torch.Tensor]], aligned: bool) -> Dict[str, object]:
    """S-parameters at the points ``(k0, eps)``, every point aligned to the previous one or none.

    Returns ``S`` ``[P, 2K, 2K]``, the propagating modes ``[P, 2K]``, the
    vectors of the modes ``[P]`` (a list of ``[2K]`` lists of the vectors on
    the free DOFs) and ``unaligned``, the number of modes past the first point
    that are not aligned (no clear counterpart in the reference, or a
    degenerate cluster).
    """
    S_all, propagating, vectors, unaligned, references = [], [], [], 0, None
    for j, (k0, eps) in enumerate(points):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)        # counted below as unaligned modes
            modes, S, prop = guide.sparameters(k0, eps, references if aligned else None)
        if aligned and j:
            unaligned += sum(int((~m.aligned).sum()) for m in modes)
        S_all.append(S.detach())
        propagating.append(prop)
        vectors.append([m.vectors[m.free_dofs, k].detach() for m in modes for k in range(m.n_modes)])
        if aligned:
            references = modes
    return {"S": torch.stack(S_all), "propagating": torch.stack(propagating), "vectors": vectors,
            "unaligned": unaligned}


def _order(default: List[torch.Tensor], aligned: List[torch.Tensor]) -> List[int]:
    """The default mode that each aligned mode is (largest overlap of the vectors, port by port)."""
    order = []
    for p in range(len(PORTS)):
        block = range(p * N_MODES, (p + 1) * N_MODES)
        for k in block:
            a = aligned[k] / aligned[k].norm()
            order.append(max(block, key=lambda m: float((default[m].conj() @ a).abs() / default[m].norm())))
    return order


def _changes(S: torch.Tensor) -> Tuple[float, int, int, int]:
    """The largest change of S between neighbouring points and the step where it is, the number of steps where an
    entry changes sign and the step of the largest such change (the step of the largest change without one)."""
    if S.shape[0] < 2:
        return 0.0, 0, 0, 0
    step = S[1:] - S[:-1]
    flips = (((S[1:] + S[:-1]).abs() <= FLIP * step.abs()) & (S[:-1].abs() >= FLOOR)).flatten(1)
    largest = step.abs().flatten(1).max(1).values
    flipped = torch.where(flips, step.abs().flatten(1), torch.zeros((), dtype=largest.dtype)).max(1).values
    worst_flip = int(flipped.argmax()) if bool(flips.any()) else int(largest.argmax())
    return float(largest.max()), int(largest.argmax()), int(flips.any(1).sum()), worst_flip


def compare(default: Dict[str, object], aligned: Dict[str, object]) -> Dict[str, float]:
    """The figures of the example for one sweep, default against aligned (see the module docstring)."""
    S_d, S_a = default["S"], aligned["S"]
    orders = [_order(d, a) for d, a in zip(default["vectors"], aligned["vectors"])]
    reordered = torch.stack([S[o][:, o] for S, o in zip(S_d, orders)])
    eye = torch.eye(S_d.shape[1], dtype=S_d.dtype)

    def unitarity(S_all, prop_all):
        worst = 0.0
        for S, prop in zip(S_all, prop_all):
            idx = torch.nonzero(prop).reshape(-1)
            block = S[idx][:, idx]
            worst = max(worst, float((block.conj().T @ block - eye[:len(idx), :len(idx)]).abs().max()))
        return worst
    step_d, _, flips_d, worst_d = _changes(S_d)
    step_a, worst_a, flips_a, _ = _changes(S_a)
    return {"step_default": step_d, "step_aligned": step_a, "worst_default": worst_d, "worst_aligned": worst_a,
            "sign_changes_default": flips_d, "sign_changes_aligned": flips_a,
            "reorders_default": sum(int(o != p) for o, p in zip(orders[1:], orders[:-1])),
            "modulus": float((S_a.abs() - reordered.abs()).abs().max()),
            "reciprocity_default": float((S_d - S_d.transpose(1, 2)).abs().max()),
            "reciprocity_aligned": float((S_a - S_a.transpose(1, 2)).abs().max()),
            "unitarity_default": unitarity(S_d, default["propagating"]),
            "unitarity_aligned": unitarity(S_a, aligned["propagating"]),
            "unaligned": aligned["unaligned"], "propagating": int(default["propagating"].sum(1).min())}


def parameter_point(mesh: Mesh, delta: float) -> Tuple[float, torch.Tensor]:
    """``(K0, ε(δ))``: a point of the parameter sweep."""
    return K0, slope_eps(mesh, delta)


def frequency_point(mesh: Mesh, k0: float) -> Tuple[float, torch.Tensor]:
    """``(k0, ε)`` of the loaded guide: a point of the frequency sweep."""
    return k0, loaded_eps(mesh)


#: the sweeps: the point at a value of the swept quantity, its first and last value, and its name
SWEEPS = {"parameter": (parameter_point, DELTA, -DELTA, "delta"),
          "frequency": (frequency_point, K0_RANGE[0], K0_RANGE[1], "k0")}


def values(lo: float, hi: float, n: int) -> List[float]:
    """``n`` values evenly from ``lo`` to ``hi`` (the middle one is 0 exactly for ``hi = −lo`` and an odd ``n``)."""
    return [(lo * (n - 1 - j) + hi * j) / (n - 1) for j in range(n)]


def run(guide: Guide, make, ts: Sequence[float]) -> Dict[str, float]:
    """The figures of the sweep over the values ``ts`` (see :func:`compare`), with the number of points, the step
    and the run time."""
    start = time.perf_counter()
    points = [make(guide.mesh, t) for t in ts]
    figures = compare(sweep(guide, points, False), sweep(guide, points, True))
    figures.update(points=len(ts), step=abs(ts[1] - ts[0]), seconds=time.perf_counter() - start)
    return figures


def zoom(guide: Guide, make, lo: float, hi: float, aligned: bool, halvings: int = 5) -> List[float]:
    """The largest change of S between neighbouring points of the sweeps from ``lo`` to ``hi`` at 3, 5, 9, ...
    (``2^r + 1``, ``r = 1, ..., halvings``) points, each point aligned to the previous one or none."""
    return [_changes(sweep(guide, [make(guide.mesh, t) for t in values(lo, hi, 2 ** r + 1)], aligned)["S"])[0]
            for r in range(1, halvings + 1)]


def _print(title: str, name: str, levels: List[Dict[str, float]], zooms: Dict[str, Dict]) -> None:
    print(title)
    print(f"  {'points':>6s} {'step':>9s}   {'largest change of S':^23s}   {'sign changes':^20s}   "
          f"{'reorders':>8s}")
    print(f"  {'':6s} {'':9s}   {'default':>11s} {'aligned':>11s}   {'default':>9s} {'aligned':>10s}   "
          f"{'default':>8s}")
    for f in levels:
        print(f"  {f['points']:6d} {f['step']:9.2e}   {f['step_default']:11.3e} {f['step_aligned']:11.3e}   "
              f"{f['sign_changes_default']:9d} {f['sign_changes_aligned']:10d}   {f['reorders_default']:8d}")
    worst = {key: max(f[key] for f in levels) for key in ("modulus", "reciprocity_default", "reciprocity_aligned",
                                                          "unitarity_default", "unitarity_aligned", "unaligned")}
    print(f"  at every point: max | |S| - |S_default| | {worst['modulus']:.1e}; max |S - S^T| default "
          f"{worst['reciprocity_default']:.1e}, aligned {worst['reciprocity_aligned']:.1e}; max |S^H S - I| default "
          f"{worst['unitarity_default']:.1e}, aligned {worst['unitarity_aligned']:.1e}; unaligned modes "
          f"{worst['unaligned']}")
    counts = ", ".join(str(2 ** r + 1) for r in range(1, len(zooms["aligned"]["changes"]) + 1))
    print(f"  one step of the sweep at {levels[-1]['points']} points swept at {counts} points, the largest change "
          f"of S:")
    for kind, what in (("default", "the step of its largest sign change"),
                       ("aligned", "the step of its largest change")):
        z = zooms[kind]
        print(f"    {kind}, {what}, {name} {z['from']:.7g} to {z['to']:.7g}:")
        print("      " + " ".join(f"{c:.3e}" for c in z["changes"]))


def main(degrees: Sequence[int] = (1, 2), delta_points: int = 21, freq_points: int = 33,
         refinements: int = 4, halvings: int = 8) -> Dict[str, Dict[int, Dict[str, object]]]:
    """Both sweeps at every degree, each at ``n`` points and refined ``refinements − 1`` times (``2n − 1`` points),
    then one step of the finest sweep swept on its own (:func:`zoom`): with the default modes the step of the
    largest change among those where an entry changes sign, with the aligned modes the step of the largest change.

    Returns ``{"parameter": {degree: result}, "frequency": {degree: result}}``, ``result`` the dict of ``levels``,
    the figures of :func:`compare` per refinement (with ``points``, ``step`` and ``seconds``), and ``zoom``,
    ``{"default" | "aligned": {"from", "to", "changes"}}`` with the largest changes of :func:`zoom`.
    """
    if delta_points < 2 or freq_points < 2 or refinements < 1 or halvings < 1:
        raise ValueError("a sweep needs at least two points, one refinement level and one halving")
    mesh = guide_mesh()
    results = {"parameter": {}, "frequency": {}}
    for degree in degrees:
        guide = Guide(mesh, degree)
        for name, n in (("parameter", delta_points), ("frequency", freq_points)):
            make, lo, hi, quantity = SWEEPS[name]
            start = time.perf_counter()
            levels = [run(guide, make, values(lo, hi, (n - 1) * 2 ** r + 1)) for r in range(refinements)]
            finest = values(lo, hi, levels[-1]["points"])
            zooms = {}
            for kind in ("default", "aligned"):
                j = levels[-1][f"worst_{kind}"]
                zooms[kind] = {"from": finest[j], "to": finest[j + 1],
                               "changes": zoom(guide, make, finest[j], finest[j + 1], kind == "aligned", halvings)}
            results[name][degree] = {"levels": levels, "zoom": zooms}
            what = (f"delta from {lo:+.0e} to {hi:+.0e}, k0 = {K0}" if name == "parameter" else
                    f"k0 from {lo} to {hi}, eps = 4 for |x - 1| < 0.5")
            _print(f"{name} sweep, degree {degree}: {what} ({levels[0]['propagating']} of {2 * N_MODES} modes "
                   f"propagate at every point; {time.perf_counter() - start:.1f} s)", quantity, levels, zooms)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2], help="degrees of the Nédélec elements")
    parser.add_argument("--delta-points", type=int, default=21, help="points of the parameter sweep")
    parser.add_argument("--freq-points", type=int, default=33, help="points of the frequency sweep")
    parser.add_argument("--refinements", type=int, default=4, help="runs of each sweep, halving the step")
    parser.add_argument("--halvings", type=int, default=8, help="sweeps of one step, at 3, 5, 9, ... points")
    args = parser.parse_args()
    print(f"torch {torch.__version__}, float64, CPU")
    main(args.degrees, args.delta_points, args.freq_points, args.refinements, args.halvings)
