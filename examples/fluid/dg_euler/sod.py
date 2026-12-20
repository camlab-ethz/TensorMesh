r"""Sod's shock tube on a strip of triangles: shock capturing by artificial viscosity.

The Riemann problem of Sod (``γ = 1.4``): left state ``(ρ, u, p) = (1, 0, 1)``,
right state ``(0.125, 0, 0.1)``, the diaphragm at ``s = 0.5`` of a strip of
length 1 along the direction ``s``, run to ``t = 0.2``. Its exact solution
(a rarefaction, a contact and a shock) comes from the exact Riemann solver
of Toro (*Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd
ed., chapter 4), written out in :func:`exact_solution`.

The strip is two rows of squares wide (``rows``), each square split into two
triangles, built from connectivity:

* ``rotated=False``: the strip along ``x``, the squares aligned with it (the
  initial discontinuity and the shock are parallel to mesh edges);
* ``rotated=True``: the strip runs along the diagonal of the squares (the
  lattice rotated by 45° relative to the strip), so that no edge is
  parallel to the waves; the strip is cut out along the diagonals of the
  squares, the ends follow the cells.

The initial state is constant per cell: the cell means of the Riemann data
smoothed over half a cell (``tanh`` profiles of density and pressure;
``start="smoothed"``, the default), or of the Riemann data themselves
(``start="sharp"``). A jump that lies on facets (``"sharp"`` on the aligned
strip) is invisible to the smoothness sensor at ``t = 0`` (constant cells),
and at ``p = 1`` the first step of the unlimited DG scheme then drives the
pressure on the facets next to the jump negative before any viscosity acts;
the ``L2`` projection of the sharp step over- and undershoots in the cells
it cuts (negative energy at ``p = 2``). The long sides are slip walls
(``"wall"``), the ends have the initial left and right states as exterior
states, HLLC, ``"DG"`` of degree 1 or 2, :class:`~tensormesh.ode.SSPRK3`
with :meth:`ConservationLaw.time_step` at ``cfl = 0.5``, and
:class:`~tensormesh.dg.ArtificialViscosity` with its defaults (density
sensor, one neighbour sweep). Before ``t = 0.2`` no wave reaches the ends.

Every stage value of every step is checked by
:class:`~tensormesh.dg.AdmissibilityCheck` (the stage hook of the
integrator): positive density and pressure at every point the residual
evaluates, the cell quadrature points, both sides of every facet and the
exterior states. A run that leaves that set stops there, before a NaN can
appear, and reports the time it reached and where it failed.

``run(n, degree)`` returns the time reached and the report of a failure,
the ``L1`` errors of density, velocity and pressure per unit length of the
strip (the mean of ``|q_h − q|`` over the strip of length 1, at the time
reached), the oscillations of the profiles along the strip (the total
variation in excess of the exact one, halved; zero for monotone profiles),
the over- and undershoots of the profiles, the smallest density and
pressure over the whole run at every point the residual evaluates, the
number of steps and the mean reduction of the time step by the artificial
viscosity. ``main()`` prints them for three meshes and both degrees,
aligned and rotated, with the observed orders of the ``L1`` errors.

Usage::

    python sod.py                    # CPU
    python sod.py --device cuda
    python sod.py --start sharp --meshes 16 --degrees 1 2
"""
import argparse
import math
import os
import sys
import time

import meshio
import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from tensormesh import Mesh                                             # noqa: E402
from tensormesh.dg import (AdmissibilityCheck, ArtificialViscosity, CompressibleEuler,  # noqa: E402
                           InadmissibleStateError)
from tensormesh.ode import SSPRK3                                       # noqa: E402
from tensormesh.space import FunctionSpace                              # noqa: E402

GAMMA = 1.4
LEFT = (1.0, 0.0, 1.0)                    # (rho, u, p)
RIGHT = (0.125, 0.0, 0.1)
DIAPHRAGM = 0.5
T_END = 0.2


# ----------------------------------------------------------------------------
# the exact Riemann solver (Toro, chapter 4)
# ----------------------------------------------------------------------------
def _pressure_function(p, rho, pk, gamma):
    """``(f_K(p), f_K'(p))`` of Toro (4.6), (4.7): a shock for ``p > p_K``, a rarefaction otherwise."""
    c = math.sqrt(gamma * pk / rho)
    if p > pk:
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * pk
        root = math.sqrt(A / (p + B))
        return (p - pk) * root, root * (1.0 - 0.5 * (p - pk) / (p + B))
    ratio = p / pk
    return (2.0 * c / (gamma - 1.0) * (ratio ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0),
            ratio ** (-(gamma + 1.0) / (2.0 * gamma)) / (rho * c))


def star_state(left=LEFT, right=RIGHT, gamma=GAMMA):
    r"""``(p*, u*, ρ*_L, ρ*_R)`` of the Riemann problem, by Newton's method on ``f_L(p) + f_R(p) + Δu = 0``."""
    rl, ul, pl = left
    rr, ur, pr = right
    p = max(1e-8, 0.5 * (pl + pr))
    for _ in range(100):
        fl, dl = _pressure_function(p, rl, pl, gamma)
        fr, dr = _pressure_function(p, rr, pr, gamma)
        step = (fl + fr + ur - ul) / (dl + dr)
        p_new = max(1e-12, p - step)
        if abs(p_new - p) <= 1e-15 * 0.5 * (p_new + p):
            p = p_new
            break
        p = p_new
    fl, _ = _pressure_function(p, rl, pl, gamma)
    fr, _ = _pressure_function(p, rr, pr, gamma)
    u = 0.5 * (ul + ur) + 0.5 * (fr - fl)
    g = (gamma - 1.0) / (gamma + 1.0)

    def density(rho, pk):
        if p > pk:                                                       # behind a shock (4.50), (4.57)
            return rho * (p / pk + g) / (g * p / pk + 1.0)
        return rho * (p / pk) ** (1.0 / gamma)                           # behind a rarefaction (4.53), (4.60)
    return p, u, density(rl, pl), density(rr, pr)


def exact_solution(xi: torch.Tensor, left=LEFT, right=RIGHT, gamma=GAMMA):
    r"""``(ρ, u, p)`` of the exact solution at ``ξ = (s − s_0) / t`` (any shape), by Toro's sampling (section 4.5)."""
    rl, ul, pl = left
    rr, ur, pr = right
    ps, us, rsl, rsr = star_state(left, right, gamma)
    cl, cr = math.sqrt(gamma * pl / rl), math.sqrt(gamma * pr / rr)
    xi = torch.as_tensor(xi, dtype=torch.float64)
    rho, u, p = torch.empty_like(xi), torch.empty_like(xi), torch.empty_like(xi)

    def fill(mask, r, v, q):
        rho[mask] = r
        u[mask] = v
        p[mask] = q

    # left of the contact
    left_side = xi <= us
    if ps > pl:                                                          # left shock
        sl = ul - cl * math.sqrt((gamma + 1) / (2 * gamma) * ps / pl + (gamma - 1) / (2 * gamma))
        fill(left_side & (xi < sl), rl, ul, pl)
        fill(left_side & (xi >= sl), rsl, us, ps)
    else:                                                                # left rarefaction
        head, tail = ul - cl, us - cl * (ps / pl) ** ((gamma - 1) / (2 * gamma))
        fill(left_side & (xi < head), rl, ul, pl)
        fill(left_side & (xi > tail), rsl, us, ps)
        fan = left_side & (xi >= head) & (xi <= tail)
        c = 2 / (gamma + 1) * (cl + 0.5 * (gamma - 1) * (ul - xi[fan]))
        rho[fan] = rl * (c / cl) ** (2 / (gamma - 1))
        u[fan] = 2 / (gamma + 1) * (cl + 0.5 * (gamma - 1) * ul + xi[fan])
        p[fan] = pl * (c / cl) ** (2 * gamma / (gamma - 1))
    right_side = ~left_side
    if ps > pr:                                                          # right shock
        sr = ur + cr * math.sqrt((gamma + 1) / (2 * gamma) * ps / pr + (gamma - 1) / (2 * gamma))
        fill(right_side & (xi > sr), rr, ur, pr)
        fill(right_side & (xi <= sr), rsr, us, ps)
    else:                                                                # right rarefaction
        head, tail = ur + cr, us + cr * (ps / pr) ** ((gamma - 1) / (2 * gamma))
        fill(right_side & (xi > head), rr, ur, pr)
        fill(right_side & (xi < tail), rsr, us, ps)
        fan = right_side & (xi >= tail) & (xi <= head)
        c = 2 / (gamma + 1) * (cr - 0.5 * (gamma - 1) * (ur - xi[fan]))
        rho[fan] = rr * (c / cr) ** (2 / (gamma - 1))
        u[fan] = 2 / (gamma + 1) * (-cr + 0.5 * (gamma - 1) * ur + xi[fan])
        p[fan] = pr * (c / cr) ** (2 * gamma / (gamma - 1))
    return rho, u, p


# ----------------------------------------------------------------------------
# the strip
# ----------------------------------------------------------------------------
def strip_mesh(n: int, rows: int = 2, rotated: bool = False):
    r"""The strip, two triangles per square, and its frame ``(mesh, e_s, width)``.

    ``rotated=False``: ``n × rows`` squares of side ``1 / n`` on ``[0, 1] × [0,
    rows / n]``, the strip direction ``e_s = (1, 0)``. ``rotated=True``: the
    triangles of a lattice of squares of side ``1 / n`` (split along their
    ``(1, 1)`` diagonals) between the diagonals ``j − i = 0`` and ``j − i =
    rows``, whose centroids lie in ``0 <= s <= 1`` with ``s`` the coordinate
    along ``e_s = (1, 1) / √2``; width ``rows / (n √2)``.
    """
    h = 1.0 / n
    if not rotated:
        s = np.linspace(0.0, 1.0, n + 1)
        r = np.linspace(0.0, rows * h, rows + 1)
        X, Y = np.meshgrid(s, r, indexing="ij")
        points = np.stack([X.ravel(), Y.ravel()], 1)
        cells = []
        for i in range(n):
            for j in range(rows):
                a = i * (rows + 1) + j
                b, c, d = a + rows + 1, a + 1, a + rows + 2
                cells += [[a, b, d], [a, d, c]]
        return _mesh(points, cells), np.array([1.0, 0.0]), rows * h
    e_s = np.array([1.0, 1.0]) / math.sqrt(2.0)
    span = int(math.ceil(n * math.sqrt(2.0))) + rows + 2                  # lattice indices covering s in [0, 1]
    index, points, cells = {}, [], []

    def vertex(i, j):
        if (i, j) not in index:
            index[i, j] = len(points)
            points.append((i * h, j * h))
        return index[i, j]
    for i in range(-rows - 2, span):
        for j in range(i, i + rows + 1):
            # the square [i, i + 1] x [j, j + 1]: lower-right triangle between the diagonals d = j - i - 1 and
            # d = j - i, upper-left between d = j - i and d = j - i + 1 (d = j - i, the strip 0 <= d <= rows)
            for tri, d_low in (([(i, j), (i + 1, j), (i + 1, j + 1)], j - i - 1),
                               ([(i, j), (i + 1, j + 1), (i, j + 1)], j - i)):
                if not 0 <= d_low <= rows - 1:
                    continue
                centroid = np.mean([(a * h, b * h) for a, b in tri], axis=0)
                if 0.0 <= centroid @ e_s <= 1.0:
                    cells.append([vertex(a, b) for a, b in tri])
    return _mesh(np.array(points), cells), e_s, rows * h / math.sqrt(2.0)


def _mesh(points, cells):
    cells = np.array(cells, dtype=np.int64)
    return Mesh(meshio.Mesh(points=np.asarray(points, dtype=np.float64), cells=[("triangle", cells)]))


def _groups(mesh, e_s, width):
    """``{"walls": the facets on the long sides, "ends": the others}`` (facet ids)."""
    ent = mesh.entities
    ids = ent.boundary_facets.cpu()
    corners = ent.facets[ids].cpu()
    centre = mesh.points.detach().cpu()[corners].mean(1).numpy()
    e_r = np.array([-e_s[1], e_s[0]])
    r = centre @ e_r
    wall = (np.abs(r) < 1e-9) | (np.abs(r - width) < 1e-9)
    wall_t = torch.as_tensor(wall)
    return {"walls": ids[wall_t], "ends": ids[~wall_t]}


# ----------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------
def cell_means(law, u: torch.Tensor) -> torch.Tensor:
    r"""The state with every cell replaced by its mean (a constant function of the nodal ``"DG"`` space).

    The cell means of admissible data are admissible (convex combinations)
    and keep the integrals; the ``L2`` projection onto ``P_p`` (``p >= 1``)
    of a profile that varies sharply inside a cell over- and undershoots.
    """
    ev = law.evaluator
    jxw = ev.JxW
    values = ev.value(u.movedim(-1, -2)).movedim(-3, -1)                 # [E, Q, C]
    means = (values * jxw[..., None]).sum(-2) / jxw.sum(-1)[:, None]     # [E, C]
    nb = law.space.nb
    return means[:, None, :].expand(-1, nb, -1).reshape(u.shape).clone()


def _profiles(law, u, e_s, n, t):
    """L1 errors per unit length and the binned profiles along the strip (``[3]`` each)."""
    ev = law.evaluator
    x = ev.x.detach()                                                    # [E, Q, 2]
    jxw = ev.JxW.detach()
    es = torch.as_tensor(e_s, dtype=x.dtype, device=x.device)
    s = (x * es).sum(-1)
    rho, v, p = CompressibleEuler.primitive(ev.value(u.movedim(-1, -2)).movedim(-3, -1).detach(), law.gamma)
    q_h = torch.stack([rho, (v * es).sum(-1), p], -1).cpu().double()      # [E, Q, 3]
    if t > 0:
        xi = ((s - DIAPHRAGM) / t).cpu().double()
    else:                                                                # the Riemann data at t = 0
        xi = torch.where(s < DIAPHRAGM, -math.inf, math.inf).cpu().double()
    rho_e, u_e, p_e = exact_solution(xi)
    q_e = torch.stack([rho_e, u_e, p_e], -1)
    w = jxw.cpu().double()
    area = float(w.sum())
    # bins of half a cell along the strip: the mean of each variable per bin
    nbins = 2 * n
    which = (s.cpu().double().clamp(0, 1 - 1e-12) * nbins).long()

    def binned(q):
        index = which.reshape(-1)
        num = torch.zeros(nbins, 3, dtype=torch.float64).index_add_(0, index, (q * w[..., None]).reshape(-1, 3))
        den = torch.zeros(nbins, dtype=torch.float64).index_add_(0, index, w.reshape(-1))
        keep = den > 0
        return num[keep] / den[keep, None]
    ph, pe = binned(q_h), binned(q_e)
    tv = lambda q: (q[1:] - q[:-1]).abs().sum(0)                          # noqa: E731
    return {"l1": ((q_h - q_e).abs() * w[..., None]).sum((0, 1)) / area,  # per unit length: area / width = 1
            "oscillation": 0.5 * (tv(ph) - tv(pe)).clamp(min=0),
            "overshoot": (ph.max(0).values - pe.max(0).values).clamp(min=0),
            "undershoot": (pe.min(0).values - ph.min(0).values).clamp(min=0)}


def run(n: int, degree: int, rotated: bool = False, t_end: float = T_END, cfl: float = 0.5, rows: int = 2,
        shock_capturing=True, start: str = "smoothed", device="cpu") -> dict:
    r"""Sod's shock tube on a strip of ``n`` squares per unit length with ``"DG"`` of the given degree.

    Parameters
    ----------
    shock_capturing : bool or ArtificialViscosity
        ``True`` (default): :class:`~tensormesh.dg.ArtificialViscosity` with
        its defaults; ``False``: none (the scheme then oscillates and may
        break down); or an instance.
    start : str
        ``"smoothed"`` (default): the cell means of the Riemann data
        smoothed over half a cell; ``"sharp"``: the cell means of the
        Riemann data.

    Returns
    -------
    dict
        ``{"time": float`` (the time reached: ``t_end``, or the end of the
        last step that stayed admissible), ``"failure"``
        (:class:`~tensormesh.dg.AdmissibilityReport` of the stage value that
        stopped the run, or ``None``), ``"l1": tensor [3]`` (density,
        velocity along the strip, pressure; per unit length, at the time
        reached), ``"oscillation", "overshoot", "undershoot": tensor [3]``
        (of the profiles along the strip, half-cell bins), ``"min_density",
        "min_pressure": float`` (over every stage value of the run that was
        admissible, at every point the residual evaluates), ``"steps": int,
        "n_dofs": int, "dt_reduction": float`` (the mean of the time step
        without shock capturing over the one with it), ``"seconds":
        float}``; float64 on the CPU.
    """
    mesh, e_s, width = strip_mesh(n, rows, rotated)
    space = FunctionSpace(mesh, "DG", degree)
    es = torch.as_tensor(e_s)
    left = CompressibleEuler.conservative(torch.tensor(LEFT[0]), LEFT[1] * es, torch.tensor(LEFT[2]), GAMMA)
    right = CompressibleEuler.conservative(torch.tensor(RIGHT[0]), RIGHT[1] * es, torch.tensor(RIGHT[2]), GAMMA)

    def initial(x, t=0.0):                                               # the Riemann data, also at the ends
        side = ((x * es.to(x)).sum(-1) < DIAPHRAGM)[..., None]
        return torch.where(side, left.to(x), right.to(x))

    def smoothed(x):                                                     # tanh over half a cell
        w = 0.5 * (1 - torch.tanh(2 * n * ((x * es.to(x)).sum(-1) - DIAPHRAGM)))
        rho = RIGHT[0] + (LEFT[0] - RIGHT[0]) * w
        p = RIGHT[2] + (LEFT[2] - RIGHT[2]) * w
        return CompressibleEuler.conservative(rho, torch.zeros_like(x), p, GAMMA)
    if start not in ("smoothed", "sharp"):
        raise ValueError(f"start must be 'smoothed' or 'sharp', got {start!r}")
    av = ArtificialViscosity() if shock_capturing is True else (shock_capturing or None)
    common = dict(gamma=GAMMA, riemann="hllc", boundary=_groups(mesh, e_s, width),
                  conditions={"walls": "wall", "ends": initial})
    law = CompressibleEuler.from_space(space, shock_capturing=av, **common).to(device)
    plain = CompressibleEuler.from_space(space, **common).to(device)
    u = cell_means(law, law.project(smoothed if start == "smoothed" else initial))
    check = AdmissibilityCheck(law)                  # every stage value, at every point the residual evaluates
    stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=check)
    t, steps, ratio, failure = 0.0, 0, 0.0, None
    clock = time.perf_counter()
    try:
        while t_end - t > 1e-12 * t_end:
            dt = float(law.time_step(u, t, cfl))
            reduction = float(plain.time_step(u, t, cfl, check=False)) / dt   # u was checked by the hook
            dt = min(dt, t_end - t)
            u = stepper.step(t, u, dt)
            t += dt
            steps += 1
            ratio += reduction
    except InadmissibleStateError as error:          # a stage value left the admissible set: stop there
        failure = error.report
    seconds = time.perf_counter() - clock
    out = _profiles(law, u, e_s, n, t)
    out.update(time=t, failure=failure, min_density=check.minima.get("density", math.nan),
               min_pressure=check.minima.get("pressure", math.nan), steps=steps, n_dofs=law.n_dofs,
               dt_reduction=ratio / steps if steps else math.nan, seconds=seconds)
    return out


def main(meshes=(50, 100, 200), degrees=(1, 2), start="smoothed", device="cpu") -> None:
    p, u, rl, rr = star_state()
    print(f"Sod, gamma = {GAMMA}, t = {T_END}: star region p* = {p:.5f}, u* = {u:.5f}, rho*L = {rl:.5f}, "
          f"rho*R = {rr:.5f}; HLLC, SSPRK3, cfl 0.5, ArtificialViscosity defaults, {start} start, {device}")
    for rotated in (False, True):
        for degree in degrees:
            previous = None
            for n in meshes:
                out = run(n, degree, rotated=rotated, start=start, device=device)
                l1 = out["l1"]
                line = (f"{'rotated' if rotated else 'aligned'} p = {degree} n = {n:3d}  t = {out['time']:.4g}  "
                        f"steps = {out['steps']:6d}  L1 rho {l1[0]:.3e} u {l1[1]:.3e} p {l1[2]:.3e}  "
                        f"osc rho {out['oscillation'][0]:.1e} u {out['oscillation'][1]:.1e} "
                        f"p {out['oscillation'][2]:.1e}  min rho {out['min_density']:.3f} "
                        f"min p {out['min_pressure']:.3f}  dt / {out['dt_reduction']:.1f}")
                if out["failure"] is None and previous is not None:
                    rates = torch.log(previous[1] / l1) / math.log(n / previous[0])
                    line += "  orders " + " ".join(f"{r:.2f}" for r in rates.tolist())
                print(f"{line}  ({out['seconds']:.0f} s)", flush=True)
                if out["failure"] is not None:
                    print(f"    stopped: {out['failure'].message()}", flush=True)
                previous = (n, l1) if out["failure"] is None else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--meshes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--start", choices=["smoothed", "sharp"], default="smoothed")
    args = parser.parse_args()
    main(meshes=tuple(args.meshes), degrees=tuple(args.degrees), start=args.start, device=args.device)
