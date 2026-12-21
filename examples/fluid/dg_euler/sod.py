r"""Sod's shock tube on a strip of triangles: artificial viscosity and the positivity limiter.

The Riemann problem of Sod (``γ = 1.4``): left state ``(ρ, u, p) = (1, 0, 1)``,
right state ``(0.125, 0, 0.1)``, the diaphragm at ``s = 0.5`` of a strip of
length 1 along the direction ``s``, run to ``t = 0.2``. Its exact solution
(a rarefaction, a contact and a shock) comes from the exact Riemann solver
of Toro (*Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd
ed., chapter 4), written out in :func:`exact_solution`. ``problem="123"``
runs the 1-2-3 problem of Einfeldt, Munz, Roe and Sjögreen (*On
Godunov-type methods near low densities*, J. Comput. Phys. 92 (1991)
273–295; test 2 of Toro) instead: ``(1, −2, 0.4)`` and ``(1, 2, 0.4)``, two
strong rarefactions that leave a region of low density and pressure
between them (``ρ* = 0.02185``, ``p* = 0.00189``), to ``t = 0.15``.

The strip is two rows of squares wide (``rows``), each square split into two
triangles, built from connectivity:

* ``rotated=False``: the strip along ``x``, the squares aligned with it (the
  initial discontinuity and the shock are parallel to mesh edges);
* ``rotated=True``: the strip runs along the diagonal of the squares (the
  lattice rotated by 45° relative to the strip), so that no edge is
  parallel to the waves; the strip is cut out along the diagonals of the
  squares, the ends follow the cells.

The initial state is constant per cell: the cell means of the Riemann data
smoothed over half a cell (``tanh`` profiles of the density, the velocity
and the pressure; ``start="smoothed"``, the default), or of the Riemann
data themselves (``start="sharp"``). A jump that lies on facets
(``"sharp"`` on the aligned strip) is invisible to the smoothness sensor at
``t = 0`` (constant cells), and at ``p = 1`` the first step of the unlimited
DG scheme then drives the pressure on the facets next to the jump negative
before any viscosity acts (on the rotated strip the cells the diaphragm cuts
take mixed means, and the jump is spread over them). The long sides are
slip walls (``"wall"``), the ends have the initial left and right states as
exterior states, HLLC (``riemann="rusanov"``: the Rusanov flux), ``"DG"`` of
degree 1 or 2, :class:`~tensormesh.ode.SSPRK3` with
:meth:`ConservationLaw.time_step` at ``cfl = 0.5``, and
:class:`~tensormesh.dg.ArtificialViscosity` with its defaults (density
sensor, one neighbour sweep; ``shock_capturing=False``: none). Before the
final time no wave reaches the ends.

Every stage value of every step is checked by
:class:`~tensormesh.dg.AdmissibilityCheck` (the stage hook of the
integrator): positive density and pressure at every point the residual
evaluates, the cell quadrature points, both sides of every facet and the
exterior states. A run that leaves that set stops there, before a NaN can
appear, and reports the time it reached and where it failed.

With ``limiter=True`` the stage hook is
:class:`~tensormesh.dg.PositivityLimiter` instead, with its check: every
stage value is limited to positive density and pressure at those points
(and at the interior points of the special quadrature of Zhang, Xia and
Shu), then checked; the time step is the smaller of
:meth:`ConservationLaw.time_step` and :meth:`PositivityLimiter.time_step`,
the step of the positivity property. A step with a stage value whose cell
mean has left the admissible set is repeated with half the time step
(``retries`` times at most). The positivity property holds for
``riemann="rusanov"`` and ``shock_capturing=False``; with HLLC or the
artificial viscosity the limiter acts all the same, but nothing guarantees
that the cell means stay admissible.

``run(n, degree)`` returns the time reached and the report of a failure,
the ``L1`` errors of density, velocity and pressure per unit length of the
strip (the mean of ``|q_h − q|`` over the strip of length 1, at the time
reached), the oscillations of the profiles along the strip (the total
variation in excess of the exact one, halved; zero for monotone profiles),
the over- and undershoots of the profiles, the smallest density and
pressure over the whole run at every point the residual evaluates, the
number of steps and the mean reduction of the time step by the artificial
viscosity; with the limiter also the number of cells it changed, of its
calls and of the repeated steps, and the largest relative change by a call
of the integrals of the conserved variables over a cell and over the strip.
``main()`` prints them for three meshes and both degrees, aligned and
rotated, with the observed orders of the ``L1`` errors.

Usage::

    python sod.py                    # CPU
    python sod.py --device cuda
    python sod.py --start sharp --meshes 16 --degrees 1 2
    python sod.py --start sharp --limiter --riemann rusanov --no-shock-capturing
    python sod.py --problem 123 --start sharp --limiter --riemann rusanov --no-shock-capturing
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
                           InadmissibleStateError, PositivityLimiter)
from tensormesh.ode import SSPRK3                                       # noqa: E402
from tensormesh.space import FunctionSpace                              # noqa: E402

GAMMA = 1.4
LEFT = (1.0, 0.0, 1.0)                    # (rho, u, p)
RIGHT = (0.125, 0.0, 0.1)
DIAPHRAGM = 0.5
T_END = 0.2
#: the Riemann problems: left and right (rho, u, p), final time
PROBLEMS = {"sod": (LEFT, RIGHT, T_END),
            "123": ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15)}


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


def _profiles(law, u, e_s, n, t, left=LEFT, right=RIGHT):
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
    rho_e, u_e, p_e = exact_solution(xi, left, right)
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


def cell_integrals(law, u: torch.Tensor) -> torch.Tensor:
    r"""``[E, C]``: the integrals ``∫_K u`` over every cell (the law's mass matrix; the nodal basis sums to one)."""
    E, nb, C = law._n_cells, law.space.nb, law.components
    return law.mass(u).reshape(E, nb, C).sum(-2)


class MeasuredLimiter:
    r"""The limiter as a stage hook that records how much its calls change the integrals of the conserved variables.

    ``cell`` and ``total`` are the largest changes so far, per component and
    relative to the largest ``|∫_K u|`` over the cells and to ``∫_Ω |u|``:
    over a cell and over the whole strip. The limiter keeps the cell means,
    so both are round-off.
    """

    def __init__(self, law, limiter):
        self.law, self.limiter = law, limiter
        self.cell, self.total = 0.0, 0.0

    def __call__(self, t, u, stage=None):
        out = self.limiter(t, u, stage)
        if out is not u:
            with torch.no_grad():
                before, after = cell_integrals(self.law, u), cell_integrals(self.law, out)       # [E, C]
                change = (after - before).abs()
                scale = before.abs().amax(0)
                cell = torch.where(scale > 0, change.amax(0) / scale, change.amax(0))
                size = before.abs().sum(0)
                drift = (after.sum(0) - before.sum(0)).abs()
                total = torch.where(size > 0, drift / size, drift)
                self.cell = max(self.cell, float(cell.max()))
                self.total = max(self.total, float(total.max()))
        return out


def run(n: int, degree: int, rotated: bool = False, t_end=None, cfl: float = 0.5, rows: int = 2,
        shock_capturing=True, start: str = "smoothed", device="cpu", problem: str = "sod", riemann: str = "hllc",
        limiter: bool = False, retries: int = 3) -> dict:
    r"""A Riemann problem on a strip of ``n`` squares per unit length with ``"DG"`` of the given degree.

    Parameters
    ----------
    t_end : float, optional
        The final time; default that of the problem (0.2 for Sod, 0.15 for
        the 1-2-3 problem).
    shock_capturing : bool or ArtificialViscosity
        ``True`` (default): :class:`~tensormesh.dg.ArtificialViscosity` with
        its defaults; ``False``: none (the scheme then oscillates and may
        break down); or an instance.
    start : str
        ``"smoothed"`` (default): the cell means of the Riemann data
        smoothed over half a cell; ``"sharp"``: the cell means of the
        Riemann data.
    problem : str
        ``"sod"`` (default) or ``"123"``.
    riemann : str
        The numerical flux, ``"hllc"`` (default) or ``"rusanov"``.
    limiter : bool
        :class:`~tensormesh.dg.PositivityLimiter` (with its check) as the
        stage hook and its time step as a bound; default ``False``.
    retries : int
        With the limiter: how often a step is repeated with half the time
        step when a cell mean leaves the admissible set; default 3.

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
        float``; with the limiter also ``"limited_cells", "limiter_calls",
        "rejected": int`` (repeated steps) and ``"cell_change",
        "total_change": float`` (of :class:`MeasuredLimiter`)``}``; float64
        on the CPU.
    """
    if problem not in PROBLEMS:
        raise ValueError(f"problem must be one of {sorted(PROBLEMS)}, got {problem!r}")
    if start not in ("smoothed", "sharp"):
        raise ValueError(f"start must be 'smoothed' or 'sharp', got {start!r}")
    left_data, right_data, final = PROBLEMS[problem]
    t_end = final if t_end is None else t_end
    mesh, e_s, width = strip_mesh(n, rows, rotated)
    space = FunctionSpace(mesh, "DG", degree)
    es = torch.as_tensor(e_s)
    left = CompressibleEuler.conservative(torch.tensor(left_data[0]), left_data[1] * es,
                                          torch.tensor(left_data[2]), GAMMA)
    right = CompressibleEuler.conservative(torch.tensor(right_data[0]), right_data[1] * es,
                                           torch.tensor(right_data[2]), GAMMA)

    def initial(x, t=0.0):                                               # the Riemann data, also at the ends
        side = ((x * es.to(x)).sum(-1) < DIAPHRAGM)[..., None]
        return torch.where(side, left.to(x), right.to(x))

    def smoothed(x):                                                     # tanh over half a cell
        w = 0.5 * (1 - torch.tanh(2 * n * ((x * es.to(x)).sum(-1) - DIAPHRAGM)))
        rho, v, p = (b + (a - b) * w for a, b in zip(left_data, right_data))
        return CompressibleEuler.conservative(rho, v[..., None] * es.to(x), p, GAMMA)
    av = ArtificialViscosity() if shock_capturing is True else (shock_capturing or None)
    common = dict(gamma=GAMMA, riemann=riemann, boundary=_groups(mesh, e_s, width),
                  conditions={"walls": "wall", "ends": initial})
    law = CompressibleEuler.from_space(space, shock_capturing=av, **common).to(device)
    plain = CompressibleEuler.from_space(space, **common).to(device)
    u = cell_means(law, law.project(smoothed if start == "smoothed" else initial))
    if limiter:
        positivity = PositivityLimiter(law, check=True)  # limited, then checked at every point the residual evaluates
        hook, check = MeasuredLimiter(law, positivity), positivity.check
    else:
        positivity = None
        hook = check = AdmissibilityCheck(law)           # every stage value, at every point the residual evaluates
    stepper = SSPRK3(lambda t, u: law.rhs(u, t), stage_hook=hook)
    t, steps, ratio, failure, rejected = 0.0, 0, 0.0, None, 0
    clock = time.perf_counter()
    try:
        while t_end - t > 1e-12 * t_end:
            dt = float(law.time_step(u, t, cfl))
            reduction = float(plain.time_step(u, t, cfl, check=False)) / dt   # u was checked by the hook
            if positivity is not None:
                dt = min(dt, float(positivity.time_step(u, t)))
            dt = min(dt, t_end - t)
            for attempt in range(retries + 1):
                try:
                    new = stepper.step(t, u, dt)
                    break
                except InadmissibleStateError as error:  # a cell mean left the admissible set: a shorter step
                    if positivity is None or error.report.where != "cell mean" or attempt == retries:
                        raise
                    rejected += 1
                    dt *= 0.5
            u = new
            t += dt
            steps += 1
            ratio += reduction
    except InadmissibleStateError as error:          # a stage value left the admissible set: stop there
        failure = error.report
    seconds = time.perf_counter() - clock
    out = _profiles(law, u, e_s, n, t, left_data, right_data)
    out.update(time=t, failure=failure, min_density=check.minima.get("density", math.nan),
               min_pressure=check.minima.get("pressure", math.nan), steps=steps, n_dofs=law.n_dofs,
               dt_reduction=ratio / steps if steps else math.nan, seconds=seconds)
    if positivity is not None:
        out.update(limited_cells=positivity.limited_cells, limiter_calls=positivity.calls, rejected=rejected,
                   cell_change=hook.cell, total_change=hook.total)
    return out


def main(meshes=(50, 100, 200), degrees=(1, 2), start="smoothed", device="cpu", problem="sod", riemann="hllc",
         shock_capturing=True, limiter=False) -> None:
    left, right, final = PROBLEMS[problem]
    p, u, rl, rr = star_state(left, right)
    name = {"sod": "Sod", "123": "1-2-3 problem"}[problem]
    print(f"{name}, gamma = {GAMMA}, t = {final}: star region p* = {p:.5f}, u* = {u:.5f}, rho*L = {rl:.5f}, "
          f"rho*R = {rr:.5f}; {riemann.upper()}, SSPRK3, cfl 0.5, "
          f"{'ArtificialViscosity defaults' if shock_capturing else 'no shock capturing'}, "
          f"{'PositivityLimiter, ' if limiter else ''}{start} start, {device}")
    for rotated in (False, True):
        for degree in degrees:
            previous = None
            for n in meshes:
                out = run(n, degree, rotated=rotated, start=start, device=device, problem=problem, riemann=riemann,
                          shock_capturing=shock_capturing, limiter=limiter)
                l1 = out["l1"]
                line = (f"{'rotated' if rotated else 'aligned'} p = {degree} n = {n:3d}  t = {out['time']:.4g}  "
                        f"steps = {out['steps']:6d}  L1 rho {l1[0]:.3e} u {l1[1]:.3e} p {l1[2]:.3e}  "
                        f"osc rho {out['oscillation'][0]:.1e} u {out['oscillation'][1]:.1e} "
                        f"p {out['oscillation'][2]:.1e}  min rho {out['min_density']:.3g} "
                        f"min p {out['min_pressure']:.3g}  dt / {out['dt_reduction']:.1f}")
                if out["failure"] is None and previous is not None:
                    rates = torch.log(previous[1] / l1) / math.log(n / previous[0])
                    line += "  orders " + " ".join(f"{r:.2f}" for r in rates.tolist())
                if limiter:
                    line += (f"  limited {out['limited_cells']} cells in {out['limiter_calls']} calls, "
                             f"{out['rejected']} steps repeated, change of the integrals by a call: cell "
                             f"{out['cell_change']:.1e} total {out['total_change']:.1e}")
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
    parser.add_argument("--problem", choices=sorted(PROBLEMS), default="sod")
    parser.add_argument("--riemann", choices=["hllc", "rusanov"], default="hllc")
    parser.add_argument("--no-shock-capturing", action="store_true", help="no artificial viscosity")
    parser.add_argument("--limiter", action="store_true", help="PositivityLimiter as the stage hook")
    args = parser.parse_args()
    main(meshes=tuple(args.meshes), degrees=tuple(args.degrees), start=args.start, device=args.device,
         problem=args.problem, riemann=args.riemann, shock_capturing=not args.no_shock_capturing,
         limiter=args.limiter)
