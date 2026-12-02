"""Problem tests of the shock capturing of ``tensormesh.dg`` (unit 7c): section 4, tests 3 to 7, with the changes of
sections 6.9, 6.10, 7.1, 7.2 and 8 of ``dg-shock-capturing-design.md`` (draft 3).

* Smooth flows (test 3, 7.1): the isentropic vortex of unit 5 on [-3, 3]^2 (k = 48 at p = 1, k = 16 at p = 2, 3) and
  the density wave of the unit-5 rate tests (k = 16 in 2-D, k = 6 in 3-D) with the default shock capturing: eps = 0
  exactly at every step, the states equal those without shock capturing to round-off; the rate p + 1 on a resolved
  pair.
* A square wave advected by ``LinearAdvection`` (test 4, 6.10): mass conserved, overshoot below a bound measured on the
  verifier's mock and below the control without shock capturing.
* A Burgers law of my own (test 5, 6.10): a ramp that steepens into a shock; after the shock forms, the shock position
  within O(h) of the exact one and the ``L1`` error decreasing at a rate near 1, two resolutions.
* Sod (tests 6 and 7, 6.9, 6.10): a strip of triangles, aligned and rotated, ``p = 1, 2``, HLLC, exterior states equal
  to the initial states at the ends, slip walls on the long sides, the default shock capturing and the default
  ``cfl``, started from the cell means of a ``tanh`` profile of the step (section 8.1): no negative density or
  pressure, the ``L1`` errors of density, velocity and pressure decrease with ``h`` (no rate asserted), the rotated
  strip gives the aligned errors; the star state of my exact solver is checked against an independent computation
  first.

The strips of one test are disjoint parts of one mesh, so that one run (the time step of the finest) serves every
resolution and orientation. Bounds are measured on the verifier's mock (the discrete operator is fixed by the design
when the parameters are given explicitly; Sod uses the defaults and asserts only what holds for any admissible
default threshold). Every test skips while the feature does not exist.
"""
import math

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh

from ..space import _reference as R
from . import _reference_dg as G
from . import _shock_reference as S
from ._reference_dg import DT, close

pytestmark = S.needs_av

WAVE_K, WAVE_V = [1.0, 0.37, 0.55], [0.5, 0.3, -0.2]


def EU():
    return G.dg("CompressibleEuler")


def LA():
    return G.dg("LinearAdvection")


def space(mesh, p):
    from tensormesh.space import FunctionSpace
    return FunctionSpace(mesh, "DG", p)


# ======================================================================================
# strips: several disjoint strips in one mesh
# ======================================================================================
class Strips:
    """Disjoint strips [x0, x1] x [0, dx] (one row of n squares, two triangles each), each rotated by its angle and
    shifted, in one mesh (cells shuffled, local orders covering every permutation, point ids scattered per strip, by
    the seed of the strip: specs (n, x0, x1, angle, shift[, seed])).
    ``groups``: the boundary facets at the ends ("left", "right") and on the long sides ("walls"); ``owner[K]`` the
    strip of cell K; ``axis(x)`` the coordinate along the strip and ``owner_of(x)`` the strip of points."""

    def __init__(self, specs, seed=0):
        self.specs = []
        points, cells, offset = [], [], 0
        for k, spec in enumerate(specs):
            n, x0, x1, angle, shift = spec[:5]
            mesh_seed = spec[5] if len(spec) > 5 else seed + k
            dx = (x1 - x0) / n
            Q = S.rotation(angle)
            A = Q @ np.diag([dx, dx])
            b = Q @ np.array([x0, 0.0]) + np.asarray(shift, dtype=float)
            m = R.grid_mesh(2, 1, mesh_seed, n=(n, 1), affine=(A, b))
            points.append(m.points.detach().cpu().numpy().astype(float))
            cells.append(m.cells["triangle"].cpu().numpy() + offset)
            offset += points[-1].shape[0]
            self.specs.append(dict(n=n, x0=x0, x1=x1, dx=dx, angle=angle, A=A, b=b, Ainv=np.linalg.inv(A)))
        self.mesh = Mesh(meshio.Mesh(points=np.concatenate(points), cells=[("triangle", np.concatenate(cells))]))
        ent = self.mesh.entities
        pts = self.mesh.points.detach().cpu().to(DT)
        corners = self.mesh.cells["triangle"].cpu().long()
        self.owner = self.owner_of(pts[corners].mean(1))
        assert bool((self.owner >= 0).all())
        bf = ent.boundary_facets.cpu()
        mids = pts[ent.facets.cpu()[bf]].mean(1)
        kinds = []
        for m in mids:
            k = int(self.owner_of(m[None])[0])
            sp = self.specs[k]
            s = sp["Ainv"] @ (m.numpy() - sp["b"])
            kinds.append("left" if abs(s[0]) < 1e-6 else "right" if abs(s[0] - sp["n"]) < 1e-6 else "walls")
        kinds = np.array(kinds)
        self.groups = {g: bf[torch.as_tensor(kinds == g)].clone() for g in ("left", "right", "walls")}

    def local(self, x, k):
        sp = self.specs[k]
        A = torch.as_tensor(sp["Ainv"], dtype=DT)
        return (x.to(DT) - torch.as_tensor(sp["b"], dtype=DT)) @ A.T

    def owner_of(self, x):
        owner = torch.full(x.shape[:-1], -1, dtype=torch.long)
        for k, sp in enumerate(self.specs):
            s = self.local(x, k)
            inside = (s[..., 0] > -1e-9) & (s[..., 0] < sp["n"] + 1e-9) & (s[..., 1] > -1e-9) & (s[..., 1] < 1 + 1e-9)
            owner = torch.where(inside, torch.full_like(owner, k), owner)
        return owner

    def axis(self, x):
        """The coordinate along the strip of each point (x0 + s_0 dx)."""
        out = torch.zeros(x.shape[:-1], dtype=DT)
        owner = self.owner_of(x)
        for k, sp in enumerate(self.specs):
            out = torch.where(owner == k, sp["x0"] + self.local(x, k)[..., 0] * sp["dx"], out)
        return out

    def direction(self, k):
        a = self.specs[k]["angle"]
        return torch.tensor([math.cos(a), math.sin(a)], dtype=DT)

    def l1(self, V, U, exact):
        """Per strip, int |q_h - q| / height over the strip for q = exact(x, uq, k) -> (numerical [E, Q, K], exact),
        with my own rule exact to degree 2p + 8."""
        rule = R.own_rule_for(2, 2 * V.degree + 8)
        T = R.tables(self.mesh, "DG", V.degree, rule)
        uq = G.cell_values(T, U, V.cell_dofs)
        out = []
        for k, sp in enumerate(self.specs):
            mask = self.owner == k
            num, ref = exact(T["x"][mask], uq[mask], k)
            out.append(torch.einsum("eqm,eq->m", (num - ref).abs(), T["JxW"][mask]) / sp["dx"])
        return out

    def cell_means(self, V, profile, order=24):
        """DOFs [n_dofs, C] of the cell means of profile(x [..., D], k) -> [..., C] on the cells of strip k (a constant
        per cell), with my own rule exact to ``order``."""
        T = R.tables(self.mesh, "DG", 0, R.own_rule_for(2, order))
        x, jxw = T["x"], T["JxW"]
        means = torch.zeros(x.shape[0], profile(x[:1], 0).shape[-1], dtype=DT)
        for k in range(len(self.specs)):
            mask = self.owner == k
            vals = profile(x[mask], k)
            means[mask] = (vals * jxw[mask][..., None]).sum(1) / jxw[mask].sum(1)[:, None]
        U = torch.zeros(V.n_dofs, means.shape[-1], dtype=DT)
        nb = V.cell_dofs.shape[1]
        U[V.cell_dofs.cpu().reshape(-1)] = means[:, None, :].expand(-1, nb, -1).reshape(-1, means.shape[-1])
        return U

    def values(self, V, U, order=None):
        """u_h [E, Q, C] at the points x [E, Q, D] of my own rule (default exact to 2p + 4)."""
        rule = R.own_rule_for(2, 2 * V.degree + 4 if order is None else order)
        T = R.tables(self.mesh, "DG", V.degree, rule)
        return T["x"], G.cell_values(T, U, V.cell_dofs), T["JxW"]


# ======================================================================================
# test 3, 7.1: smooth flows
# ======================================================================================
SMOOTH = [("vortex", 2, 1, 48), ("vortex", 2, 2, 16), ("vortex", 2, 3, 16), ("wave", 2, 1, 16), ("wave", 2, 2, 16),
          ("wave", 3, 1, 6), ("wave", 3, 2, 6)]


def _smooth_problem(kind, D, k):
    if kind == "vortex":
        return G.square_mesh(3.0, k, seed=70 + k), (lambda x, t: G.vortex(x, t))
    kv, vel = WAVE_K[:D], WAVE_V[:D]
    return R.unit_grid(D, k, seed=60 + k, kind="sheared"), (lambda x, t: G.density_wave(x, t, kv, vel))


# pins (1 constraint 3, 3.2.2, 4 test 3, 6.8, 7.1): with the default shock capturing, eps is exactly zero on the smooth
# calibration targets (the isentropic vortex of unit 5 on [-3, 3]^2, k = 48 at p = 1 and k = 16 at p = 2, 3; the density
# wave of the unit-5 rate tests, k = 16 in 2-D and k = 6 in 3-D) at every step, and the states equal those of the law
# without shock capturing to round-off
# catches: threshold-p (at p = 2, 3), an offset calibrated too low
@pytest.mark.parametrize("kind, D, p, k", SMOOTH)
def test_smooth_flows_unchanged(kind, D, p, k):
    mesh, exact = _smooth_problem(kind, D, k)
    V = space(mesh, p)
    law = EU().from_space(V, riemann="hllc", conditions={"boundary": exact}, shock_capturing=S.AV())
    plain = EU().from_space(V, riemann="hllc", conditions={"boundary": exact})
    U = plain.project(lambda x: exact(x, 0.0))
    s = law.sensor(U)
    print("%s D=%d p=%d k=%d: largest s %.3f" % (kind, D, p, k, float(s.max())))
    dt = 0.5 * float(plain.time_step(U))
    W = U.clone()
    t = 0.0
    with torch.no_grad():
        for _ in range(6):
            assert bool((law.viscosity(W, t) == 0).all()), "eps > 0 on a smooth flow (largest s %.3f)" % float(
                law.sensor(W).max())
            W = G.ssprk3_shu_osher(lambda tt, u: law.rhs(u, tt), t, W, dt)
            U = G.ssprk3_shu_osher(lambda tt, u: plain.rhs(u, tt), t, U, dt)
            t += dt
    assert bool((law.viscosity(W, t) == 0).all())
    close(W, U, rtol=1e-12, atol=1e-12, what="with and without shock capturing")


# pins (3.2.2, 7.1): the rate p + 1 with the default shock capturing on a resolved pair (the density wave, k = 16 and
# 32, a short time): eps = 0 on both levels
@pytest.mark.parametrize("p, interval", [(1, (1.6, 2.4)), (2, (2.5, 3.5))])   # measured 1.834, 2.781
def test_smooth_rate_with_shock_capturing(p, interval):
    D = 2
    errors = []
    for k in (16, 32):
        mesh, exact = _smooth_problem("wave", D, k)
        V = space(mesh, p)
        law = EU().from_space(V, riemann="hllc", conditions={"boundary": exact}, shock_capturing=S.AV())
        U = law.project(lambda x: exact(x, 0.0))
        h = G.cell_sizes(mesh, law.mass_order, law.facet_quadrature_order)
        U, _ = S.run_fixed(law, U, 0.02, 0.25 * float(h.min()) / ((p + 1) * (p + D) * 2.0))
        assert bool((law.viscosity(U, 0.02) == 0).all())
        err = G.own_error(mesh, p, V.cell_dofs, U, lambda x: exact(x, 0.02), R.own_rule_for(D, 2 * p + 6))
        errors.append(float(torch.linalg.vector_norm(err)))
    r = G.rate(*errors)
    print("density wave p=%d: errors %s, rate %.3f" % (p, errors, r))
    assert interval[0] < r < interval[1], (errors, r)


# ======================================================================================
# test 4: a square wave
# ======================================================================================
#: (p, bound of the overshoot and undershoot with shock capturing): 1.25 times the largest measured on the mock
#: (strip [0, 2]: p = 1 0.0762 / 0.0789, p = 2 0.0849 / 0.0445; the controls without: 0.0912 / 0.0954 and
#: 0.1159 / 0.1167; mass change 1e-17)
SQUARE = [(1, 0.10), (2, 0.108)]


# pins (4 test 4, 6.10): a square wave (2 on [0.2, 0.4), 1 elsewhere, inflow 1) advected by LinearAdvection with shock
# capturing (explicit threshold_offset): mass conserved to round-off; overshoot and undershoot below a measured bound
# and below the control without shock capturing. (On a background 0 the sensor, which is relative, switches the
# viscosity on in the round-off noise ahead of the wave, which then leaks mass through the outflow: 2e-8 measured at
# p = 1; a background of 1 is the setting of a density. Even without shock capturing the precursor of the DG scheme
# carried 1.5e-11 through an outflow 0.6 ahead of the wave: the strip is [0, 2].)
@pytest.mark.parametrize("p, bound", SQUARE)
def test_square_wave(p, bound):
    st = Strips([(40, 0.0, 2.0, 0.0, (0.0, 0.0))], seed=3)
    V = space(st.mesh, p)
    groups = st.groups
    kw = dict(inflow=1.0, boundary=groups)
    law = LA().from_space(V, [1.0, 0.0], shock_capturing=S.AV(strength=0.25, threshold_offset=1.4), **kw)
    plain = LA().from_space(V, [1.0, 0.0], **kw)

    def wave(x):
        s = st.axis(x)
        return 1.0 + ((s >= 0.2) & (s < 0.4)).to(DT)
    U0 = law.project(wave)
    m0 = float(law.integral(U0)[0])
    out = {}
    for name, lw in (("shock capturing", law), ("control", plain)):
        U, steps, smallest = S.run(lw, U0, 0.2)
        _, uq, _ = st.values(V, U)
        out[name] = (float(uq.max()) - 2.0, 1.0 - float(uq.min()), steps, float(lw.integral(U)[0]) - m0)
    print("square wave p=%d: overshoot, undershoot, steps, mass change: %s" % (p, out))
    over, under, _, dm = out["shock capturing"]
    assert abs(dm) < 1e-13, dm
    assert over < bound and under < bound, out
    assert over < out["control"][0] and under < out["control"][1], out


# ======================================================================================
# test 5: Burgers
# ======================================================================================
# pins (4 test 5, 6.10): a Burgers law of my own (flux u^2/2 along x), the ramp u0 = 1, 1 - x/w, 0 steepening into a
# shock at t = w; at t = 0.25 (> w = 0.1) the 1/2-crossing of the column averages is within 0.25 h of the exact shock
# position and the L1 error decreases between h and h/2 at a rate in an interval around 1 (two strips, one run; the
# parameters explicit: strength 0.25, threshold_offset 1.4)
@pytest.mark.parametrize("p", [1])
def test_burgers_shock(p):
    w, t_end, x_lo, x_hi = 0.1, 0.25, -0.1, 0.38
    st = Strips([(12, x_lo, x_hi, 0.0, (0.0, 0.0)), (24, x_lo, x_hi, 0.0, (0.0, 1.0))], seed=5)
    V = space(st.mesh, p)
    Burgers = S.burgers_class()
    law = Burgers.from_space(V, {"left": 1.0, "right": 0.0}, boundary=st.groups,
                             shock_capturing=S.AV(strength=0.25, threshold_offset=1.4))
    U = law.project(lambda x: S.burgers_ramp(st.axis(x), 0.0, 0.0, w)[..., None])
    U, steps, smallest = S.run(law, U, t_end)
    xs = S.burgers_shock_position(t_end, 0.0, w)

    def exact(x, uq, k):
        return uq, S.burgers_ramp(st.axis(x), t_end, 0.0, w)[..., None]
    errors = [float(e[0]) for e in st.l1(V, U, exact)]
    # the shock position: the 1/2-crossing of the column averages, linearly interpolated
    x, uq, jxw = st.values(V, U)
    positions = []
    for k, sp in enumerate(st.specs):
        mask = st.owner == k
        xc = st.axis(x[mask])
        col = torch.clamp(((xc.mean(-1) - sp["x0"]) / sp["dx"]).floor().long(), 0, sp["n"] - 1)
        mean = (uq[mask][..., 0] * jxw[mask]).sum(-1)
        area = jxw[mask].sum(-1)
        avg = torch.zeros(sp["n"], dtype=DT).index_add_(0, col, mean) / torch.zeros(sp["n"], dtype=DT).index_add_(
            0, col, area)
        centres = sp["x0"] + (torch.arange(sp["n"], dtype=DT) + 0.5) * sp["dx"]
        j = int(torch.nonzero((avg[:-1] >= 0.5) & (avg[1:] < 0.5))[-1])
        positions.append(float(centres[j] + (avg[j] - 0.5) / (avg[j] - avg[j + 1]) * sp["dx"]))
    r = G.rate(*errors)
    print("Burgers p=%d: steps %d, L1 errors %s, rate %.3f, shock at %s (exact %.4f), h %s" % (
        p, steps, errors, r, positions, xs, [sp["dx"] for sp in st.specs]))
    for pos, sp in zip(positions, st.specs):                 # measured 0.031 h and 0.050 h
        assert abs(pos - xs) < 0.25 * sp["dx"], (pos, xs, sp["dx"])
    assert 0.85 < r < 1.4, (errors, r)                       # measured 1.121


# ======================================================================================
# tests 6 and 7: Sod
# ======================================================================================
#: (p, n coarse, largest fine / coarse L1 ratio of rho, u, p measured on the mock with the margin of the report)
SOD = [(1, 11, 0.85), (2, 11, 0.85)]


# pins (4 tests 6 and 7, 3.2.4 as corrected by 6.9, 6.10, 7.2, 8.1, 8.2): Sod on strips of triangles (aligned, and
# rotated by an angle not aligned with the axes), HLLC, the initial left and right states as exterior states at the
# ends, slip walls on the long sides, the default shock capturing and the default cfl (time_step at every step),
# started (8.1) from the cell means of a tanh profile of the step of width one cell: the run is stable, no negative
# density or pressure at my points every five steps; the L1 errors of density, velocity and pressure against my exact
# solution of the sharp step decrease from h to h/2 (no rate); the rotated strip has the errors of the aligned one; my
# exact solver is first checked against the independent shock-Mach computation
@pytest.mark.parametrize("p, n, ratio", SOD)
def test_sod(p, n, ratio):
    gamma, t_end, x_lo, x_hi, x_d = 1.4, 0.1, 0.25, 0.8, 0.5
    exact = S.ExactRiemann(S.SOD_LEFT, S.SOD_RIGHT, gamma)
    ind = S.star_by_shock_mach(S.SOD_LEFT, S.SOD_RIGHT, gamma)
    dL, dR = exact.star_densities()
    for mine, other in ((exact.p_star, ind["p"]), (exact.u_star, ind["u"]), (dL, ind["rho_L"]), (dR, ind["rho_R"])):
        assert abs(mine - other) < 1e-10, (mine, other)
    st = Strips([(n, x_lo, x_hi, 0.0, (0.0, 0.0), 7), (2 * n, x_lo, x_hi, 0.0, (0.0, 1.0), 8),
                 (n, x_lo, x_hi, 0.55, (2.0, 2.0), 7)])                  # the rotated copy of the coarse strip
    V = space(st.mesh, p)
    Euler = EU()
    left = Euler.conservative(torch.tensor(1.0, dtype=DT), torch.zeros(2, dtype=DT), torch.tensor(1.0, dtype=DT))
    right = Euler.conservative(torch.tensor(0.125, dtype=DT), torch.zeros(2, dtype=DT), torch.tensor(0.1, dtype=DT))
    law = Euler.from_space(V, riemann="hllc", boundary=st.groups,
                           conditions={"left": left, "right": right, "walls": "wall"}, shock_capturing=S.AV())

    def profile(x, k):                                       # tanh of width one cell of strip k, at rest
        w = 0.5 * (1 - torch.tanh((st.axis(x) - x_d) / st.specs[k]["dx"]))
        return G.euler_conservative(0.125 + 0.875 * w, torch.zeros(x.shape, dtype=DT), 0.1 + 0.9 * w, gamma)
    U = st.cell_means(V, profile)
    T = R.tables(st.mesh, "DG", p, R.own_rule_for(2, 2 * p + 2))
    lowest = [math.inf, math.inf]

    def positive(U, t):                                      # density and pressure at my points during the run
        rho, _, pr = G.euler_primitive(G.cell_values(T, U, V.cell_dofs))
        lowest[0], lowest[1] = min(lowest[0], float(rho.min())), min(lowest[1], float(pr.min()))
        assert lowest[0] > 0 and lowest[1] > 0, "negative density or pressure at t = %.4f: %s" % (t, lowest)
    U, steps, smallest = S.run(law, U, t_end, check=positive, every=5)
    assert bool(torch.isfinite(U).all())
    print("Sod p=%d: %d steps, smallest dt %.3e, smallest rho %.4f and p %.4f during the run" % (
        p, steps, smallest, lowest[0], lowest[1]))

    def errors(x, uq, k):
        rho, v, pr = G.euler_primitive(uq)
        r_, u_, p_ = exact.sample(((st.axis(x) - x_d) / t_end).numpy())
        num = torch.stack([rho, (v * st.direction(k)).sum(-1), pr], -1)
        return num, torch.stack([torch.as_tensor(r_), torch.as_tensor(u_), torch.as_tensor(p_)], -1)
    coarse, fine, rotated = st.l1(V, U, errors)
    print("Sod p=%d: L1 (rho, u, p) coarse %s fine %s rotated %s, ratio %s" % (
        p, coarse.tolist(), fine.tolist(), rotated.tolist(), (fine / coarse).tolist()))
    assert bool((fine < ratio * coarse).all()), (coarse, fine)
    close(rotated, coarse, rtol=1e-6, atol=0, what="the rotated strip")
