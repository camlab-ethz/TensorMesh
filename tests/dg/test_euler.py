"""Tests of ``CompressibleEuler``: fluxes, Riemann solvers, boundary conditions, parameters, convergence and the
isentropic-vortex example.

Specification: sections 2.3 and 2.5 of the DG design (draft 3) with section 9, items 11 to 13, and tests 8,
9 and 11 of section 5. State ``(rho, rho v, E)``; ``p = (gamma - 1)(E - rho |v|^2 / 2)``; the Euler flux;
``max_speed = |v . n| + c``, ``cell_speed = |v| + c``; ``riemann="rusanov"`` or ``"hllc"`` (Davis wave
speeds, the star states of section 2.3); ``conditions``: ``"wall"`` (normal momentum reflected), a
constant state [C] or a callable (x, t); the parameter rule of section 2.3 for ``gamma`` and the constant
states; the example ``examples/fluid/dg_euler/isentropic_vortex.py``.

References: my own Euler formulas, Rusanov flux, HLLC in Toro's rotated frame (``_reference_dg.py``, which
checks it against the vector formulas of the design and against exact Riemann facts), exact solutions
checked by autograd to solve the equations, my dense residual, my own projection, errors and time-step
formula, finite differences.
"""
import importlib
import math
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _laws as L
from . import _reference_dg as G
from ._reference_dg import DT, close, needs_dg

pytestmark = needs_dg


def gen(seed):
    return torch.Generator().manual_seed(seed)


def Euler():
    return G.dg("CompressibleEuler")


def law_on(name, p=1, **kwargs):
    kwargs.setdefault("conditions", {"boundary": "wall"})
    return Euler().from_space(L.space(name, p), **kwargs)


def numflux(law, UL, UR, n):
    x = torch.zeros(tuple(n.shape), dtype=DT)
    return law.numerical_flux(UL, UR, n, x, torch.tensor(0.0, dtype=DT))


# ======================================================================================
# test 8: fluxes and Riemann solvers
# ======================================================================================
# catches (2.3): the Euler flux with a wrong pressure term or energy flux, max_speed without the sound speed
# or without |.|, cell_speed not |v| + c, primitive / conservative not inverse to each other, not batched, or
# with another default gamma
@pytest.mark.parametrize("D", [2, 3])
def test_flux_speeds_and_variables(D):
    law = law_on("hand2" if D == 2 else "hand3")
    g = gen(1)
    U = G.random_euler_states((3, 4), D, g, speed=1.5)
    x = torch.randn(3, 4, D, generator=g, dtype=DT)
    n = G.random_unit_vectors((3, 4), D, g)
    t = torch.tensor(0.2, dtype=DT)
    close(law.flux(U, x, t), G.euler_flux(U), what="Euler flux")
    close(G.broadcast(law.max_speed(U, n, x, t), (3, 4)), G.euler_max_speed(U, n), what="max_speed")
    close(G.broadcast(law.cell_speed(U, x, t), (3, 4)), G.euler_cell_speed(U), what="cell_speed")
    rho, v, p = Euler().primitive(U)
    r2, v2, p2 = G.euler_primitive(U)
    close(rho, r2, what="rho")
    close(v, v2, what="v")
    close(p, p2, what="p")
    close(Euler().conservative(rho, v, p), U, what="round trip")
    rho, v, p = Euler().primitive(U, 1.67)
    close(p, G.euler_primitive(U, 1.67)[2], what="primitive with gamma")
    close(Euler().conservative(rho, v, p, 1.67), U, what="conservative with gamma")
    law5 = law_on("hand2" if D == 2 else "hand3", gamma=1.67)
    close(law5.flux(U, x, t), G.euler_flux(U, 1.67), what="flux with gamma = 1.67")


# catches (test 8): a numerical flux that is not consistent (F(u, u, n) = F(u) . n), not conservative
# (F(uL, uR, n) = -F(uR, uL, -n)) or not rotationally invariant (F(Q uL, Q uR, Q n) = Q F(uL, uR, n) for
# rotations Q acting on the momentum), for both solvers on random admissible states and normals
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("riemann", ["rusanov", "hllc"])
def test_numerical_flux_properties(D, riemann):
    law = law_on("hand2" if D == 2 else "hand3", riemann=riemann)
    g = gen(2)
    UL = G.random_euler_states((60,), D, g, speed=2.0)
    UR = G.random_euler_states((60,), D, g, speed=2.0)
    n = G.random_unit_vectors((60,), D, g)
    close(numflux(law, UL, UL, n), G.euler_normal_flux(UL, n), what="consistency")
    close(numflux(law, UL, UR, n), -numflux(law, UR, UL, -n), what="conservation")
    Q = G.random_rotation(D, g)
    close(numflux(law, G.rotate_state(UL, Q), G.rotate_state(UR, Q), n @ Q.T),
          G.rotate_state(numflux(law, UL, UR, n), Q), what="rotational invariance")
    mine = G.hllc_toro if riemann == "hllc" else G.euler_rusanov
    close(numflux(law, UL, UR, n), mine(UL, UR, n), what="against my %s" % riemann)


def _branch(D, g, branch, count=30):
    """States whose HLLC wave speeds fall into one branch (see test_reference_dg._branch_states)."""
    out = []
    while len(out) < count:
        UL = G.random_euler_states((200,), D, g, speed=2.5)
        UR = G.random_euler_states((200,), D, g, speed=2.5)
        n = G.random_unit_vectors((200,), D, g)
        SL, Ss, SR = G.hllc_wave_speeds(UL, UR, n)
        pick = {"L*": (SL < -0.05) & (Ss > 0.05), "R*": (Ss < -0.05) & (SR > 0.05),
                "L": SL > 0.05, "R": SR < -0.05}[branch]
        out += [(UL[i], UR[i], n[i]) for i in torch.nonzero(pick).reshape(-1).tolist()]
    return tuple(torch.stack([o[j] for o in out[:count]]) for j in range(3))


# catches (test 8): HLLC with a wrong star state (tangential velocity, energy), wrong branches, S_L and S_R
# swapped: on states in each of the two subsonic branches (S_L < 0 <= S*, S* < 0 <= S_R) the flux equals my
# implementation of Toro's formulas; supersonic states (S_L > 0, S_R < 0) give the upwind flux for HLLC (and
# not for Rusanov)
@pytest.mark.parametrize("D", [2, 3])
def test_hllc_against_toro(D):
    law = law_on("hand2" if D == 2 else "hand3", riemann="hllc")
    rus = law_on("hand2" if D == 2 else "hand3", riemann="rusanov")
    g = gen(3)
    for branch in ("L*", "R*", "L", "R"):
        UL, UR, n = _branch(D, g, branch)
        close(numflux(law, UL, UR, n), G.hllc_toro(UL, UR, n), what="HLLC, branch %s" % branch)
        if branch in ("L", "R"):
            upwind = G.euler_normal_flux(UL if branch == "L" else UR, n)
            close(numflux(law, UL, UR, n), upwind, what="supersonic: the upwind flux")
            assert float((numflux(rus, UL, UR, n) - upwind).abs().max()) > 1e-3, "control: Rusanov is not upwind"


# catches (test 8): HLLC that smears a moving contact with tangential shear (a wrong star state), Rusanov
# that resolves it (dissipation missing): q_L = q_R = q != 0, equal pressures, different densities and
# tangential velocities; HLLC gives F(u_L) . n for q > 0 and F(u_R) . n for q < 0, exactly
@pytest.mark.parametrize("D", [2, 3])
def test_moving_contact_with_shear(D):
    law = law_on("hand2" if D == 2 else "hand3", riemann="hllc")
    rus = law_on("hand2" if D == 2 else "hand3", riemann="rusanov")
    g = gen(4)
    n = G.random_unit_vectors((20,), D, g)
    tang = torch.randn(20, D, generator=g, dtype=DT)
    tang = tang - (tang * n).sum(-1, keepdim=True) * n
    for q in (0.45, -0.3):
        UL = G.euler_conservative(torch.full((20,), 1.4, dtype=DT), q * n + tang, torch.full((20,), 0.9, dtype=DT))
        UR = G.euler_conservative(torch.full((20,), 0.5, dtype=DT), q * n - 0.6 * tang, torch.full((20,), 0.9, dtype=DT))
        exact = G.euler_normal_flux(UL if q > 0 else UR, n)
        close(numflux(law, UL, UR, n), exact, what="HLLC resolves the moving contact")
        assert float((numflux(rus, UL, UR, n) - exact).abs().max()) > 1e-2, "control: Rusanov smears it"


# catches (9 item 13): HLLC that is discontinuous where a wave speed vanishes -- a wrong star state makes
# F*_L != F*_R at S* = 0; S_L and S_R swapped in the star fluxes make it jump at S_L = 0 or S_R = 0: states with
# S* = 0 (mirror states with different tangential velocities), S_L = 0 (a sonic left state, supersonic right)
# and S_R = 0, perturbed by +-1e-7: the flux changes by O(1e-7), and the value at the point lies between
FD_EPS = 1e-7


def _continuity(law, make, D):
    F0 = numflux(law, *make(0.0))
    Fp = numflux(law, *make(FD_EPS))
    Fm = numflux(law, *make(-FD_EPS))
    scale = float(F0.abs().max())
    assert float((Fp - Fm).abs().max()) < 1e-4 * scale, float((Fp - Fm).abs().max())
    assert float((F0 - Fp).abs().max()) < 1e-4 * scale and float((F0 - Fm).abs().max()) < 1e-4 * scale


@pytest.mark.parametrize("D", [2, 3])
def test_hllc_continuity_where_wave_speeds_vanish(D):
    law = law_on("hand2" if D == 2 else "hand3", riemann="hllc")
    g = gen(5)
    n = G.random_unit_vectors((10,), D, g)
    tang = torch.randn(10, D, generator=g, dtype=DT)
    tang = tang - (tang * n).sum(-1, keepdim=True) * n
    rho, p = torch.full((10,), 1.2, dtype=DT), torch.full((10,), 0.8, dtype=DT)
    c = torch.sqrt(1.4 * p / rho)

    def star_zero(e):
        UL = G.euler_conservative(rho, 0.4 * n + tang, p)
        UR = G.euler_conservative(rho, -0.4 * n - 0.5 * tang, p * (1 + e))
        return UL, UR, n

    def left_zero(e):
        UL = G.euler_conservative(rho, (c * (1 + e))[:, None] * n + tang, p)
        UR = G.euler_conservative(0.7 * rho, (c / math.sqrt(0.7) + 0.5)[:, None] * n - tang, p)
        return UL, UR, n

    def right_zero(e):
        UR = G.euler_conservative(rho, (-c * (1 + e))[:, None] * n + tang, p)
        UL = G.euler_conservative(0.7 * rho, (-c / math.sqrt(0.7) - 0.5)[:, None] * n - tang, p)
        return UL, UR, n
    SL, Ss, SR = G.hllc_wave_speeds(*star_zero(0.0))
    assert float(Ss.abs().max()) < 1e-12 and bool((SL < 0).all()) and bool((SR > 0).all())
    _continuity(law, star_zero, D)
    SL, _, _ = G.hllc_wave_speeds(*left_zero(0.0))
    assert float(SL.abs().max()) < 1e-12
    _continuity(law, left_zero, D)
    _, _, SR = G.hllc_wave_speeds(*right_zero(0.0))
    assert float(SR.abs().max()) < 1e-12
    _continuity(law, right_zero, D)


# catches (2.3, test 8): a wall that reflects the whole momentum (tangential momentum flux appears) or
# leaves the normal momentum: boundary_state of a "wall" group is (rho, rho v - 2 (rho v . n) n, E); the
# flux through the wall has zero mass and energy and no tangential momentum, for both solvers
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("riemann", ["rusanov", "hllc"])
def test_wall(D, riemann):
    law = law_on("hand2" if D == 2 else "hand3", riemann=riemann)
    g = gen(6)
    U = G.random_euler_states((2, 15), D, g, speed=1.0)
    n = G.random_unit_vectors((15,), D, g)
    x = torch.randn(15, D, generator=g, dtype=DT)
    t = torch.tensor(0.0, dtype=DT)
    Ub = G.broadcast(law.boundary_state("boundary", U, n, x, t), U.shape)
    close(Ub, G.euler_wall_state(U, n), what="wall state")
    F = law.numerical_flux(U, Ub, n.expand(2, 15, D), x, t)
    close(F[..., 0], torch.zeros(2, 15, dtype=DT), atol=1e-12, what="no mass through the wall")
    close(F[..., -1], torch.zeros(2, 15, dtype=DT), atol=1e-12, what="no energy through the wall")
    m = F[..., 1:-1]
    close(m - (m * n).sum(-1, keepdim=True) * n, torch.zeros_like(m), atol=1e-12, what="no tangential momentum")


# ======================================================================================
# conditions, groups, parameters
# ======================================================================================
# catches (2.3, 9 items 11 and 13): several boundary groups at once -- a wall, constant states given as a
# sequence (buffer), a tensor that requires grad and an nn.Parameter, a callable, an empty group, the names
# "bc.wall" and "" -- conditions applied to the wrong group or stored by name (dots), constant states
# detached: the residual equals my dense computation and the gradients with respect to the constant states
# match finite differences
@pytest.mark.parametrize("riemann", ["rusanov", "hllc"])
def test_several_boundary_groups(riemann):
    V = L.space("small-tri6c", 1)
    bf = V.mesh.entities.boundary_facets.cpu()
    assert len(bf) >= 6
    s1 = [1.1, 0.2, -0.1, 2.4]
    leaf = torch.tensor([0.9, -0.1, 0.15, 2.2], dtype=DT, requires_grad=True)
    param = nn.Parameter(torch.tensor([1.05, 0.05, 0.05, 2.3], dtype=DT))

    def far(x, t):
        rho = 1.0 + 0.05 * torch.sin(x[..., 0] + t)
        return G.euler_conservative(rho, torch.full(tuple(x.shape), 0.2, dtype=DT), torch.ones_like(rho))
    groups = {"bc.wall": bf[0:2], "": bf[2:3], "tensor": bf[3:4], "param": bf[4:5], "far": bf[5:], "empty": []}
    conditions = {"bc.wall": "wall", "": s1, "tensor": leaf * 1.0, "param": param, "far": far, "empty": "wall"}
    law = Euler().from_space(V, riemann=riemann, boundary=groups, conditions=conditions)
    assert list(law.boundary.keys()) == list(groups.keys())
    assert any(p is param for p in law.parameters())
    U = L.euler_state(V, seed=7)
    mine = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in conditions.items()}
    vol, fac = L.euler_reference(V, U, 0.3, riemann, {k: torch.as_tensor(v, dtype=torch.long) for k, v in groups.items()},
                                 mine, L.orders_of(law))
    close(law.residual(U, 0.3), vol + fac, what="several groups")
    w = torch.randn(U.shape, generator=gen(8), dtype=DT)
    g_leaf, g_param = torch.autograd.grad((w * law.rhs(U, 0.3)).sum(), (leaf, param))
    d = torch.tensor([0.1, -0.2, 0.3, 0.05], dtype=DT)
    eps = 1e-6
    for key, base, grad in (("tensor", leaf.detach(), g_leaf), ("param", param.detach(), g_param)):
        def J(s):
            c = dict(conditions)
            c["tensor"], c["param"] = leaf.detach(), param.detach()
            c[key] = s
            return float((w * Euler().from_space(V, riemann=riemann, boundary=groups, conditions=c).rhs(U, 0.3)).sum())
        fd = (J(base + eps * d) - J(base - eps * d)) / (2 * eps)
        assert abs(float(grad @ d) - fd) < 1e-6 * max(1.0, abs(fd)) and abs(fd) > 1e-4, (key, float(grad @ d), fd)
    plain = Euler().from_space(V, riemann=riemann, boundary=groups,
                               conditions=dict(conditions, **{"": torch.tensor(s1, dtype=DT)}))
    assert len(law.state_dict()) == len(plain.state_dict()) + 1, "a sequence becomes a buffer, a tensor does not"


# catches (2.3, 9 item 11): construction errors of the Euler law -- an unknown Riemann solver, conditions that
# are not a mapping, an unknown condition string, a constant state of the wrong shape, a group without a
# condition, a condition for an unknown group, a numeric gamma <= 1 or not a scalar -- and tensor values of
# gamma checked when they must not be; a law without boundary groups needs no conditions
def test_construction_errors():
    V = L.space("hand2", 1)
    groups = L.two_groups(V.mesh)
    ok = {"a": "wall", "b": "wall"}
    with pytest.raises(ValueError):
        Euler().from_space(V, riemann="roe", boundary=groups, conditions=ok)
    for bad in ("wall", [("a", "wall")], 3):
        with pytest.raises(TypeError):
            Euler().from_space(V, boundary=groups, conditions=bad)
    for bad in ({"a": "wal", "b": "wall"}, {"a": [1.0, 0.0, 0.0, 2.5, 1.0], "b": "wall"},
                {"a": torch.ones(2, 4, dtype=DT), "b": "wall"}, {"a": "wall"}, dict(ok, c="wall")):
        with pytest.raises(ValueError):
            Euler().from_space(V, boundary=groups, conditions=bad)
    with pytest.raises(ValueError):
        Euler().from_space(V, boundary=groups)                       # groups but no conditions
    for gamma in (1.0, 0.5, [1.4], np.array([1.4, 1.4])):
        with pytest.raises(ValueError):
            Euler().from_space(V, gamma=gamma, boundary=groups, conditions=ok)
    Euler().from_space(V, gamma=torch.tensor(0.5, dtype=DT), boundary=groups, conditions=ok)
    Euler().from_space(V, gamma=np.float64(1.3), boundary=groups, conditions=ok)
    from tensormesh.space import FunctionSpace
    Euler().from_space(FunctionSpace(R.empty_mesh(2), "DG", 1))


# catches (2.3, 9 item 13): the parameter rule for gamma -- a number not a buffer in the law's precision (not
# cast by .float(), missing from the state_dict), a plain tensor copied into a buffer (it would then not
# receive gradients, and casts would touch it), a tensor of another precision accepted, an nn.Parameter not
# registered, assignment through law.gamma not used by the residual
def test_gamma_parameter_rule():
    V = L.space("hand2", 1)
    U = L.euler_state(V, seed=9)
    buf = law_on("hand2", gamma=1.4)
    g = torch.tensor(1.4, dtype=DT)
    plain = law_on("hand2", gamma=g)
    assert len(buf.state_dict()) == len(plain.state_dict()) + 1
    assert plain.gamma is g and float(buf.gamma) == pytest.approx(1.4, rel=1e-15)
    close(buf.residual(U), plain.residual(U), what="number and tensor gamma")
    buf.float()
    assert buf.gamma.dtype == torch.float32
    plain.float()
    assert plain.gamma is g and g.dtype == DT
    with pytest.raises(ValueError):
        law_on("hand2", gamma=torch.tensor(1.4, dtype=torch.float32))
    p = nn.Parameter(torch.tensor(1.4, dtype=DT))
    law = law_on("hand2", gamma=p)
    assert law.gamma is p and any(q is p for q in law.parameters())
    p32 = nn.Parameter(torch.tensor(1.4, dtype=torch.float32))
    assert law_on("hand2", gamma=p32).gamma is p32, "section 10, item 6: an nn.Parameter is not checked for precision"
    law = law_on("hand2")
    law.gamma = 1.6
    close(law.residual(U), law_on("hand2", gamma=1.6).residual(U), what="assigned gamma")
    q = nn.Parameter(torch.tensor(1.5, dtype=DT))
    law.gamma = q
    assert law.gamma is q and any(r is q for r in law.parameters())
    close(law.residual(U), law_on("hand2", gamma=1.5).residual(U), what="assigned Parameter")


# ======================================================================================
# test 9: convergence
# ======================================================================================
def _evolve(law, U, T, cfl, speed):
    """My own SSPRK3 (Shu-Osher) with a fixed step dt <= cfl h_min / ((p + 1)(p + D) speed) ending at T."""
    V = law.space
    h = G.cell_sizes(V.mesh, law.mass_order, law.facet_quadrature_order)
    dt = cfl * float(h.min()) / ((V.degree + 1) * (V.degree + V.dim) * speed)
    n = max(1, math.ceil(T / dt))
    dt, t = T / n, 0.0
    for _ in range(n):
        U = G.ssprk3_shu_osher(lambda s, u: law.rhs(u, s), t, U, dt)
        t += dt
    return U


def _euler_error(mesh, p, exact, T, riemann, speed, cfl=0.25):
    from tensormesh.space import FunctionSpace
    V = FunctionSpace(mesh, "DG", p)
    law = Euler().from_space(V, riemann=riemann, conditions={"boundary": exact})
    U = law.project(lambda x: exact(x, 0.0))
    U = _evolve(law, U, T, cfl, speed)
    D = V.dim
    err = G.own_error(mesh, p, V.cell_dofs, U, lambda x: exact(x, T), R.own_rule_for(D, 2 * p + 6))
    return float(torch.linalg.vector_norm(err))


#: (D, p, levels, interval): the wave vector is not aligned with the grid (with k = (1, 1) on the axis-aligned
#: unit square the mock showed a pre-asymptotic projection error, rate 1.5 between 4 and 8 squares at p = 2)
DENSITY_WAVE = [(2, 1, (8, 16), (1.6, 2.5)), (2, 2, (8, 16), (2.5, 3.6)), (3, 1, (3, 6), (1.4, 2.6)),
                (3, 2, (3, 6), (2.2, 3.6))]
WAVE_K, WAVE_V = [1.0, 0.37, 0.55], [0.5, 0.3, -0.2]


# catches (test 9): the Euler residual of lower order (a wrong flux or numerical flux, exterior states not
# reaching the boundary, time-dependent conditions frozen at t = 0): the density wave (constant velocity and
# pressure, exact boundary data) converges at the rate p + 1 in 2-D and 3-D, p = 1, 2, both solvers
@pytest.mark.parametrize("D, p, levels, interval", DENSITY_WAVE)
def test_density_wave_convergence(D, p, levels, interval):
    k_vec, vel = WAVE_K[:D], WAVE_V[:D]

    def exact(x, t):
        return G.density_wave(x, t, k_vec, vel)
    for riemann in (("hllc", "rusanov") if p == 1 else ("hllc",)):
        errors = []
        for k in levels:
            mesh = R.unit_grid(D, k, seed=60 + k, kind="sheared")
            errors.append(_euler_error(mesh, p, exact, 0.1 if D == 2 else 0.05, riemann, 2.0))
        r = G.rate(*errors)
        print("density wave D=%d p=%d %s: errors %s, rate %.3f" % (D, p, riemann, errors, r))
        assert interval[0] < r < interval[1], (riemann, errors, r)


# catches (test 9): the full nonlinear system (momentum-energy coupling the density wave does not exercise):
# the isentropic vortex of section 2.5 on [-3, 3]^2 with the exact solution as exterior state converges at
# the rate p + 1 (p = 1, 2) over a short time
@pytest.mark.parametrize("p, interval", [(1, (1.5, 2.7)), (2, (2.4, 3.8))])
def test_vortex_convergence(p, interval):
    errors = []
    for k in (8, 16):
        mesh = G.square_mesh(3.0, k, seed=70 + k)
        errors.append(_euler_error(mesh, p, lambda x, t: G.vortex(x, t), 0.25, "hllc", 3.0))
    r = G.rate(*errors)
    print("vortex p=%d: errors %s, rate %.3f" % (p, errors, r))
    assert interval[0] < r < interval[1], (errors, r)


# ======================================================================================
# the example
# ======================================================================================
def _load_example():
    sys.path.insert(0, str(G.EXAMPLE.parent))
    try:
        sys.modules.pop("isentropic_vortex", None)
        return importlib.import_module("isentropic_vortex")
    finally:
        sys.path.remove(str(G.EXAMPLE.parent))


def _spy(monkeypatch):
    """Record the laws, projections, time steps and SSPRK3 steps of the example (wrapping the methods of the
    classes, which the example reaches through tensormesh.dg / tensormesh.ode)."""
    Euler_, SSPRK3 = Euler(), G.ode("SSPRK3")
    rec = {"project": [], "time_step": [], "step": []}
    project0, time_step0, step0 = Euler_.project, Euler_.time_step, SSPRK3.step

    def project(self, fn, quadrature_order=None):
        out = project0(self, fn, quadrature_order) if quadrature_order is not None else project0(self, fn)
        rec["project"].append((self, fn, quadrature_order, out.detach().clone()))
        return out

    def time_step(self, u, t=0.0, cfl=0.5):
        out = time_step0(self, u, t, cfl)
        rec["time_step"].append((self, u.detach().clone(), float(t), float(cfl), float(out)))
        return out

    def step(self, t0, u0, dt):
        out = step0(self, t0, u0, dt)
        rec["step"].append((float(t0), u0.detach().clone(), float(dt), out.detach().clone()))
        return out
    monkeypatch.setattr(Euler_, "project", project)
    monkeypatch.setattr(Euler_, "time_step", time_step)
    monkeypatch.setattr(SSPRK3, "step", step)
    return rec


def _my_step(law, cd, groups, t, u, dt):
    """My own SSPRK3 step of my own HLLC residual with the exact vortex as exterior state."""
    V = law.space
    M = G.mass_blocks(V.mesh, V.degree)

    def my_rhs(s, v):
        vol, fac = L.euler_reference(V, v, s, "hllc", groups, {"boundary": lambda x, t: G.vortex(x, t)},
                                     L.orders_of(law))
        return G.solve_blocks(M, cd, vol + fac)
    return G.ssprk3_shu_osher(my_rhs, t, u, dt)


# catches (2.5, 9 item 12): the example with another vortex (initial state or boundary data), a float32 mesh,
# another return schema, another mesh, steps that do not end at t_end or are not those of law.time_step, a
# trajectory that is not SSPRK3 of the HLLC residual, an initial state that is not the projection, main()
# run on import: run(2, 1) with t_end = 0 returns steps = 0 and the projection error; with t_end > 0 every
# step equals my own SSPRK3 step of my own residual, the steps add up to t_end, each is min(my time step,
# t_end - t), and the errors are those of the final state
@needs_dg
@G.needs_ssprk3
@G.needs_example
def test_isentropic_vortex_example(monkeypatch, capsys):
    rec = _spy(monkeypatch)
    module = _load_example()
    assert capsys.readouterr().out == "" and not any(rec.values()), "main() must not run on import"
    assert callable(getattr(module, "run", None)) and callable(getattr(module, "main", None))
    out = module.run(2, 1, t_end=0.0)
    assert isinstance(out, dict) and set(out) == {"error", "steps", "n_dofs", "failure", "drift"}, out
    assert out["failure"] is None and out["drift"] is None, "no failure; the drift is reported in the periodic box"
    assert out["steps"] == 0 and isinstance(out["steps"], int) and not rec["step"]
    assert isinstance(out["n_dofs"], int) and out["n_dofs"] == 2 * 2 * 2 * 3
    err = out["error"]
    assert isinstance(err, torch.Tensor) and tuple(err.shape) == (4,) and err.dtype == DT and err.device.type == "cpu"
    (law, fn, order, U0), = rec["project"]
    assert law.dtype == DT and law.mesh.points.dtype == DT, "the mesh is float64"
    mesh = law.mesh
    V = law.space
    ent = mesh.entities
    assert ent.n_cell == 8
    pts = mesh.points.detach().cpu()
    grid = torch.round((pts + 10.0) / 10.0)
    close(pts, grid * 10.0 - 10.0, what="the vertices of 2 x 2 squares of [-10, 10]^2")
    close(R.cell_volumes(mesh).sum(), torch.tensor(400.0, dtype=DT), what="the area of [-10, 10]^2")
    x = (torch.rand(5, 3, 2, generator=gen(10), dtype=DT) - 0.5) * 6
    close(torch.as_tensor(fn(x)), G.vortex(x, 0.0), what="the initial state is the vortex of section 2.5 at t = 0")
    assert list(law.boundary.keys()) and len(law.boundary) == 1
    (tr,) = law.boundary.values()
    assert sorted(tr.facets.cpu().tolist()) == ent.boundary_facets.cpu().tolist()
    name = list(law.boundary.keys())[0]
    for t in (0.0, 0.37, 1.0):
        u_dummy = G.random_euler_states((5, 3), 2, gen(11))
        n = G.random_unit_vectors((5, 3), 2, gen(12))
        close(G.broadcast(law.boundary_state(name, u_dummy, n, x, torch.tensor(t, dtype=DT)), u_dummy.shape),
              G.vortex(x, t), what="the exterior state is the exact vortex at t = %g" % t)
    UL, UR = G.random_euler_states((20,), 2, gen(13)), G.random_euler_states((20,), 2, gen(14))
    nn_ = G.random_unit_vectors((20,), 2, gen(15))
    close(law.numerical_flux(UL, UR, nn_, torch.zeros(20, 2, dtype=DT), torch.tensor(0.0, dtype=DT)),
          G.hllc_toro(UL, UR, nn_), what="riemann='hllc' by default, gamma = 1.4")
    D = 2
    o = G.default_orders(D, 1, 1)
    p_rule = G.library_rule(D, o["project"] if order is None else order)
    mine0 = G.own_projection(mesh, 1, V.cell_dofs, V.n_dofs, lambda x: G.vortex(x, 0.0), p_rule)
    close(U0, mine0, rtol=1e-10, atol=1e-10, what="the initial state is the L2 projection")
    e_rule = G.library_rule(D, o["error"])
    close(err, G.own_error(mesh, 1, V.cell_dofs, U0, lambda x: G.vortex(x, 0.0), e_rule), rtol=1e-6, atol=1e-10,
          what="t_end = 0: the projection error (L2 errors of the conserved variables)")
    for key in rec:
        rec[key].clear()
    t_end, cfl = 0.25, 0.3
    out = module.run(2, 1, t_end=t_end, cfl=cfl)
    (law, _, _, U0), = rec["project"]
    V = law.space
    assert out["steps"] == len(rec["step"]) and out["steps"] >= 2
    assert abs(sum(r[2] for r in rec["step"]) - t_end) < 1e-12, "the steps end at t_end"
    groups = {"boundary": law.mesh.entities.boundary_facets.cpu()}
    u, t = U0, 0.0
    orders = (law.quadrature_order, law.facet_quadrature_order, law.mass_order)

    def my_time_step(v, s):
        return float(G.time_step_reference(law.mesh, 1, V.cell_dofs, v, s, cfl, orders,
                                           max_speed=lambda w, n, x, r: G.euler_max_speed(w, n),
                                           cell_speed=lambda w, x, r: G.euler_cell_speed(w),
                                           groups=[(groups["boundary"], lambda w, n, x, r: G.vortex(x, r))]))
    first_dt = my_time_step(U0, 0.0)
    per_step, fixed = True, True              # 2.5 allows both readings: dt from the current state, or once
    for t0, u_in, dt, u_out in rec["step"]:
        assert abs(t0 - t) < 1e-12
        close(u_in, u, rtol=1e-9, atol=1e-9, what="the state entering step at t = %g" % t)
        per_step &= dt == pytest.approx(min(my_time_step(u, t), t_end - t), rel=1e-9)
        fixed &= dt == pytest.approx(min(first_dt, t_end - t), rel=1e-9)
        u = _my_step(law, V.cell_dofs, groups, t, u, dt)
        close(u_out, u, rtol=1e-9, atol=1e-9, what="SSPRK3 step of the HLLC residual at t = %g" % t)
        t += dt
    assert per_step or fixed, "the steps are not law.time_step(u, t, cfl), shortened to end at t_end: %s" % (
        [r[2] for r in rec["step"]],)
    close(out["error"], G.own_error(law.mesh, 1, V.cell_dofs, u, lambda x: G.vortex(x, t_end), e_rule), rtol=1e-6,
          atol=1e-10, what="the errors of the final state")


# catches (2.5): run(device="cuda") that leaves pieces on the CPU or returns the errors on the GPU or in
# another precision: the errors are float64 on the CPU and equal those of the CPU run
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@G.needs_ssprk3
@G.needs_example
def test_isentropic_vortex_example_on_cuda():
    module = _load_example()
    cpu = module.run(2, 1, t_end=0.2)
    gpu = module.run(2, 1, t_end=0.2, device="cuda")
    assert gpu["error"].device.type == "cpu" and gpu["error"].dtype == DT and gpu["steps"] == cpu["steps"]
    close(gpu["error"], cpu["error"], rtol=1e-9, atol=1e-12, what="CUDA run")
