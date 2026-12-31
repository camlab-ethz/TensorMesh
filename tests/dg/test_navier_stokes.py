"""Tests of ``CompressibleNavierStokes``: the viscous flux, the wall conditions, conservation, manufactured solutions,
Couette flow, the Taylor-Green vortex, the examples, constants, gradients and devices.

Also the signature, HLLC by default, the wall descriptor, the adiabatic energy flux (tau(u_b, q) n) . v_w, the
helpers, the walls through _boundary_viscous_flux_at built on _viscous_flux_at, the validation of the constants,
gas_constant, wall validation and squeezing.

References: my own Navier-Stokes flux from primitive variables with autograd gradients, wall states and fluxes, my
dense BR2 terms, my inviscid Euler / HLLC (Toro's rotated frame) / Rusanov, manufactured sources by autograd of exact
fields (``_viscous_reference.py``, ``_reference_dg.py``). Couette, the 2-D Taylor-Green vortex and the examples need
periodic meshes and skip without Mesh.make_periodic.
"""
import copy
import inspect
import math
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from ..space import _reference as R
from . import _reference_dg as G
from . import _viscous_reference as V
from ._viscous_reference import DT, close, needs_cuda, needs_periodic, needs_viscous

pytestmark = needs_viscous
#: the formula, state, gradient and CUDA tests give constant wall velocities to groups of boundary facets of several
#: orientations, which warn (see test_a_wall_velocity_with_a_normal_component_warns)
NOT_TANGENTIAL = pytest.mark.filterwarnings("ignore:.*is not tangential to the wall:UserWarning")


def NS():
    return V.dg("CompressibleNavierStokes")


#: Rates are asserted in [measured - RATE_BELOW, measured + RATE_ABOVE] around the rate measured on an independent
#: implementation for the same meshes, data and final time (the scheme is fully specified; the library chooses the time
#: step constant c_v, and the time error is far below the spatial one)
RATE_BELOW, RATE_ABOVE = 0.25, 0.35


def check_rate(r, measured, what):
    print("%s: rate %.3f (measured on an independent implementation: %.3f)" % (what, r, measured))
    assert measured - RATE_BELOW <= r <= measured + RATE_ABOVE, \
        "%s: rate %.3f, outside [%.2f, %.2f] around the rate %.3f measured on an independent implementation" \
        % (what, r, measured - RATE_BELOW, measured + RATE_ABOVE, measured)


def ns(W, mu=0.05, **kwargs):
    return NS().from_space(W, mu=mu, **kwargs)


def _line_of(function, text):
    """The line of this file on which ``text`` first appears in the source of ``function``."""
    lines, start = inspect.getsourcelines(function)
    return start + next(i for i, line in enumerate(lines) if text in line)


def hand(D, curved=False):
    return V.hand_mesh(D, curved)


def orders(law):
    return law.quadrature_order, law.facet_quadrature_order


conservative_with_gradient = V.conservative_with_gradient


def random_primitive(N, D, seed, speed=0.5):
    g = V.gen(seed)
    rho = 0.6 + torch.rand(N, generator=g, dtype=DT)
    v = speed * (2 * torch.rand(N, D, generator=g, dtype=DT) - 1)
    T = 0.7 + 0.6 * torch.rand(N, generator=g, dtype=DT)
    grho = torch.randn(N, D, generator=g, dtype=DT)
    gv = torch.randn(N, D, D, generator=g, dtype=DT)
    gT = torch.randn(N, D, generator=g, dtype=DT)
    return rho, grho, v, gv, T, gT


# ======================================================================================
# the viscous flux and the helpers
# ======================================================================================
# catches: grad v^T omitted from tau, the bulk term missing or with another factor, -v_i grad rho dropped
# in grad v, the heat flux with the wrong sign, kappa without c_p, gas_constant or prandtl misplaced, the viscous work
# tau v missing, a G[0] that is not zero: viscous_flux against my primitive-variable flux (gradients of v and T by
# autograd) on random admissible states and gradients, batched, 2-D and 3-D
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("constants", [dict(), dict(gamma=1.3, prandtl=0.9, gas_constant=0.7)])
def test_viscous_flux_against_primitive_reference(D, constants):
    W = V.space(hand(D), 1)
    mu = 0.37
    law = ns(W, mu=mu, conditions={"boundary": NS().wall()}, **constants)
    gamma = constants.get("gamma", 1.4)
    prandtl = constants.get("prandtl", 0.72)
    R_ = constants.get("gas_constant", 1.0)
    g = V.gen(11 + D)
    U = V.random_ns_states((2, 7), D, g, gamma=gamma, gas_constant=R_)
    gradU = torch.randn(2, 7, D + 2, D, generator=g, dtype=DT)
    x = torch.rand(7, D, generator=g, dtype=DT)
    got = law.viscous_flux(U, gradU, x, torch.tensor(0.3, dtype=DT))
    want = V.ns_viscous_flux(U, gradU, mu, gamma, prandtl, R_)
    assert tuple(got.shape) == (2, 7, D + 2, D)
    close(got, want, rtol=1e-11, atol=1e-12, what="viscous_flux")
    rho, v, T, gv, gT = V.primitive_gradients(U, gradU, gamma, R_)
    close(NS().stress(U, gradU, mu), V.stress_from(gv, mu), rtol=1e-11, atol=1e-12, what="stress")
    close(NS().temperature(U, gamma, R_), T, rtol=1e-12, atol=1e-13, what="temperature")


# catches: the helpers' defaults (gamma = 1.4, gas_constant = 1.0), non-tensor inputs refused
def test_helpers_defaults_and_non_tensor_inputs():
    U = V.random_ns_states((4,), 2, V.gen(21))
    gradU = torch.randn(4, 4, 2, generator=V.gen(22), dtype=DT)
    _, _, T, gv, _ = V.primitive_gradients(U, gradU)
    close(NS().temperature(U), T, rtol=1e-12, atol=1e-13, what="temperature defaults")
    close(NS().temperature(U.tolist()), T, rtol=1e-12, atol=1e-13, what="temperature of a list")
    close(NS().stress(U.tolist(), gradU.tolist(), 0.2), V.stress_from(gv, 0.2), rtol=1e-12, atol=1e-13,
          what="stress of lists")
    close(NS().temperature(U, 1.4, 2.0), T / 2.0, rtol=1e-12, atol=1e-13, what="T = p / (rho R)")


# catches: gamma missing in gamma / Pr, the maximum with 4/3 missing (both regimes), mu / rho
@pytest.mark.parametrize("gamma, prandtl", [(1.4, 0.72), (1.2, 1.0), (1.4, 2.0)])
def test_diffusivity_both_regimes(gamma, prandtl):
    W = V.space(hand(2), 1)
    law = ns(W, mu=0.3, gamma=gamma, prandtl=prandtl, conditions={"boundary": NS().wall()})
    U = V.random_ns_states((5,), 2, V.gen(31), gamma=gamma)
    x = torch.zeros(5, 2, dtype=DT)
    got = V.bcast(law.diffusivity(U, x, torch.tensor(0.0, dtype=DT)), (5,))
    close(got, max(4.0 / 3.0, gamma / prandtl) * 0.3 / U[..., 0], rtol=1e-13, atol=0, what="diffusivity")


# catches: G not zero for a uniform velocity and temperature over any density field, tau not zero
# for a rigid rotation (a wrong velocity gradient), the momentum part not Galilean invariant, G not rotation
# equivariant
@pytest.mark.parametrize("D", [2, 3])
def test_flux_invariances(D):
    W = V.space(hand(D), 1)
    mu = 0.4
    law = ns(W, mu=mu, conditions={"boundary": NS().wall()})
    N = 6
    t = torch.tensor(0.0, dtype=DT)
    x = torch.zeros(N, D, dtype=DT)
    rho, grho, v, gv, T, gT = random_primitive(N, D, seed=40 + D)
    zero_v = torch.zeros(N, D, D, dtype=DT)
    U, gU = conservative_with_gradient(rho, grho, v, zero_v, T, torch.zeros(N, D, dtype=DT))
    close(law.viscous_flux(U, gU, x, t), torch.zeros(N, D + 2, D, dtype=DT), rtol=0, atol=1e-12,
          what="uniform v and T, any density: G = 0")
    A = torch.randn(N, D, D, generator=V.gen(44), dtype=DT)
    rotation = A - A.transpose(-1, -2)                                   # grad v of a rigid rotation
    U, gU = conservative_with_gradient(rho, grho, v, rotation, T, gT)
    Gr = law.viscous_flux(U, gU, x, t)
    close(Gr[..., 1:-1, :], torch.zeros(N, D, D, dtype=DT), rtol=0, atol=1e-12, what="rigid rotation: tau = 0")
    U, gU = conservative_with_gradient(rho, grho, v, gv, T, gT)
    G0 = law.viscous_flux(U, gU, x, t)
    boost = torch.randn(D, generator=V.gen(45), dtype=DT)
    Ub, gUb = conservative_with_gradient(rho, grho, v + boost, gv, T, gT)
    close(law.viscous_flux(Ub, gUb, x, t)[..., :-1, :], G0[..., :-1, :], rtol=1e-11, atol=1e-12,
          what="Galilean boost: the momentum part")
    Q = G.random_rotation(D, V.gen(46))
    Ur, gUr = conservative_with_gradient(rho, grho @ Q.T, v @ Q.T, Q @ gv @ Q.T, T, gT @ Q.T)
    Gq = law.viscous_flux(Ur, gUr, x, t)
    close(Gq[..., 1:-1, :], Q @ G0[..., 1:-1, :] @ Q.T, rtol=1e-11, atol=1e-12, what="rotation: tau")
    close(Gq[..., -1, :], G0[..., -1, :] @ Q.T, rtol=1e-11, atol=1e-12, what="rotation: energy flux")
    close(Gq[..., 0, :], torch.zeros(N, D, dtype=DT), rtol=0, atol=0, what="no mass flux")


# ======================================================================================
# walls
# ======================================================================================
def tangential(n, speed=0.3):
    """A velocity [..., D] tangential to the unit normals n."""
    D = n.shape[-1]
    if D == 2:
        return speed * torch.stack([-n[..., 1], n[..., 0]], -1)
    a = torch.tensor([0.3, -0.5, 0.8], dtype=DT)
    t_ = a - (a * n).sum(-1, keepdim=True) * n
    return speed * t_ / torch.linalg.vector_norm(t_, dim=-1, keepdim=True)


def four_groups(m):
    bf = m.entities.boundary_facets.cpu()
    return {"iso": bf[0::4].clone(), "iso_fn": bf[1::4].clone(), "adiabatic": bf[2::4].clone(), "far": bf[3::4].clone()}


FAR = [1.1, 0.2, -0.1, 2.6]


def wall_velocity_fn(x, t):
    return torch.stack([0.2 * torch.cos(x[..., 1]) + 0.1 * t, -0.1 * torch.sin(x[..., 0])], -1)


def wall_temperature_fn(x, t):
    return (1.1 + 0.1 * torch.sin(x[..., 0] + t))[..., None]                    # [..., 1]: squeezed


def conditions_2d():
    """The four groups: two isothermal walls (constant and callable data), an adiabatic moving wall, a far field
    (constants as lists: buffers that follow casts and moves)."""
    W_ = NS().wall
    return {"iso": W_(velocity=[0.25, -0.05], temperature=1.2),
            "iso_fn": W_(velocity=wall_velocity_fn, temperature=wall_temperature_fn),
            "adiabatic": W_(velocity=[-0.1, 0.15]),
            "far": list(FAR)}


def wall_data_2d(name, x, t):
    """(v_w, T_w or None) of the groups of conditions_2d at points x [..., 2]."""
    if name == "iso":
        return torch.tensor([0.25, -0.05], dtype=DT), torch.tensor(1.2, dtype=DT)
    if name == "iso_fn":
        return wall_velocity_fn(x, t), wall_temperature_fn(x, t)[..., 0]
    return torch.tensor([-0.1, 0.15], dtype=DT), None


# catches: the inviscid wall state not the mirror state (rho, rho (2 v_w - v), E') (the Euler slip
# state, the wall velocity ignored), the viscous wall state wrong (the isothermal and adiabatic states swapped, the
# kinetic energy of the interior kept, R missing in the isothermal state, the wall velocity ignored), the two states
# swapped, callables of the wall velocity and temperature ([..., 1] squeezed) not used, the exterior state not used for
# both
@NOT_TANGENTIAL
def test_wall_states_against_the_formulas():
    W = V.space(hand(2), 1)
    m = W.mesh
    law = ns(W, mu=0.1, gas_constant=0.8, boundary=four_groups(m), conditions=conditions_2d())
    N = 9
    U = V.random_ns_states((3, N), 2, V.gen(51), gas_constant=0.8)
    n = G.random_unit_vectors((N,), 2, V.gen(52))
    x = torch.rand(N, 2, generator=V.gen(53), dtype=DT)
    t = torch.tensor(0.4, dtype=DT)
    for name in ("iso", "iso_fn", "adiabatic"):
        vw, Tw = wall_data_2d(name, x, t)
        close(V.bcast(law.boundary_state(name, U, n, x, t), U.shape), V.wall_mirror_state(U, vw),
              rtol=1e-12, atol=1e-13, what="inviscid wall state of %s" % name)
        close(V.bcast(law.viscous_boundary_state(name, U, n, x, t), U.shape),
              V.wall_viscous_state(U, vw, Tw, gas_constant=0.8), rtol=1e-12, atol=1e-13,
              what="viscous wall state of %s" % name)
    far = torch.tensor(FAR, dtype=DT).expand(U.shape)
    close(V.bcast(law.boundary_state("far", U, n, x, t), U.shape), far, rtol=1e-15, atol=0, what="exterior state")
    close(V.bcast(law.viscous_boundary_state("far", U, n, x, t), U.shape), far, rtol=1e-15, atol=0,
          what="exterior state is also the viscous boundary state")


def ns_reference_groups(groups, mu, gamma=1.4, prandtl=0.72, gas_constant=1.0, t=None):
    """dense_br2 groups of conditions_2d: (ids, viscous state, B^v)."""
    vflux = V.ns_reference_flux(mu, gamma, prandtl, gas_constant)
    out = []
    for name, ids in groups.items():
        if name == "far":
            out.append((ids, lambda u, n, x, t: torch.tensor(FAR, dtype=DT), None))
            continue

        def state(u, n, x, t, name=name):
            vw, Tw = wall_data_2d(name, x, t)
            return V.wall_viscous_state(u, vw, Tw, gamma, gas_constant)

        def bflux(u, ub, q, n, x, t, cells, name=name):
            vw, Tw = wall_data_2d(name, x, t)
            return V.wall_viscous_flux(vflux, vw, Tw is None)(u, ub, q, n, x, t, cells)
        out.append((ids, state, bflux))
    return vflux, out


def ns_inviscid_reference(W, U, t, groups, riemann, orders_, gamma=1.4):
    """(volume, facet) of the inviscid part with the mirror states of the walls and the exterior state."""
    nf = G.hllc_toro if riemann == "hllc" else G.euler_rusanov

    def B(name):
        def bf(u, n, x, t):
            if name == "far":
                ub = torch.tensor(FAR, dtype=DT).expand(u.shape)
            else:
                vw, _ = wall_data_2d(name, x, t)
                ub = V.wall_mirror_state(u, vw)
            return nf(u, ub, n, gamma)
        return bf
    return G.dense_residual(W.mesh, W.degree, W.cell_dofs, U, t, lambda u, x, t: G.euler_flux(u, gamma),
                            lambda um, up, n, x, t: nf(um, up, n, gamma),
                            groups=[(ids, B(name)) for name, ids in groups.items()], orders=orders_)


# catches: B^v of the walls wrong (u- instead of u_b, the adiabatic energy flux not
# (tau(u_b, q) n) . v_w (the viscous work dropped, the heat flux kept), the mass flux not zero), the lifting with the
# wrong wall state, the Riemann solver fed the viscous state, HLLC not the default: the viscous and inviscid parts of
# the residual against my dense references on straight and curved cells
@pytest.mark.parametrize("name", ["hand2", "hand2c", "small-tri"])
@NOT_TANGENTIAL
def test_ns_residual_against_dense_reference(name):
    m = V.hand_mesh(2, curved=name == "hand2c") if name.startswith("hand") else V.fixture(name)
    W = V.space(m, 1 if name != "small-tri" else 2)
    groups = four_groups(m)
    mu = 0.23
    law = ns(W, mu=mu, boundary=groups, conditions=conditions_2d())
    assert law.riemann == "hllc"
    U = torch.stack([V.ns_state(W, seed=61), V.ns_state(W, seed=62)])
    t = 0.35
    vflux, rgroups = ns_reference_groups(groups, mu)
    ref = V.dense_br2(W, U, t, vflux, rgroups, orders(law), law.viscous_penalty)
    close(law.viscous_volume_residual(U, t), ref["volume"], rtol=1e-10, atol=1e-11, what="viscous volume")
    close(law.viscous_facet_residual(U, t), ref["facet"], rtol=1e-10, atol=1e-11, what="viscous facets")
    vol_i, fac_i = ns_inviscid_reference(W, U, t, groups, "hllc", orders(law))
    close(law.residual(U, t), vol_i + fac_i + ref["volume"] + ref["facet"], rtol=1e-10, atol=1e-11,
          what="residual (HLLC by default)")
    rus = ns(W, mu=mu, riemann="rusanov", boundary=groups, conditions=conditions_2d())
    vol_r, fac_r = ns_inviscid_reference(W, U, t, groups, "rusanov", orders(law))
    close(rus.residual(U, t), vol_r + fac_r + ref["volume"] + ref["facet"], rtol=1e-10, atol=1e-11,
          what="residual (Rusanov)")


# catches: mass or total energy not conserved in a closed box of stationary adiabatic walls (a wall that
# passes mass, does work or passes heat), with both Riemann solvers, straight and curved, 2-D and 3-D
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3", "small-tet10c"])
@pytest.mark.parametrize("riemann", ["hllc", "rusanov"])
def test_closed_box_conserves_mass_and_energy(name, riemann):
    m = {"hand2": lambda: hand(2), "hand2c": lambda: hand(2, True), "hand3": lambda: hand(3),
         "small-tet10c": lambda: V.fixture("small-tet10c")}[name]()
    W = V.space(m, 1)
    law = ns(W, mu=0.2, riemann=riemann, conditions={"boundary": NS().wall()})
    U = torch.stack([V.ns_state(W, seed=71), V.ns_state(W, seed=72, speed=0.5)])
    r = law.rhs(U, 0.0)
    I = law.integral(r)
    scale = float(law.residual(U).abs().sum(-2).max())                 # the size of the terms that cancel
    close(I[..., 0], torch.zeros(2, dtype=DT), rtol=0, atol=1e-13 * scale, what="mass")
    close(I[..., -1], torch.zeros(2, dtype=DT), rtol=0, atol=1e-13 * scale, what="total energy")
    assert float(I[..., 1:-1].abs().max()) > 1e-6, "the momentum is not conserved (wall forces): a control"


# catches: the viscous work on a moving adiabatic wall dropped or with the wrong sign, the heat flux kept:
# on a box whose horizontal walls move tangentially (HLLC passes no mass and no energy through a mirror-state wall
# whose velocity is tangential), the energy integral of rhs is the boundary integral of (tau(u_b, q) n) . v_w from
# my reference, and the mass integral is zero
@pytest.mark.parametrize("p", [1, 2])
def test_moving_adiabatic_wall_energy(p):
    m = V.structured_mesh((3, 2), (0.0, 0.0), (1.5, 1.0), seed=9)
    W = V.space(m, p)
    moving = V.boundary_facets_where(m, lambda c: float(c[1]) < 1e-9 or float(c[1]) > 1 - 1e-9)
    still = V.boundary_facets_where(m, lambda c: 1e-9 <= float(c[1]) <= 1 - 1e-9)
    vw = torch.tensor([0.3, 0.0], dtype=DT)
    mu = 0.4
    law = ns(W, mu=mu, boundary={"moving": moving, "still": still},
             conditions={"moving": NS().wall(velocity=[0.3, 0.0]), "still": NS().wall()})
    U = V.ns_state(W, seed=81)
    vflux = V.ns_reference_flux(mu)
    zero = torch.zeros(2, dtype=DT)
    groups = [(moving, lambda u, n, x, t: V.wall_viscous_state(u, vw), V.wall_viscous_flux(vflux, vw, True)),
              (still, lambda u, n, x, t: V.wall_viscous_state(u, zero), V.wall_viscous_flux(vflux, zero, True))]
    ref = V.dense_br2(W, U, 0.0, vflux, groups, orders(law), law.viscous_penalty)
    I = law.integral(law.rhs(U))
    scale = float(law.residual(U).abs().sum(-2).max())
    close(I[0], torch.tensor(0.0, dtype=DT), rtol=0, atol=1e-13 * scale, what="mass through a moving wall")
    close(I[-1], ref["bint"][-1], rtol=1e-10, atol=1e-13 * scale, what="energy = viscous work of the moving wall")
    assert float(ref["bint"][-1].abs()) > 1e-4, "the wall does work"


# catches: a constant wall velocity with a component normal to the wall taken without a warning, although the mirror
# state then passes mass through the wall (d/dt of the mass is not zero, with either solver): the warning names the
# group, at the caller's line (the line of the call that builds the law). A velocity tangential to every facet of
# its group does not warn, nor do a tensor and a callable (not checked)
@pytest.mark.parametrize("riemann", ["hllc", "rusanov"])
def test_a_wall_velocity_with_a_normal_component_warns(riemann):
    m = V.structured_mesh((3, 2), (0.0, 0.0), (1.5, 1.0), seed=9)
    W = V.space(m, 1)
    lid = V.boundary_facets_where(m, lambda c: float(c[1]) > 1 - 1e-9)
    rest = V.boundary_facets_where(m, lambda c: float(c[1]) <= 1 - 1e-9)
    U = V.ns_state(W, seed=82)

    def law_with(velocity):
        return ns(W, mu=0.1, riemann=riemann, boundary={"lid": lid, "rest": rest},
                  conditions={"lid": NS().wall(velocity=velocity), "rest": NS().wall()})

    def mass_rate(law):
        return float(law.integral(law.rhs(U))[0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tangential = law_with([0.3, 0.0])
        law_with(torch.tensor([0.3, 0.1], dtype=DT))
        law_with(lambda x, t: torch.tensor([0.3, 0.1], dtype=DT).expand(x.shape))
    assert not [w for w in caught if "not tangential" in str(w.message)], [str(w.message) for w in caught]
    scale = float(tangential.residual(U).abs().sum(-2).max())
    assert abs(mass_rate(tangential)) <= 1e-13 * scale, "control: a tangential wall velocity passes no mass"
    for velocity in ([0.3, 0.1], [0.0, -0.2]):
        with pytest.warns(UserWarning, match="wall velocity .* of the group 'lid' is not tangential") as record:
            law = law_with(velocity)
        assert [(w.filename, w.lineno) for w in record if "not tangential" in str(w.message)] == \
            [(__file__, _line_of(ns, "from_space("))]                                              # the caller's line
        assert abs(mass_rate(law)) > 1e-2, "control: the normal component passes mass through the wall"


# catches: the check of a constant wall velocity made on its norm, which overflows or underflows in float32: on the
# horizontal lid [1e20, 1e20] (normal component 1e20) has the norm inf and was taken without a warning, and
# [1e-25, 1e-30] (normal component 1e-5 of the velocity, below sqrt(eps)) has the norm 0 and warned. Checked on the
# velocity divided by its largest component; tangential and normal controls at both scales and at 1
def test_the_wall_velocity_check_at_extreme_scales_in_float32():
    m = V.structured_mesh((3, 2), (0.0, 0.0), (1.5, 1.0), seed=9)
    m.points = m.points.float()
    W = V.space(m, 1)
    lid = V.boundary_facets_where(m, lambda c: float(c[1]) > 1 - 1e-6)
    rest = V.boundary_facets_where(m, lambda c: float(c[1]) <= 1 - 1e-6)
    line = _line_of(ns, "from_space(")
    cases = {(1e20, 1e20): True, (1e-25, 1e-30): False, (1e20, 0.0): False, (1e-30, 1e-25): True,
             (1.0, 1e-5): False, (1.0, 1.0): True}
    for velocity, normal in cases.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            law = ns(W, mu=0.1, boundary={"lid": lid, "rest": rest},
                     conditions={"lid": NS().wall(velocity=list(velocity)), "rest": NS().wall()})
        assert law.dtype == torch.float32, "control: a float32 law"
        found = [(w.filename, w.lineno) for w in caught if "not tangential" in str(w.message)]
        assert found == ([(__file__, line)] if normal else []), (velocity, [str(w.message) for w in caught])


# catches: the check of a constant wall velocity (numbers) reading the normals through the trace of the group, which
# then held the facet geometry of the points of construction: the first call of a fresh law through
# torch.func.functional_call with other points (all parameters and buffers with strict=True, or the points alone) used
# that geometry (the length of the lid and the RHS at the points of construction), also for a wall at rest. The call
# gives what a law built on those points gives, and construction leaves the trace of the group with the buffers of a
# trace built on its facets
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("velocity", [[0.3, 0.0], [0.0, 0.0]])
def test_the_wall_velocity_check_caches_no_geometry(velocity, strict):
    class Rates(torch.nn.Module):
        def __init__(self, law):
            super().__init__()
            self.law = law

        def forward(self, u):
            return self.law.rhs(u), self.law.boundary["lid"].FxW.sum()

    def law_on(width):
        m = V.structured_mesh((3, 2), (0.0, 0.0), (width, 1.0), seed=9)
        lid = V.boundary_facets_where(m, lambda c: float(c[1]) > 1 - 1e-9)
        rest = V.boundary_facets_where(m, lambda c: float(c[1]) <= 1 - 1e-9)
        return ns(V.space(m, 1), mu=0.1, boundary={"lid": lid, "rest": rest},
                  conditions={"lid": NS().wall(velocity=velocity), "rest": NS().wall()})

    law, wide = law_on(1.5), law_on(3.0)
    lid = law.boundary["lid"]
    names = sorted(name for name, _ in lid.named_buffers())                       # after construction, before use
    assert torch.equal(wide.boundary["lid"].facets, lid.facets), "control: the same facets"
    assert torch.equal(wide.evaluator.points, law.evaluator.points * torch.tensor([2.0, 1.0], dtype=DT)), \
        "control: the points of the wide law are those of the law with x stretched by 2"
    U = V.ns_state(law.space, seed=82)
    model = Rates(law)
    tensors = {"law.evaluator.points": wide.evaluator.points}
    if strict:
        tensors = {**dict(model.named_parameters()), **dict(model.named_buffers()), **tensors}
    rates, length = torch.func.functional_call(model, tensors, (U,), strict=strict)
    assert float(length) == pytest.approx(3.0), "the length of the lid at the points of the call"
    close(rates, wide.rhs(U), what="the RHS at the points of the call")
    built = law.space.trace(lid.facets, lid.quadrature_order)
    assert names == sorted(name for name, _ in built.named_buffers()), "construction caches no geometry"


# catches: "wall" (the slip wall of the Euler law) or another string accepted
def test_wall_string_raises():
    W = V.space(hand(2), 1)
    for bad in ("wall", "noslip"):
        with pytest.raises(ValueError):
            ns(W, conditions={"boundary": bad})


# catches: a wall descriptor that is mutable, not reusable for several groups and laws, that validates its
# temperature late (or not at all), a wrong shape of the wall velocity or temperature accepted by from_space,
# temperatures [1] and callables [..., 1] not squeezed
@NOT_TANGENTIAL
def test_wall_descriptor():
    W_ = NS().wall
    w = W_(velocity=[0.2, 0.0], temperature=1.3)
    with pytest.raises((AttributeError, TypeError)):
        w.temperature = 2.0
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            W_(temperature=bad)
    with pytest.raises(TypeError):
        W_(temperature=True)
    m = hand(2)
    W = V.space(m, 1)
    groups = V.two_groups(m)
    a = ns(W, mu=0.1, boundary=groups, conditions={"a": w, "b": w})
    b = ns(W, mu=0.1, boundary=groups, conditions={"a": w, "b": w})
    U = V.ns_state(W, seed=91)
    close(a.residual(U), b.residual(U), rtol=0, atol=0, what="one descriptor, two laws")
    with pytest.raises(ValueError):
        ns(W, conditions={"boundary": W_(velocity=[0.1, 0.0, 0.0])})
    with pytest.raises(ValueError):
        ns(W, conditions={"boundary": W_(temperature=torch.tensor([1.0, 1.1], dtype=DT))})
    scalar = ns(W, mu=0.1, conditions={"boundary": W_(temperature=1.3)})
    one = ns(W, mu=0.1, conditions={"boundary": W_(temperature=torch.tensor([1.3], dtype=DT))})
    fn = ns(W, mu=0.1, conditions={"boundary": W_(temperature=lambda x, t: torch.full(x.shape[:-1] + (1,), 1.3,
                                                                                         dtype=x.dtype))})
    close(one.residual(U), scalar.residual(U), rtol=1e-13, atol=1e-13, what="temperature [1]")
    close(fn.residual(U), scalar.residual(U), rtol=1e-13, atol=1e-13, what="temperature callable [..., 1]")


# catches: mu not required and keyword-only, numbers of gamma / mu / prandtl / gas_constant not
# validated (gamma <= 1, non-positive, NaN, infinite), bools or callables accepted, tensors of another shape than ()
# accepted, the parameter rule of the inviscid laws not followed (buffer, parameter, plain tensor), assignments not
# validated
def test_constants_validation_and_parameter_rule():
    m = hand(2)
    W = V.space(m, 1)
    cond = {"boundary": NS().wall()}
    with pytest.raises(TypeError):
        NS().from_space(W, conditions=cond)                                     # mu is required
    with pytest.raises(TypeError):
        NS().from_space(W, 0.1, conditions=cond)                                # and keyword-only
    for name, bads in (("gamma", (1.0, 0.5, float("inf"), float("nan"))),
                       ("mu", (0.0, -1.0, float("inf"), float("nan"))),
                       ("prandtl", (0.0, -0.7, float("inf"), float("nan"))),
                       ("gas_constant", (0.0, -1.0, float("inf"), float("nan")))):
        kwargs = dict(mu=0.1)
        for bad in bads:
            kwargs[name] = bad
            with pytest.raises(ValueError):
                NS().from_space(W, conditions=cond, **kwargs)
        for bad in (True, lambda x, t: 1.0):
            kwargs[name] = bad
            with pytest.raises(TypeError):
                NS().from_space(W, conditions=cond, **kwargs)
        kwargs[name] = torch.tensor(True)
        with pytest.raises(TypeError):
            NS().from_space(W, conditions=cond, **kwargs)
        kwargs[name] = torch.tensor([1.5], dtype=DT)
        with pytest.raises(ValueError):
            NS().from_space(W, conditions=cond, **kwargs)
        kwargs[name] = torch.tensor(-3.0, dtype=DT)                             # 0-d tensors are not checked
        NS().from_space(W, conditions=cond, **kwargs)
    law = ns(W, mu=0.1, prandtl=0.7, conditions=cond)
    for name in ("gamma", "mu", "prandtl", "gas_constant"):
        assert name in law.state_dict() and getattr(law, name).dtype == DT
    with pytest.raises(ValueError):
        law.mu = -0.1
    law.mu = 0.25
    assert float(law.mu) == 0.25
    p = nn.Parameter(torch.tensor(0.3, dtype=DT))
    law_p = ns(W, mu=p, conditions=cond)
    assert law_p.mu is p and any(q is p for q in law_p.parameters())
    plain = torch.tensor(0.3, dtype=DT, requires_grad=True)
    law_t = ns(W, mu=plain, conditions=cond)
    assert law_t.mu is plain and "mu" not in law_t.state_dict()


# ======================================================================================
# time step, hooks, gradients, devices
# ======================================================================================
# catches: the time step of Navier-Stokes without the acoustic speeds or without nu_K = max(4/3, gamma / Pr)
# mu / rho at the cell and facet points and at the viscous wall state
@NOT_TANGENTIAL
def test_ns_time_step():
    m = hand(2, curved=True)
    W = V.space(m, 2)
    groups = four_groups(m)
    mu = 0.05
    law = ns(W, mu=mu, boundary=groups, conditions=conditions_2d())
    U = V.ns_state(W, seed=101)

    def max_speed(u, n, x, t):
        return G.euler_max_speed(u, n)

    def exterior(name):
        def state(u, n, x, t):
            if name == "far":
                return torch.tensor(FAR, dtype=DT).expand(u.shape)
            return V.wall_mirror_state(u, wall_data_2d(name, x, t)[0])
        return state

    def viscous_state(name):
        def state(u, n, x, t):
            if name == "far":
                return torch.tensor(FAR, dtype=DT).expand(u.shape)
            vw, Tw = wall_data_2d(name, x, t)
            return V.wall_viscous_state(u, vw, Tw)
        return state
    lam = V.cell_lambdas(W, U, 0.1, orders(law), max_speed=max_speed,
                         cell_speed=lambda u, x, t: G.euler_cell_speed(u),
                         groups=[(ids, exterior(name)) for name, ids in groups.items()])
    nu = V.cell_nus(W, U, 0.1, orders(law), lambda u, x, t, cells: V.ns_diffusivity(u, mu),
                    groups=[(ids, viscous_state(name)) for name, ids in groups.items()])
    want = V.viscous_time_step(W, lam, nu, 0.5, law.viscous_penalty, float(type(law).viscous_step_factor),
                               law.mass_order, law.facet_quadrature_order)
    close(law.time_step(U, 0.1), want, rtol=1e-12, atol=0, what="time_step of Navier-Stokes")


# catches: the walls of CompressibleNavierStokes built on the public viscous_flux instead of _viscous_flux_at
# (a subclass that changes the hook does not reach the walls), the cells of the minus side not passed at the walls
@NOT_TANGENTIAL
def test_subclass_hook_reaches_the_walls():
    m = hand(2, curved=True)
    W = V.space(m, 1)
    groups = four_groups(m)
    seen = []

    class Scaled(NS()):
        def _viscous_flux_at(self, u, grad_u, x, t, cells, context):
            if cells is not None:
                seen.append(cells.detach().cpu().clone())
            return 2.5 * super()._viscous_flux_at(u, grad_u, x, t, cells, context)
    law = ns(W, mu=0.2, boundary=groups, conditions=conditions_2d())
    scaled = Scaled.from_space(W, mu=0.2, boundary=groups, conditions=conditions_2d())
    U = V.ns_state(W, seed=111)
    close(scaled.viscous_facet_residual(U), 2.5 * law.viscous_facet_residual(U), rtol=1e-12, atol=1e-12,
          what="the hook reaches the walls")
    close(scaled.viscous_volume_residual(U), 2.5 * law.viscous_volume_residual(U), rtol=1e-12, atol=1e-12,
          what="the hook in the cells")
    fc = m.entities.facet_cells.cpu()
    lists = [s.tolist() for s in seen]
    for name, ids in groups.items():
        if len(ids):
            assert fc[ids, 0].tolist() in lists, "the minus cells of the group %s were not passed" % name


def directional_fd(f, x, d, eps=1e-6):
    return (f(x + eps * d) - f(x - eps * d)) / (2 * eps)


# catches: rhs not differentiable in mu, prandtl, gas_constant (with an isothermal wall, where R
# enters), the wall velocity and the wall temperature (constants that are tensors used as they are), against
# directional finite differences; temperature() differentiable in gas_constant
@pytest.mark.parametrize("which", ["mu", "prandtl", "gas_constant", "velocity", "temperature"])
@NOT_TANGENTIAL
def test_gradients_with_respect_to_constants(which):
    m = hand(2, curved=True)
    W = V.space(m, 1)
    U = V.ns_state(W, seed=121)
    weights = torch.randn(W.n_dofs, 4, generator=V.gen(122), dtype=DT)
    base = dict(mu=0.2, prandtl=0.8, gas_constant=1.1, velocity=[0.2, -0.1], temperature=1.2)

    def build(values):
        wall = NS().wall(velocity=values["velocity"], temperature=values["temperature"])
        return ns(W, mu=values["mu"], prandtl=values["prandtl"], gas_constant=values["gas_constant"],
                  conditions={"boundary": wall})

    def loss_at(value):
        values = dict(base)
        values[which] = value
        return (build(values).rhs(U, 0.0) * weights).sum()
    x0 = torch.tensor(base[which], dtype=DT)
    leaf = x0.clone().requires_grad_(True)
    g, = torch.autograd.grad(loss_at(leaf), leaf)
    d = torch.ones_like(x0) if x0.dim() == 0 else torch.tensor([0.6, 0.8], dtype=DT)
    fd = directional_fd(lambda v: loss_at(v), x0, d, eps=1e-6)
    close((g * d).sum(), fd, rtol=1e-6, atol=1e-8, what="d loss / d %s" % which)
    assert float(g.abs().max()) > 1e-8
    if which == "gas_constant":
        R_ = torch.tensor(1.1, dtype=DT, requires_grad=True)
        T = NS().temperature(U, 1.4, R_)
        gT, = torch.autograd.grad(T.sum(), R_)
        close(gT, -(T.detach() / 1.1).sum(), rtol=1e-12, atol=0, what="dT / dR")


# catches: the Navier-Stokes rhs not differentiable in the state and the points, no double backward, on a
# curved mesh with walls and an exterior state
@NOT_TANGENTIAL
def test_ns_gradients_state_points_double_backward():
    m = hand(2, curved=True)
    W = V.space(m, 1)
    groups = four_groups(m)
    law = ns(W, mu=0.2, boundary=groups, conditions=conditions_2d())
    U = V.ns_state(W, seed=131)
    weights = torch.randn(W.n_dofs, 4, generator=V.gen(132), dtype=DT)

    def loss(u):
        return (law.rhs(u, 0.1) * weights).sum()
    u = U.clone().requires_grad_(True)
    g, = torch.autograd.grad(loss(u), u, create_graph=True)
    d = 0.1 * torch.randn(U.shape, generator=V.gen(133), dtype=DT)
    close((g * d).sum(), directional_fd(loss, U, d), rtol=1e-6, atol=1e-8, what="d loss / d u")
    hv, = torch.autograd.grad((g * d).sum(), u)
    fd = directional_fd(lambda w: torch.autograd.grad(loss(w.requires_grad_(True)), w)[0], U.clone(), d, eps=1e-5)
    close(hv, fd, rtol=1e-5, atol=1e-7, what="double backward")
    points = m.points.detach().clone().to(DT)
    dP = 1e-1 * torch.randn(points.shape, generator=V.gen(134), dtype=DT)

    def at_points(P):
        fresh = ns(W, mu=0.2, boundary=groups, conditions=conditions_2d())
        fresh.update_points(P)
        return (fresh.rhs(U, 0.1) * weights).sum()
    P = points.clone().requires_grad_(True)
    gp, = torch.autograd.grad(at_points(P), P)
    close((gp * dP).sum(), directional_fd(at_points, points, dP), rtol=1e-6, atol=1e-8, what="d loss / d points")


# catches: float32 and CUDA for Navier-Stokes; state_dict keys changed by calls
@NOT_TANGENTIAL
def test_ns_float32_and_state_dict():
    m = hand(2, curved=True)
    W = V.space(m, 1)
    groups = four_groups(m)
    law = ns(W, mu=0.2, boundary=groups, conditions=conditions_2d())
    U = V.ns_state(W, seed=141)
    keys = sorted(law.state_dict().keys())
    ref = law.rhs(U, 0.1)
    law.time_step(U), law.lifted_gradient(U)
    assert sorted(law.state_dict().keys()) == keys
    law32 = copy.deepcopy(law).float()
    got = law32.rhs(U.float(), 0.1)
    assert got.dtype == torch.float32
    close(got.double(), ref, rtol=1e-4, atol=1e-4,
          what="float32 (measured 3.9e-7 relative on an independent implementation)")


@needs_cuda
@needs_viscous                                      # evaluated first: the feature guard decides the skip reason
@NOT_TANGENTIAL
def test_ns_cuda_equals_cpu():
    m = hand(2, curved=True)
    W = V.space(m, 1)
    groups = four_groups(m)
    law = ns(W, mu=0.2, boundary=groups, conditions=conditions_2d())
    U = V.ns_state(W, seed=151)
    cpu = (law.rhs(U, 0.1), law.time_step(U, 0.1))
    gpu = copy.deepcopy(law).cuda()
    got = (gpu.rhs(U.cuda(), 0.1), gpu.time_step(U.cuda(), 0.1))
    for a, b, what in zip(got, cpu, ("rhs", "time_step")):
        assert a.device.type == "cuda"
        close(a.cpu(), b, rtol=1e-10, atol=1e-10, what="CUDA " + what)


# ======================================================================================
# a manufactured solution
# ======================================================================================
def mms_fields(x, t):
    """rho, v, T of the manufactured solution (2-D or 3-D): smooth, admissible, time-dependent."""
    D = x.shape[-1]
    X, Y = x[..., 0], x[..., 1]
    Z = x[..., 2] if D == 3 else torch.zeros_like(X)
    w = math.pi
    rho = 1.0 + 0.2 * torch.sin(w * (X - 0.3 * t)) * torch.cos(w * Y) + 0.1 * torch.cos(0.5 * w * Z)
    v = [0.4 + 0.2 * torch.cos(w * X) * torch.sin(w * (Y - 0.2 * t)),
         -0.3 + 0.15 * torch.sin(w * (X + Y) + t)]
    if D == 3:
        v.append(0.1 * torch.cos(0.5 * w * (X - Z) + 0.5 * t))
    T = 1.0 + 0.2 * torch.cos(w * (X - Y)) + 0.1 * torch.sin(t) + 0.05 * torch.sin(0.5 * w * Z)
    return rho, torch.stack(v, -1), T


def mms_state(x, t):
    rho, v, T = mms_fields(x, torch.as_tensor(t, dtype=x.dtype))
    return V.ns_conservative(rho, v, T)


_MMS = {}


def mms_class():
    if "cls" in _MMS:
        return _MMS["cls"]

    class Manufactured(NS()):
        def source(self, u, x, t):
            flat = x.reshape(-1, x.shape[-1])
            tt = torch.full((flat.shape[0],), float(t), dtype=x.dtype)
            S = V.ns_flux_divergence(mms_fields, flat, tt, float(self.mu), float(self.gamma), float(self.prandtl),
                                     float(self.gas_constant))
            return S.reshape(x.shape[:-1] + (S.shape[-1],))
    _MMS["cls"] = Manufactured
    return Manufactured


def mms_error(W, U, t, order):
    T = V.tables(W, order)
    cd = torch.as_tensor(W.cell_dofs).long()
    uh = torch.einsum("eqn,enc->eqc", T["value"], U.detach()[cd])
    ex = mms_state(T["x"], t)
    return float(torch.sqrt(((uh - ex) ** 2).sum(-1).mul(T["JxW"]).sum()))


#: (D, p, meshes, measured rate): measured on an independent implementation (mu = 0.02, t = 0.05; t = 0.2 gave 1.83 /
#: 2.61 / 1.81 at four times the cost, the wavenumbers doubled 1.58 / 2.42 / 1.10: the coarse meshes are pre-asymptotic,
#: the rate approaches p + 1 as the fields are resolved)
MMS_CASES = [(2, 1, (4, 8), 1.778), (2, 2, (4, 8), 2.617), (3, 1, (2, 4), 1.677)]
MMS_T_END = 0.05


# catches: a Navier-Stokes discretization that is not consistent (any term of the viscous flux, the liftings
# or the exterior states), at the rate measured on an independent implementation (p + 1 asymptotically), with a source
# computed by automatic differentiation of the exact fields and the exact solution as exterior state
@pytest.mark.parametrize("D, p, ns_, measured", MMS_CASES)
def test_manufactured_solution_rates(D, p, ns_, measured):
    mu = 0.02
    t_end = MMS_T_END
    errors = []
    for n in ns_:
        m = V.structured_mesh((n, n) if D == 2 else (n,), (0.0,) * D, (1.0,) * D, seed=n + 7)
        W = V.space(m, p)
        law = mms_class().from_space(W, mu=mu, conditions={"boundary": lambda x, t: mms_state(x, t)})
        U0 = law.project(lambda x: mms_state(x, 0.0))
        U, steps = V.integrate(lambda t, u: law.rhs(u, t), U0, 0.0, t_end, lambda t, u: law.time_step(u, t))
        errors.append(mms_error(W, U, t_end, G.positive_order(G.cell_element(D), 2 * p + 4)))
    check_rate(V.rate(*errors), measured, "manufactured solution, D = %d, p = %d, errors %s" % (D, p, errors))


# catches (the test itself): the manufactured source is the residual of the PDE (zero source for an exact solution)
def test_manufactured_source_of_an_exact_solution():
    def uniform(x, t):
        rho = 1.0 + 0.3 * torch.sin(x[..., 0] - 0.5 * t)            # a density wave: v and p constant
        v = torch.stack([0.5 * torch.ones_like(rho), torch.zeros_like(rho)], -1)
        return rho, v, 1.0 / rho                                      # p = rho T = 1
    x = torch.rand(20, 2, generator=V.gen(161), dtype=DT)
    t = torch.rand(20, generator=V.gen(162), dtype=DT)
    S = V.ns_flux_divergence(uniform, x, t, 0.3)
    # the density wave is exact for Euler; with viscosity its temperature gradient conducts heat, so only the mass and
    # momentum components vanish
    close(S[:, :3], torch.zeros(20, 3, dtype=DT), rtol=0, atol=1e-12, what="source of an exact solution")


# ======================================================================================
# Couette flow and the Taylor-Green vortex (periodic meshes)
# ======================================================================================
_COUETTE = {}


def couette_example():
    if "module" not in _COUETTE:
        _COUETTE["module"] = V.load_example("couette")
    return _COUETTE["module"]


def couette_run(n, degree, **kwargs):
    """couette.run(n, degree, **kwargs), each configuration computed once per session (the runs are long)."""
    key = (n, degree, tuple(sorted(kwargs.items())))
    if key not in _COUETTE:
        _COUETTE[key] = couette_example().run(n, degree, **kwargs)
    return _COUETTE[key]


# catches: the schema of couette.run (keys, float64 on the CPU, steps, n_dofs, t_end), t_end = 0 giving the
# projection error and no step, the default t_end not 0.25 tau_d
@needs_periodic
def test_couette_example_schema():
    couette_example()
    assert 'if __name__ == "__main__":' in (V.EXAMPLES / "couette.py").read_text(), "main() only as a script"
    out = couette_run(2, 1, t_end=0.0)
    assert set(out) >= {"error", "steps", "n_dofs", "t_end"}
    assert out["error"].dtype == torch.float64 and out["error"].device.type == "cpu" and out["error"].shape == (4,)
    assert out["steps"] == 0 and out["t_end"] == 0.0 and out["n_dofs"] == 6 * 2 * 3
    c = V.couette_parameters()
    short = couette_run(2, 1)
    assert math.isclose(short["t_end"], 0.25 * c["tau_d"], rel_tol=1e-12)
    assert isinstance(short["steps"], int) and short["steps"] > 0


#: measured on an independent implementation (p = 1, n = 2): the L2 error of the projected exact solution 2.05e-3, of
#: the start perturbed by 0.1 U_w sin(pi y / H) 4.22e-2, after 0.5 tau_d 3.25e-3 (perturbed) -- the scheme's own
#: steady-state error at n = 2 is about 3e-3, so the difference from the *exact* solution cannot fall by a factor 50
#: (13 measured); what falls by more than 50 is the perturbation: the perturbed and the unperturbed runs agree
#: at 0.5 tau_d to within 1/50 of the initial perturbation (5 e-foldings of the slowest mode pi^2 t / tau_d)


# catches: the relaxation of a perturbed Couette flow (wall conditions, viscous terms, time scales): after
# 0.5 tau_d the perturbation has decayed by more than a factor 50 (the errors of the perturbed and of the unperturbed
# run differ by less than 1/50 of the initial perturbation), and the unperturbed run stays at the accuracy of the
# scheme
@needs_periodic
def test_couette_relaxation():
    c = V.couette_parameters()
    clean = couette_run(2, 1, t_end=0.0)["error"]
    start = couette_run(2, 1, t_end=0.0, perturbation=0.1)["error"]
    perturbed = couette_run(2, 1, t_end=0.5 * c["tau_d"], perturbation=0.1)["error"]
    unperturbed = couette_run(2, 1, t_end=0.5 * c["tau_d"])["error"]
    print("Couette relaxation: projection %.3e, perturbed %.3e, after 0.5 tau_d %.3e (unperturbed %.3e), "
          "difference %.3e" % (clean.norm(), start.norm(), perturbed.norm(), unperturbed.norm(),
                               (perturbed - unperturbed).norm()))
    assert float(start.norm()) > 5 * float(clean.norm()), "the perturbation must matter"
    assert float((perturbed - unperturbed).norm()) < float(start.norm()) / 50, "the perturbation did not decay"
    assert float(unperturbed.norm()) < 3 * float(clean.norm()), "the exact solution is not kept"


# catches: Couette not converging at p + 1 from the projected exact solution,
# or a discrete steady state that hides the scheme (the state must change). run() returns the error per unit area of
# the strip (the strip is 3 cells wide, its area 3 H / n shrinks with n). Run to 0.05 tau_d with cfl 0.9 at
# p = 2 to keep CI short; the rate is checked against the order p + 1 itself.
@needs_periodic
@pytest.mark.parametrize("p, cfl", [(1, 0.5), (2, 0.9)])
def test_couette_rates(p, cfl):
    errors = []
    t_end = 0.05 * V.couette_parameters()["tau_d"]
    for n in (2, 4):
        e0 = couette_run(n, p, t_end=0.0)["error"]
        e = couette_run(n, p, t_end=t_end, cfl=cfl)["error"]
        assert float((e - e0).abs().max()) > 1e-3 * float(e0.abs().max()), "the state did not change"
        errors.append(float(e.norm()))
    r = V.rate(*errors)
    print("Couette, p = %d, errors %s: rate %.3f (order p + 1 = %d)" % (p, errors, r, p + 1))
    assert p + 1 - RATE_BELOW <= r <= p + 1 + RATE_ABOVE, \
        "Couette, p = %d: rate %.3f outside [%.2f, %.2f] around the order p + 1" % (p, r, p + 1 - RATE_BELOW,
                                                                                    p + 1 + RATE_ABOVE)


# catches (the test itself): the Couette state is a steady solution (zero viscous + inviscid residual of the
# PDE: k T'' + mu (u')^2 = 0 and constant pressure)
def test_couette_exact_solution_is_steady():
    c = V.couette_parameters()

    def fields(x, t):
        U = V.couette_exact(x)
        rho, v, T = V.ns_primitive(U, c["gamma"], c["gas_constant"])
        return rho, v, T
    x = torch.rand(30, 2, generator=V.gen(171), dtype=DT)
    S = V.ns_flux_divergence(fields, x, torch.zeros(30, dtype=DT), c["mu"], c["gamma"], c["prandtl"],
                             c["gas_constant"])
    close(S, torch.zeros_like(S), rtol=0, atol=1e-12, what="Couette is steady")


def taylor_green_mesh(n):
    m = V.structured_mesh((n, n), (-math.pi, -math.pi), (math.pi, math.pi), seed=n)
    m.make_periodic([2 * math.pi, 0.0], [0.0, 2 * math.pi])
    return m


#: measured on an independent implementation (n = 4, p = 2, Re = 20, 4 mu t = 0.2, 330 steps): the relative deviation of
#: E_k(t) / E_k(0) from exp(-4 mu t) is -4.5e-3; asserted below TG_TOLERANCE (margin 3.3; of the order M_0^2 = 1e-2)
TG_TOLERANCE = 0.015


# catches: the low-Mach 2-D Taylor-Green vortex not decaying like exp(-4 mu t) (a wrong stress, a
# wrong viscous time scale, too much numerical dissipation)
@needs_periodic
def test_taylor_green_2d_kinetic_energy_decay():
    mu = 1.0 / 20.0
    t_end = 0.2 / (4 * mu)
    W = V.space(taylor_green_mesh(4), 2)
    law = ns(W, mu=mu)
    assert len(law.boundary) == 0
    U0 = law.project(lambda x: V.taylor_green_2d(x))
    order = G.positive_order(G.cell_element(2), 8)
    k0 = V.kinetic_energy(W, U0, order)
    U, steps = V.integrate(lambda t, u: law.rhs(u, t), U0, 0.0, t_end, lambda t, u: law.time_step(u, t))
    k1 = V.kinetic_energy(W, U, order)
    deviation = (k1 / k0) / math.exp(-4 * mu * t_end) - 1
    print("2-D Taylor-Green: E_k %.6f -> %.6f in %d steps, relative deviation %.3e" % (k0, k1, steps, deviation))
    assert abs(deviation) < TG_TOLERANCE


def taylor_green_example():
    return V.load_example("taylor_green")


# catches: the schema of taylor_green.run (keys, float64 on the CPU, one entry per `every` steps and at the
# end, t_end = 0 giving the initial values), a kinetic energy that does not decay or a dissipation that is not
# positive, an initial kinetic energy that is not (1 / |Omega|) int rho |v|^2 / 2 of the projected state
@needs_periodic
def test_taylor_green_example_run():
    ex = taylor_green_example()
    assert 'if __name__ == "__main__":' in (V.EXAMPLES / "taylor_green.py").read_text(), "main() only as a script"
    out0 = ex.run(3, 1, t_end=0.0)
    assert out0["steps"] == 0 and out0["t"].shape == (1,) and float(out0["t"][0]) == 0.0
    out = ex.run(3, 1, reynolds=100.0, t_end=0.05, every=2)
    for key in ("t", "kinetic_energy", "dissipation"):
        assert out[key].dtype == torch.float64 and out[key].device.type == "cpu" and out[key].dim() == 1
    steps = out["steps"]
    assert len(out["t"]) == 1 + steps // 2 + (1 if steps % 2 else 0)
    assert math.isclose(float(out["t"][-1]), 0.05, rel_tol=1e-12) and out["n_dofs"] == 6 * 27 * 4
    k = out["kinetic_energy"]
    print("Taylor-Green example, n = 3, p = 1, Re = 100: E_k %s, dissipation %s, %d steps"
          % (k.tolist(), out["dissipation"].tolist(), steps))
    assert float(k[-1]) < float(k[0]), "the kinetic energy must decay"
    assert bool((out["dissipation"] > 0).all())
    # the exact initial kinetic energy of the vortex is 1/8 up to O(M_0^2) (rho = p / T_0); on the tiny mesh the
    # projection loses some of it: measured 0.1141 on an independent implementation
    assert 0.10 < float(k[0]) < 0.126
    # the exact initial dissipation (1/|Omega|) int tau : grad v = 2 mu <S : S> = 3 mu / 4 (div v = 0); from the lifted
    # gradient of the projected state on the tiny mesh: measured 0.00852 = 1.135 * 3 mu / 4 on an independent
    # implementation, from the broken gradient alone (without the lifting) 0.00540 = 0.72 * 3 mu / 4
    eps0 = 0.75 / 100.0
    ratio = float(out["dissipation"][0]) / eps0
    assert 0.9 < ratio < 1.4, "the initial dissipation is %.3f times 3 mu / 4: not (1/|Omega|) int tau : grad v from " \
                              "the lifted gradient" % ratio
