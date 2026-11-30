"""Tests of ``ConservationLaw``: construction, default orders, the residual, its properties, mass and projection.

Specification: sections 2.2, 3.1 and 3.2 of the DG design (draft 3) with the clarifications of section 9,
tests 2 to 6 and 11 (construction errors, missing methods, hooks, user functions) of section 5 and the
further tests of section 9, item 13 (custom family, n_components, hooks, positive weights, the
free-stream control).

Every expected value comes from ``_reference_dg.py`` / ``tests/space/_reference.py``: my own bases,
geometry, matching points and normals at the library's rules of the orders the law reports (and checks
that those orders are the defaults of section 2.2), my own Rusanov / HLLC / Euler formulas, my own exact
mass and projection, ``SpaceAssembler`` for the mass matrix -- never from the law itself.

Skipped with "feature not implemented yet" while ``import tensormesh.dg`` raises ImportError and there
is no ``tensormesh/dg/``.
"""
import math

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


def Law():
    return G.dg("ConservationLaw")


def advection(V, velocity, inflow=None, **kwargs):
    return G.dg("LinearAdvection").from_space(V, velocity, inflow=inflow, **kwargs)


def euler(V, **kwargs):
    return G.dg("CompressibleEuler").from_space(V, **kwargs)


def fn_smooth(C):
    """A non-polynomial function of x [E, Q, D] -> [E, Q, C] (the default rules matter for it)."""
    def fn(x):
        cols = [torch.exp(0.5 * torch.sin(2 * x[..., 0] + c) + 0.3 * x[..., -1]) for c in range(C)]
        return torch.stack(cols, -1)
    return fn


# ======================================================================================
# construction, attributes, defaults
# ======================================================================================
# catches (2.2): a law that is not an nn.Module, attributes of 2.2 missing or wrong (space, components,
# n_dofs, degree, dtype, device, mesh, evaluator at quadrature_order, interior over every interior facet
# ascending, boundary a read-only mapping in the order given with the given facets, h [E]), the mesh
# registered as a submodule, __init__ without the signature of from_space, boundary=None not giving one
# group "boundary" with every boundary facet ascending
def test_attributes():
    from tensormesh.space import SpaceEvaluator, TraceEvaluator
    V = L.space("small-tri6c", 2)
    mesh = V.mesh
    ent = mesh.entities
    groups = L.two_groups(mesh)
    groups = {"b": groups["b"].flip(0), "a": groups["a"]}
    law = L.law_class("Scalar").from_space(V, L.SCALAR_B[:2], boundary=groups)
    assert isinstance(law, nn.Module)
    assert law.space is V and law.mesh is mesh and law.components == 1 and law.n_dofs == V.n_dofs
    assert law.degree == 2 and law.dtype == DT and law.device == torch.device("cpu")
    assert isinstance(law.evaluator, SpaceEvaluator) and law.evaluator.quadrature_order == law.quadrature_order
    assert isinstance(law.interior, TraceEvaluator) and law.interior.quadrature_order == law.facet_quadrature_order
    assert torch.equal(law.interior.facets.cpu(), ent.interior_facets.cpu())
    assert list(law.boundary.keys()) == ["b", "a"]
    for name, tr in law.boundary.items():
        assert isinstance(tr, TraceEvaluator) and tr.quadrature_order == law.facet_quadrature_order
        assert torch.equal(tr.facets.cpu(), groups[name]), name
    with pytest.raises(TypeError):
        law.boundary["c"] = law.interior
    with pytest.raises(TypeError):
        law.boundary["a"] = law.interior
    modules = list(law.modules())
    assert any(m is law.evaluator for m in modules) and any(m is law.interior for m in modules)
    assert all(any(m is tr for m in modules) for tr in law.boundary.values())
    assert not any(m is mesh or m is ent for m in modules), "the mesh is not a submodule"
    assert tuple(law.h.shape) == (ent.n_cell,)
    direct = L.law_class("Scalar")(V, L.SCALAR_B[:2], boundary=groups, quadrature_order=law.quadrature_order)
    assert list(direct.boundary.keys()) == ["b", "a"] and direct.quadrature_order == law.quadrature_order
    default = L.law_class("Scalar").from_space(V, L.SCALAR_B[:2])
    assert list(default.boundary.keys()) == ["boundary"]
    assert torch.equal(default.boundary["boundary"].facets.cpu(), ent.boundary_facets.cpu())
    empty = L.law_class("Scalar").from_space(api_space(R.empty_mesh(2), "DG", 1), L.SCALAR_B[:2])
    assert len(empty.boundary) == 0 and empty.n_dofs == 0


def api_space(mesh, family, degree):
    from tensormesh.space import FunctionSpace
    return FunctionSpace(mesh, family, degree)


# catches (2.2, 9 item 13): default orders that are not P(max(1, 2p, p - 1 + (D - 1)(m - 1))) for cells,
# P(max(2p + 1, p + (D - 1)(m - 1))) for facets and P(max(quadrature_order, 2p + D (m - 1))) for the mass,
# with P the smallest order >= q whose rule has positive weights (default rules with negative weights:
# triangle orders 3 and 7, tetrahedron orders 3 and 4); default project / error rules other than
# P(max(mass_order, 2p + 2)) / P(max(mass_order, 2p + 4)); given orders not used as they are -- for D = 2,
# 3, p = 0 to 4, m = 1 to 3
@pytest.mark.parametrize("name", ["tri", "tri6c", "tri10", "tet", "tet10c", "tet20"])
def test_default_orders_have_positive_weights(name):
    D, m = L.dim(name), L.mesh_order(name)
    for p in range(5):
        V = L.space(name, p)
        law = L.law_class("Scalar").from_space(V, L.SCALAR_B[:D])
        want = G.default_orders(D, p, m)
        got = (law.quadrature_order, law.facet_quadrature_order, law.mass_order)
        assert got == (want["cell"], want["facet"], want["mass"]), (p, got, want)
        for order, element in ((got[0], G.cell_element(D)), (got[1], G.facet_element(D)), (got[2], G.cell_element(D)),
                               (want["project"], G.cell_element(D)), (want["error"], G.cell_element(D))):
            assert bool((element.get_quadrature(order, DT)[0] > 0).all())
        if p in (0, 2, 4):
            fn = fn_smooth(1)
            close(law.project(fn), law.project(fn, quadrature_order=want["project"]), rtol=1e-12, atol=1e-12,
                  what="the default rule of project, p = %d" % p)
            u = L.random_state(V, 1, seed=3)
            close(law.error(u, fn), law.error(u, fn, quadrature_order=want["error"]), rtol=1e-12, atol=1e-12,
                  what="the default rule of error, p = %d" % p)
    given = L.law_class("Scalar").from_space(L.space(name, 1), L.SCALAR_B[:D], quadrature_order=3,
                                             facet_quadrature_order=3)
    assert (given.quadrature_order, given.facet_quadrature_order) == (3, 3), "a given order is used as it is"
    assert given.mass_order == G.positive_order(G.cell_element(D), max(3, 2 + D * (m - 1)))


# ======================================================================================
# test 3: the residual against my dense computation
# ======================================================================================
# catches (3.1, test 3): a residual with the wrong sign of the volume term, of the minus or of the plus
# side, with the normal reversed, with the boundary term on the wrong side or with the wrong sign, with
# the source dropped or not weighted by JxW, the default Rusanov flux with the dissipation sign reversed
# or lambda from one side only, the exterior state not broadcast (boundary_state returns no batch
# dimensions here), x or t not passed to the user functions: volume_residual, facet_residual, residual
# and rhs equal my dense computation with discontinuous data (my own bases, matching points, normals, facet
# geometry, the law's rules) on meshes of three cells of different sizes and both orientations, straight
# and curved, and on the curved fixtures
@pytest.mark.parametrize("name", ["hand2", "hand2c", "hand3", "hand3c", "small-tri6c", "small-tet10c"])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_scalar_residual_against_my_dense_computation(name, p):
    law = L.scalar_law(name, p)
    V = law.space
    groups = L.two_groups(V.mesh)
    U = L.random_state(V, 1, seed=10 + p)
    t = 0.37
    vol, fac = L.scalar_reference(V, U, t, groups, L.orders_of(law))
    close(law.volume_residual(U, t), vol, what="volume_residual")
    close(law.facet_residual(U, t), fac, what="facet_residual")
    close(law.residual(U, t), vol + fac, what="residual")
    close(law.residual(U, torch.tensor(t, dtype=DT)), vol + fac, what="residual, t a 0-d tensor")
    close(law.residual(U, t), law.volume_residual(U, t) + law.facet_residual(U, t), rtol=1e-13, atol=1e-13,
          what="volume + facet = residual")
    close(law.rhs(U, t), G.solve_blocks(G.mass_blocks(V.mesh, p), V.cell_dofs, vol + fac), rtol=1e-9, atol=1e-9,
          what="rhs = M^{-1} R")
    assert float(fac.abs().max()) > 1e-3 and float(vol.abs().max()) > 1e-3


# catches (3.1, test 3, 2.2): an overridden numerical_flux or boundary_flux not used (the default Rusanov
# flux / boundary_state path taken instead), the boundary flux of one group applied to another, a system
# whose components are mixed up (component-major layout, the flux [C, D] transposed)
@pytest.mark.parametrize("name", ["hand2c", "hand3", "small-tri"])
@pytest.mark.parametrize("p", [1, 2])
def test_system_residual_against_my_dense_computation(name, p):
    law = L.system_law(name, p)
    V = law.space
    groups = L.two_groups(V.mesh)
    U = L.random_state(V, L.SYSTEM_C, seed=20 + p)
    vol, fac = L.system_reference(V, U, 0.2, groups, L.orders_of(law))
    close(law.volume_residual(U, 0.2), vol, what="volume_residual")
    close(law.facet_residual(U, 0.2), fac, what="facet_residual")
    close(law.residual(U, 0.2), vol + fac, what="residual")


# catches (2.3, 3.1, test 3): the Euler residual with a wrong flux, numerical flux or wall / far-field
# state, conditions applied to the wrong group: CompressibleEuler with both Riemann solvers equals my dense
# computation with my own Euler flux, Rusanov flux, HLLC (Toro's rotated frame) and wall state
@pytest.mark.parametrize("name", ["hand2c", "hand3", "small-tri6c"])
@pytest.mark.parametrize("riemann", ["rusanov", "hllc"])
def test_euler_residual_against_my_dense_computation(name, riemann):
    V = L.space(name, 1)
    D = V.dim
    groups = L.two_groups(V.mesh)
    far = G.euler_conservative(torch.tensor(1.1, dtype=DT), torch.tensor([0.3, -0.2, 0.1][:D], dtype=DT),
                               torch.tensor(0.9, dtype=DT))

    def inflow(x, t):
        rho = 1.0 + 0.1 * torch.sin(x[..., 0] + t)
        v = torch.stack([0.2 + 0.05 * x[..., d] for d in range(D)], -1)
        return G.euler_conservative(rho, v, torch.ones_like(rho))
    for conditions in ({"a": "wall", "b": inflow}, {"a": far, "b": "wall"}):
        law = euler(V, riemann=riemann, boundary=groups, conditions=conditions)
        U = L.euler_state(V, seed=30)
        vol, fac = L.euler_reference(V, U, 0.25, riemann, groups, conditions, L.orders_of(law))
        close(law.volume_residual(U, 0.25), vol, what="Euler volume_residual")
        close(law.facet_residual(U, 0.25), fac, what="Euler facet_residual (%s)" % riemann)
        close(law.rhs(U, 0.25), G.solve_blocks(G.mass_blocks(V.mesh, 1), V.cell_dofs, vol + fac), rtol=1e-9,
              atol=1e-9, what="Euler rhs")


# ======================================================================================
# test 4: consistency (3.2.1)
# ======================================================================================
# catches (3.2.1, test 4): a residual that is not consistent -- a wrong sign or a missing facet term, the
# normal of the wrong side, an inexact mass -- with the minimal orders of 3.2.1 (max(1, 2p - 1) for cells,
# max(1, 2p) for facets): for linear advection with a constant velocity, a continuous polynomial state of
# degree p on a straight mesh and its own trace as inflow, M^{-1} R is the nodal interpolant of -a . grad u;
# control: a facet rule below degree 2p breaks it (2-D, p >= 1)
@pytest.mark.parametrize("name, degrees", [("tri", [0, 1, 2, 3]), ("tet", [0, 1, 2])])
def test_consistency_for_linear_advection(name, degrees):
    D = L.dim(name)
    a = torch.tensor([0.8, -0.45, 0.3][:D], dtype=DT)
    for p in degrees:
        V = L.space(name, p)
        poly = R.Polynomial(D, p, seed=40 + p)

        def exact(x, t=None):
            return poly(x.reshape(-1, D)).reshape(x.shape[:-1])
        U = G.nodal_state(V.mesh, p, V.cell_dofs, V.n_dofs, lambda x: exact(x)[..., None])
        want = G.nodal_state(V.mesh, p, V.cell_dofs, V.n_dofs,
                             lambda x: -(poly.grad(x.reshape(-1, D)) @ a).reshape(x.shape[:-1] + (1,)))
        law = advection(V, a, inflow=lambda x, t: exact(x), quadrature_order=max(1, 2 * p - 1),
                        facet_quadrature_order=max(1, 2 * p))
        close(law.rhs(U), want, rtol=1e-9, atol=1e-9, what="consistency, p = %d" % p)
        if D == 2 and p >= 1:
            low = advection(V, a, inflow=lambda x, t: exact(x), quadrature_order=max(1, 2 * p - 1),
                            facet_quadrature_order=2 * p - 1)
            err = float((low.rhs(U) - want).abs().max())
            assert err > 1e-6 * float(want.abs().max() + 1), "control: a facet rule below degree 2p must break it"


# ======================================================================================
# test 5: conservation (3.2.2)
# ======================================================================================
# catches (3.2.2, test 5): a scheme that is not conservative -- the interior flux scattered with
# different values or weights to the two sides, a non-single-valued flux, a mass inverse that is not the
# inverse of the exact mass, the source or the boundary flux integrated with another rule: for random
# discontinuous states, integral(rhs(u)) and the sum of R over the DOFs equal -(sum of the boundary
# integrals of B) + (integral of S), both with the law's rules, on straight and curved meshes in 2-D and 3-D
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "small-tet", "small-tet10c"])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_conservation_scalar(name, p):
    law = L.scalar_law(name, p)
    V = law.space
    groups = L.two_groups(V.mesh)
    U = L.random_state(V, 1, seed=50 + p)
    t = 0.6
    _, _, bflux = L.scalar_parts(V.dim)
    want = -G.boundary_integrals(V.mesh, p, V.cell_dofs, U, t, [(ids, bflux) for ids in groups.values()],
                                 law.facet_quadrature_order) \
        + G.source_integral(V.mesh, p, V.cell_dofs, U, t, L.scalar_source, law.quadrature_order)
    close(law.integral(law.rhs(U, t)), want, rtol=1e-10, atol=1e-10, what="integral(rhs)")
    close(law.residual(U, t).sum(0), want, rtol=1e-10, atol=1e-10, what="sum of R over the DOFs")


# catches (3.2.2, test 5): the same for Euler with both Riemann solvers and exterior states (a constant far
# field and a callable state); with walls on the whole boundary the mass and energy integrals of rhs vanish
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet10c", "hand3"])
@pytest.mark.parametrize("riemann", ["rusanov", "hllc"])
def test_conservation_euler(name, riemann):
    V = L.space(name, 1)
    D = V.dim
    groups = L.two_groups(V.mesh)
    far = G.euler_conservative(torch.tensor(1.2, dtype=DT), torch.tensor([0.4, 0.1, -0.2][:D], dtype=DT),
                               torch.tensor(1.1, dtype=DT))

    def state(x, t):
        rho = 1.0 + 0.1 * torch.cos(x[..., 0] - t)
        return G.euler_conservative(rho, torch.full(tuple(x.shape), 0.25, dtype=DT), torch.ones_like(rho))
    conditions = {"a": far, "b": state}
    law = euler(V, riemann=riemann, boundary=groups, conditions=conditions)
    U = L.euler_state(V, seed=60)
    want = -G.boundary_integrals(V.mesh, 1, V.cell_dofs, U, 0.3,
                                 [(ids, L.euler_boundary_flux(conditions[k], riemann)) for k, ids in groups.items()],
                                 law.facet_quadrature_order)
    close(law.integral(law.rhs(U, 0.3)), want, rtol=1e-10, atol=1e-10, what="Euler integral(rhs)")
    walls = euler(V, riemann=riemann, conditions={"boundary": "wall"})
    I = walls.integral(walls.rhs(U))
    scale = float(walls.residual(U).abs().max())
    assert abs(float(I[0])) < 1e-11 * scale and abs(float(I[-1])) < 1e-11 * scale, (I, scale)
    assert float(I[1:-1].abs().max()) > 1e-6 * scale, "control: the walls exert a pressure force"


# ======================================================================================
# test 6: free stream (3.2.3)
# ======================================================================================
# catches (3.2.3, test 6): default orders too low for curved cells (volume or facet terms not exact for
# the metric terms), curved facets integrated with straight chords or with the normal of another point,
# x-independent fluxes evaluated wrongly: a constant state with exterior states equal to it has R = 0 for
# linear advection and for Euler (both solvers), straight and curved, 2-D and 3-D, p = 0 to 2 (p = 0 with
# m = 2 in 3-D included), with the default orders
@pytest.mark.parametrize("name", ["small-tri", "small-tri6c", "small-tet", "small-tet10c", "hand2c", "hand3c"])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_free_stream(name, p):
    V = L.space(name, p)
    D = V.dim
    a = torch.tensor([0.9, -0.35, 0.6][:D], dtype=DT)
    adv = advection(V, a, inflow=1.7)
    R0 = adv.residual(torch.full((V.n_dofs, 1), 1.7, dtype=DT))
    close(R0, torch.zeros_like(R0), atol=1e-12, what="advection free stream")
    if p >= 1:
        assert float(adv.volume_residual(torch.full((V.n_dofs, 1), 1.7, dtype=DT)).abs().max()) > 1e-3
    u0 = G.euler_conservative(torch.tensor(1.3, dtype=DT), torch.tensor([0.5, -0.3, 0.2][:D], dtype=DT),
                              torch.tensor(0.8, dtype=DT))
    for riemann in ("rusanov", "hllc"):
        law = euler(V, riemann=riemann, conditions={"boundary": u0})
        Rr = law.residual(u0.expand(V.n_dofs, D + 2).clone())
        close(Rr, torch.zeros_like(Rr), atol=1e-12, what="Euler free stream (%s)" % riemann)


# catches (9 item 13, the control of test 6): a free-stream test that cannot fail -- with a facet rule
# whose exactness is below p + (D - 1)(m - 1) (order 1 with p = 0, m = 2 in 3-D and with p = 1, m = 2 in
# 2-D) the curved meshes do not keep the free stream
@pytest.mark.parametrize("name, p", [("small-tet10c", 0), ("small-tri6c", 1), ("hand3c", 0), ("hand2c", 1)])
def test_free_stream_control(name, p):
    V = L.space(name, p)
    D = V.dim
    a = torch.tensor([0.9, -0.35, 0.6][:D], dtype=DT)
    law = advection(V, a, inflow=1.7, facet_quadrature_order=1)
    assert law.facet_quadrature_order == 1
    R1 = law.residual(torch.full((V.n_dofs, 1), 1.7, dtype=DT))
    assert float(R1.abs().max()) > 1e-6, "control: an inexact facet rule on curved facets"


# ======================================================================================
# test 2: mass, projection, integral, error
# ======================================================================================
def _mass_form():
    def forward(self, u, v):
        return u * v
    return R.form_class([R.sfield("u", "v")], forward=forward, name="MassForm")


# catches (2.2, test 2): a mass without |det J| (cells of both orientations), under-integrated on curved
# cells (2p + D (m - 1) needed), not block diagonal per component, an inverse that is not the inverse: mass
# equals the matrix of a SpaceAssembler mass form at mass_order and my own exact mass, mass_inverse
# inverts it both ways, batched states included
@pytest.mark.parametrize("name", ["hand2", "small-tri6c", "hand3c", "small-tet10c", "tri10"])
@pytest.mark.parametrize("p", [0, 1, 3])
def test_mass(name, p):
    law = L.scalar_law(name, p)
    V = law.space
    U = L.random_state(V, 1, seed=70 + p)
    Ub = torch.randn(2, V.n_dofs, 1, generator=gen(71), dtype=DT)
    MU = law.mass(U)
    K = R.dense(_mass_form().from_spaces({"u": V}, quadrature_order=law.mass_order)())
    close(MU[:, 0], K @ U[:, 0], what="mass against the SpaceAssembler mass matrix at mass_order")
    close(MU, G.apply_blocks(G.mass_blocks(V.mesh, p), V.cell_dofs, U), what="mass against my exact mass")
    close(law.mass_inverse(MU), U, rtol=1e-9, atol=1e-9, what="mass_inverse(mass(u))")
    close(law.mass(law.mass_inverse(Ub)), Ub, rtol=1e-9, atol=1e-9, what="mass(mass_inverse(r)), batched")
    close(law.mass(Ub)[1], law.mass(Ub[1]), what="batched mass")


# catches (2.2, test 2): project with another rule or another mass, not reproducing the space: on straight
# meshes it reproduces polynomials of degree <= p; on curved meshes constants and any function of the space
# given through SpaceEvaluator(V, mass_order) at the law's points with quadrature_order = mass_order; it
# conserves the integral (integral(project(fn)) = sum JxW fn at the rule of project); the default rule is
# P(max(mass_order, 2p + 2)) (my own projection at that rule)
@pytest.mark.parametrize("name", ["tri", "tet", "small-tri6c", "small-tet10c", "hand2c"])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_project(name, p):
    law = L.scalar_law(name, p)
    V = law.space
    D, m = V.dim, L.mesh_order(name)
    mesh = V.mesh
    o = G.default_orders(D, p, m)
    fn = fn_smooth(1)
    mine = G.own_projection(mesh, p, V.cell_dofs, V.n_dofs, fn, G.library_rule(D, o["project"]))
    close(law.project(fn), mine, rtol=1e-10, atol=1e-10, what="project at the default rule")
    T = R.tables(mesh, "DG", p, G.library_rule(D, o["project"]))
    total = torch.einsum("eqc,eq->c", fn(T["x"]), T["JxW"])
    close(law.integral(law.project(fn)), total, rtol=1e-10, atol=1e-10, what="project conserves the integral")
    close(law.project(lambda x: torch.full(tuple(x.shape[:-1]) + (1,), 2.5, dtype=DT)),
          torch.full((V.n_dofs, 1), 2.5, dtype=DT), what="constants")
    close(law.project(lambda x: torch.full(tuple(x.shape[:-1]), 2.5, dtype=DT)),
          torch.full((V.n_dofs, 1), 2.5, dtype=DT), what="a result [E, Q] for C = 1")
    if m == 1:
        poly = R.Polynomial(D, p, seed=80 + p)
        want = G.nodal_state(mesh, p, V.cell_dofs, V.n_dofs, lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,)))
        close(law.project(lambda x: poly(x.reshape(-1, D)).reshape(x.shape[:-1] + (1,))), want, rtol=1e-9, atol=1e-9,
              what="polynomials of degree p")
    U = L.random_state(V, 1, seed=81)
    ev = V.evaluator(law.mass_order)
    ev.update_points(law.evaluator.points)
    close(law.project(lambda x: ev.value(U[:, 0])[..., None], quadrature_order=law.mass_order), U, rtol=1e-9,
          atol=1e-9, what="a function of the space")
    with pytest.raises(ValueError):
        law.project(lambda x: torch.zeros(tuple(x.shape[:-1]) + (2,), dtype=DT))
    with pytest.raises(ValueError):
        law.project(lambda x: torch.zeros(3, dtype=DT))


# catches (2.2, test 2): integral with another rule (inexact on curved cells), error with another default
# rule (P(max(mass_order, 2p + 4))), without the square root, not per component, not broadcast over the batch
# of u, or a fn returning [E, Q] for C = 1 rejected; also p = 0 in 3-D
@pytest.mark.parametrize("name, p", [("small-tri6c", 1), ("small-tet10c", 0), ("tet", 0), ("hand2", 2)])
def test_integral_and_error(name, p):
    V = L.space(name, p)
    D, m = V.dim, L.mesh_order(name)
    mesh = V.mesh
    law = L.system_law(name, p)
    U = torch.randn(2, V.n_dofs, 3, generator=gen(90), dtype=DT)
    close(law.integral(U), G.own_integral(mesh, p, V.cell_dofs, U, G.exact_mass_rule(mesh, p)), what="integral")
    fn = fn_smooth(3)
    o = G.default_orders(D, p, m)
    want = G.own_error(mesh, p, V.cell_dofs, U, fn, G.library_rule(D, o["error"]))
    got = law.error(U, fn)
    assert tuple(got.shape) == (2, 3)
    close(got, want, rtol=1e-10, atol=1e-10, what="error at the default rule")
    close(law.error(U, fn, quadrature_order=6), G.own_error(mesh, p, V.cell_dofs, U, fn, G.library_rule(D, 6)),
          rtol=1e-10, atol=1e-10, what="error at a given order")
    scalar = L.scalar_law(name, p)
    u1 = U[0, :, :1]
    f1 = fn_smooth(1)
    close(scalar.error(u1, lambda x: f1(x)[..., 0]), scalar.error(u1, f1), what="fn returning [E, Q] for C = 1")
    with pytest.raises(ValueError):
        law.error(U, fn_smooth(2))


# ======================================================================================
# hooks, user functions, t
# ======================================================================================
# catches (2.2, 9 item 13): residual computed without calling volume_residual / facet_residual (so that a
# subclass of a later unit could not replace one of them)
def test_overriding_the_two_parts_changes_the_residual():
    Scalar = L.law_class("Scalar")

    class DoubleVolume(Scalar):
        def volume_residual(self, u, t=0.0):
            return 2.0 * super().volume_residual(u, t)

    class NoFacets(Scalar):
        def facet_residual(self, u, t=0.0):
            return torch.zeros_like(u)
    V = L.space("hand2c", 1)
    groups = L.two_groups(V.mesh)
    base = Scalar.from_space(V, L.SCALAR_B[:2], boundary=groups)
    U = L.random_state(V, 1, seed=100)
    vol, fac = base.volume_residual(U, 0.1), base.facet_residual(U, 0.1)
    close(DoubleVolume.from_space(V, L.SCALAR_B[:2], boundary=groups).residual(U, 0.1), 2 * vol + fac,
          what="overridden volume_residual")
    close(NoFacets.from_space(V, L.SCALAR_B[:2], boundary=groups).residual(U, 0.1), vol, what="overridden facet_residual")


def _variant(name, **methods):
    """A one-component law with the flux and speed of Scalar and the given method overrides."""
    def maker(Base):
        ns = {"components": 1,
              "__post_init__": lambda self, b: self.register_buffer("b", torch.as_tensor(b, dtype=self.dtype)),
              "flux": lambda self, u, x, t: L.scalar_flux(u, x, t, self.b),
              "max_speed": lambda self, u, n, x, t: L.scalar_speed(u, n, x, t, self.b),
              "boundary_state": lambda self, name, u, n, x, t: L.scalar_exterior(u, n, x, t)}
        ns.update(methods)
        return type(name, (Base,), ns)
    return L.law_class(name, maker)


# catches (2.2, 9 item 4): results of source, boundary_state, boundary_flux, max_speed and cell_speed that
# omit the batch dimensions (or are 0-d, or [C]) not broadcast, or broadcast from the left: laws whose
# functions return such shapes give the same residual and time step as laws returning the full shapes,
# for a batched state; a result that does not broadcast raises ValueError naming the method; flux and
# numerical_flux must return the full shape
def test_results_of_user_functions_are_broadcast():
    V = L.space("small-tri6c", 1)
    U = torch.randn(2, 3, V.n_dofs, 1, generator=gen(110), dtype=DT)
    groups = L.two_groups(V.mesh)
    full = {
        "source": lambda self, u, x, t: (torch.sin(x[..., :1]) + 0.1 * t).expand(u.shape),
        "boundary_flux": lambda self, name, u, n, x, t: (0.3 * torch.cos(x[..., :1]) + 0.0 * n[..., :1]).expand(u.shape),
        "cell_speed": lambda self, u, x, t: torch.full(tuple(u.shape[:-1]), 1.7, dtype=DT),
    }
    short = {
        "source": lambda self, u, x, t: torch.sin(x[..., :1]) + 0.1 * t,               # [E, Q, 1]
        "boundary_flux": lambda self, name, u, n, x, t: 0.3 * torch.cos(x[..., :1]),   # [F, Qf, 1]
        "cell_speed": lambda self, u, x, t: torch.tensor(1.7, dtype=DT),               # 0-d
    }
    A = _variant("BroadcastFull", **full).from_space(V, L.SCALAR_B[:2], boundary=groups)
    B = _variant("BroadcastShort", **short).from_space(V, L.SCALAR_B[:2], boundary=groups)
    close(B.residual(U, 0.4), A.residual(U, 0.4), what="results without the batch dimensions")
    assert float(B.time_step(U, 0.4)) == pytest.approx(float(A.time_step(U, 0.4)), rel=1e-12)
    C_ = _variant("BroadcastC", source=lambda self, u, x, t: torch.tensor([0.25], dtype=DT)).from_space(
        V, L.SCALAR_B[:2], boundary=groups)
    D_ = _variant("BroadcastCFull", source=lambda self, u, x, t: torch.full(tuple(u.shape), 0.25, dtype=DT)).from_space(
        V, L.SCALAR_B[:2], boundary=groups)
    close(C_.residual(U), D_.residual(U), what="a source [C]")
    E_ = _variant("SpeedNoBatch", max_speed=lambda self, u, n, x, t: (n * self.b).sum(-1).abs() * 1.3).from_space(
        V, L.SCALAR_B[:2], boundary=groups)
    F_ = _variant("SpeedFull", max_speed=lambda self, u, n, x, t: ((n * self.b).sum(-1).abs() * 1.3).expand(
        u.shape[:-1])).from_space(V, L.SCALAR_B[:2], boundary=groups)
    close(E_.residual(U), F_.residual(U), what="max_speed without the batch dimensions")
    bad = {"source": lambda self, u, x, t: torch.zeros(5, dtype=DT),
           "boundary_state": lambda self, name, u, n, x, t: torch.zeros(4, 1, 1, 1, 7, 1, dtype=DT),
           "max_speed": lambda self, u, n, x, t: torch.zeros(7, dtype=DT),
           "flux": lambda self, u, x, t: L.scalar_flux(u, x, t, self.b)[..., 0],
           "numerical_flux": lambda self, um, up, n, x, t: um[..., 0]}
    for method, fn in bad.items():
        law = _variant("Bad_" + method, **{method: fn}).from_space(V, L.SCALAR_B[:2], boundary=groups)
        with pytest.raises(ValueError, match=method):
            law.residual(U)
    # section 10, item 8: Python numbers where broadcasting is allowed, converted to the law's precision (12.3
    # and 1.3 are not float32 numbers: a conversion through float32 changes the residual by ~1e-9)
    num = _variant("NumberSource", source=lambda self, u, x, t: 12.3).from_space(V, L.SCALAR_B[:2], boundary=groups)
    ten = _variant("TensorSource", source=lambda self, u, x, t: torch.tensor([12.3], dtype=DT)).from_space(
        V, L.SCALAR_B[:2], boundary=groups)
    close(num.residual(U), ten.residual(U), rtol=1e-12, atol=1e-12, what="a source given as a Python number")
    num = _variant("NumberSpeed", max_speed=lambda self, u, n, x, t: 1.3).from_space(V, L.SCALAR_B[:2], boundary=groups)
    ten = _variant("TensorSpeed", max_speed=lambda self, u, n, x, t: torch.tensor(1.3, dtype=DT)).from_space(
        V, L.SCALAR_B[:2], boundary=groups)
    close(num.residual(U), ten.residual(U), rtol=1e-12, atol=1e-12, what="max_speed given as a Python number")


# catches (9 item 9, 10 item 9): a law that fails on a mesh without cells, calls fn in project there, or returns
# results of the wrong shapes: project gives [0, C] without calling fn; residual, rhs, mass [0, C]; integral and
# error zeros [C]; time_step inf
def test_a_mesh_without_cells():
    law = L.law_class("Scalar").from_space(api_space(R.empty_mesh(3), "DG", 2), L.SCALAR_B)

    def never(x):
        raise AssertionError("project called fn on a mesh without cells")
    out = law.project(never)
    assert tuple(out.shape) == (0, 1) and out.dtype == DT
    U = torch.zeros(0, 1, dtype=DT)
    for method in ("residual", "rhs", "volume_residual", "facet_residual", "mass", "mass_inverse"):
        assert tuple(getattr(law, method)(U).shape) == (0, 1), method
    close(law.integral(U), torch.zeros(1, dtype=DT), what="integral")
    close(law.error(U, lambda x: torch.zeros(tuple(x.shape[:-1]) + (1,), dtype=DT)), torch.zeros(1, dtype=DT),
          what="error")
    assert math.isinf(float(law.time_step(U)))


# catches (2.2, 9 item 5): t passed to the user functions as a Python number, detached, in another dtype,
# not converted when given as an int; t of the wrong type or shape accepted: every user function receives
# a 0-d tensor in the law's precision; a t that requires grad gives the derivative of the residual in t
# (a time-dependent source and exterior state), checked by finite differences; TypeError / ValueError
def test_time_argument():
    seen = []

    def source(self, u, x, t):
        seen.append(t)
        return torch.sin(x[..., :1]) * torch.cos(2 * t)
    law = _variant("TimeLaw", source=source).from_space(L.space("hand2c", 1), L.SCALAR_B[:2],
                                                         boundary=L.two_groups(L.space("hand2c", 1).mesh))
    U = L.random_state(law.space, 1, seed=120)
    for t in (0.3, 1, torch.tensor(0.3, dtype=torch.float32), torch.tensor(0.3, dtype=DT)):
        seen.clear()
        law.residual(U, t)
        assert seen and all(isinstance(s, torch.Tensor) and s.dim() == 0 and s.dtype == DT for s in seen), seen
    close(law.residual(U, 0.3), law.residual(U, torch.tensor(0.3, dtype=DT)), what="t number or tensor")
    close(law.residual(U, np.float64(0.3)), law.residual(U, 0.3), what="t a NumPy float (section 10, item 4)")
    close(law.residual(U, torch.tensor(1)), law.residual(U, 1.0), what="t an integer 0-d tensor (section 10, item 4)")
    t = torch.tensor(0.3, dtype=DT, requires_grad=True)
    w = torch.randn(law.n_dofs, 1, generator=gen(121), dtype=DT)
    g = torch.autograd.grad((w * law.rhs(U, t)).sum(), t)[0]
    eps = 1e-6
    fd = (float((w * law.rhs(U, 0.3 + eps)).sum()) - float((w * law.rhs(U, 0.3 - eps)).sum())) / (2 * eps)
    assert abs(float(g) - fd) < 1e-6 * max(1.0, abs(fd)) and abs(fd) > 1e-3, (float(g), fd)
    for bad in ("0.1", [0.1], None, 1j, True, False):     # section 10, item 4: bool and complex raise TypeError
        with pytest.raises(TypeError):
            law.residual(U, bad)
    for bad in (torch.tensor([0.1], dtype=DT), torch.zeros(2, 2, dtype=DT)):
        with pytest.raises(ValueError):
            law.residual(U, bad)


# catches (2.2, 9 item 6): missing methods detected from the data (only when facets or cells exist) or from
# instance attributes: residual / volume_residual raise NotImplementedError without flux; residual /
# facet_residual without numerical_flux and without max_speed; with a boundary group (also an empty one)
# without boundary_flux and boundary_state; also on a mesh without cells; an instance attribute does not
# count as an override
def test_missing_methods():
    def make(name, **methods):
        def maker(Base):
            return type(name, (Base,), dict({"components": 1}, **methods))
        return L.law_class(name, maker)
    flux = lambda self, u, x, t: u[..., None] * torch.ones(2, dtype=DT)  # noqa: E731
    speed = lambda self, u, n, x, t: torch.ones(u.shape[:-1], dtype=DT)  # noqa: E731
    state = lambda self, name, u, n, x, t: u  # noqa: E731
    NoFlux = make("NoFlux", max_speed=speed, boundary_state=state)
    NoSpeed = make("NoSpeed", flux=flux, boundary_state=state)
    NoBoundary = make("NoBoundary", flux=flux, max_speed=speed)
    for mesh_name in ("hand2", None):
        V = L.space(mesh_name, 1) if mesh_name else api_space(R.empty_mesh(2), "DG", 1)
        U = torch.zeros(V.n_dofs, 1, dtype=DT)
        law = NoFlux.from_space(V)
        for method in ("residual", "volume_residual", "rhs"):
            with pytest.raises(NotImplementedError):
                getattr(law, method)(U)
        law = NoSpeed.from_space(V)
        for method in ("residual", "facet_residual"):
            with pytest.raises(NotImplementedError):
                getattr(law, method)(U)
        law.max_speed = lambda u, n, x, t: torch.ones(u.shape[:-1], dtype=DT)       # an instance attribute
        with pytest.raises(NotImplementedError):
            law.facet_residual(U)
        with pytest.raises(NotImplementedError):
            law.time_step(U)
        groups = {"all": None} if mesh_name else {"empty": []}
        law = NoBoundary.from_space(V, boundary=groups)
        for method in ("residual", "facet_residual"):
            with pytest.raises(NotImplementedError):
                getattr(law, method)(U)
        if not mesh_name:
            NoBoundary.from_space(V).residual(U)                # no boundary facet, no group: nothing missing


# ======================================================================================
# construction errors, components, families
# ======================================================================================
# catches (2.2, 9 items 2, 3, 7): spaces that are not scalar, identity-mapped and discontinuous accepted
# (Lagrange, N1curl, RT), anything else than a FunctionSpace accepted; components that are not a positive
# int (0, -1, True, 1.5, None) accepted; a boundary that is not a mapping or has non-str keys accepted
# (TypeError); the selector errors of unit 3 (KeyError, TypeError, IndexError, ValueError for a wrong mask
# length, an interior facet, a repeated id); a boundary facet in no group or in two accepted (ValueError
# naming it); invalid quadrature orders
def test_construction_errors():
    Scalar = L.law_class("Scalar")
    mesh = L.mesh("small-tri")
    ent = mesh.entities
    b = L.SCALAR_B[:2]
    for family, degree in (("Lagrange", 1), ("N1curl", 1), ("RT", 1)):
        with pytest.raises(ValueError):
            Scalar.from_space(api_space(mesh, family, degree), b)
    with pytest.raises(ValueError):
        Scalar.from_space(mesh, b)
    V = L.space("small-tri", 1)
    for C in (0, -1, True, 1.5, None, "2"):
        Bad = type("BadComponents", (Scalar,), {"components": C})
        with pytest.raises(ValueError):
            Bad.from_space(V, b)
    bf = ent.boundary_facets.cpu()
    for boundary in ([("a", bf)], "boundary_part", bf):
        with pytest.raises(TypeError):
            Scalar.from_space(V, b, boundary=boundary)
    with pytest.raises(TypeError):
        Scalar.from_space(V, b, boundary={1: bf})
    errors = [(KeyError, {"a": "no such side set"}),
              (TypeError, {"a": bf.to(DT)}),
              (IndexError, {"a": torch.tensor([ent.n_facet])}),
              (IndexError, {"a": torch.tensor([-1])}),
              (ValueError, {"a": torch.zeros(ent.n_facet + 1, dtype=torch.bool)}),
              (ValueError, {"a": torch.cat([bf, ent.interior_facets.cpu()[:1]])}),
              (ValueError, {"a": torch.cat([bf, bf[:1]])}),
              (ValueError, {"a": bf[1:]}),
              (ValueError, {"a": bf, "b": bf[:1]})]
    for error, boundary in errors:
        with pytest.raises(error):
            Scalar.from_space(V, b, boundary=boundary)
    with pytest.raises(ValueError, match=str(int(bf[0]))):
        Scalar.from_space(V, b, boundary={"a": bf[1:]})
    with pytest.raises(ValueError, match=str(int(bf[2]))):
        Scalar.from_space(V, b, boundary={"a": bf, "b": bf[2:3]})
    for kw in ({"quadrature_order": 0}, {"quadrature_order": 1.5}, {"facet_quadrature_order": 0}):
        with pytest.raises(ValueError):
            Scalar.from_space(V, b, **kw)
    mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    mask[bf] = True
    law = Scalar.from_space(V, b, boundary={"part": "boundary_part", "rest": mask & ~mesh_side_mask(mesh), "none": []})
    assert list(law.boundary) == ["part", "rest", "none"] and law.boundary["none"].facets.numel() == 0


def mesh_side_mask(mesh):
    ent = mesh.entities
    mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    mask[ent.side_set_facets("boundary_part").cpu()] = True
    return mask


# catches (9 item 2): components read before n_components, n_components ignored, law.components set after
# __post_init__: a class attribute components gives that many; a class overriding n_components(space) gets
# its value whatever components says (also one set in a subclass); n_components results that are not
# positive ints raise ValueError
def test_n_components_and_components():
    Scalar = L.law_class("Scalar")
    V = L.space("hand2", 1)
    seen = []

    class Three(Scalar):
        components = 3

        def __post_init__(self, b):
            seen.append(self.components)
            super().__post_init__(b)

        def flux(self, u, x, t):
            return u[..., None] * torch.ones(2, dtype=DT)

    assert Three.from_space(V, L.SCALAR_B[:2]).components == 3 and seen == [3]

    class ByDimension(Three):
        components = 7

        @classmethod
        def n_components(cls, space):
            return space.dim + 2

    seen.clear()
    assert ByDimension.from_space(V, L.SCALAR_B[:2]).components == 4 and seen == [4]

    class Again(ByDimension):
        components = 5
    assert Again.from_space(V, L.SCALAR_B[:2]).components == 4
    Euler = G.dg("CompressibleEuler")
    assert Euler.n_components(V) == 4
    Sub = type("EulerSix", (Euler,), {"components": 6})
    assert Sub.from_space(V, conditions={"boundary": "wall"}).components == 4
    for bad in (0, True, 2.5, None):
        Bad = type("BadN", (Scalar,), {"n_components": classmethod(lambda cls, space, v=bad: v)})
        with pytest.raises(ValueError):
            Bad.from_space(V, L.SCALAR_B[:2])


class MeshFrameDG:
    """A scalar discontinuous family passed as an object, not named "DG": the nodal basis of
    Element.get_basis(p) (degree 0: the constant), like "DG" but a family of the test's own."""
    frame = "mesh"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"
    name = "verifier-dg-copy"

    def supports(self, cell, degree):
        return cell in (R.Triangle, R.Tetrahedron) and degree >= 0

    def dofs_per_entity(self, cell, degree):
        nb = R.lagrange_nodes(cell.dim, degree).shape[0]
        return (0,) * cell.dim + (nb,)

    def tabulate(self, cell, degree, points):
        val, grad = R.lagrange_basis(cell.dim, degree)(torch.as_tensor(points, dtype=DT))
        return {"value": val, "grad": grad}

    def dual(self, cell, degree):
        nodes = R.lagrange_nodes(cell.dim, degree)
        return [None] * cell.dim + [(nodes, torch.eye(nodes.shape[0], dtype=DT))]


class SortedFrameDG(MeshFrameDG):
    """The same in the sorted frame (all DOFs in the cell)."""
    frame = "sorted"
    name = "verifier-dg-sorted"


# catches (9 items 3, 13): a structural check that reads the family name ("DG" only) or requires a
# registered family or one frame: a custom family object with the structure of 2.2 is accepted in either
# frame; with the DG basis in the mesh frame its residual equals that of "DG"; in the sorted frame it is
# conservative (the sum of R over the DOFs is the boundary integral)
@pytest.mark.parametrize("name, p", [("hand2c", 1), ("small-tet", 2)])
def test_custom_discontinuous_family(name, p):
    from tensormesh.space import FunctionSpace
    mesh = L.mesh(name)
    D = mesh.entities.dim
    groups = L.two_groups(mesh)
    ref = L.scalar_law(name, p)
    W = FunctionSpace(mesh, MeshFrameDG(), p)
    law = L.law_class("Scalar").from_space(W, L.SCALAR_B[:D], boundary=groups)
    assert W.n_dofs == ref.n_dofs and torch.equal(W.cell_dofs, ref.space.cell_dofs)
    U = L.random_state(W, 1, seed=130)
    close(law.residual(U, 0.2), ref.residual(U, 0.2), what="a custom mesh-frame family")
    S = FunctionSpace(mesh, SortedFrameDG(), p)
    law = L.law_class("Scalar").from_space(S, L.SCALAR_B[:D], boundary=groups)
    U = L.random_state(S, 1, seed=131)
    r = law.residual(U, 0.2)
    assert tuple(r.shape) == (S.n_dofs, 1)
    I = law.integral(law.rhs(U, 0.2))
    close(r.sum(0), I, rtol=1e-10, atol=1e-10, what="sorted frame: sum of R = integral(rhs)")
