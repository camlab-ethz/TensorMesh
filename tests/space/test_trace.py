"""Tests of ``TraceEvaluator`` (``V.trace``): geometry, one-sided values, bases, errors.

Specification: the second half of section 3.4 of the foundation design (draft 5, with the
rulings added to 3.4), and sections 3.1 to 3.3 for the conventions it uses; from section 6 the
tests that need the trace evaluator: 9b (the RT half, and the 2-D N1curl half "from the trace
quantities"), 11 (first half), 12, 14 (trace parts), 17 and 18 (trace parts), 20, 21, 22a, 22
and 23, plus the facet arguments of 3.4 (any order, repeats, interior and boundary mixed, an
empty set) and its error cases. The state of the evaluator (casts, caches, the points buffer,
inference mode, devices, the sharing rule) is in test_trace_state.py.

Every expected value comes from ``_reference.py``: the facet's own nodes (points, canonical
tangents and normal, measure), my own geometry and mapped reference bases at the matching
points that I compute from facet_embed and EMBEDS, my own quadrature -- or, where section 6
asks for it, from V.tabulate, V.interpolate and the cell evaluator; never from the trace.

Skipped as a whole while tensormesh.space does not exist; every test skips with "feature not
implemented yet" while V.trace raises NotImplementedError (R.get_trace).
"""
import meshio
import pytest
import torch
import torch.nn as nn

from tensormesh import Mesh

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space
space = R.space
trace = R.get_trace
shuffled = R.shuffled
SIDES = ("minus", "plus")


def deriv(tr, V, u, side):
    return getattr(tr, V.derivative)(u, side)


def mesh_order(name):
    return R.facts(name)[1]


def side_cells(ent, facets, side):
    return ent.facet_cells.cpu()[facets, R.SIDE_INDEX[side]]


def two_traces(V, ent, seed, **kwargs):
    """[(facets, tr, sides)]: a trace over all facets in a random order with repeats (interior
    and boundary mixed: the minus side only) and one over the interior facets in a random order
    with repeats (both sides)."""
    out = []
    for facets, sides in ((shuffled(torch.arange(ent.n_facet), seed), ("minus",)),
                          (shuffled(ent.interior_facets, seed + 1), SIDES)):
        out.append((facets, trace(V, facets, **kwargs), sides))
    return out


def tabulator(V):
    return lambda xi, cells: V.tabulate(xi, cells)


def at(g, x):
    """g at the points x [..., D] (g takes [N, D])."""
    y = g(x.reshape(-1, x.shape[-1]))
    return y.reshape(tuple(x.shape[:-1]) + tuple(y.shape[1:]))


# ======================================================================================
# the object, its attributes, defaults and parameter names
# ======================================================================================
# catches: V.trace returning something other than a TraceEvaluator nn.Module, a trace that
# defines forward (3.4: neither evaluator does), attributes of 3.4 missing or of the wrong dtype
# or shape (facets long [F] as given, is_interior bool [F], x [F, Qf, D], FxW [F, Qf], normal
# [F, Qf, D], orientation [F] in the points dtype), a default quadrature order other than
# max(2, 2 k) (the facet rules of these orders have positive weights), the parameter names of 3.4 (facets, quadrature_order, side, index) not accepted as keywords, a
# per-call points= argument (3.4: there is none; x and FxW must belong to the values' geometry)
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tet10c", "RT", 1),
                                                  ("gen-tri6c", "Lagrange", 2), ("tet", "DG", 1)])
def test_trace_object_attributes_and_defaults(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, degree)
    facets = shuffled(ent.interior_facets, seed=1)
    tr = trace(V, facets)
    assert isinstance(tr, api("TraceEvaluator")) and isinstance(tr, nn.Module)
    assert type(tr).forward is nn.Module.forward, "3.4: a TraceEvaluator defines no forward"
    order = R.default_order(D, degree, facet=True)
    assert tr.quadrature_order == order == max(2, 2 * degree)
    F, Q = len(facets), len(R.facet_rule(D, order)[0])
    assert tr.facets.dtype == torch.long and torch.equal(tr.facets.cpu(), facets)
    assert tr.is_interior.dtype == torch.bool and tuple(tr.is_interior.shape) == (F,) and bool(tr.is_interior.all())
    for attr, shape in (("x", (F, Q, D)), ("FxW", (F, Q)), ("normal", (F, Q, D)), ("orientation", (F,))):
        t = getattr(tr, attr)
        assert t.dtype == DT and tuple(t.shape) == shape, "%s: %s %s, expected float64 %s" % (attr, t.dtype, tuple(t.shape), shape)
    close(tr.x, R.trace_geometry(mesh, facets, order)["x"], what="the default quadrature order is max(2, 2 k)")
    by_keyword = V.trace(facets=facets, quadrature_order=order)
    close(by_keyword.x, tr.x, what="V.trace(facets=..., quadrature_order=...)")
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(2), dtype=DT)
    close(tr.value(u, side="plus"), tr.value(u, "plus"), what="value(u, side=...)")
    close(getattr(tr, V.derivative)(u, side="minus"), deriv(tr, V, u, "minus"), what="derivative(u, side=...)")
    sel = torch.tensor([1, 0, 1])
    full = tr.basis("plus")
    for key, val in tr.basis(side="plus", index=sel).items():
        close(val, full[key][sel], what="basis(side=..., index=...) %s" % key)
    with pytest.raises(TypeError):            # 3.4: "There is no per-call points= argument"
        tr.value(u, "minus", points=mesh.points)


# ======================================================================================
# test 20: matching points, facet weights and measures
# ======================================================================================
# catches (test 20): points that do not match on the two sides -- reference coordinates in the
# cell's own local facet order (that of Transformation's facet tables) instead of
# EMBEDS[facet_embed], on one side or on both; straight chords on curved facets; a boundary
# facet's point mixed with an absent plus cell read with index -1 (the last cell): tr.x is
# F_K(xi_q) at the canonical parameters r_q of the facet rule (from the facet's own nodes), and
# tr.value(c, side) of the coordinate fields c of the mesh-order Lagrange space (whose DOFs are
# the mesh points) equals tr.x on both sides, straight and curved
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("order", [1, 2, 4])
def test_trace_points_match_on_both_sides(name, order):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "Lagrange", mesh_order(name))
    coords = mesh.points.detach().T.contiguous()                    # [D, n_points]: x, y(, z)
    for facets, tr, sides in two_traces(V, ent, seed=20 + order, quadrature_order=order):
        close(tr.x, R.trace_geometry(mesh, facets, order)["x"], what="tr.x, order %d" % order)
        for side in sides:
            close(tr.value(coords, side).permute(1, 2, 0), tr.x,
                  what="coordinate fields on the %s side, order %d" % (side, order))


# catches (test 20, 3.4 as amended: "FxW carries the sign of the quadrature weight"): facet weights
# without the reference-facet measure (Nanson's formula with a unit reference normal is short by
# sqrt(2) / sqrt(3) on the facet opposite local vertex 0), a straight-facet formula on curved
# facets, weights without w_q, of another rule, or made positive (|w_q|) for rules with negative
# weights (the triangle rules of degree 3 and 7): FxW = w_q |N_c(r_q)| (= w_q sqrt(det(J_f^T J_f)))
# pointwise with the sign of w_q, from the facet's own nodes; and sum FxW over a facet is its
# measure -- exactly on straight facets at every order (negative weights included), and on curved
# ones at order 16 to 1e-9 (the curvature changes the measure by more than 1e-5 on most facets)
@pytest.mark.parametrize("name", R.MAIN)
def test_facet_weights_and_measures(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "DG", 0)
    facets = shuffled(torch.arange(ent.n_facet), seed=3)
    measure = R.facet_measures(mesh)[facets]
    curved = R.is_curved(name)
    for order in (1, 2, 3, 4, 7, 16):
        w, _ = R.facet_rule(D, order)
        if D == 3 and order in (3, 7):
            assert bool((w < 0).any()), "control: the triangle rule of degree %d has a negative weight" % order
        tr = trace(V, facets, quadrature_order=order)
        close(tr.FxW, R.trace_geometry(mesh, facets, order)["FxW"], what="FxW = w_q |N_c|, order %d" % order)
        assert torch.equal(torch.sign(tr.FxW.detach().cpu()), torch.sign(w).expand(len(facets), -1)), \
            "FxW must carry the sign of w_q (order %d)" % order
        if not curved or order == 16:
            close(tr.FxW.sum(1), measure, rtol=1e-9 if curved else 1e-10, atol=1e-12,
                  what="sum FxW = facet measure, order %d" % order)


# ======================================================================================
# test 21: normals, orientation, divergence theorem
# ======================================================================================
# catches (test 21): normals that are inward for left-handed minus cells (a factor sign(det J_K),
# or N_c oriented by the parity of the cell permutation alone), normals taken from the plus cell,
# not unit, not normal to curved facets, and weights or normals that do not close a cell:
# tr.normal is +-N_c / |N_c| pointing out of the minus cell (outward on the boundary), and the
# sum over the facets of every cell of +-sum_q tr.normal FxW (+ where the cell is the minus side)
# vanishes, straight and curved
@pytest.mark.parametrize("name", R.MAIN)
def test_normals_point_out_of_the_minus_cell_and_close_every_cell(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "DG", 0)
    facets = shuffled(torch.arange(ent.n_facet), seed=4, repeats=0)
    tr = trace(V, facets)
    close(tr.normal, R.trace_geometry(mesh, facets, 2)["normal"], what="tr.normal out of the minus cell")
    close(tr.normal.norm(dim=-1), torch.ones(tr.FxW.shape, dtype=DT), what="|tr.normal| = 1")
    flux = torch.zeros(ent.n_facet, D, dtype=DT)
    flux[facets] = (tr.normal * tr.FxW[..., None]).sum(1).detach().cpu()
    cf, sign = R.cell_facet_signs(ent)
    per_cell = (flux[cf] * sign[..., None]).sum(1)
    close(per_cell, torch.zeros_like(per_cell), atol=1e-12 * float(R.facet_measures(mesh).max()),
          what="sum over the facets of each cell of the outward int n dS")


# catches (test 21): tr.orientation constant +1, of the opposite sign, read from the plus cell, or
# not in the points dtype: it equals sign(tr.normal . N_c) with my N_c from the facet's own nodes
# (a sign constant along the facet), and my reference; both values occur
@pytest.mark.parametrize("name", R.MAIN)
def test_orientation_is_the_sign_of_normal_dot_canonical_normal(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "N1curl", 1)
    facets = shuffled(torch.arange(ent.n_facet), seed=5)
    tr = trace(V, facets)
    ref = R.trace_geometry(mesh, facets, 2)
    o = tr.orientation
    assert o.dtype == R.points_buffer(tr, mesh).dtype, "3.4: the orientation is in the points dtype"
    s = torch.sign((tr.normal.detach().cpu() * ref["N"]).sum(-1))
    assert bool((s == s[:, :1]).all()), "sign(tr.normal . N_c) varies along a facet"
    close(o, s[:, 0], what="orientation = sign(tr.normal . N_c)")
    close(o, ref["orientation"], what="orientation, reference")
    assert set(o.cpu().tolist()) == {-1.0, 1.0}, "control: both orientations occur on the fixture"


# catches (test 21): tr.orientation (or the geometry) cached at construction and not recomputed
# after update_points: with points reflected through a coordinate plane every orientation flips
# (N_c is reflected and negated, the outward normal only reflected) and x, the normals and the
# weights follow the reflected geometry; update_points back restores them
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_orientation_flips_after_update_points_with_reflected_points(name):
    mesh = R.fresh(name)
    ent = mesh.entities
    D = ent.dim
    V = api("FunctionSpace")(mesh, family="RT", degree=1)
    facets = shuffled(torch.arange(ent.n_facet), seed=6)
    tr = trace(V, facets)
    before = tr.orientation.clone()
    _ = tr.x, tr.FxW, tr.normal
    P = torch.eye(D, dtype=DT)
    P[0, 0] = -1.0
    reflected = mesh.points.detach().clone() @ P.T
    tr.update_points(reflected)
    close(tr.orientation, -before, what="every orientation flips")
    ref = R.trace_geometry(mesh, facets, 2, points=reflected)
    for attr in ("orientation", "normal", "x", "FxW"):
        close(getattr(tr, attr), ref[attr], what="%s after the reflection" % attr)
    tr.update_points(mesh.points.detach().clone())
    close(tr.orientation, before, what="orientation after reflecting back")


def _per_cell_boundary_flux(ent, flux_minus, flux_plus):
    """sum over the facets of each cell of the flux out of it: the minus-side flux where the
    cell is the minus side, minus the plus-side flux where it is the plus side; [..., E]."""
    cf, sign = R.cell_facet_signs(ent)
    return torch.where(sign > 0, flux_minus[..., cf], -flux_plus[..., cf]).sum(-1)


def _one_sided_fluxes(ent, V, U, order, value_of):
    """(minus, plus) fluxes [..., n_facet] of value_of(tr, side) . tr.normal FxW, from a trace over
    all facets (minus) and one over the interior facets (plus), both in a random order."""
    out = []
    for facets, side in ((shuffled(torch.arange(ent.n_facet), seed=7, repeats=0), "minus"),
                         (shuffled(ent.interior_facets, seed=8, repeats=0), "plus")):
        tr = trace(V, facets, quadrature_order=order)
        f = ((value_of(tr, side) * tr.normal).sum(-1) * tr.FxW).sum(-1).detach().cpu()
        full = torch.zeros(f.shape[:-1] + (ent.n_facet,), dtype=f.dtype)
        full[..., facets] = f
        out.append(full)
    return out


# catches (test 21): one-sided RT values with |det J~| (their normal component then changes sign
# with det J~), normals or weights of the wrong sign or size, plus-side values gathered with the
# minus cell's DOFs or mapped with its Jacobian (both change the normal flux): for every cell,
# int_K div v (cell evaluator) equals the sum over its facets of int v_K . n_K (trace values of the
# side of K, n_K = +-tr.normal out of K), exactly on straight and curved cells (both integrands are
# constant in reference coordinates). It cannot catch a plus side that returns the minus side's
# values: the normal flux is continuous (test_dg_one_sided_* and test_one_sided_* catch that)
@pytest.mark.parametrize("name", R.MAIN)
def test_divergence_theorem_for_rt_fields(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "RT", 1)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(9), dtype=DT)
    ev = V.evaluator()
    inside = (ev.div(U) * ev.JxW).sum(-1).detach().cpu()
    fm, fp = _one_sided_fluxes(ent, V, U, 2, lambda tr, side: tr.value(U, side))
    close(_per_cell_boundary_flux(ent, fm, fp), inside, what="int_K div v = int_dK v . n")


# catches (test 21): for identity-mapped fields (P1 to P3 one-sided values), plus-side values
# gathered with the minus cell's DOFs, normals or weights of the wrong sign or size: for random
# Lagrange vector fields v = (u_1, ..., u_D), int_K div v (cell evaluator, sum_i of the gradients)
# equals the boundary flux from the trace values, with rules of order degree + 2, exact for both
# integrands also on curved cells. It cannot catch a plus side that returns the minus side's
# values (the fields are continuous) or a plus-side Jacobian error (identity-mapped values do not
# use it); test_dg_one_sided_* and test_one_sided_* catch those
@pytest.mark.parametrize("name, degree", [("tri", 1), ("tri", 2), ("gen-tri", 3), ("tri6c", 2), ("gen-tri6c", 1),
                                          ("tet", 2), ("tet10c", 2), ("gen-tet10c", 1)])
def test_divergence_theorem_for_lagrange_vector_fields(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "Lagrange", degree)
    order = degree + 2
    U = torch.randn(D, V.n_dofs, generator=torch.Generator().manual_seed(10), dtype=DT)
    ev = V.evaluator(quadrature_order=order)
    G = ev.grad(U)                                                  # [D, E, Q, D]
    inside = (sum(G[i, ..., i] for i in range(D)) * ev.JxW).sum(-1).detach().cpu()
    fm, fp = _one_sided_fluxes(ent, V, U, order, lambda tr, side: tr.value(U, side).permute(1, 2, 0))
    close(_per_cell_boundary_flux(ent, fm, fp), inside, what="int_K div v = int_dK v . n (Lagrange P%d)" % degree)


# ======================================================================================
# tests 11, 12, 14: continuity across interior facets, from the two sides of the trace
# ======================================================================================
# catches (test 11, first half): tangential traces of N1curl that jump -- per-cell orientation,
# matching points in different orders on the two sides, the plus side mapped with the minus
# cell's Jacobian, a transposed or straight Jacobian on curved cells: on every interior facet
# (listed in a random order with repeats) the components of tr.value(u, "minus") and
# tr.value(u, "plus") along my canonical tangents agree, and so does (I - n n^T) v, n = tr.normal
@pytest.mark.parametrize("name", R.MAIN)
def test_n1curl_tangential_continuity_through_the_trace(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "N1curl", 1)
    facets = shuffled(ent.interior_facets, seed=11)
    tr = trace(V, facets)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(12), dtype=DT)
    vm, vp = tr.value(U, "minus"), tr.value(U, "plus")
    for i, t in enumerate(R.trace_geometry(mesh, facets, 2)["tangents"]):
        close((vm * t).sum(-1), (vp * t).sum(-1), what="tangential component %d" % i)
    n = tr.normal

    def tangential(v):
        return v - (v * n).sum(-1, keepdim=True) * n
    close(tangential(vm), tangential(vp), what="(I - n n^T) v")


# catches (test 12): normal traces of RT that jump -- the outward-normal RT convention, |det J~|
# instead of det J~, flat normals or straight Jacobians on curved facets, points in different
# orders on the two sides: (tr.value(u, "minus") - tr.value(u, "plus")) . tr.normal vanishes on
# every interior facet (and . N_c from the facet's own nodes)
@pytest.mark.parametrize("name", R.MAIN)
def test_rt_normal_continuity_through_the_trace(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "RT", 1)
    facets = shuffled(ent.interior_facets, seed=13)
    tr = trace(V, facets)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(14), dtype=DT)
    vm, vp = tr.value(U, "minus"), tr.value(U, "plus")
    n = tr.normal
    close((vm * n).sum(-1), (vp * n).sum(-1), what="normal component (tr.normal)")
    N = R.trace_geometry(mesh, facets, 2)["N"]
    close((vm * N).sum(-1), (vp * N).sum(-1), what="normal component (N_c)")


CUSTOM_MESHES = ["tri", "gen-tri", "tri6c", "tet", "gen-tet", "tet10c"]


# catches (test 14): the identity map in the sorted frame done wrong in the trace -- sorted-frame
# tables indexed by facet_embed instead of facet_sorted_local (review round 1, finding 1), eta at
# sigma(xi) or xi, a gradient without D sigma^{-T} or with the transposed Jacobian; edge DOFs under
# reversal and face DOFs under every orientation: on straight meshes the interpolants of degree-4
# polynomials are exact in tr.value and tr.grad on both sides (all facets on the minus side), and
# on straight and curved meshes tr.value agrees from both sides of every interior facet
@pytest.mark.parametrize("name", CUSTOM_MESHES)
def test_custom_family_traces(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, R.register_custom(), 4)
    order = 4
    loose = dict(atol=1e-9)
    if not R.is_curved(name):
        p = R.Polynomial(D, 4, seed=15)
        u = V.interpolate(p)
        for facets, tr, sides in two_traces(V, ent, seed=16, quadrature_order=order):
            x = R.trace_geometry(mesh, facets, order)["x"]
            for side in sides:
                close(tr.value(u, side), at(p, x), what="degree-4 value, %s side" % side, **loose)
                close(tr.grad(u, side), at(p.grad, x), what="degree-4 gradient, %s side" % side, **loose)
    facets = shuffled(ent.interior_facets, seed=17)
    tr = trace(V, facets, quadrature_order=order)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(18), dtype=DT)
    close(tr.value(U, "minus"), tr.value(U, "plus"), what="degree-4 trace from both sides", **loose)


# ======================================================================================
# test 22a: one-sided traces of fields that jump
# ======================================================================================
# catches (test 22a): the plus side evaluated with the minus cell's data (cell, DOFs, embedding,
# Jacobian), the two sides swapped, boundary facets read from a wrong cell: DG of degrees 1 and 2
# with DOFs set cell by cell from different polynomials (through the nodal property) -- tr.value
# and tr.grad on each side are the polynomial of the cell on that side (physical polynomials at
# tr.x on straight meshes; on curved ones polynomials of the reference coordinates, at my
# matching points, with the gradient J_K^{-T} grad p)
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("degree", [1, 2])
def test_dg_one_sided_traces_of_jumping_fields(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "DG", degree)
    curved = R.is_curved(name)
    polys = R.CellPolynomials(D, degree, ent.n_cell, seed=300 + degree)
    u = R.dg_dofs(mesh, degree, polys, V.cell_dofs, V.n_dofs, reference=curved)
    order = 3
    _, r = R.facet_rule(D, order)
    geom = R.Geometry(mesh)
    for facets, tr, sides in two_traces(V, ent, seed=31, quadrature_order=order):
        x = R.trace_geometry(mesh, facets, order)["x"]
        for side in sides:
            cells = side_cells(ent, facets, side)
            if curved:
                xi = R.facet_xi(D, ent.facet_embed.cpu()[facets, R.SIDE_INDEX[side]], r)
                val, g_ref = polys(cells, xi)
                _, J = geom.map(xi, cells)
                grad = torch.einsum("fqji,fqj->fqi", torch.linalg.inv(J), g_ref)
            else:
                val, grad = polys(cells, x)
            close(tr.value(u, side), val, what="DG%d value, %s side" % (degree, side))
            close(tr.grad(u, side), grad, what="DG%d gradient, %s side" % (degree, side))


# catches (test 22a): for random P1, N1curl and RT fields, a one-sided value that is right only in
# its continuous component (the plus side with the minus cell's data, its Jacobian or its DOFs):
# the full one-sided value and derivative equal the cell-wise field of the cell on that side,
# reconstructed from V.tabulate of that cell at my matching points, on both sides; boundary facets
# on the minus side
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("family", ["Lagrange", "N1curl", "RT"])
def test_one_sided_traces_equal_the_cell_fields(name, family):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, 1)
    der = V.derivative
    U = torch.randn(2, V.n_dofs, generator=torch.Generator().manual_seed(41), dtype=DT)
    _, r = R.facet_rule(D, 2)
    for facets, tr, sides in two_traces(V, ent, seed=42):
        for side in sides:
            cd = V.cell_dofs[side_cells(ent, facets, side)]
            tab = R.side_tables(mesh, tabulator(V), facets, side, r, keys=("value", der))
            close(tr.value(U, side), R.contract(tab["value"], U, cd), what="%s value, %s side" % (family, side))
            close(deriv(tr, V, U, side), R.contract(tab[der], U, cd), what="%s %s, %s side" % (family, der, side))


# ======================================================================================
# test 22: derivatives on the facets
# ======================================================================================
# catches (test 22): a transposed Jacobian in tr.grad (the fixtures are sheared and rotated), a
# gradient of the other cell or at other points: for Lagrange spaces (mesh order and other
# degrees) on straight meshes, the interpolant of a polynomial of the space's degree has the
# exact value and gradient on both sides, at tr.x
@pytest.mark.parametrize("name, degree", [("tri", 1), ("tri", 2), ("tri", 3), ("gen-tri", 3), ("tri10", 3),
                                          ("tet", 1), ("tet", 2), ("gen-tet", 2)])
def test_lagrange_trace_gradients_are_exact(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "Lagrange", degree)
    p = R.Polynomial(ent.dim, degree, seed=50 + degree)
    u = V.interpolate(p)
    for facets, tr, sides in two_traces(V, ent, seed=51, quadrature_order=3):
        x = R.trace_geometry(mesh, facets, 3)["x"]
        for side in sides:
            close(tr.value(u, side), at(p, x), what="P%d value, %s side" % (degree, side))
            close(tr.grad(u, side), at(p.grad, x), what="P%d gradient, %s side" % (degree, side))


# catches (test 22): a P1 gradient of the wrong cell or with the wrong map on one side (straight
# and curved): the tangential derivatives along my canonical tangents agree from both sides of
# every interior facet; control: the normal derivative jumps (else the two sides could be one)
@pytest.mark.parametrize("name", R.MAIN)
def test_p1_tangential_gradient_is_continuous(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "Lagrange", 1)
    facets = shuffled(ent.interior_facets, seed=52)
    tr = trace(V, facets)
    U = torch.randn(2, V.n_dofs, generator=torch.Generator().manual_seed(53), dtype=DT)
    gm, gp = tr.grad(U, "minus"), tr.grad(U, "plus")
    for i, t in enumerate(R.trace_geometry(mesh, facets, 2)["tangents"]):
        close((gm * t).sum(-1), (gp * t).sum(-1), what="tangential derivative %d" % i)
    jump = ((gm - gp) * tr.normal).sum(-1).abs()
    assert float((jump > 1e-6 * float(gm.abs().max())).double().mean()) > 0.5, \
        "the normal derivative of a random P1 field must jump: the two sides look identical"


# catches (test 22): tr.curl / tr.div of the wrong cell, with |det| or a transposed Jacobian, or
# without the 1 / det J~ factor: for lowest-order fields they equal ev.curl / ev.div of the cell on
# that side (cell-wise constant on straight meshes) and, on curved meshes, the field of that cell
# from V.tabulate at my matching points
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("family", ["N1curl", "RT"])
def test_trace_curl_and_div_of_lowest_order_fields(name, family):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, 1)
    der = V.derivative
    U = torch.randn(2, V.n_dofs, generator=torch.Generator().manual_seed(61), dtype=DT)
    cellwise = getattr(V.evaluator(), der)(U).detach().cpu()        # [2, E, Q, ...]
    _, r = R.facet_rule(D, 2)
    for facets, tr, sides in two_traces(V, ent, seed=62):
        for side in sides:
            got = deriv(tr, V, U, side)
            cells = side_cells(ent, facets, side)
            if R.is_curved(name):
                tab = R.side_tables(mesh, tabulator(V), facets, side, r, keys=(der,))
                expected = R.contract(tab[der], U, V.cell_dofs[cells])
            else:
                expected = cellwise[:, cells, :1].expand(tuple(got.shape))
            close(got, expected, what="tr.%s, %s side" % (der, side))


# ======================================================================================
# test 23: tr.basis
# ======================================================================================
BASIS_CASES = [  # (name, family, degree, quadrature order); Qf = nb where marked
    ("tri", "Lagrange", 1, 4),         # Qf = nb = 3: a swapped (Qf, nb) axis order keeps the shape
    ("tri6c", "N1curl", 1, 4),         # Qf = nb = 3
    ("tri6c", "RT", 1, 2), ("gen-tri6c", "DG", 2, 2), ("tri", "Lagrange", 3, 2),
    ("tet", "RT", 1, 3),               # Qf = nb = 4
    ("tet10c", "Lagrange", 1, 3),      # Qf = nb = 4
    ("tet10c", "N1curl", 1, 2), ("tet10c", "Lagrange", 2, 2), ("gen-tet", "DG", 1, 2),
    ("tri6c", "custom", 4, 2), ("tet10c", "custom", 4, 2),
]
SQUARE = {("tri", "Lagrange", 1, 4), ("tri6c", "N1curl", 1, 4), ("tet", "RT", 1, 3), ("tet10c", "Lagrange", 1, 3)}


# catches (test 23): tr.basis with the wrong keys or shapes, a wrong axis order (also where
# Qf = nb, so that the shape does not show it), a missing map (reference tables: no J~^{-T},
# J~ / det J~ or J_K^{-T}), the plus side's tables from the minus cell; tr.value / the derivative
# that are not the contraction of tr.basis(side) with u gathered through tr.cell_dofs(side) (which
# must be V.cell_dofs of the cell on that side); tr.basis(side, index) that is not the rows of the
# positions in index (slices, an index tensor with repeats; the facets are in a random order, so
# positions are not facet ids)
@pytest.mark.parametrize("name, family, degree, order", BASIS_CASES)
def test_trace_basis_shapes_contraction_and_rows(name, family, degree, order):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, R.register_custom() if family == "custom" else family, degree)
    der = V.derivative
    facets = shuffled(ent.interior_facets, seed=71)
    tr = trace(V, facets, quadrature_order=order)
    F, Q = len(facets), len(R.facet_rule(D, order)[0])
    if (name, family, degree, order) in SQUARE:
        assert Q == V.nb, "control: Qf = nb in this case"
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(72), dtype=DT)
    vs, ds = R.value_shape(family, D), R.derivative_shape(family, D)
    tol = dict(atol=1e-9) if family == "custom" else {}
    for side in SIDES:
        b = tr.basis(side)
        assert set(b) == {"value", der}, sorted(b)
        assert tuple(b["value"].shape) == (F, Q, V.nb) + vs, tuple(b["value"].shape)
        assert tuple(b[der].shape) == (F, Q, V.nb) + ds, tuple(b[der].shape)
        ref, cells = R.trace_basis(mesh, family, degree, facets, side, order, custom=R.CUSTOM)
        for key in ("value", der):
            close(b[key], ref[key], what="tr.basis(%r)[%r], the mapped basis" % (side, key), **tol)
        cd = tr.cell_dofs(side)
        assert torch.equal(cd.cpu(), V.cell_dofs[cells]), "tr.cell_dofs(%r) is not V.cell_dofs of that side" % side
        coeff = u.to(cd.device)[cd].to(b["value"].device)
        close(tr.value(u, side), torch.einsum("fqn...,fn->fq...", b["value"], coeff),
              what="value = basis . u[tr.cell_dofs], %s side" % side, **tol)
        close(deriv(tr, V, u, side), torch.einsum("fqn...,fn->fq...", b[der], coeff),
              what="derivative = basis . u[tr.cell_dofs], %s side" % side, **tol)
        for index in (slice(2, 7), slice(None, None, 3), torch.tensor([5, 0, 3, 3, F - 1])):
            part = tr.basis(side, index)
            for key in ("value", der):
                close(part[key], b[key][index], what="basis(%r, %s)[%r]" % (side, index, key))


# catches (3.4 as amended: tr.cells(side), tr.cell_dofs(side)): cells or DOFs of the other side, of
# sorted or de-duplicated facets instead of the given ones, of another dtype or shape, not on the
# evaluator's device, or no ValueError for the plus side of a trace with a boundary facet or for an
# invalid side: tr.cells(side) = facet_cells[facets, side] and tr.cell_dofs(side) = V.cell_dofs of
# those cells, in the order of the given facets with their repeats
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tri6c", "Lagrange", 2), ("gen-tri", "RT", 1),
                                                  ("tet", "RT", 1), ("tet10c", "DG", 1), ("gen-tet", "Lagrange", 1)])
def test_trace_cells_and_cell_dofs(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, family, degree)
    for facets, tr, sides in two_traces(V, ent, seed=73):
        device = R.points_buffer(tr, mesh).device
        F = len(facets)
        for side in sides:
            cells, cd = tr.cells(side), tr.cell_dofs(side)
            expected = side_cells(ent, facets, side)
            assert cells.dtype == torch.long and tuple(cells.shape) == (F,) and cells.device == device
            assert torch.equal(cells.cpu(), expected), "tr.cells(%r)" % side
            assert cd.dtype == torch.long and tuple(cd.shape) == (F, V.nb) and cd.device == device
            assert torch.equal(cd.cpu(), V.cell_dofs[expected]), "tr.cell_dofs(%r)" % side
        if sides == ("minus",):
            for what, call in (("cells", lambda: tr.cells("plus")), ("cell_dofs", lambda: tr.cell_dofs("plus"))):
                with pytest.raises(ValueError):
                    call()
                    pytest.fail("tr.%s('plus') of a trace with boundary facets did not raise" % what)
        for bad in ("Plus", "", None, 0):
            for call in (lambda: tr.cells(bad), lambda: tr.cell_dofs(bad)):
                with pytest.raises(ValueError):
                    call()


# catches (3.4 as amended: tr.cell_dofs "for scattering"): local functions and DOFs that do not
# correspond (another order of the local functions, the other side's DOFs, positions instead of
# repeats): scattering w-weighted tr.basis(side) through tr.cell_dofs(side) with index_add -- an
# assembled vector -- equals the gradient with respect to u of sum w tr.value(u, side) (autograd),
# for values and derivatives, on both sides of interior facets listed with repeats
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("gen-tri6c", "RT", 1), ("tri", "Lagrange", 2),
                                                  ("tet10c", "RT", 1), ("tet", "N1curl", 1), ("tet10c", "DG", 1)])
def test_scattering_the_trace_basis_through_cell_dofs(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    der = V.derivative
    tr = trace(V, shuffled(ent.interior_facets, seed=74, repeats=4))
    gen = torch.Generator().manual_seed(75)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    for side in SIDES:
        b, cd = tr.basis(side), tr.cell_dofs(side)
        for key, values_of in (("value", lambda v: tr.value(v, side)), (der, lambda v: deriv(tr, V, v, side))):
            w = torch.randn(values_of(u).shape, generator=gen, dtype=DT)
            local = torch.einsum("fqn...,fq...->fn", b[key].detach().cpu(), w)
            assembled = torch.zeros(V.n_dofs, dtype=DT).index_add_(0, cd.cpu().reshape(-1), local.reshape(-1))
            ur = u.clone().requires_grad_(True)
            (w.to(b[key].device) * values_of(ur)).sum().backward()
            close(assembled, ur.grad, what="scattered tr.basis(%r)[%r] vs d/du sum w %s" % (side, key, key))


# catches (3.4 as amended: basis(..., derivative=False) for both evaluators): the derivative table
# returned anyway, or a value table that differs from the default call's, with and without index
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "Lagrange", 2),
                                                  ("tri", "DG", 1)])
def test_basis_without_the_derivative(kind, name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    if kind == "trace":
        obj, sides = trace(V, shuffled(ent.interior_facets, seed=76)), SIDES
    else:
        obj, sides = V.evaluator(), (None,)

    def basis(side, *args, **kwargs):
        return obj.basis(*args, **kwargs) if side is None else obj.basis(side, *args, **kwargs)
    for side in sides:
        for index in (None, slice(1, 4), torch.tensor([2, 0, 2])):
            full = basis(side, index)
            only = basis(side, index, derivative=False)
            assert set(only) == {"value"}, "derivative=False returned %s" % sorted(only)
            close(only["value"], full["value"], what="value table with derivative=False, index %s" % (index,))
            again = basis(side, index=index, derivative=True)
            assert set(again) == {"value", V.derivative}


ERROR_CASES = [("tri", "N1curl", 1), ("tri6c", "Lagrange", 2), ("tet", "RT", 1), ("tet10c", "DG", 1),
               ("gen-tet", "N1curl", 1)]


# catches (test 23, 3.4): a trace over interior and boundary facets mixed that fails on the minus
# side, or whose plus side does not raise ValueError but reads the absent cell (index -1 is the last
# cell in PyTorch): value, derivative and basis of the plus side raise; is_interior per position
@pytest.mark.parametrize("name, family, degree", ERROR_CASES)
def test_mixed_traces_work_on_the_minus_side_and_raise_on_the_plus_side(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, family, degree)
    der = V.derivative
    facets = shuffled(torch.arange(ent.n_facet), seed=81)
    tr = trace(V, facets)
    interior = ent.facet_cells.cpu()[facets, 1] >= 0
    assert bool(interior.any()) and bool((~interior).any()), "control: a mixed facet list"
    assert torch.equal(tr.is_interior.cpu(), interior)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(82), dtype=DT)
    ref, cells = R.trace_basis(mesh, family, degree, facets, "minus", R.default_order(ent.dim, degree, facet=True))
    close(tr.value(u, "minus"), R.contract(ref["value"], u, V.cell_dofs[cells]), what="minus value, mixed facets")
    close(deriv(tr, V, u, "minus"), R.contract(ref[der], u, V.cell_dofs[cells]), what="minus derivative, mixed facets")
    for key, val in tr.basis("minus").items():
        close(val, ref[key], what="minus basis %s, mixed facets" % key)
    for what, call in (("value", lambda: tr.value(u, "plus")), ("derivative", lambda: deriv(tr, V, u, "plus")),
                       ("basis", lambda: tr.basis("plus"))):
        with pytest.raises(ValueError):
            call()
            pytest.fail("plus side %s of a trace with boundary facets did not raise" % what)


# catches (3.4, literal reading of "side='plus' raises ValueError if tr contains a boundary
# facet"): tr.basis("plus", index) of a mixed trace accepted because the selected positions are
# interior ones. A separate test: an implementation that checks only the selected rows is wrong
# by the letter of 3.4 but reads no -1 table
@pytest.mark.parametrize("name, family, degree", ERROR_CASES[:3])
def test_plus_basis_of_interior_positions_of_a_mixed_trace_raises(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    facets = shuffled(torch.arange(ent.n_facet), seed=85)
    tr = trace(V, facets)
    only_interior = torch.nonzero(ent.facet_cells.cpu()[facets, 1] >= 0).reshape(-1)
    with pytest.raises(ValueError):
        tr.basis("plus", only_interior)


# catches (test 23, 3.4): a side other than "minus" / "plus" accepted (a misspelling, another
# case, an index, None), or rejected with another error type; a derivative the family does not
# have that does not raise ValueError on either side, or the one it has that is missing
@pytest.mark.parametrize("name, family, degree", ERROR_CASES)
def test_invalid_sides_and_missing_derivatives_raise(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    tr = trace(V, shuffled(ent.interior_facets, seed=83))
    u = torch.zeros(V.n_dofs, dtype=DT)
    for bad in ("Minus", "PLUS", "left", "", "minus ", "both", None, 0, 1):
        for what, call in (("value", lambda: tr.value(u, bad)), ("derivative", lambda: deriv(tr, V, u, bad)),
                           ("basis", lambda: tr.basis(bad))):
            with pytest.raises(ValueError):
                call()
                pytest.fail("%s accepted side %r" % (what, bad))
    for d in ("grad", "curl", "div"):
        for side in SIDES:
            if d == V.derivative:
                getattr(tr, d)(u, side)
            else:
                with pytest.raises(ValueError):
                    getattr(tr, d)(u, side)


# catches (3.4): positions of tr.basis out of range accepted or wrapped around (negative ones
# included: IndexError), boolean or floating indices accepted as masks or truncated, also when
# they are empty -- the dtype decides (TypeError)
@pytest.mark.parametrize("name, family, degree", ERROR_CASES)
def test_trace_basis_index_errors(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    tr = trace(V, shuffled(ent.interior_facets, seed=84))
    F = tr.facets.shape[0]
    for side in SIDES:
        for bad in ([F], [0, -1], [-F - 1], [3, F + 10]):
            with pytest.raises(IndexError):
                tr.basis(side, torch.tensor(bad, dtype=torch.long))
        for bad in (torch.ones(F, dtype=torch.bool), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0], dtype=DT),
                    torch.zeros(0, dtype=torch.bool), torch.zeros(0), torch.zeros(0, dtype=DT)):
            with pytest.raises(TypeError):
                tr.basis(side, bad)
                pytest.fail("basis(%r, %s %s) accepted" % (side, bad.dtype, tuple(bad.shape)))


# catches (3.4): update_points of a trace accepting integer, boolean or complex points (TypeError:
# not a floating tensor) or points of the wrong shape (ValueError: another number of points or of
# coordinates, flattened, batched)
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_trace_update_points_errors(name, family):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=1)
    tr = trace(V, mesh.entities.interior_facets.cpu())
    p = mesh.points.detach().clone()
    for bad in (p.long(), p > 0, p.to(torch.complex128), p.to(torch.complex64)):
        with pytest.raises(TypeError):
            tr.update_points(bad)
            pytest.fail("update_points accepted %s points" % bad.dtype)
    for bad in (p[:-1], p[:, :-1], torch.cat([p, p[:, :1]], 1), p.reshape(-1), p[None]):
        with pytest.raises(ValueError):
            tr.update_points(bad)


# catches: a quadrature order of V.trace that is not a positive integer accepted (0, a negative
# one, a float) instead of raising ValueError, as get_quadrature does
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_trace_rejects_invalid_quadrature_orders(name):
    ent = R.fixture(name).entities
    V = space(name, "RT", 1)
    facets = ent.interior_facets.cpu()[:3]
    trace(V, facets)                                                # the feature exists
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            V.trace(facets, quadrature_order=bad)
            pytest.fail("quadrature_order=%r accepted" % (bad,))


# catches (reading, by the rule of 3.3 for the degree: "a bool counts as not an integer"):
# quadrature_order=True taken as 1. The quadrature module rejects bools, but Element.get_quadrature
# is an lru_cache: True == 1 with the same hash, so once order 1 is cached, get_quadrature(True)
# returns the cached rule without reaching the check -- an implementation must validate the order
# itself. Order 1 is used first here, so the cache is filled
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_trace_rejects_a_bool_quadrature_order(name):
    ent = R.fixture(name).entities
    V = space(name, "RT", 1)
    facets = ent.interior_facets.cpu()[:3]
    trace(V, facets, quadrature_order=1)
    R.facet_element(ent.dim).get_quadrature(1, DT)
    for bad in (True, False):
        with pytest.raises(ValueError):
            V.trace(facets, quadrature_order=bad)
            pytest.fail("quadrature_order=%r accepted" % (bad,))


# catches (3.4: u is [..., n_dofs]): u whose last dimension is not n_dofs (one DOF short or too
# many, the DOF axis first, a scalar) accepted -- gathered silently or wrapped -- instead of
# raising ValueError, on both sides, for the value and the derivative
@pytest.mark.parametrize("name, family, degree", ERROR_CASES)
def test_trace_rejects_u_of_a_wrong_shape(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    tr = trace(V, shuffled(ent.interior_facets, seed=86))
    n = V.n_dofs
    assert n > 3, "control"
    for bad in (torch.zeros(n - 1, dtype=DT), torch.zeros(n + 1, dtype=DT), torch.zeros(n, 3, dtype=DT),
                torch.zeros((), dtype=DT), torch.zeros(2, n + 3, dtype=DT)):
        for side in SIDES:
            for what, call in (("value", lambda: tr.value(bad, side)), ("derivative", lambda: deriv(tr, V, bad, side))):
                with pytest.raises(ValueError):
                    call()
                    pytest.fail("%s accepted u of shape %s" % (what, tuple(bad.shape)))


# ======================================================================================
# test 17: batches and complex DOF vectors
# ======================================================================================
# catches (test 17): leading batch dimensions of u mishandled (broadcast against the facets, one
# batch dimension only), complex u whose imaginary part is dropped or mixed in, on both sides
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tri", "RT", 1), ("tri6c", "Lagrange", 2),
                                                  ("tet10c", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "DG", 1)])
def test_trace_batched_and_complex_dofs(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    tr = trace(V, shuffled(ent.interior_facets, seed=91))
    u = torch.randn(2, 3, V.n_dofs, generator=torch.Generator().manual_seed(92), dtype=DT)
    for side in SIDES:
        val, der = tr.value(u, side), deriv(tr, V, u, side)
        assert tuple(val.shape) == (2, 3) + tuple(tr.value(u[1, 2], side).shape)
        assert tuple(der.shape) == (2, 3) + tuple(deriv(tr, V, u[1, 2], side).shape)
        for i in range(2):
            for j in range(3):
                close(val[i, j], tr.value(u[i, j], side), what="batched value [%d, %d], %s" % (i, j, side))
                close(der[i, j], deriv(tr, V, u[i, j], side), what="batched derivative [%d, %d], %s" % (i, j, side))
        uc = u[0, 0] + 1j * u[1, 1]
        vc = tr.value(uc, side)
        assert vc.dtype == torch.complex128
        close(vc, tr.value(u[0, 0], side) + 1j * tr.value(u[1, 1], side), what="complex value, %s" % side)
        close(deriv(tr, V, uc, side), deriv(tr, V, u[0, 0], side) + 1j * deriv(tr, V, u[1, 1], side),
              what="complex derivative, %s" % side)
        ub = u[0] + 1j * u[1]
        close(tr.value(ub, side), tr.value(u[0], side) + 1j * tr.value(u[1], side), what="batched complex, %s" % side)


# ======================================================================================
# test 18: derivatives with respect to u and to the points
# ======================================================================================
FD_CASES = [(n, f) for n in ("small-tri", "small-tri6c", "small-tet", "small-tet10c") for f in ("N1curl", "RT", "Lagrange")]


def _fd_space(name, family):
    """A fresh mesh and space (update_points must never reach the cached fixtures)."""
    mesh = R.fresh(name)
    degree = mesh_order(name) if family == "Lagrange" else 1
    return mesh, api("FunctionSpace")(mesh, family=family, degree=degree), degree


# catches (test 18): wrong or missing derivatives of tr.value (both sides), the derivative, tr.FxW,
# tr.normal and tr.x with respect to the points (geometry cached across update_points, detached
# Jacobians, determinants or normalisations) and with respect to u, against central differences
# along random directions
@pytest.mark.parametrize("name, family", FD_CASES)
def test_trace_gradients_match_finite_differences(name, family):
    mesh, V, _ = _fd_space(name, family)
    ent = mesh.entities
    gen = torch.Generator().manual_seed(181)
    tr_all = trace(V, shuffled(torch.arange(ent.n_facet), seed=182))
    tr_int = trace(V, shuffled(ent.interior_facets, seed=183))
    p0 = mesh.points.detach().clone()
    u0 = torch.randn(V.n_dofs, generator=gen, dtype=DT)

    def parts(u):
        return [tr_all.value(u, "minus"), deriv(tr_all, V, u, "minus"), tr_int.value(u, "plus"),
                deriv(tr_int, V, u, "plus"), tr_all.FxW, tr_all.normal, tr_all.x]
    weights = [torch.randn(t.shape, generator=gen, dtype=DT) for t in parts(u0)]

    def loss(u, p):
        tr_all.update_points(p)
        tr_int.update_points(p)
        return sum((w * t).sum() for w, t in zip(weights, parts(u)))
    p = p0.clone().requires_grad_(True)
    u = u0.clone().requires_grad_(True)
    L0 = loss(u, p)
    gp, gu = torch.autograd.grad(L0, (p, u))
    h = 1e-6
    for _ in range(3):
        dp = torch.randn(p0.shape, generator=gen, dtype=DT)
        du = torch.randn(u0.shape, generator=gen, dtype=DT)
        with torch.no_grad():
            fd_p = (loss(u0, p0 + h * dp) - loss(u0, p0 - h * dp)) / (2 * h)
            fd_u = (loss(u0 + h * du, p0) - loss(u0 - h * du, p0)) / (2 * h)
        for fd, ad, what in ((fd_p, (gp * dp).sum(), "points"), (fd_u, (gu * du).sum(), "u")):
            tol = 1e-6 * max(abs(float(fd)), abs(float(ad))) + 1e-7 * (abs(float(L0)) + 1)
            assert abs(float(fd) - float(ad)) <= tol, "d/d%s: autograd %.12e, finite differences %.12e" % (what, ad, fd)


# catches (test 18): geometry cached while the points require grad, so that a second backward
# through a new expression fails ("backward through the graph a second time") or differs
@pytest.mark.parametrize("name, family", FD_CASES)
def test_trace_second_backward_with_points_that_require_grad(name, family):
    mesh, V, _ = _fd_space(name, family)
    tr = trace(V, shuffled(mesh.entities.interior_facets, seed=184))
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(185), dtype=DT)
    p = mesh.points.detach().clone().requires_grad_(True)
    tr.update_points(p)

    def loss():
        return ((tr.value(u, "minus") ** 2).sum() + (deriv(tr, V, u, "plus") ** 2).sum() + tr.FxW.sum()
                + (tr.normal * tr.x).sum())
    loss().backward()
    first = p.grad.clone()
    p.grad = None
    loss().backward()
    close(p.grad, first, what="second backward")


# catches (test 18): update_points with points that do not require grad leaving the geometry,
# the orientation or the values of the old points: the results equal those of a trace built from
# scratch on a mesh with those points, and x and the derivative (which depend on the geometry for
# every family; Lagrange values do not) differ from those before
@pytest.mark.parametrize("name, family", FD_CASES)
def test_trace_update_points_changes_the_results(name, family):
    mesh, V, degree = _fd_space(name, family)
    facets = shuffled(mesh.entities.interior_facets, seed=186)
    tr = trace(V, facets)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(187), dtype=DT)
    before = tr.x.clone(), deriv(tr, V, u, "plus").clone()
    new = mesh.points.detach().clone() + 0.02 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(188),
                                                            dtype=DT)
    tr.update_points(new)
    moved = Mesh(meshio.Mesh(points=new.numpy(), cells=[(k, v.cpu().numpy()) for k, v in mesh.cells.items()]))
    tr2 = api("FunctionSpace")(moved, family=family, degree=degree).trace(facets)
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), getattr(tr2, attr), what="%s after update_points" % attr)
    for side in SIDES:
        close(tr.value(u, side), tr2.value(u, side), what="value after update_points, %s" % side)
        close(deriv(tr, V, u, side), deriv(tr2, V, u, side), what="derivative after update_points, %s" % side)
    assert float((tr.x - before[0]).abs().max()) > 1e-6, "update_points did not change tr.x"
    assert float((deriv(tr, V, u, "plus") - before[1]).abs().max()) > 1e-6, "update_points did not change the derivative"


# ======================================================================================
# test 9b: interpolation on curved meshes, through the trace quantities
# ======================================================================================
def smooth_vector_field(D):
    """A smooth non-polynomial vector field, in the dtype of x."""
    def g(x):
        cols = [torch.sin(1.3 * x[:, 0] - 0.4 * x[:, 1]) + x[:, -1], torch.cos(0.7 * x[:, 1]) * x[:, 0]]
        if D == 3:
            cols.append(torch.exp(0.3 * x[:, 2]) - x[:, 0] * x[:, 1])
        return torch.stack(cols, -1)
    return g


def trace_flux(tr, g):
    """tr.orientation * sum_q (g(tr.x) . tr.normal) FxW: the flux through every facet of the trace
    in its canonical orientation (9b)."""
    return tr.orientation * ((at(g, tr.x) * tr.normal).sum(-1) * tr.FxW).sum(-1)


def trace_circulation(tr, g):
    """2-D: tr.orientation * sum_q (g(tr.x) . t) FxW with t = tr.normal rotated by +90 degrees
    (N_c = (t_y, -t_x)): the circulation along every edge in its canonical direction (9b)."""
    n = tr.normal
    t = torch.stack([-n[..., 1], n[..., 0]], -1)
    return tr.orientation * ((at(g, tr.x) * t).sum(-1) * tr.FxW).sum(-1)


# catches (test 9b): interpolation or traces that use straight facets on curved meshes, a trace
# whose points, normals, weights or orientation do not belong to the curved facet: with the same
# quadrature on both sides (an RT family registered by the test whose flux functional uses the
# trace's own facet rule) the DOF of every facet equals tr.orientation * sum_q (g(tr.x) .
# tr.normal) FxW for a smooth non-polynomial g, at orders 1, 2 and 4; and for the shipped RT, with
# a linear g whose flux integrand on a P2 facet has degree 3 (2-D) / 4 (3-D), with the order-4 rule
# (this half needs the shipped RT functional to be exact for that degree, like
# test_rt_dofs_are_the_fluxes_through_curved_facets)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D + ["tri", "tet"])
def test_rt_dofs_are_trace_fluxes(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    facets = shuffled(torch.arange(ent.n_facet), seed=93, repeats=0)
    g = smooth_vector_field(D)
    for order in (1, 2, 4):
        V = api("FunctionSpace")(mesh, family=R.FacetRuleFamily("RT", D, order), degree=1)
        tr = trace(V, facets, quadrature_order=order)
        dofs = V.interpolate(g)[V.entity_dofs(D - 1)[:, 0]]
        close(trace_flux(tr, g), dofs[facets], what="RT DOFs vs trace fluxes, same rule of order %d" % order)
    V = space(name, "RT", 1)
    tr = trace(V, facets, quadrature_order=4)
    lin = R.linear_field(D, seed=94)
    close(trace_flux(tr, lin), V.interpolate(lin)[V.entity_dofs(D - 1)[:, 0]][facets],
          what="shipped RT DOFs vs exact trace fluxes")


# catches (test 9b, 2-D N1curl "also from the trace quantities"): the same errors for edge
# circulations: with the same rule on both sides (an N1curl family whose circulation uses the
# trace's own facet rule) every DOF equals the circulation from tr.x, tr.normal, FxW and
# tr.orientation for a smooth g; for the shipped N1curl with a linear g and the order-4 rule
@pytest.mark.parametrize("name", R.CURVED_2D + ["tri"])
def test_n1curl_dofs_are_trace_circulations_in_2d(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    facets = shuffled(torch.arange(ent.n_facet), seed=95, repeats=0)
    g = smooth_vector_field(2)
    for order in (1, 2, 4):
        V = api("FunctionSpace")(mesh, family=R.FacetRuleFamily("N1curl", 2, order), degree=1)
        tr = trace(V, facets, quadrature_order=order)
        dofs = V.interpolate(g)[V.entity_dofs(1)[:, 0]]
        close(trace_circulation(tr, g), dofs[facets], what="N1curl DOFs vs trace circulations, order %d" % order)
    V = space(name, "N1curl", 1)
    tr = trace(V, facets, quadrature_order=4)
    lin = R.linear_field(2, seed=96)
    close(trace_circulation(tr, lin), V.interpolate(lin)[V.entity_dofs(1)[:, 0]][facets],
          what="shipped N1curl DOFs vs exact trace circulations")


# ======================================================================================
# facet arguments: any order, repeats, an empty set, a mesh without cells, ids out of range
# ======================================================================================
# catches (3.4): facets sorted or made unique, results by global facet id instead of by position,
# is_interior wrong for repeats or mixed lists, a plus side that depends on the order: tr.facets is
# the given list; every per-facet quantity at position i is that of facets[i] (my reference, and
# the trace over all facets in order); both sides of a shuffled interior list with repeats
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("family", ["Lagrange", "N1curl", "RT", "DG"])
def test_facets_in_any_order_with_repeats(name, family):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, family, mesh_order(name) if family == "Lagrange" else 1)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(97), dtype=DT)
    base = trace(V, torch.arange(ent.n_facet))
    inner_ids = ent.interior_facets.cpu()
    inner = trace(V, inner_ids)
    position = torch.full((ent.n_facet,), -1, dtype=torch.long)
    position[inner_ids] = torch.arange(len(inner_ids))
    for facets, sides in ((shuffled(torch.arange(ent.n_facet), seed=98, repeats=5), ("minus",)),
                          (shuffled(inner_ids, seed=99, repeats=5), SIDES)):
        tr = trace(V, facets)
        assert torch.equal(tr.facets.cpu(), facets), "tr.facets must be the facets as given"
        assert torch.equal(tr.is_interior.cpu(), ent.facet_cells.cpu()[facets, 1] >= 0)
        ref = R.trace_geometry(mesh, facets, R.default_order(ent.dim, V.degree, facet=True))
        for attr in ("x", "FxW", "normal", "orientation"):
            close(getattr(tr, attr), ref[attr], what="%s by position" % attr)
            close(getattr(tr, attr), getattr(base, attr)[facets], what="%s vs the trace over all facets" % attr)
        for side in sides:
            src, rows = (base, facets) if side == "minus" else (inner, position[facets])
            close(tr.value(u, side), src.value(u, side)[rows], what="value by position, %s" % side)
            close(deriv(tr, V, u, side), deriv(src, V, u, side)[rows], what="derivative by position, %s" % side)
            b, b0 = tr.basis(side), src.basis(side)
            for key in b0:
                close(b[key], b0[key][rows], what="basis %s by position, %s" % (key, side))


def _check_empty(tr, V, D):
    Q = len(R.facet_rule(D, R.default_order(D, V.degree, facet=True))[0])
    vs, ds = tuple(V.value_shape), tuple(V.derivative_shape)
    assert tuple(tr.facets.shape) == (0,) and tr.facets.dtype == torch.long
    assert tuple(tr.is_interior.shape) == (0,) and tr.is_interior.dtype == torch.bool
    assert tuple(tr.x.shape) == (0, Q, D) and tuple(tr.FxW.shape) == (0, Q)
    assert tuple(tr.normal.shape) == (0, Q, D) and tuple(tr.orientation.shape) == (0,)
    u = torch.randn(2, V.n_dofs, dtype=DT).requires_grad_(True)
    total = 0
    for side in SIDES:                     # an empty set contains no boundary facet
        val, der = tr.value(u, side), deriv(tr, V, u, side)
        assert tuple(val.shape) == (2, 0, Q) + vs and tuple(der.shape) == (2, 0, Q) + ds, (side, val.shape, der.shape)
        b = tr.basis(side)
        assert tuple(b["value"].shape) == (0, Q, V.nb) + vs and tuple(b[V.derivative].shape) == (0, Q, V.nb) + ds
        total = total + val.sum() + der.sum()
    total.backward()
    assert u.grad is not None and tuple(u.grad.shape) == tuple(u.shape) and not bool(u.grad.abs().sum() > 0)


# catches (3.4): an empty facet set that fails (empty reshapes, max of an empty tensor), gives the
# wrong shapes, or whose plus side raises (an empty set contains no boundary facet); results
# detached from u (backward through them must work and give a zero gradient)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("N1curl", 1), ("RT", 1), ("DG", 2)])
def test_an_empty_facet_set(name, family, degree):
    V = space(name, family, degree)
    _check_empty(trace(V, torch.zeros(0, dtype=torch.long)), V, R.facts(name)[0])


# catches: traces that fail on a mesh without cells (no facets at all) or give the wrong shapes
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("DG", 0), ("N1curl", 1), ("RT", 1)])
def test_traces_on_a_mesh_without_cells(D, family, degree):
    V = api("FunctionSpace")(R.empty_mesh(D), family=family, degree=degree)
    _check_empty(trace(V, torch.zeros(0, dtype=torch.long)), V, D)


# catches (by analogy; 3.4 states no error for invalid facet ids): facet ids out of range
# accepted, or negative ones wrapped around to the last facets. Every other index argument of
# unit 1 (facet_ids, boundary_dofs, basis, tabulate) raises IndexError for ids out of range,
# negative ones included, and this test encodes that reading for V.trace
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_trace_rejects_facet_ids_out_of_range(name):
    ent = R.fixture(name).entities
    V = space(name, "N1curl", 1)
    trace(V, ent.interior_facets.cpu()[:3])                         # the feature exists
    for bad in ([ent.n_facet], [0, -1], [-ent.n_facet - 1], [3, ent.n_facet + 5]):
        with pytest.raises(IndexError):
            V.trace(torch.tensor(bad, dtype=torch.long))
