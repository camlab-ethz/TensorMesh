"""Test 7 of section 5 of the high-order design (unit 6, draft 3; sections 1 to 4 and 9 normative, items 2.5 and 9.7):
everything generic at k = 2, 3 -- the evaluators and ``tabulate`` against my mapped tables, ``boundary_dofs`` and
``layout.boundary_mask`` (the closure of facets with several DOFs per edge and face), ``SpaceFacetAssembler``,
``WavePort``, ``load`` as the transpose of evaluation, ``batch_size`` equal to unchunked, gradients with respect to the
points and the DOF vector against finite differences (evaluators, ``SpaceAssembler``, ``WavePort``), a first use under
``torch.inference_mode`` in a fresh process followed by autograd, casts, devices (CUDA-guarded), the default quadrature
orders of 2.5.

Every expected value comes from ``_reference.py`` (my own mapped tables, geometry, facet geometry, closure, port
reference, dense load), from finite differences or from the transpose identity. Skipped with "feature not implemented
yet" while ``get_family("N1curl").supports(Triangle, 2)`` is false.
"""
import json
import os
import subprocess
import sys

import pytest
import torch

from . import _reference as R
from ._reference import DT, close

pytestmark = pytest.mark.skipif(
    not R.ho_available(), reason="feature not implemented yet: get_family('N1curl').supports(Triangle, 2) is False")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

FAMS = R.HO_FAMILIES
MESHES = ["tri", "tri6c", "tet", "tet10c"]
CASES = [(name, f, k) for name in MESHES for f in FAMS for k in (2, 3)]
SOME = [("tri6c", "N1curl", 3), ("tri", "RT", 2), ("tet", "N1curl", 2), ("tet10c", "RT", 2), ("tet10c", "N1curl", 3),
        ("tet", "RT", 3)]


def space(name, family, k):
    return R.space(name, family, k)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rand(shape, seed, dtype=DT):
    g = gen(seed)
    x = torch.randn(tuple(shape), generator=g, dtype=DT)
    return torch.complex(x, torch.randn(tuple(shape), generator=g, dtype=DT)) if dtype.is_complex else x


def derivative(ev, u, side=None):
    name = ev.space.derivative
    return getattr(ev, name)(u) if side is None else getattr(ev, name)(u, side)


def curl_curl_mass(self, curlE, curlF, E, F):
    return (curlE * curlF).sum() + (E * F).sum()


def div_div_mass(self, divu, divv, u, v):
    return divu * divv + (u * v).sum()


def load_F(self, F, g):
    return (g * F).sum()


def load_v(self, v, g):
    return (g * v).sum()


def names_of(family):
    """(trial, test) names and the linear integrand of my forms."""
    return (("E", "F"), load_F) if family == "N1curl" else (("u", "v"), load_v)


def volume_form(V):
    f = curl_curl_mass if V.family.name == "N1curl" else div_div_mass
    names, _ = names_of(V.family.name)
    return R.form_class([R.sfield(*names)], forward=f).from_spaces({names[0]: V})


# ======================================================================================
# defaults (2.5), evaluators, tabulate, traces
# ======================================================================================
# catches (2.5): default quadrature orders that do not follow the degree, or a default cell rule with a negative
# weight -- FunctionSpace.evaluator() and .trace() default to max(2, 2k), the volume and facet assemblers and WavePort
# to max(1, 2 max degree) = 2k, each raised to the lowest order whose rule has only positive weights: the cell rule on
# tetrahedra at k = 2 is that of order 5 (the order-4 rule has a negative weight), the triangle and facet rules of
# order 2k have positive weights
@pytest.mark.parametrize("name, family, k, cell_order",
                         [("tri", "N1curl", 3, 6), ("tet", "RT", 2, 5), ("tet10c", "N1curl", 2, 5)])
def test_default_quadrature_orders(name, family, k, cell_order):
    mesh = R.fixture(name)
    V = space(name, family, k)
    assert V.evaluator().quadrature_order == cell_order
    assert V.trace(mesh.entities.boundary_facets).quadrature_order == 2 * k
    vol = volume_form(V)
    assert vol.quadrature_order == cell_order
    names, vec = names_of(family)
    bnd = R.facet_form_class([R.sfield(*names)], forward_vector=vec)
    assert bnd.from_spaces({names[0]: V}, facets="boundary_part").quadrature_order == 2 * k
    if family == "N1curl":
        port = R.em("WavePort")(vol, "boundary_part", lambda x: torch.sin(x) + 1.0)
        assert port.quadrature_order == 2 * k


# catches (constraint 2, test 7): evaluators and tabulate that do not map the high-order reference tables correctly in
# every sorted frame -- fold_sorted applied to several DOFs per entity, cell_perm groups, the Piola maps on curved
# cells with both orientations: ev.basis, ev.value, the derivative, ev.x and ev.JxW at order 2k, and V.tabulate at
# arbitrary points of chosen cells, against my own mapped tables and geometry
@pytest.mark.parametrize("name, family, k", CASES)
def test_evaluator_and_tabulate_against_my_tables(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    order = 2 * k
    ev = V.evaluator(order)
    t = R.tables(mesh, family, k, R.library_rule(D, order))
    b = ev.basis()
    close(b["value"], t["value"], rtol=1e-10, atol=1e-10, what="ev.basis value")
    close(b[V.derivative], t["der"], rtol=1e-10, atol=1e-10, what="ev.basis derivative")
    close(ev.x, t["x"], what="ev.x")
    close(ev.JxW, t["JxW"], what="ev.JxW")
    U = torch.randn(2, V.n_dofs, generator=gen(701), dtype=DT)
    close(ev.value(U), torch.stack([R.field_tables(t["value"], U[i], V.cell_dofs) for i in range(2)]), rtol=1e-10,
          atol=1e-10, what="ev.value")
    close(derivative(ev, U), torch.stack([R.field_tables(t["der"], U[i], V.cell_dofs) for i in range(2)]), rtol=1e-10,
          atol=1e-10, what="ev derivative")
    cells = torch.tensor([0, mesh.entities.n_cell - 1, 3, 3])
    xi = torch.cat([R.random_ref_points(D, 3, seed=702), torch.zeros(1, D, dtype=DT)])
    tab = V.tabulate(xi, cells)
    ref = R.reference_tabulate(mesh, family, k, xi, cells)
    for key in ("value", V.derivative):
        close(tab[key], ref[key], rtol=1e-10, atol=1e-10, what="V.tabulate %s" % key)
    empty = V.tabulate(torch.zeros(0, D, dtype=DT), cells)
    assert tuple(empty["value"].shape) == (4, 0, V.nb, D)


# catches (constraint 2, test 7): traces of the high-order spaces taken from the wrong table row (facet_sorted_local)
# or mapped with the wrong Jacobian on either side: tr.basis(side) on interior facets (both sides) and boundary
# facets (minus side) against my mapped tables at the matching points
@pytest.mark.parametrize("name, family, k", CASES)
def test_trace_basis_against_my_tables(name, family, k):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, family, k)
    facets = R.shuffled(ent.interior_facets, seed=703)
    tr = V.trace(facets, quadrature_order=2 * k)
    for side in ("minus", "plus"):
        ref, _ = R.trace_basis(mesh, family, k, facets, side, order=2 * k)
        got = tr.basis(side)
        for key in ("value", V.derivative):
            close(got[key], ref[key], rtol=1e-10, atol=1e-10, what="tr.basis(%s) %s" % (side, key))
    bf = ent.boundary_facets
    ref, _ = R.trace_basis(mesh, family, k, bf, "minus", order=2 * k)
    close(V.trace(bf, quadrature_order=2 * k).basis("minus")["value"], ref["value"], rtol=1e-10, atol=1e-10,
          what="boundary trace")


# ======================================================================================
# boundary DOFs
# ======================================================================================
def expected_closure_mask(mesh, family, k, facets):
    """My mask of the DOFs on the closure of ``facets``: the DOFs of their edges (3-D: through face_edges; 2-D: the
    facets themselves) and of their faces (3-D), by my numbering; these families have no vertex DOFs."""
    ent = mesh.entities
    D = ent.dim
    _, kd, total = R.ho_layout(mesh, family, k)
    _, edges, faces = R.closure(ent, facets)
    mask = torch.zeros(total, dtype=torch.bool)
    if kd[1] and len(edges):
        mask[R.ho_entity_dofs(mesh, family, k, 1)[edges].reshape(-1)] = True
    if D == 3 and kd[2] and len(faces):
        mask[R.ho_entity_dofs(mesh, family, k, 2)[faces].reshape(-1)] = True
    return mask


# catches (test 7): boundary DOFs of the closure that miss the second or third DOF of an edge or face, take face DOFs
# of N1curl only through the edges, select an interior entity whose vertices all lie on the boundary, or a
# layout.boundary_mask that is not V.boundary_dofs at the field's offset: every boundary facet, a side set, and a
# mixed list of interior and boundary facet ids, against my closure; control: interior entities with all vertices on
# the boundary exist and are not selected
@pytest.mark.parametrize("name, family, k", CASES)
def test_boundary_dofs_and_boundary_mask(name, family, k):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, k)
    mixed = torch.cat([ent.interior_facets[:3], ent.boundary_facets[:2]])
    P1 = space(name, "Lagrange", 1)
    names, _ = names_of(family)

    def pq(self, p, q):
        return p * q
    asm = R.form_class([R.sfield("p", "q"), R.sfield(*names)], forward=pq).from_spaces({"p": P1, names[0]: V})
    for selector, facets in ((None, ent.boundary_facets), ("boundary_part", ent.side_set_facets("boundary_part")),
                             (mixed, mixed)):
        expected = expected_closure_mask(mesh, family, k, facets)
        got = V.boundary_dofs(selector)
        assert got.dtype == torch.bool and torch.equal(got, expected), "boundary_dofs(%s)" % (
            selector if isinstance(selector, str) else type(selector).__name__)
        lay = asm.layout.boundary_mask(names[0], selector=selector)
        assert torch.equal(lay.cpu(), torch.cat([torch.zeros(P1.n_dofs, dtype=torch.bool), expected]))
    bverts, cedges, cfaces = R.closure(ent, ent.boundary_facets)
    bverts = set(bverts.tolist())
    g2l = ent.vertex_g2l.cpu()
    if D == 3 and R.ho_dofs_per_entity(family, D, k)[2]:
        rows, closed, d = ent.faces, set(cfaces.tolist()), 2
    else:
        rows, closed, d = ent.edges, set(cedges.tolist()), 1
    inner = [i for i, row in enumerate(rows.cpu().tolist())
             if i not in closed and all(int(g2l[v]) in bverts for v in row)]
    assert inner, "control: an interior entity with all its vertices on the boundary"
    full = V.boundary_dofs()
    assert not bool(full[R.ho_entity_dofs(mesh, family, k, d)[inner].reshape(-1)].any())


# ======================================================================================
# the facet assembler and the wave port
# ======================================================================================
def tangential_mass(self, E, F, n):
    return (R.tan_point(n, E) * R.tan_point(n, F)).sum()


def normal_mass(self, u, v, n):
    return (u * n).sum() * (v * n).sum()


def facet_trace(family, normal, value):
    """[F, Q, nb, ...]: n x phi (2-D: the scalar n_0 phi_1 - n_1 phi_0) for N1curl, n . phi for RT."""
    n = normal[:, :, None, :]
    if family == "N1curl":
        return R.tangential(n, value)
    return (n * value).sum(-1)


def my_facet_matrix(mesh, family, k, V, facets, order):
    D = mesh.entities.dim
    t = R.facet_space_tables(mesh, family, k, facets, R.library_facet_rule(D, order))
    tp = facet_trace(family, t["normal"], t["value"])
    if tp.dim() == 4:
        local = torch.einsum("fq,fqid,fqjd->fij", t["FxW"], tp, tp)
    else:
        local = torch.einsum("fq,fqi,fqj->fij", t["FxW"], tp, tp)
    return R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs)), t


# catches (test 7): SpaceFacetAssembler at k >= 2 -- traces of the wrong cell or table row, the facet measure, the
# outward normal, misplaced DOFs: the tangential (N1curl) / normal (RT) mass on a side set and on shuffled boundary
# facet ids, and a facet load, against my dense reference on facets at the default order 2k
@pytest.mark.parametrize("name, family, k", CASES)
def test_facet_assembler_against_my_reference(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    names, vec = names_of(family)
    form = R.facet_form_class([R.sfield(*names)], forward=tangential_mass if family == "N1curl" else normal_mass,
                              forward_vector=vec)
    for facets in ("boundary_part", R.shuffled(mesh.entities.boundary_facets, seed=704, repeats=0)):
        asm = form.from_spaces({names[0]: V}, facets=facets)
        assert asm.quadrature_order == 2 * k
        ids = mesh.entities.side_set_facets(facets) if isinstance(facets, str) else facets
        ref, t = my_facet_matrix(mesh, family, k, V, ids, 2 * k)
        close(R.dense(asm()), ref, rtol=1e-11, atol=1e-11, what="facet mass")
        g = R.SmoothField(mesh.entities.dim, seed=705)(asm.x.reshape(-1, mesh.entities.dim)).reshape(asm.x.shape)
        vec = asm.assemble_vector(quadrature_data={"g": g})
        local = torch.einsum("fq,fqd,fqid->fi", t["FxW"], g.to(DT), t["value"])
        close(vec, R.facet_place_vector(local, V.cell_dofs, t["cells"], V.n_dofs), rtol=1e-11, atol=1e-11,
              what="facet load")


def smooth_mode(D, seed):
    gen_ = torch.Generator().manual_seed(seed)
    A = torch.randn(D, D, generator=gen_, dtype=DT)
    B = torch.randn(D, D, generator=gen_, dtype=DT)
    c = torch.randn(D, generator=gen_, dtype=DT)

    def e(x):
        return torch.sin(x @ B.T.to(x) + c.to(x)) @ A.T.to(x)
    return e


# catches (test 7): WavePort at k >= 2 -- its vector and norms (n x e tested with n x phi_i) of the wrong trace, rule
# or measure, an operator that is not the tangential mass, a facet rule that does not follow the degree: against my
# port reference with my N1curl basis of degree k at the order 2k, and my facet matrix (unit 8.0: the norm of the
# launched discrete mode is c_F^T T_FF^-1 c_F of my facet matrix, every DOF on the closure of the facets free here)
@pytest.mark.parametrize("name, k", [("tri", 2), ("tri6c", 3), ("tet", 2), ("tet10c", 2), ("tet10c", 3)])
def test_wave_port_against_my_reference(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "N1curl", k)
    facets = R.shuffled(mesh.entities.side_set_facets("boundary_part"), seed=706, repeats=0)
    mode = smooth_mode(D, 707)
    port = R.em("WavePort")(volume_form(V), facets, mode, dirichlet=False)
    assert port.quadrature_order == 2 * k
    c, m = R.port_reference(mesh, V.cell_dofs, V.n_dofs, facets, mode, order=2 * k, degree=k)
    close(port.vector, c, rtol=1e-11, atol=1e-11, what="port.vector")
    close(port.profile_norm, m, rtol=1e-11, atol=1e-11, what="port.profile_norm")
    ref, _ = my_facet_matrix(mesh, "N1curl", k, V, facets, 2 * k)
    close(R.dense(port.operator()), ref, rtol=1e-11, atol=1e-11, what="port.operator()")
    close(port.norm, R.projection_norm(ref, c, V.boundary_dofs(facets)), rtol=1e-11, atol=1e-11, what="port.norm")


# ======================================================================================
# load
# ======================================================================================
# catches (test 7): load at k >= 2 that is not the transpose of evaluation -- a pull-back of the wrong orientation,
# the table of another cell group, misplaced DOFs: on cells, ev.load(value=, derivative=) against my dense transpose of
# my tables and the transpose identity with ev.value / derivative; on facets (both sides, repeats), tr.load
CASES_LOAD = [("tri", "N1curl", 3), ("tri6c", "RT", 2), ("tet", "RT", 3), ("tet10c", "N1curl", 2), ("tet10c", "RT", 2)]


@pytest.mark.parametrize("name, family, k", CASES_LOAD)
def test_load_is_the_transpose_of_evaluation(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    order = 2 * k
    ev = V.evaluator(order)
    E, Q = mesh.entities.n_cell, ev.n_quadrature
    wv = rand((E, Q) + tuple(V.value_shape), 708)
    wd = rand((E, Q) + tuple(V.derivative_shape), 709)
    tables = R.full_tables(mesh, family, k, R.library_rule(D, order))
    close(ev.load(value=wv, derivative=wd), R.dense_load(tables, V.cell_dofs, V.n_dofs, value=wv, derivative=wd),
          rtol=1e-10, atol=1e-10, what="ev.load")
    u = rand((V.n_dofs,), 710)
    close((ev.load(value=wv) * u).sum(), (wv * ev.value(u)).sum(), rtol=1e-11, atol=1e-11, what="transpose (value)")
    close((ev.load(derivative=wd) * u).sum(), (wd * derivative(ev, u)).sum(), rtol=1e-11, atol=1e-11,
          what="transpose (derivative)")
    facets = R.shuffled(mesh.entities.interior_facets, seed=711)
    tr = V.trace(facets, quadrature_order=order)
    for side in ("minus", "plus"):
        tab, cells = R.side_full_tables(mesh, family, k, facets, side, order)
        w = rand((len(facets), tr.n_quadrature) + tuple(V.value_shape), 712)
        close(tr.load(side, value=w), R.dense_load(tab, V.cell_dofs[cells], V.n_dofs, value=w), rtol=1e-10, atol=1e-10,
              what="tr.load(%s)" % side)


# ======================================================================================
# batch_size, gradients
# ======================================================================================
# catches (test 7): chunked assembly at k >= 2 that differs from the unchunked one (chunks of cells mapped with the
# tables of other cells, a lost last chunk): batch_size = 7 equals -1 for the matrix and for a vector
@pytest.mark.parametrize("name, family, k", SOME)
def test_batch_size_equals_unchunked(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    asm = volume_form(V)
    close(R.dense(asm(batch_size=7)), R.dense(asm()), rtol=1e-12, atol=1e-12, what="matrix, batch_size 7")
    vec = (lambda F, g: (g * F).sum()) if family == "N1curl" else (lambda v, g: (g * v).sum())
    g = R.SmoothField(D, seed=713)(asm.x.reshape(-1, D)).reshape(asm.x.shape)
    close(asm.assemble_vector(func=vec, quadrature_data={"g": g}, batch_size=7),
          asm.assemble_vector(func=vec, quadrature_data={"g": g}), rtol=1e-12, atol=1e-12, what="vector, batch_size 7")


def directional(fn, p0, d, h=1e-6):
    return (float(fn(p0 + h * d)) - float(fn(p0 - h * d))) / (2 * h)


# catches (test 7, item 9.7): evaluators, SpaceAssembler and WavePort at k >= 2 that are not differentiable with respect
# to the points and the DOF vector, or whose gradients are wrong (tables or geometry detached, a Jacobian that does not
# follow the points): autograd against central finite differences (step 1e-6; tolerance 1e-6 relative)
@pytest.mark.parametrize("name, family, k", [("tri6c", "N1curl", 2), ("tet10c", "RT", 2), ("tet", "N1curl", 3)])
def test_gradients_with_respect_to_points_and_dofs(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    p0 = mesh.points.detach().clone().to(DT)
    d = torch.randn(p0.shape, generator=gen(714), dtype=DT)
    U0 = torch.randn(V.n_dofs, generator=gen(715), dtype=DT)
    dU = torch.randn(V.n_dofs, generator=gen(716), dtype=DT)
    ev = V.evaluator(2 * k)

    def energy(points, U):
        ev.update_points(points)
        return ((ev.value(U) ** 2).sum(-1) * ev.JxW).sum() + ((derivative(ev, U) ** 2).reshape(ev.JxW.shape + (-1,))
                                                             .sum(-1) * ev.JxW).sum()
    p = p0.clone().requires_grad_(True)
    U = U0.clone().requires_grad_(True)
    gp, gU = torch.autograd.grad(energy(p, U), (p, U))
    fd_p = directional(lambda q: energy(q, U0), p0, d)
    fd_U = directional(lambda W: energy(p0, W), U0, dU)
    close((gp * d).sum(), torch.tensor(fd_p, dtype=DT), rtol=1e-6, atol=1e-8, what="evaluator: d/d points")
    close((gU * dU).sum(), torch.tensor(fd_U, dtype=DT), rtol=1e-6, atol=1e-8, what="evaluator: d/d DOFs")
    assert abs(fd_p) > 1e-3 and abs(fd_U) > 1e-3
    asm = volume_form(V)
    w = torch.randn(asm().values.shape, generator=gen(717), dtype=DT)
    p = p0.clone().requires_grad_(True)
    ga, = torch.autograd.grad((w * asm(p).values).sum(), p)
    fd_a = directional(lambda q: (w * asm(q).values).sum(), p0, d)
    close((ga * d).sum(), torch.tensor(fd_a, dtype=DT), rtol=1e-6, atol=1e-8, what="SpaceAssembler: d/d points")
    asm.update_points(p0)
    if family == "N1curl":
        port = R.em("WavePort")(asm, "boundary_part", smooth_mode(mesh.entities.dim, 718))
        wv = torch.randn(V.n_dofs, generator=gen(719), dtype=DT)
        p = p0.clone().requires_grad_(True)
        port.update_points(p)
        gn, = torch.autograd.grad(port.norm, p, retain_graph=True)
        gv, = torch.autograd.grad((wv * port.vector).sum(), p)

        def at(q):
            port.update_points(q)
            return float(port.norm), float((wv * port.vector).sum())
        (n1, v1), (n2, v2) = at(p0 + 1e-6 * d), at(p0 - 1e-6 * d)
        close((gn * d).sum(), torch.tensor((n1 - n2) / 2e-6, dtype=DT), rtol=1e-6, atol=1e-8, what="port.norm")
        close((gv * d).sum(), torch.tensor((v1 - v2) / 2e-6, dtype=DT), rtol=1e-6, atol=1e-8, what="port.vector")


# ======================================================================================
# casts, inference mode, devices
# ======================================================================================
# catches (test 7): casts of an evaluator at k >= 2 that degrade the float64 reference tables, or complex DOF vectors
# handled wrongly: a float32 copy agrees with float64 to single precision; back in float64 with the full points, to
# round-off; value / derivative of a complex vector equal the real and imaginary parts evaluated separately
@pytest.mark.parametrize("name, family, k", SOME)
def test_casts_and_complex_vectors(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    ev = V.evaluator(2 * k)
    U = torch.randn(V.n_dofs, generator=gen(720), dtype=DT)
    ref_v, ref_d = ev.value(U), derivative(ev, U)
    ev32 = V.evaluator(2 * k).float()
    v32 = ev32.value(U.float())
    assert v32.dtype == torch.float32
    close(v32, ref_v, rtol=1e-4, atol=1e-4, what="float32 values")
    ev32.double()
    ev32.update_points(mesh.points)
    close(ev32.value(U), ref_v, rtol=1e-12, atol=1e-12, what="back in float64")
    Ui = torch.randn(V.n_dofs, generator=gen(721), dtype=DT)
    Uc = torch.complex(U, Ui)
    close(ev.value(Uc), torch.complex(ref_v, ev.value(Ui)), rtol=1e-13, atol=1e-13, what="complex value")
    close(derivative(ev, Uc), torch.complex(ref_d, derivative(ev, Ui)), rtol=1e-13, atol=1e-13,
          what="complex derivative")


INFERENCE_SCRIPT = r'''
import json, sys
import torch, numpy as np, meshio
from tensormesh import Mesh
from tensormesh.element import Triangle, Tetrahedron
from tensormesh.space import FunctionSpace, get_family

mode = sys.argv[1]                               # "inference": first use under inference mode; "control": none
pts2 = np.array([[0.0, 0.0], [1.0, 0.1], [0.2, 1.0], [1.1, 1.2]])
pts3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.1, 1.0, 0.2], [0.0, 0.2, 1.0], [1.0, 1.0, 1.0]])
meshes = {2: Mesh(meshio.Mesh(points=pts2, cells=[("triangle", np.array([[0, 1, 2], [3, 2, 1]]))])),
          3: Mesh(meshio.Mesh(points=pts3, cells=[("tetra", np.array([[0, 1, 2, 3], [4, 3, 2, 1]]))]))}
cases = [(f, D, k) for f in ("N1curl", "RT") for D in (2, 3) for k in (2, 3)]

def fn(x):
    return torch.sin(x) + x ** 2

first = {(f, D, k): FunctionSpace(meshes[D], f, k) for f, D, k in cases}     # only supports / dofs_per_entity
if mode == "inference":
    with torch.inference_mode():                 # the first use of every (family, cell, degree) of this process
        for (f, D, k), V in first.items():
            V.tabulate(torch.full((3, D), 0.2, dtype=torch.float64))
            V.interpolate(fn)
# probe: is the family's tabulate differentiable in the reference points (the protocol does not require it, so only
# the outcome is recorded; it must not depend on whether the first use was under inference mode)
probe = {}
for f, D, k in cases:
    cell = Triangle if D == 2 else Tetrahedron
    pts = torch.full((2, D), 0.25, dtype=torch.float64).requires_grad_(True)
    try:
        v = torch.as_tensor(get_family(f).tabulate(cell, k, pts)["value"])
        if v.requires_grad:
            torch.autograd.grad(v.sum(), pts)
            probe["%s %d %d" % (f, D, k)] = "differentiable"
        else:
            probe["%s %d %d" % (f, D, k)] = "not differentiable"
    except Exception as error:
        probe["%s %d %d" % (f, D, k)] = "raises " + type(error).__name__
        print("probe %s D=%d k=%d raises %r" % (f, D, k, error))
print("PROBE " + json.dumps(probe, sort_keys=True))
if mode == "control":
    print("OK")
    sys.exit(0)
for f, D, k in cases:
    where = "%s D=%d k=%d" % (f, D, k)
    fam = get_family(f)
    cell = Triangle if D == 2 else Tetrahedron
    for entry in fam.dual(cell, k):
        if entry is None:
            continue
        for t in entry:
            assert not t.is_inference(), where + ": dual() returns an inference tensor"
            x = torch.randn(t.shape, dtype=torch.float64, requires_grad=True)
            g, = torch.autograd.grad((t * x).sum(), x)
            assert torch.equal(g, t), where
    for v in fam.tabulate(cell, k, torch.full((2, D), 0.25, dtype=torch.float64)).values():
        assert not torch.as_tensor(v).is_inference(), where + ": tabulate returns an inference tensor"
    for V in (first[f, D, k], FunctionSpace(meshes[D], f, k)):
        ev = V.evaluator(quadrature_order=2 * k)
        p = meshes[D].points.detach().clone().requires_grad_(True)
        ev.update_points(p)
        U = torch.randn(V.n_dofs, dtype=torch.float64, requires_grad=True)
        loss = (ev.value(U) ** 2).sum() + (getattr(ev, V.derivative)(U) ** 2).sum()
        gp, gU = torch.autograd.grad(loss, (p, U))
        assert bool(torch.isfinite(gp).all()) and float(gp.abs().max()) > 0 and float(gU.abs().max()) > 0, where
        s = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        u = V.interpolate(lambda x: s * fn(x))
        gs, = torch.autograd.grad((u ** 2).sum(), s)
        assert float(gs) > 0, where
        tab = V.tabulate(torch.full((2, D), 0.25, dtype=torch.float64))
        assert all(not t.is_inference() for t in tab.values()), where
print("OK")
'''


# catches (2.4, items 9.7, test 7): caches of the families poisoned by a first use under torch.inference_mode (the
# coefficient matrices or the dual rules built in the caller's mode and handed out later, which autograd then
# rejects): in a fresh process -- the caches are per process and the earlier tests warm them -- tabulate and
# interpolate under inference mode first, for both families, 2-D and 3-D, k = 2, 3; then outside it dual() and
# tabulate() return normal tensors usable by autograd, and autograd works through an evaluator (points and DOF
# vector) and through interpolate, on the space built under inference mode and on a new one. A cache that holds
# inference tensors but hands out only copies is invisible to all of this; it shows where autograd meets the cached
# tensors themselves, i.e. if tabulate is differentiable in the reference points: whether it is (the protocol does not
# say) must be the same in this process as in a control process whose first use is outside inference mode
def test_first_use_under_inference_mode_in_a_fresh_process(tmp_path):
    import tensormesh
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(tensormesh.__file__)))
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    probes = {}
    for mode in ("control", "inference"):
        proc = subprocess.run([sys.executable, "-c", INFERENCE_SCRIPT, mode], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0 and proc.stdout.strip().endswith("OK"), \
            (mode, proc.stdout[-2000:], proc.stderr[-4000:])
        line = [s for s in proc.stdout.splitlines() if s.startswith("PROBE ")]
        assert len(line) == 1, proc.stdout[-2000:]
        probes[mode] = json.loads(line[0][len("PROBE "):])
    print("[measure] differentiability of tabulate in the points (control process): %s" % probes["control"])
    assert probes["inference"] == probes["control"], \
        "tabulate behaves differently after a first use under inference mode: %s vs %s" % (probes["inference"],
                                                                                            probes["control"])


# catches (test 7): evaluators, traces and assemblers at k >= 2 that do not work on CUDA or differ there from the CPU
# beyond round-off (tables copied in another dtype, a device mismatch in the cell groups)
@needs_cuda
@pytest.mark.parametrize("name, family, k", [("tri6c", "N1curl", 3), ("tet10c", "RT", 2), ("tet", "N1curl", 2)])
def test_devices(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    U = torch.randn(V.n_dofs, generator=gen(722), dtype=DT)
    ev = V.evaluator(2 * k)
    cpu_v, cpu_d = ev.value(U), derivative(ev, U)
    evc = V.evaluator(2 * k).cuda()
    close(evc.value(U.cuda()).cpu(), cpu_v, rtol=1e-12, atol=1e-12, what="value on CUDA")
    close(derivative(evc, U.cuda()).cpu(), cpu_d, rtol=1e-12, atol=1e-12, what="derivative on CUDA")
    fi = mesh.entities.interior_facets
    tr, trc = V.trace(fi, 2 * k), V.trace(fi, 2 * k).cuda()
    close(trc.value(U.cuda(), "plus").cpu(), tr.value(U, "plus"), rtol=1e-12, atol=1e-12, what="trace on CUDA")
    asm = volume_form(V)
    K = R.dense(asm())
    close(R.dense(volume_form(V).cuda()()), K, rtol=1e-12, atol=1e-12, what="assembler on CUDA")
