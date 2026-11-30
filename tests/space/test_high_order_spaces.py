"""Tests 3 and 4 of section 5 of the high-order design (unit 6, draft 3; sections 1 to 4 and 9 normative, item 9.7 for
the corrections): conformity and interpolation of "N1curl" and "RT" of degree 2 to 4 on meshes, through the real
``FunctionSpace`` (numbering, ``interpolate``, ``tabulate``, ``trace``) on top of the families.

* Conformity (test 3) on meshes whose global vertex ids are randomly permuted, with the control that every relative
  position of a shared facet in its two sorted cells and both signs of det J~ occur (``_reference.random_id_mesh``),
  straight and curved, k = 2, 3 and 4 in 2-D, k = 2, 3 in 3-D, and k = 4 in 3-D on the two tiny meshes of item 9.7.
* Interpolation (test 4): functions of the space reproduced on straight meshes (my own point location) and on a single
  curved cell (Newton inversion of the map); P_{k-1}^D reproduced; ``interpolate`` against my own entity integrals on
  curved meshes (edges and faces through their own nodes); order k of the interpolation error; complex fields.

Every expected value comes from ``_reference.py`` (my own dual basis and its Piola maps, my own numbering, DOFs, facet
geometry, point location), never from the feature. Skipped with "feature not implemented yet" while
``get_family("N1curl").supports(Triangle, 2)`` is false.
"""
import math

import pytest
import torch

from . import _reference as R
from ._reference import DT, close

pytestmark = pytest.mark.skipif(
    not R.ho_available(), reason="feature not implemented yet: get_family('N1curl').supports(Triangle, 2) is False")

FAMS = R.HO_FAMILIES
SQUARE = ["ho-tri", "ho-tri6c"]
#: (mesh, family, k) of the conformity and numbering tests
CONF = ([(name, f, k) for name in SQUARE for f in FAMS for k in (2, 3, 4)]
        + [(name, f, k) for name in ("ho-tet", "ho-tet10c") for f in FAMS for k in (2, 3)]
        + [(name, f, 4) for name in ("ho-tet-small", "ho-tet10c") for f in FAMS])
STRAIGHT = ([("ho-tri", f, k) for f in FAMS for k in (2, 3, 4)] + [("ho-tet", f, k) for f in FAMS for k in (2, 3)]
            + [("ho-tet-small", f, 4) for f in FAMS])
CURVED = [(name, f, k) for name in ("ho-tri6c", "ho-tet10c") for f in FAMS for k in (2, 3, 4)]


def space(name, family, k):
    return R.space(name, family, k)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def continuous_part(family, n, jump):
    """(the component that must be continuous, the other one): tangential and normal for N1curl, the reverse for RT."""
    tang, norm = R.tangential(n, jump), (n * jump).sum(-1)
    return (tang, norm) if family == "N1curl" else (norm, tang)


def trace_component(family, n, v):
    """The tangential (N1curl) / normal (RT) trace of values v [..., D] with the unit normals n."""
    return R.tangential(n, v) if family == "N1curl" else (n * v).sum(-1)


# ======================================================================================
# test 3: numbering, conformity
# ======================================================================================
# catches (test 3, items 7, 9.7): conformity meshes on which an orientation error of face DOFs could hide -- every
# pair (position of the facet in the sorted minus cell, position in the sorted plus cell) occurs on the interior facets
# (16 pairs in 3-D, 9 in 2-D), det J~ takes both signs, and my positions are MeshEntities.facet_sorted_local
@pytest.mark.parametrize("name", ["ho-tri", "ho-tri6c", "ho-tet", "ho-tet-small", "ho-tet10c"])
def test_meshes_cover_every_relative_position(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    ranks, signs = R.relative_positions(mesh)
    pairs = {(int(a), int(b)) for a, b in ranks.tolist()}
    assert pairs == {(a, b) for a in range(D + 1) for b in range(D + 1)}, sorted(pairs)
    assert bool((signs > 0).any()) and bool((signs < 0).any()), "det J~ of one sign only"
    assert torch.equal(ranks, ent.facet_sorted_local.cpu()[ent.interior_facets.cpu()])


# catches (constraint 2, 2.2, test 3): a generic numbering that assumes one DOF per entity, or a family whose counts
# disagree with the numbering: n_dofs, nb, dofs_per_entity, cell_dofs (the local order of the protocol read on the
# sorted reference cell, every entity's DOFs in the order of its functionals) and entity_dofs (dof = offset[d] +
# entity_id k_d + j) against my own numbering
@pytest.mark.parametrize("name, family, k", CONF)
def test_numbering_with_several_dofs_per_entity(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    _, kd, total = R.ho_layout(mesh, family, k)
    assert V.n_dofs == total and V.nb == R.ho_dimension(family, D, k) and tuple(V.dofs_per_entity) == kd
    assert torch.equal(V.cell_dofs.cpu(), R.ho_cell_dofs(mesh, family, k)), "cell_dofs"
    for d in range(D + 1):
        assert torch.equal(V.entity_dofs(d), R.ho_entity_dofs(mesh, family, k, d)), "entity_dofs(%d)" % d


# catches (3.2, test 3): tangential (N1curl) / normal (RT) traces that jump across interior facets -- face DOFs
# oriented by the cell instead of the sorted frame, the two parameters of a face swapped on some of its positions in
# the sorted cell (visible only where the facet sits at different positions in its two cells: all of them occur here,
# test above), edge DOFs reversed, a wrong sign of det J~ on curved cells: for random DOF vectors, through
# TraceEvaluator at the matching points, straight and curved; control: the other component does jump
@pytest.mark.parametrize("name, family, k", CONF)
def test_continuity_through_the_trace(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    tr = V.trace(mesh.entities.interior_facets, quadrature_order=4)
    U = torch.randn(3, V.n_dofs, generator=gen(301), dtype=DT)
    vm, vp = tr.value(U, "minus"), tr.value(U, "plus")
    scale = float(vm.abs().max())
    cont, other = continuous_part(family, tr.normal, vm - vp)
    close(cont, torch.zeros_like(cont), rtol=0, atol=1e-10 * scale, what="the conforming component jumps")
    assert float(other.abs().max()) > 1e-3 * scale, "control: the other component does not jump"


# catches (3.2, test 3, item 9.7): the same through V.tabulate at matching points that I compute myself from
# facet_embed and EMBEDS (the cell tables and fold_sorted, which the trace does not use), with the canonical tangents
# and normal from each facet's own nodes (curved facets included)
@pytest.mark.parametrize("name, family, k", CONF)
def test_continuity_through_tabulate(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    r = R.random_ref_points(D - 1, 4, seed=302)
    U = torch.randn(2, V.n_dofs, generator=gen(303), dtype=DT)
    fi, f = R.side_fields(mesh, lambda xi, cells: V.tabulate(xi, cells), V.cell_dofs, U, r)
    _, tangents, N = R.facet_frames(mesh, fi, r)
    jump = f["value"][0] - f["value"][1]                                      # [F, Q, R, D]
    scale = float(f["value"].abs().max())
    tt = [t[:, :, None, :] for t in tangents]
    nn_ = N[:, :, None, :]
    if family == "N1curl":
        for i, t in enumerate(tt):
            size = float(t.norm(dim=-1).max())
            close((jump * t).sum(-1), torch.zeros(jump.shape[:-1], dtype=DT), rtol=0, atol=1e-10 * scale * size,
                  what="tangential component %d" % i)
        other, size = (jump * nn_).sum(-1), float(nn_.norm(dim=-1).max())
    else:
        size = float(nn_.norm(dim=-1).max())
        close((jump * nn_).sum(-1), torch.zeros(jump.shape[:-1], dtype=DT), rtol=0, atol=1e-10 * scale * size,
              what="normal component")
        other, size = (jump * tt[0]).sum(-1), float(tt[0].norm(dim=-1).max())
    assert float(other.abs().max()) > 1e-3 * scale * size, "control: the other component does not jump"


# catches (3.2, test 3): edge DOFs of 3-D N1curl whose tangential trace along an edge differs between the cells around
# it (an edge reversed in some cells, edge functionals counted from the other end for k >= 2): from every cell around
# every edge, through V.tabulate at points of the curved edge, the tangential component agrees; control: the full
# vector differs between cells
@pytest.mark.parametrize("name, k", [("ho-tet", 2), ("ho-tet", 3), ("ho-tet10c", 2), ("ho-tet10c", 3), ("ho-tet10c", 4),
                                     ("ho-tet-small", 4)])
def test_n1curl_tangential_component_along_3d_edges(name, k):
    mesh = R.fixture(name)
    V = space(name, "N1curl", k)
    r = torch.tensor([0.13, 0.5, 0.86], dtype=DT)
    _, te = R.edge_curve(mesh.points, R.edge_nodes(mesh), r)
    U = torch.randn(2, V.n_dofs, generator=gen(304), dtype=DT)
    first, full = {}, {}
    worst, spread, scale = 0.0, 0.0, 0.0
    for m, forward, cells, edges in R.edge_occurrence_groups(mesh):
        val = V.tabulate(R.edge_ref_points(3, m, forward, r), cells)["value"]              # [C, P, nb, 3]
        fld = torch.einsum("cpnd,bcn->bcpd", val, U[:, V.cell_dofs[cells]])
        tang = (fld * te[edges][None]).sum(-1)                                           # [B, C, P]
        scale = max(scale, float(fld.abs().max()))
        for i, e in enumerate(edges.tolist()):
            if e not in first:
                first[e], full[e] = tang[:, i], fld[:, i]
            else:
                worst = max(worst, float((tang[:, i] - first[e]).abs().max()))
                spread = max(spread, float((fld[:, i] - full[e]).abs().max()))
    assert len(first) == mesh.entities.n_edge
    assert worst <= 1e-10 * scale, "tangential components along an edge differ by %.3e (scale %.3e)" % (worst, scale)
    assert spread > 1e-3 * scale, "control: the full vector does not differ between the cells of an edge"


def all_facet_traces(mesh, V, family, U):
    """The tangential / normal trace of U on every facet from its minus cell and on every interior facet from its plus
    cell, at the trace's points (order 4): ([F, Q, ...], [F_int, Q, ...], the largest |value|)."""
    ent = mesh.entities
    tr = V.trace(torch.arange(ent.n_facet), quadrature_order=4)
    vm = tr.value(U, "minus")
    trp = V.trace(ent.interior_facets, quadrature_order=4)
    vp = trp.value(U, "plus")
    return trace_component(family, tr.normal, vm), trace_component(family, trp.normal, vp), \
        max(float(vm.abs().max()), float(vp.abs().max()))


# catches (3.2, items 9.7, test 3): cell-interior DOFs whose functions have a tangential (N1curl) / normal (RT) trace
# on some facet (functionals of the cell built with the wrong pull-back or entity, interior functions that are not
# bubbles): a vector supported on the cell DOFs has zero such trace on every facet, from both sides; control: the full
# vector trace does not vanish
@pytest.mark.parametrize("name, family, k", [c for c in CONF if R.ho_dofs_per_entity(c[1], 2 if c[0] in SQUARE else 3,
                                                                                         c[2])[-1] > 0])
def test_cell_interior_dofs_have_no_trace(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    U = torch.zeros(2, V.n_dofs, dtype=DT)
    cells = R.ho_entity_dofs(mesh, family, k, D).reshape(-1)
    U[:, cells] = torch.randn(2, len(cells), generator=gen(305), dtype=DT)
    tm, tp, scale = all_facet_traces(mesh, V, family, U)
    close(tm, torch.zeros_like(tm), rtol=0, atol=1e-10 * scale, what="trace of interior DOFs (minus side)")
    close(tp, torch.zeros_like(tp), rtol=0, atol=1e-10 * scale, what="trace of interior DOFs (plus side)")
    assert scale > 1e-3, "control: the full trace of the interior functions does not vanish"


# catches (3.2, items 9.7, test 3): facet DOFs that leak into the tangential / normal trace on other facets or have
# none on their own (a face functional of the wrong entity, face DOFs of one face numbered on another): a vector
# supported on one facet's DOFs (an interior and a boundary facet) has a non-zero trace on that facet, from both sides,
# and a zero one on every other facet; for 3-D N1curl also one edge's DOFs: non-zero only on the facets around the edge
@pytest.mark.parametrize("name, family, k", CONF)
def test_one_facet_dofs_trace_on_that_facet_only(name, family, k):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, k)
    fi, bf = ent.interior_facets.cpu(), ent.boundary_facets.cpu()
    cases = [("facet", int(fi[len(fi) // 3])), ("facet", int(bf[len(bf) // 2]))]
    if family == "N1curl" and D == 3:
        cases.append(("edge", int(ent.face_edges.cpu()[int(fi[len(fi) // 2]), 1])))
    is_interior = torch.zeros(ent.n_facet, dtype=torch.bool)
    is_interior[fi] = True
    for what, eid in cases:
        dofs = R.ho_entity_dofs(mesh, family, k, D - 1 if what == "facet" else 1)[eid]
        U = torch.zeros(V.n_dofs, dtype=DT)
        U[dofs] = torch.randn(len(dofs), generator=gen(306 + eid), dtype=DT)
        tm, tp, scale = all_facet_traces(mesh, V, family, U)
        if what == "facet":
            on = torch.zeros(ent.n_facet, dtype=torch.bool)
            on[eid] = True
        else:
            on = (ent.face_edges.cpu() == eid).any(1)
        on_int = on[fi]
        size_m = tm.reshape(ent.n_facet, -1).abs().max(1).values
        size_p = tp.reshape(len(fi), -1).abs().max(1).values
        assert bool((size_m[on] > 1e-3 * scale).all()), "%s %d: no trace on its own facets (minus side)" % (what, eid)
        assert bool((size_p[on_int] > 1e-3 * scale).all()), "%s %d: no trace on its own facets (plus side)" % (what, eid)
        close(size_m[~on], torch.zeros(int((~on).sum()), dtype=DT), rtol=0, atol=1e-10 * scale,
              what="%s %d: trace on the other facets (minus side)" % (what, eid))
        close(size_p[~on_int], torch.zeros(int((~on_int).sum()), dtype=DT), rtol=0, atol=1e-10 * scale,
              what="%s %d: trace on the other facets (plus side)" % (what, eid))


# ======================================================================================
# test 4: interpolation
# ======================================================================================
# catches (3.5, test 4): interpolation that does not invert the basis on meshes -- functionals evaluated in the mesh
# frame instead of the sorted one, face parameters swapped, the wrong pull-back on a cell, a family whose dual() and
# tabulate() disagree on some entity: a random function of the space (my own mapped basis, evaluated through my own
# point location) is reproduced by V.interpolate, on straight meshes with permuted ids
@pytest.mark.parametrize("name, family, k", STRAIGHT)
def test_functions_of_the_space_are_reproduced(name, family, k):
    mesh = R.fixture(name)
    V = space(name, family, k)
    U = torch.randn(V.n_dofs, generator=gen(401), dtype=DT)

    def fn(x):
        return R.field_at(mesh, family, k, V.cell_dofs, U, x).to(x.dtype)
    close(V.interpolate(fn), U, rtol=1e-10, atol=1e-10, what="interpolate(a function of the space)")


# catches (3.1, 3.5, items 9.7, test 4): the same on one curved cell (straight-chord geometry for the functionals,
# a pull-back that is not Piola-invariant on curved entities, the wrong cell pull-back J~^T / adj(J~)): my own mapped
# basis at points located by Newton's method is reproduced; k = 2 to 4, 2-D and 3-D, two cells
@pytest.mark.parametrize("family", FAMS)
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_functions_of_the_space_are_reproduced_on_a_curved_cell(family, D, k):
    for seed in (410, 411):
        mesh = R.single_cell_mesh(D, seed)
        V = R.api("FunctionSpace")(mesh, family, k)
        U = torch.randn(V.n_dofs, generator=gen(seed), dtype=DT)

        def fn(x):
            where = (torch.zeros(x.shape[0], dtype=torch.long), R.invert_cell(mesh, x))
            return R.field_at(mesh, family, k, V.cell_dofs, U, x, where=where).to(x.dtype)
        close(V.interpolate(fn), U, rtol=1e-10, atol=1e-10, what="interpolate on a curved cell (seed %d)" % seed)


# catches (3.4, 3.5, test 4): P_{k-1}^D not reproduced on straight meshes (functionals or basis of the wrong space, a
# missing scale of N_c, J_e^T on faces): the interpolant of a random field of P_{k-1}^D equals it at my own quadrature
# points, with its curl / div
@pytest.mark.parametrize("name, family, k", STRAIGHT)
def test_polynomials_of_degree_k_minus_one_are_reproduced(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    g = R.PolyField(D, k - 1, seed=402)
    u = V.interpolate(g)
    t = R.tables(mesh, family, k, R.own_rule(D, 4))
    x = t["x"].reshape(-1, D)
    val = R.field_tables(t["value"], u, V.cell_dofs)
    close(val, g(x).reshape(val.shape), rtol=1e-10, atol=1e-10, what="P_{k-1} values")
    der = R.field_tables(t["der"], u, V.cell_dofs)
    exact = g.curl(x) if family == "N1curl" else g.div(x)
    close(der, exact.reshape(der.shape), rtol=1e-9, atol=1e-9, what="P_{k-1} derivative")


# catches (2.3, 3.1, items 9.7, test 4): interpolation on curved meshes with the wrong functionals -- edges and faces
# taken straight, the facet normal normalised or reversed, the cell pull-back J~^T for RT or adj(J~) for N1curl, the
# cell read in the mesh frame, a face parametrisation off the canonical order, test functions in another order:
# V.interpolate(g) equals my own entity integrals (own_dofs: every edge and face through its own nodes, the cell in
# its sorted frame, my own rules) for a polynomial g whose integrands the named rules integrate exactly (degree 2 in
# 2-D, 1 in 3-D); also on the straight meshes
@pytest.mark.parametrize("name, family, k", CURVED + STRAIGHT)
def test_interpolate_equals_my_entity_integrals(name, family, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, k)
    g = R.PolyField(D, 2 if D == 2 else 1, seed=403)
    expected = R.own_dofs(mesh, family, k, g)
    close(V.interpolate(g), expected, rtol=1e-11, atol=1e-11, what="interpolate vs my entity integrals")


#: interpolation errors: (D, family, k) -> the two meshes (k x k squares / k^3 cubes) of the rate
RATE_LEVELS = {2: (4, 8), 3: (2, 4)}


# catches (3.4, test 4): an interpolation of the wrong order (functionals that only reproduce lower degrees, a wrong
# derivative): the L2 error and the curl / div error of the interpolant of a smooth field (SmoothField, non-zero curl
# and div) decrease at the rate k between two sheared unit grids (measured with my mock: see the [measure] lines)
@pytest.mark.parametrize("family", FAMS)
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("k", [2, 3])
def test_interpolation_error_is_of_order_k(family, D, k):
    g = R.SmoothField(D, seed=404)
    exact_der = g.curl if family == "N1curl" else g.div
    errors = []
    for level, n in enumerate(RATE_LEVELS[D]):
        mesh = R.unit_grid(D, n, seed=405 + level, kind="sheared")
        V = R.api("FunctionSpace")(mesh, family, k)
        u = V.interpolate(g)
        rule = R.own_rule(D, k + 3)
        errors.append((R.error_norm(mesh, family, k, V.cell_dofs, u, g, rule),
                       R.error_norm(mesh, family, k, V.cell_dofs, u, exact_der, rule, key="der")))
    r0, r1 = R.rate(errors[0][0], errors[1][0]), R.rate(errors[0][1], errors[1][1])
    print("[measure] interpolation %s D=%d k=%d: L2 %.3e -> %.3e (rate %.2f), %s %.3e -> %.3e (rate %.2f)"
          % (family, D, k, errors[0][0], errors[1][0], r0, "curl" if family == "N1curl" else "div",
             errors[0][1], errors[1][1], r1))
    assert k - 0.4 < r0 < k + 0.8, "L2 rate %.2f, expected %d" % (r0, k)
    assert k - 0.4 < r1 < k + 0.8, "derivative rate %.2f, expected %d" % (r1, k)


# catches (test 4): complex fields interpolated wrongly (the imaginary part dropped or conjugated, a real result): the
# interpolant of g_r + i g_i is complex128 and equals interpolate(g_r) + i interpolate(g_i), straight and curved
@pytest.mark.parametrize("name, family, k", [("ho-tri6c", f, 3) for f in FAMS] + [("ho-tet", f, 2) for f in FAMS]
                         + [("ho-tet10c", f, 3) for f in FAMS])
def test_interpolate_complex(name, family, k):
    D = R.fixture(name).entities.dim
    V = space(name, family, k)
    gr, gi = R.SmoothField(D, seed=406), R.SmoothField(D, seed=407)
    uc = V.interpolate(lambda x: torch.complex(gr(x), gi(x)))
    assert uc.dtype == torch.complex128 and tuple(uc.shape) == (V.n_dofs,)
    close(uc, torch.complex(V.interpolate(gr), V.interpolate(gi)), rtol=1e-13, atol=1e-13, what="complex interpolate")
    assert float(uc.imag.abs().max()) > 1e-3
