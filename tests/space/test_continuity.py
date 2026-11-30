"""Orientation and the discrete de Rham complex, without the trace evaluator.

Specification: sections 3.1 to 3.4 of the foundation design (draft 5); from section 6:
* test 11, second half: tangential continuity of N1curl on 3-D edges through V.tabulate
  from every incident cell;
* tangential continuity of N1curl and normal continuity of RT across every interior facet
  through V.tabulate, at matching points that I compute from facet_embed and EMBEDS
  (xi_q = sum_a lambda_a(r_q) v_{loc_K[a]}, section 3.4), with the canonical tangents and
  normals from the facet's own nodes (straight and curved); the continuity part of 6b for
  Lagrange spaces;
* test 13: the discrete de Rham identities pointwise at ev.x, straight and curved, with G and
  C built from edges / faces / face_edges and placed through entity_dofs, and the ranks;
* test 14, restricted to ev.value / ev.grad and continuity through V.tabulate: a degree-4
  sorted-frame nodal Lagrange family registered from this test through the protocol.

Skipped as a whole while ``tensormesh.space`` does not exist.
"""
import pytest
import torch

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space
space = R.space


def tabulator(V):
    return lambda xi, cells: V.tabulate(xi, cells)


# ======================================================================================
# test 11: N1curl on 3-D edges
# ======================================================================================
# catches (test 11): edge DOFs whose tangential traces differ between the cells around an
# edge (per-cell orientation instead of the sorted frame, eta = sigma(xi) or xi, a wrong
# D sigma), on straight and curved edges; and Whitney functions whose tangential trace on
# their own edge is not 1 (t = dx/dr from the edge's nodes, canonical direction)
@pytest.mark.parametrize("name", R.STRAIGHT_3D + R.CURVED_3D)
def test_n1curl_tangential_traces_agree_on_every_3d_edge(name):
    mesh = R.fixture(name)
    V = space(name, "N1curl", 1)
    r = torch.tensor([0.13, 0.5, 0.86], dtype=DT)
    _, te = R.edge_curve(mesh.points, R.edge_nodes(mesh), r)
    edof = V.entity_dofs(1)[:, 0]
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(201), dtype=DT)
    occurrences = []
    for m, forward, cells, edges in R.edge_occurrence_groups(mesh):
        val = V.tabulate(R.edge_ref_points(3, m, forward, r), cells)["value"]
        tang = torch.einsum("cpnd,cpd->cpn", val, te[edges])
        occurrences.append((m, edges, cells, tang, torch.einsum("cpn,rcn->cpr", tang, U[:, V.cell_dofs[cells]])))
    reference = torch.zeros((mesh.entities.n_edge, 3, 3), dtype=DT)
    visited = torch.zeros(mesh.entities.n_edge, dtype=torch.bool)
    for _, edges, _, _, field in occurrences:
        reference[edges] = field
        visited[edges] = True
    assert bool(visited.all()), "every edge must be seen from at least one cell"
    for m, edges, _, _, field in occurrences:
        close(field, reference[edges], what="tangential trace on edges seen as local edge %d" % m)
    for m, edges, cells, tang, _ in occurrences:
        own = (V.cell_dofs[cells] == edof[edges][:, None]).to(DT)[:, None, :].expand_as(tang)
        close(tang, own, what="phi . t on local edge %d (1 for the edge's own DOF, else 0)" % m)


# ======================================================================================
# interior facets
# ======================================================================================
def _own_facet_check(mesh, V, r, project):
    """From every cell of every facet: project(value, facet ids) of each local function at
    the matching points, against 'is this the facet's own DOF' times the expected constant."""
    ent = mesh.entities
    D = ent.dim
    fdof = V.entity_dofs(D - 1)[:, 0]
    for s in (0, 1):
        facets = torch.arange(ent.n_facet) if s == 0 else ent.interior_facets.cpu()
        codes = ent.facet_embed.cpu()[facets, s]
        cells = ent.facet_cells.cpu()[facets, s]
        for code in torch.unique(codes).tolist():
            sel = torch.nonzero(codes == code).reshape(-1)
            val = V.tabulate(R.embed_points(D, code, r), cells[sel])["value"]
            got, constant = project(val, facets[sel])
            own = (V.cell_dofs[cells[sel]] == fdof[facets[sel]][:, None]).to(DT)[:, None, :].expand_as(got)
            close(got, constant * own, what="own-facet trace, side %d, embedding %d" % (s, code))


# catches: N1curl tangential traces that jump across interior facets (2-D and 3-D, straight
# and curved) -- orientation by per-cell signs, wrong matching of the local frames, a
# transposed Jacobian on curved cells; in 2-D also phi . t = 1 for an edge's own DOF from both
# cells and 0 for the others
@pytest.mark.parametrize("name", R.MAIN)
def test_n1curl_tangential_continuity_across_interior_facets(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "N1curl", 1)
    r = R.random_ref_points(D - 1, 4, seed=211)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(212), dtype=DT)
    fi, f = R.side_fields(mesh, tabulator(V), V.cell_dofs, U, r)
    _, tangents, _ = R.facet_frames(mesh, fi, r)
    v = f["value"]
    for i, t in enumerate(tangents):
        tt = t[:, :, None, :]
        close((v[0] * tt).sum(-1), (v[1] * tt).sum(-1), what="tangential component %d" % i)
    if D == 2:
        _, (t_all,), _ = R.facet_frames(mesh, torch.arange(mesh.entities.n_facet), r)
        _own_facet_check(mesh, V, r, lambda val, fs: (torch.einsum("cqnd,cqd->cqn", val, t_all[fs]), 1.0))


# catches: RT normal traces that jump across interior facets (the outward-normal convention
# makes them jump wherever the two outward normals are opposite), |det J~| instead of det J~,
# flat normals on curved facets; and phi . N_c = 1 (2-D) / 2 (3-D) on a function's own facet
# from both cells, 0 for the other functions
@pytest.mark.parametrize("name", R.MAIN)
def test_rt_normal_continuity_across_interior_facets(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "RT", 1)
    r = R.random_ref_points(D - 1, 4, seed=221)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(222), dtype=DT)
    fi, f = R.side_fields(mesh, tabulator(V), V.cell_dofs, U, r)
    _, _, N = R.facet_frames(mesh, fi, r)
    v = f["value"]
    nn_ = N[:, :, None, :]
    close((v[0] * nn_).sum(-1), (v[1] * nn_).sum(-1), what="normal component")
    _, _, N_all = R.facet_frames(mesh, torch.arange(mesh.entities.n_facet), r)
    _own_facet_check(mesh, V, r, lambda val, fs: (torch.einsum("cqnd,cqd->cqn", val, N_all[fs]),
                                                   1.0 if D == 2 else 2.0))


# catches (test 6b, continuity): Lagrange spaces (mesh order, degree 1 on curved meshes,
# lagrange_dofmap degrees) whose values jump across interior facets, e.g. edge DOFs not
# reversed on edges traversed backwards
@pytest.mark.parametrize("name, degree", [("tri", 2), ("tri", 3), ("gen-tri", 3), ("tri6c", 2), ("tri6c", 3),
                                          ("tri10", 3), ("tet", 2), ("gen-tet", 2), ("tet10c", 2), ("tet10c", 1)])
def test_lagrange_continuity_across_interior_facets(name, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "Lagrange", degree)
    r = R.random_ref_points(D - 1, 4, seed=231)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(232), dtype=DT)
    _, f = R.side_fields(mesh, tabulator(V), V.cell_dofs, U, r)
    close(f["value"][0], f["value"][1], what="Lagrange trace")


# ======================================================================================
# test 13: discrete de Rham complex
# ======================================================================================
# catches (test 13): Piola maps that are wrong on curved cells, where no polynomial lies in
# the mapped spaces -- the transposed or straight-chord Jacobian, |det| instead of det J~,
# inconsistent orientations between the P1, N1curl and RT spaces: pointwise at ev.x,
# N1curl(G u) = grad P1(u), curl N1curl(G u) = 0, RT(C w) = curl N1curl(w), div RT(C w) = 0,
# with G and C from edges / faces / face_edges placed through entity_dofs; and the ranks
@pytest.mark.parametrize("name", R.MAIN)
def test_discrete_de_rham_identities(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    P1, NED = space(name, "Lagrange", 1), space(name, "N1curl", 1)
    evP, evN = P1.evaluator(quadrature_order=2), NED.evaluator(quadrature_order=2)
    close(evN.x, evP.x, what="the spaces share the physical quadrature points")
    close(evN.JxW, evP.JxW, what="the spaces share the weights")
    G, C = R.incidence(ent)
    assert int(torch.linalg.matrix_rank(G)) == ent.n_vertex - 1
    vdof, edof = P1.entity_dofs(0)[:, 0], NED.entity_dofs(1)[:, 0]
    Gd = torch.zeros(NED.n_dofs, P1.n_dofs, dtype=DT)
    Gd[edof[:, None], vdof[None, :]] = G
    gen = torch.Generator().manual_seed(241)
    u = torch.randn(2, P1.n_dofs, generator=gen, dtype=DT)
    Gu = u @ Gd.T
    close(evN.value(Gu), evP.grad(u), what="N1curl(G u) = grad P1(u)")
    curl = evN.curl(Gu)
    scale = float(evN.curl(torch.randn(NED.n_dofs, generator=gen, dtype=DT)).abs().max())
    close(curl, torch.zeros_like(curl), atol=1e-11 * scale, what="curl N1curl(G u) = 0")
    if D == 3:
        assert int(torch.linalg.matrix_rank(C)) == ent.n_edge - ent.n_vertex + 1
        RT = space(name, "RT", 1)
        evR = RT.evaluator(quadrature_order=2)
        close(evR.x, evN.x, what="RT shares the quadrature points")
        fdof = RT.entity_dofs(2)[:, 0]
        Cd = torch.zeros(RT.n_dofs, NED.n_dofs, dtype=DT)
        Cd[fdof[:, None], edof[None, :]] = C
        w = torch.randn(2, NED.n_dofs, generator=gen, dtype=DT)
        Cw = w @ Cd.T
        close(evR.value(Cw), evN.curl(w), what="RT(C w) = curl N1curl(w)")
        div = evR.div(Cw)
        scale = float(evR.div(torch.randn(RT.n_dofs, generator=gen, dtype=DT)).abs().max())
        close(div, torch.zeros_like(div), atol=1e-11 * scale, what="div RT(C w) = 0")


# ======================================================================================
# test 14: a degree-4 sorted-frame family registered through the protocol
# ======================================================================================
CUSTOM_MESHES = ["tri", "gen-tri", "tri6c", "tet", "gen-tet", "tet10c"]
CUSTOM_STRAIGHT = ["tri", "gen-tri", "tet", "gen-tet"]


def custom_space(name):
    return space(name, R.register_custom(), 4)


# catches: a FunctionSpace that does not build cell_dofs from the protocol (dofs_per_entity,
# the entity tables read on the sorted reference cell, cell_perm) or that numbers the DOFs
# otherwise than offset[d] + entity_id * k_d + j; wrong attributes of a protocol family
@pytest.mark.parametrize("name", CUSTOM_MESHES)
def test_custom_family_numbering(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = custom_space(name)
    offsets, k, n = R.custom_layout(ent)
    assert V.n_dofs == n and V.nb == (15 if D == 2 else 35)
    assert (V.frame, V.mapping, V.derivative) == ("sorted", "identity", "grad")
    assert tuple(V.value_shape) == () and tuple(V.derivative_shape) == (D,)
    counts = [ent.n_vertex, ent.n_edge] + ([ent.n_face] if D == 3 else []) + [ent.n_cell]
    for d, (o, kd, c) in enumerate(zip(offsets, k, counts)):
        assert torch.equal(V.entity_dofs(d), o + torch.arange(c * kd).reshape(c, kd)), "entity_dofs(%d)" % d
    assert torch.equal(V.cell_dofs, R.custom_cell_dofs(mesh))


# catches: dual functionals of a protocol family placed in the wrong frame -- edge points not
# counted from the lower vertex id (reversal), face points in a cell's local frame instead of
# the face's canonical one, cell points in the mesh frame instead of the sorted one (the
# triangle's three cell DOFs move under the sorting permutation), straight edges on curved
# meshes: every DOF is the value of fn at its own node
@pytest.mark.parametrize("name", CUSTOM_MESHES)
def test_custom_family_dofs_sit_at_their_nodes(name):
    mesh = R.fixture(name)
    V = custom_space(name)

    def f(x):
        return torch.sin(1.1 * x[:, 0] + 0.4) * torch.cos(0.8 * x[:, 1]) + x[:, -1] ** 2
    close(V.interpolate(f), f(R.custom_node_positions(mesh)), what="degree-4 DOFs = nodal values")


# catches (test 14): the identity map in the sorted frame done wrong -- value tables at
# sigma(xi) or xi instead of sigma^{-1}(xi), a gradient without D sigma^{-T} or with the
# transposed Jacobian: interpolants of degree-4 polynomials are exact in ev.value and ev.grad
@pytest.mark.parametrize("name", CUSTOM_STRAIGHT)
def test_custom_family_interpolants_of_degree_four_are_exact(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = custom_space(name)
    ev = V.evaluator(quadrature_order=4)
    p = R.Polynomial(D, 4, seed=251)
    u = V.interpolate(p)
    x, _ = R.Geometry(mesh).map(R.cell_class(D).get_quadrature(4, DT)[1])
    close(ev.value(u), p(x.reshape(-1, D)).reshape(x.shape[:2]), atol=1e-9, what="degree-4 value")
    close(ev.grad(u), p.grad(x.reshape(-1, D)).reshape(x.shape), atol=1e-9, what="degree-4 gradient")


# catches (test 14): the same errors at arbitrary reference points and on curved cells:
# V.tabulate of the protocol family equals phi^(sigma^{-1}(xi)) and J~^{-T} grad phi^
@pytest.mark.parametrize("name", CUSTOM_MESHES)
def test_custom_family_tabulate_is_the_mapped_reference_basis(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = custom_space(name)
    xi = R.random_ref_points(D, 5, seed=252)
    ref = R.mapped_sorted_identity(R.Geometry(mesh), xi, R.CUSTOM)
    tab = V.tabulate(xi)
    assert set(tab) == {"value", "grad"}
    close(tab["value"], ref["value"], atol=1e-9, what="degree-4 tabulate value")
    close(tab["grad"], ref["grad"], atol=1e-9, what="degree-4 tabulate grad")


# catches (test 14): traces that do not agree from both sides of interior facets -- edge DOFs
# under reversal, face DOFs under all face orientations, on straight and curved meshes
@pytest.mark.parametrize("name", CUSTOM_MESHES)
def test_custom_family_continuity_across_interior_facets(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = custom_space(name)
    r = R.random_ref_points(D - 1, 5, seed=253)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(254), dtype=DT)
    _, f = R.side_fields(mesh, tabulator(V), V.cell_dofs, U, r)
    close(f["value"][0], f["value"][1], atol=1e-9, what="degree-4 trace")
