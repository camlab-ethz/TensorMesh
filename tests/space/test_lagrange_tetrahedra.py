"""Continuous Lagrange spaces of degrees 3 and 4 on tetrahedra.

They complete the first space of the three-dimensional sequence P_k -> N1curl_k -> RT_k -> DG_{k-1} for
k = 3, 4. Their edge and face DOFs are numbered through ``mesh.entities`` in the canonical frame of each
entity (vertices in ascending global id), so the numbering has to be right for every orientation in
which a cell can hold an edge or a face; the three DOFs of a face at degree 4 are permuted by it.

* the layout of the lattice nodes on the reference cell: DOFs per entity, the canonical order of the
  DOFs of an edge and of a face, the slot tables for every orientation;
* unisolvence of the reference basis: identity at the nodes, reproduction of every monomial;
* the numbering: counts, ``entity_dofs``, every global DOF is one physical node seen alike from all of
  its cells (straight and curved meshes with shuffled cells, local vertex orders and vertex ids); the
  numbering of every degree ``lagrange_dofmap`` supports is unchanged; the mesh-node numbering at the
  mesh order (tetra20, tetra35) reads faces in their canonical frame;
* continuity of traces across faces under random permutations, with a control that a misordered face
  DOF is detected;
* interpolation reproduces P_k (values and gradients) on straight meshes;
* boundary DOFs are the closure of the selected faces;
* Poisson on sheared structured grids converges at the rates k + 1 in L2 and k in H1.

The values are checked against the independent nodal basis, geometry and point location of
``_reference.py``.
"""
import itertools
import math

import pytest
import torch

from tensormesh.assemble.topology import lagrange_dofmap
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.operator import Condenser

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space

CELLS = {2: Triangle, 3: Tetrahedron}


def FS(mesh, degree):
    return api("FunctionSpace")(mesh, family="Lagrange", degree=degree)


def layout(cell, degree):
    from tensormesh.space.families import _lagrange_layout
    return _lagrange_layout(cell, degree)


def lattice(cell, degree):
    """[nb, D + 1] integer barycentric coordinates degree * lambda of the nodes of get_basis(degree)."""
    xi = cell.get_basis(degree, DT)
    lam = R.bary(xi) * degree
    out = torch.round(lam).long()
    assert torch.allclose(lam, out.to(DT), atol=1e-10)
    return out


def node_positions(mesh, degree):
    """x [E, nb, D]: the physical node of every local slot, F_K(get_basis(degree)), my own geometry."""
    x, _ = R.Geometry(mesh).map(Tetrahedron.get_basis(degree, DT))
    return x


def random_mesh(seed, order=1, n=(2,)):
    """A cube grid with its cells, their local vertex orders and every point id shuffled, on which every
    relative position of the cells around a face occurs and det J~ has both signs."""
    return R.random_id_mesh(3, n, order, seed=seed, curved=order == 2)


# ======================================================================================
# layout of the lattice nodes
# ======================================================================================
# catches: a wrong number of DOFs per entity (face and cell nodes lumped together, the "interior"
# of Element.classify_nodes), a canonical order of edge or face DOFs other than the documented one,
# canonical coordinates that are not integer barycentric coordinates of the degree (a vertex row
# [1] instead of [degree])
@pytest.mark.parametrize("D, degree", [(3, 1), (3, 2), (3, 3), (3, 4), (2, 1), (2, 3), (2, 4), (2, 6)])
def test_layout_counts_and_canonical_orders(D, degree):
    lay = layout(CELLS[D], degree)
    expected = tuple(math.comb(degree - 1, d) for d in range(D + 1))
    assert lay.counts == expected
    assert api("get_family")("Lagrange").dofs_per_entity(CELLS[D], degree) == expected
    assert lay.canonical[0].tolist() == [[degree]]
    for d, rows in enumerate(lay.canonical):
        assert rows.dtype == torch.long and tuple(rows.shape) == (expected[d], d + 1), d
        assert bool((rows.sum(1) == degree).all()) and bool((rows > 0).all()), d
    assert lay.canonical[1].tolist() == [[degree - j, j] for j in range(1, degree)]
    if D == 3:
        faces = {3: [[1, 1, 1]], 4: [[2, 1, 1], [1, 2, 1], [1, 1, 2]]}.get(degree, [])
        assert lay.canonical[2].tolist() == faces
    total = sum(c * math.comb(D + 1, d + 1) for d, c in enumerate(expected))
    assert total == lattice(CELLS[D], degree).shape[0] == math.comb(degree + D, D)


# catches: a slot table that sends a DOF of an edge or face to a node of another entity, or to the
# node of another lattice position, for any of the orientations of the entity in the cell
@pytest.mark.parametrize("D, degree", [(3, 2), (3, 3), (3, 4), (2, 3), (2, 5)])
def test_layout_slot_tables(D, degree):
    cell = CELLS[D]
    lay = layout(cell, degree)
    lat = lattice(cell, degree)
    for d in range(1, D):
        local = cell.edge.tolist() if d == 1 else [list(f) for f in cell.face]
        table = lay.entity_slots[d - 1]
        orders = list(itertools.permutations(range(d + 1)))
        assert tuple(table.shape) == (len(local), len(orders), lay.counts[d])
        for m, loc in enumerate(local):
            on_entity = {i for i in range(lat.shape[0])
                         if set(torch.nonzero(lat[i]).reshape(-1).tolist()) == set(loc)}
            for c, p in enumerate(orders):
                assert set(table[m, c].tolist()) == on_entity
                for j, t in enumerate(lay.canonical[d].tolist()):
                    row = lat[table[m, c, j]]
                    assert [int(row[loc[p[a]]]) for a in range(d + 1)] == t
    assert torch.equal(lat[lay.vertex_slots], degree * torch.eye(D + 1, dtype=torch.long))
    assert bool((lat[lay.cell_slots] > 0).all())


# ======================================================================================
# the reference basis
# ======================================================================================
# catches: a reference basis that is not nodal or does not span P_k (nodes that are not unisolvent):
# the basis is the identity at its nodes, its Vandermonde matrix is well conditioned, and
# sum_i m(node_i) phi_i(x) = m(x) for every monomial m of degree <= k at random points
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_reference_basis_is_unisolvent_and_reproduces_monomials(degree):
    fam = api("get_family")("Lagrange")
    nodes = Tetrahedron.get_basis(degree, DT)
    exps = R.exponents(3, degree)
    V, _ = R.monomials(nodes, exps)
    assert V.shape == (nodes.shape[0], nodes.shape[0])
    cond = float(torch.linalg.cond(V))
    print("[measure] Vandermonde condition number, degree %d: %.3e" % (degree, cond))
    assert cond < 1e4
    # the nodal basis carries the round-off of the Vandermonde system: about eps * cond (2e-12 at degree 4 on
    # Linux, the tolerance is 1e-14 * cond)
    tol = 1e-14 * cond
    tab = fam.tabulate(Tetrahedron, degree, nodes)
    close(tab["value"], torch.eye(nodes.shape[0], dtype=DT), rtol=0, atol=tol, what="phi_i(node_j)")
    x = R.random_ref_points(3, 40, seed=301)
    tab = fam.tabulate(Tetrahedron, degree, x)
    mx, gx = R.monomials(x, exps)
    close(tab["value"] @ V, mx, atol=max(1e-11, tol), what="monomials from the nodal basis")
    close(torch.einsum("pnd,nm->pmd", tab["grad"], V), gx, atol=max(1e-10, 10 * tol), what="their gradients")


# catches: dual functionals of the family that do not sit at the nodes of their entity in its
# canonical frame (the documented reference, not used by FunctionSpace)
@pytest.mark.parametrize("degree", [3, 4])
def test_dual_lists_the_canonical_nodes(degree):
    dual = api("get_family")("Lagrange").dual(Tetrahedron, degree)
    lay = layout(Tetrahedron, degree)
    assert len(dual) == 4
    for d in (1, 2):
        points, weights = dual[d]
        close(points, lay.canonical[d][:, 1:].to(DT) / degree, atol=0, what="dual points of dimension %d" % d)
        assert torch.equal(weights, torch.eye(lay.counts[d], dtype=DT))
    if degree == 3:
        assert dual[3] is None
    else:
        close(dual[3][0], torch.full((1, 3), 0.25, dtype=DT), atol=1e-15, what="the cell node")


# ======================================================================================
# numbering
# ======================================================================================
MESHES = ["tet", "gen-tet", "tet10c", "gen-tet10c", "ho-tet", "small-tet"]


def entity_counts(ent, degree):
    return (ent.n_vertex, (degree - 1) * ent.n_edge, math.comb(degree - 1, 2) * ent.n_face,
            math.comb(degree - 1, 3) * ent.n_cell)


# catches: wrong counts (face DOFs dropped or doubled), entity_dofs that do not follow the layout
# offset[d] + id * k_d + j, a cell whose DOFs are not those of its own vertices, edges, faces and
# interior, unused or out-of-range DOFs
@pytest.mark.parametrize("name", MESHES)
@pytest.mark.parametrize("degree", [3, 4])
def test_counts_and_entity_dofs(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = FS(mesh, degree)
    counts = entity_counts(ent, degree)
    assert V.n_dofs == sum(counts) and V.nb == math.comb(degree + 3, 3)
    assert V.dofs_per_entity == (1, degree - 1, math.comb(degree - 1, 2), math.comb(degree - 1, 3))
    offset = 0
    rows = []
    for d, n in enumerate((ent.n_vertex, ent.n_edge, ent.n_face, ent.n_cell)):
        k = V.dofs_per_entity[d]
        E = V.entity_dofs(d)
        assert torch.equal(E, offset + torch.arange(n * k).reshape(n, k)), "entity_dofs(%d)" % d
        offset += n * k
        rows.append(E)
    assert torch.equal(torch.sort(torch.unique(V.cell_dofs)).values, torch.arange(V.n_dofs))
    corners = mesh.cells[mesh.default_element_type][:, :4].cpu().long()
    g2l = ent.vertex_g2l.cpu()
    for K in range(0, ent.n_cell, max(1, ent.n_cell // 25)):
        own = [rows[0][g2l[corners[K]]].reshape(-1), rows[1][ent.cell_edges.cpu()[K]].reshape(-1),
               rows[2][ent.cell_faces.cpu()[K]].reshape(-1), rows[3][K]]
        assert sorted(torch.cat(own).tolist()) == sorted(V.cell_dofs[K].tolist()), "cell %d" % K


# catches: the core of the numbering -- an edge DOF not reversed where a cell runs along the edge
# backwards, a face DOF of degree 4 not permuted with the orientation of the face in the cell, a face
# or cell DOF placed on another entity: the global DOF of every local slot (K, i) is one physical
# node, F_K(node_i), the same from every cell that holds it, and two DOFs never share a node;
# straight and curved meshes whose cells hold their faces in every orientation
@pytest.mark.parametrize("name", MESHES)
@pytest.mark.parametrize("degree", [3, 4])
def test_every_dof_is_one_physical_node(name, degree):
    mesh = R.fixture(name)
    V = FS(mesh, degree)
    x = node_positions(mesh, degree).reshape(-1, 3)
    dofs = V.cell_dofs.reshape(-1)
    first = torch.full((V.n_dofs,), -1, dtype=torch.long)
    first[dofs.flip(0)] = torch.arange(dofs.shape[0] - 1, -1, -1)          # some (K, i) of every DOF
    scale = float(x.abs().max())
    close(x, x[first[dofs]], rtol=0, atol=1e-12 * scale, what="the node of a DOF from all of its cells")
    nodes = x[first]
    gaps = torch.cdist(nodes, nodes) + torch.eye(V.n_dofs, dtype=DT) * scale
    assert float(gaps.min()) > 1e-3 * scale / mesh.entities.n_cell ** (1 / 3), "two DOFs share a node"
    if degree == 4 and name in ("ho-tet", "tet10c"):
        # the meshes hold faces in all six orientations, which is what makes this a test of the permutation
        corners = mesh.cells[mesh.default_element_type][:, :4].cpu().long()
        seen = set()
        for f in Tetrahedron.face:
            seen |= {tuple(r) for r in torch.argsort(corners[:, list(f)], dim=1).tolist()}
        assert len(seen) == 6


# catches: random cell orders, local vertex orders and vertex relabellings that the fixtures above
# miss: the same check on a fresh shuffle of the grid for several seeds, straight and curved
@pytest.mark.parametrize("seed", [911, 912, 913])
@pytest.mark.parametrize("order", [1, 2])
def test_every_dof_is_one_physical_node_under_random_permutations(seed, order):
    mesh = random_mesh(seed + 10 * order, order=order)
    for degree in (3, 4):
        V = FS(mesh, degree)
        x = node_positions(mesh, degree).reshape(-1, 3)
        dofs = V.cell_dofs.reshape(-1)
        first = torch.full((V.n_dofs,), -1, dtype=torch.long)
        first[dofs.flip(0)] = torch.arange(dofs.shape[0] - 1, -1, -1)
        close(x, x[first[dofs]], rtol=0, atol=1e-12 * float(x.abs().max()), what="degree %d" % degree)


# catches: a changed numbering of the spaces that existed before degree 3 on tetrahedra: on every
# degree that lagrange_dofmap supports the entity-based numbering is that of lagrange_dofmap, bit for bit
@pytest.mark.parametrize("name, degree", [("tri", 2), ("tri", 3), ("tri", 5), ("gen-tri", 4), ("tri6c", 3),
                                          ("tri6c", 1), ("tri10", 2), ("tri10", 4), ("tet", 2), ("gen-tet", 2),
                                          ("tet10c", 1), ("tet20", 2), ("tet20", 1), ("ho-tet", 2)])
def test_numbering_of_degrees_lagrange_dofmap_supports_is_unchanged(name, degree):
    mesh = R.fixture(name)
    V = FS(mesh, degree)
    et = mesh.default_element_type
    assert degree != R.facts(name)[1], "the mesh order is numbered on the mesh nodes"
    dofmap = lagrange_dofmap({et: mesh.cells[et].cpu().long()}, mesh.n_points, degree)
    assert V.n_dofs == dofmap.n_dofs
    assert torch.equal(V.cell_dofs, dofmap.conn[et])


# catches: the mesh-node numbering at the mesh order (tetra20 at degree 3, tetra35 at degree 4) with
# face and cell nodes lumped together, or face nodes read in a cell's local order: entity_dofs(2)
# lists the point ids of the face nodes at their canonical lattice positions, entity_dofs(3) the
# cell nodes; the traces are continuous
@pytest.mark.parametrize("name, degree", [("tet20", 3), ("tet35", 4)])
def test_mesh_node_numbering_at_the_mesh_order(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = FS(mesh, degree)
    assert V.n_dofs == mesh.n_points and torch.equal(V.cell_dofs, mesh.cells[mesh.default_element_type].cpu())
    lay = layout(Tetrahedron, degree)
    faces = V.entity_dofs(2)
    assert tuple(faces.shape) == (ent.n_face, lay.counts[2])
    pts = mesh.points.detach().cpu().to(DT)
    corners = pts[ent.faces.cpu()]                                         # [F, 3, D] in ascending id
    expected = torch.einsum("ja,fad->fjd", lay.canonical[2].to(DT) / degree, corners)
    close(pts[faces], expected, atol=1e-12, what="face nodes in the canonical frame")
    cells = V.entity_dofs(3)
    assert tuple(cells.shape) == (ent.n_cell, lay.counts[3])
    if lay.counts[3]:
        X = pts[mesh.cells[mesh.default_element_type][:, :4].cpu().long()]
        close(pts[cells[:, 0]], X.mean(1), atol=1e-12, what="the cell node")
    edges = V.entity_dofs(1)
    ends = pts[ent.edges.cpu()]
    t = torch.arange(1, degree, dtype=DT) / degree
    close(pts[edges], ends[:, None, 0] + t[None, :, None] * (ends[:, None, 1] - ends[:, None, 0]), atol=1e-12,
          what="edge nodes from the lower vertex id")
    r = R.random_ref_points(2, 5, seed=302)
    U = torch.randn(2, V.n_dofs, generator=torch.Generator().manual_seed(303), dtype=DT)
    _, f = R.side_fields(mesh, lambda xi, c: V.tabulate(xi, c), V.cell_dofs, U, r)
    close(f["value"][0], f["value"][1], atol=1e-10, what="trace")


# catches: degrees 5 and above accepted on tetrahedra, where Tetrahedron.get_basis has no nodes,
# and family methods that fail with an unrelated error (IndexError, AssertionError) on a degree
# the family does not support instead of NotImplementedError
def test_degree_five_or_more_is_refused_on_tetrahedra():
    fam = api("get_family")("Lagrange")
    for degree in (1, 2, 3, 4):
        assert fam.supports(Tetrahedron, degree)
    x = torch.full((1, 3), 0.25, dtype=DT)
    for degree in (5, 6, 8):
        assert not fam.supports(Tetrahedron, degree)
        with pytest.raises(NotImplementedError, match="degree %d on Tetrahedron" % degree):
            FS(R.fixture("tet"), degree)
    for degree in (0, 5):
        for call in (lambda: fam.dofs_per_entity(Tetrahedron, degree), lambda: fam.dual(Tetrahedron, degree),
                     lambda: fam.tabulate(Tetrahedron, degree, x)):
            with pytest.raises(NotImplementedError, match="degree %d on Tetrahedron" % degree):
                call()
    assert fam.supports(Triangle, 7)


# ======================================================================================
# continuity
# ======================================================================================
def trace_jump(mesh, V, cell_dofs, seed):
    """max |u^- - u^+| over interior faces at random points, for random DOF vectors, and max |u|."""
    r = R.random_ref_points(2, 6, seed=seed)
    U = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(seed + 1), dtype=DT)
    fi, f = R.side_fields(mesh, lambda xi, c: V.tabulate(xi, c), cell_dofs, U, r)
    v = f["value"]
    return (v[0] - v[1]).abs().amax(dim=(1, 2)), float(v.abs().max()), fi


# catches: traces that jump across interior faces (an edge DOF not reversed, a face DOF misordered
# under one of the six orientations, a face DOF of another face); the meshes are fresh shuffles
# (cells, local vertex orders, vertex ids) with every relative position of the cells around a face,
# straight and curved. Control: swapping two DOFs of one face in one of its cells is detected
@pytest.mark.parametrize("seed", [921, 922, 923])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("degree", [3, 4])
def test_traces_agree_across_faces_under_random_permutations(seed, order, degree):
    mesh = random_mesh(seed + 10 * order, order=order)
    V = FS(mesh, degree)
    jump, scale, fi = trace_jump(mesh, V, V.cell_dofs, seed)
    print("[measure] Lagrange %d, mesh order %d, seed %d: max trace jump %.2e (field max %.2e)"
          % (degree, order, seed, float(jump.max()), scale))
    assert float(jump.max()) < 1e-11 * scale
    if degree == 4:
        ent = mesh.entities
        face = int(fi[0])
        plus = int(ent.facet_cells[face, 1])
        dofs = V.entity_dofs(2)[face]
        wrong = V.cell_dofs.clone()
        a = torch.nonzero(wrong[plus] == dofs[0]).item()
        b = torch.nonzero(wrong[plus] == dofs[1]).item()
        wrong[plus, a], wrong[plus, b] = wrong[plus, b].clone(), wrong[plus, a].clone()
        bad, _, _ = trace_jump(mesh, V, wrong, seed)
        assert float(bad[0]) > 1e-2 * scale, "control: a misordered face DOF must show"


# ======================================================================================
# interpolation and boundary DOFs
# ======================================================================================
# catches: interpolation at the wrong points (face nodes of the wrong cell or position) and a
# basis that does not match the numbering: the interpolant of a polynomial of degree k is exact in
# ev.value and ev.grad at the default quadrature points of straight meshes
@pytest.mark.parametrize("name", ["tet", "gen-tet", "ho-tet", "tet20", "tet35"])
@pytest.mark.parametrize("degree", [3, 4])
def test_interpolation_reproduces_polynomials(name, degree):
    mesh = R.fixture(name)
    V = FS(mesh, degree)
    ev = V.evaluator()
    p = R.Polynomial(3, degree, seed=311 + degree)
    u = V.interpolate(p)
    x = ev.x.reshape(-1, 3)
    scale = float(p(x).abs().max())
    close(ev.value(u), p(x).reshape(ev.x.shape[:2]), rtol=0, atol=1e-11 * scale, what="value")
    close(ev.grad(u), p.grad(x).reshape(ev.x.shape), rtol=0, atol=1e-9 * scale, what="gradient")


# catches: interpolation or evaluation on curved cells that is not the pull-back of P_k. The space holds the
# functions whose pull-back to the reference cell lies in P_k: on a quadratic geometry the interpolant of a physical
# polynomial of degree floor(k / 2), whose pull-back has degree <= k, is exact in value and gradient, while a physical
# polynomial of degree k (pull-back of degree 2k) is not reproduced
@pytest.mark.parametrize("name", ["tet10c", "gen-tet10c"])
@pytest.mark.parametrize("degree", [3, 4])
def test_interpolation_on_curved_meshes_reproduces_pulled_back_polynomials(name, degree):
    mesh = R.fixture(name)
    V = FS(mesh, degree)
    ev = V.evaluator(2 * degree + 2)
    x = ev.x.reshape(-1, 3)
    errors = []
    for deg in (degree // 2, degree):
        p = R.Polynomial(3, deg, seed=311 + degree)
        u = V.interpolate(p)
        scale = float(p(x).abs().max())
        errors.append(float((ev.value(u) - p(x).reshape(ev.x.shape[:2])).abs().max()) / scale)
        if deg == degree // 2:
            close(ev.value(u), p(x).reshape(ev.x.shape[:2]), rtol=0, atol=1e-11 * scale, what="value")
            close(ev.grad(u), p.grad(x).reshape(ev.x.shape), rtol=0, atol=1e-9 * scale, what="gradient")
    print("[measure] %s P%d: physical degree %d %.2e, physical degree %d %.2e relative"
          % (name, degree, degree // 2, errors[0], degree, errors[1]))
    assert errors[1] > 1e-7, "a physical polynomial of degree k is not in the space on curved cells"


# catches: boundary DOFs that miss the face DOFs of boundary faces or take those of interior faces
# whose edges are on the boundary: the mask is the union of the DOFs of the vertices, edges and
# faces of the closure of the selected faces
@pytest.mark.parametrize("name", ["tet", "gen-tet", "tet10c"])
@pytest.mark.parametrize("degree", [3, 4])
@pytest.mark.parametrize("selector", [None, "boundary_part"])
def test_boundary_dofs_are_the_closure(name, degree, selector):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = FS(mesh, degree)
    facets = ent.boundary_facets.cpu() if selector is None else ent.side_set_facets(selector).cpu()
    verts, edges, faces = R.closure(ent, facets)
    expected = torch.zeros(V.n_dofs, dtype=torch.bool)
    for d, ids in ((0, verts), (1, edges), (2, faces)):
        expected[V.entity_dofs(d)[ids].reshape(-1)] = True
    mask = V.boundary_dofs(selector)
    assert torch.equal(mask, expected)
    assert int(mask.sum()) == len(verts) + (degree - 1) * len(edges) + math.comb(degree - 1, 2) * len(faces)


# ======================================================================================
# Poisson
# ======================================================================================
C = (2.0, 1.5, 0.8)


def exact(x):
    """u = sin(2 x + 0.5) cos(1.5 y - 0.2) exp(0.8 z), -lap u = (4 + 2.25 - 0.64) u."""
    return torch.sin(C[0] * x[:, 0] + 0.5) * torch.cos(C[1] * x[:, 1] - 0.2) * torch.exp(C[2] * x[:, 2])


def exact_grad(x):
    a, b, c = C[0] * x[:, 0] + 0.5, C[1] * x[:, 1] - 0.2, C[2] * x[:, 2]
    return torch.stack([C[0] * torch.cos(a) * torch.cos(b) * torch.exp(c),
                        -C[1] * torch.sin(a) * torch.sin(b) * torch.exp(c),
                        C[2] * torch.sin(a) * torch.cos(b) * torch.exp(c)], -1)


def laplace(self, gradu, gradv):
    return (gradu * gradv).sum()


def load(self, v, f):
    return f * v


def poisson_errors(mesh, degree):
    """(L2 error, H1 seminorm error) of -lap u = f with u = g on the boundary, my own rule and tables."""
    V = FS(mesh, degree)
    asm = R.form_class([R.sfield("u", "v")], forward=laplace, forward_vector=load).from_spaces({"u": V})
    E, Q = mesh.entities.n_cell, asm.n_quadrature
    lam = C[0] ** 2 + C[1] ** 2 - C[2] ** 2
    K = asm()
    b = asm.assemble_vector(quadrature_data={"f": lam * exact(asm.x.reshape(-1, 3)).reshape(E, Q)})
    lay = asm.layout
    cond = Condenser(lay.boundary_mask("u"), lay.cat({"u": V.interpolate(exact)}))
    K_, b_ = cond(K, b)
    u = cond.recover(K_.solve(b_))
    rule = R.own_rule(3, degree + 4)
    return (R.error_norm(mesh, "Lagrange", degree, V.cell_dofs, u, exact, rule),
            R.error_norm(mesh, "Lagrange", degree, V.cell_dofs, u, exact_grad, rule, key="der"))


#: degree -> the two grids (n^3 cubes of six tetrahedra) of the rate
POISSON = {3: (2, 4), 4: (1, 2)}


# catches: anything wrong in the assembled problem at degree 3 or 4 that matters for the solution
# (misnumbered face DOFs, boundary values on the wrong DOFs): the error does not decrease at the
# optimal rates k + 1 in L2 and k in the H1 seminorm between two sheared unit grids with shuffled
# cells, local vertex orders and vertex ids. The study on unstructured meshes is
# examples/poisson/poisson_3d_lagrange_convergence.py
@pytest.mark.parametrize("degree", [3, 4])
def test_poisson_converges_at_optimal_rates(degree):
    levels = POISSON[degree]
    errors = [poisson_errors(R.unit_grid(3, n, seed=930 + n, kind="sheared"), degree) for n in levels]
    factor = levels[1] / levels[0]
    l2, h1 = R.rate(errors[0][0], errors[1][0], factor), R.rate(errors[0][1], errors[1][1], factor)
    print("[measure] Poisson Lagrange %d grids %s: L2 %.3e -> %.3e (rate %.2f), H1 %.3e -> %.3e (rate %.2f)"
          % (degree, levels, errors[0][0], errors[1][0], l2, errors[0][1], errors[1][1], h1))
    assert degree + 1 - 0.4 < l2 < degree + 1 + 0.8, "L2 rate %.2f" % l2
    assert degree - 0.4 < h1 < degree + 0.8, "H1 rate %.2f" % h1
