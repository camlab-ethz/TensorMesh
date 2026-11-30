"""Self-tests of the reference machinery (``_reference.py``) and of the mesh fixtures.

None of these tests needs ``tensormesh.space``. They establish the controls the feature
tests rely on -- closed-form integrals, the statements of the design about the reference
cells, TensorMesh's existing ``Transformation`` for the geometry, internal consistency of
the bases (duality, de Rham identities, continuity of the mapped bases on curved meshes) --
and check that the fixtures have the properties the feature tests need (local orders that
cover every permutation, both signs of det J_K, non-symmetric Jacobians, valid curved
cells, ...). A failure of a feature test can therefore be attributed to the feature.
"""
import math

import numpy as np
import pytest
import torch

from tensormesh.element import Transformation, element_type2order

from . import _reference as R
from ._reference import DT, close

NAN, INF = float("nan"), float("inf")


# --------------------------------------------------------------------------------------
# the comparison helper itself
# --------------------------------------------------------------------------------------
def _fails(actual, expected, **kw):
    with pytest.raises(AssertionError):
        close(torch.as_tensor(actual), torch.as_tensor(expected), **kw)


# catches: a comparison that passes silently on NaN or infinity (NaN > tol is False, and a
# NaN in the expected value used to turn the tolerance itself into NaN): every non-finite
# entry of the result fails, and of the expected value unless nonfinite=True is asked for
def test_reference_close_rejects_non_finite_values():
    real_cases = [([NAN], [1.0]), ([1.0], [NAN]), ([999.0, 0.0], [1.0, NAN]), ([NAN, 0.0], [1.0, 0.0]),
                  ([INF], [1.0]), ([1.0], [INF]), ([-INF], [-INF]), ([NAN], [NAN]), ([1.0, INF], [1.0, 2.0])]
    for actual, expected in real_cases:
        _fails(actual, expected)
        _fails(torch.tensor(actual, dtype=torch.float32), expected)
    complex_cases = [([complex(NAN, 0.0)], [1 + 0j]), ([1 + 0j], [complex(0.0, INF)]),
                     ([complex(1.0, NAN)], [1.0]), ([1.0], [complex(1.0, NAN)]),
                     ([complex(INF, 0.0)], [complex(INF, 0.0)])]
    for actual, expected in complex_cases:
        _fails(actual, expected)
    nan2d = torch.full((2, 3), NAN, dtype=DT)
    _fails(nan2d, torch.zeros(2, 3, dtype=DT))
    _fails(torch.zeros(2, 3, dtype=DT), nan2d)


# catches: an opt-in for non-finite expected values that is too lax: the non-finite entries
# must coincide (NaN with NaN, an infinity with the same infinity, componentwise for complex
# values) and the finite entries are still compared
def test_reference_close_nonfinite_opt_in():
    for actual, expected in [([NAN, 1.0], [NAN, 1.0]), ([INF, -INF, 2.0], [INF, -INF, 2.0]),
                             ([complex(1.0, NAN)], [complex(1.0, NAN)]),
                             ([complex(INF, 2.0)], [complex(INF, 2.0)])]:
        close(torch.tensor(actual), torch.tensor(expected), nonfinite=True)
    for actual, expected in [([NAN], [INF]), ([INF], [-INF]), ([NAN], [1.0]), ([1.0], [NAN]),
                             ([NAN, 1.0], [NAN, 2.0]), ([INF], [1.0]), ([1.0], [INF]),
                             ([complex(1.0, NAN)], [complex(NAN, 1.0)]),
                             ([complex(1.0, NAN)], [complex(2.0, NAN)])]:
        _fails(actual, expected, nonfinite=True)


# catches: a comparison that broadcasts or ignores shapes, mishandles empty tensors, compares
# complex values by their real parts only, or uses another tolerance than documented
def test_reference_close_shapes_tolerances_and_complex_values():
    close(torch.zeros(0), torch.zeros(0))
    close(torch.zeros(0, 3, dtype=torch.complex128), torch.zeros(0, 3))
    for actual, expected in [(torch.zeros(0, 3), torch.zeros(0, 2)), (torch.zeros(0), torch.ones(1)),
                             (torch.zeros(2), torch.zeros(3)), (torch.zeros(2, 1), torch.zeros(2)),
                             (torch.zeros(1), torch.tensor(0.0)), (torch.zeros(3, 2), torch.zeros(2, 3))]:
        _fails(actual, expected)
    def t64(v):
        return torch.tensor(v, dtype=DT)

    def c128(v):
        return torch.tensor(v, dtype=torch.complex128)
    close(t64([1.0 + 1e-12]), t64([1.0]))
    _fails(t64([1.0 + 1e-8]), t64([1.0]))
    close(t64([1e6 * (1 + 1e-12)]), t64([1e6]))
    _fails(t64([1e6 + 1.0]), t64([1e6]))
    close(t64([1.001]), t64([1.0]), rtol=1e-2)
    _fails(t64([1.001]), t64([1.0]), rtol=1e-4, atol=1e-4)
    close(t64([1e-12]), t64([0.0]))
    _fails(t64([1e-8]), t64([0.0]))
    close(c128([1 + 1j]), c128([1 + 1j]))
    close(c128([1 + 0j]), t64([1.0]))
    close(t64([2.0]), c128([2 + 0j]))
    close(c128([1 + 1e-12j]), t64([1.0]))
    for actual, expected in [(c128([1 + 1j]), c128([1 + 1.001j])), (c128([1 + 1e-6j]), t64([1.0])),
                             (t64([1.0]), c128([1 + 1e-6j])), (c128([1 + 1j]), c128([1 - 1j])),
                             (c128([1j]), t64([1.0]))]:
        _fails(actual, expected)
    close(torch.tensor(3.0), torch.tensor(3.0))
    _fails(torch.tensor(3.0), torch.tensor(3.5))


# catches: helpers of the evaluator tests that pick the wrong buffer or contract wrongly
def test_reference_points_buffer_and_contract():
    class Holder(torch.nn.Module):
        def __init__(self, names):
            super().__init__()
            for n in names:
                self.register_buffer(n, torch.zeros(5, 2, dtype=DT))
            self.register_buffer("cells", torch.zeros(5, 2, dtype=torch.long))

    class Mesh_:
        points = torch.zeros(5, 2, dtype=DT)
    named = Holder(["cache", "points"])
    assert R.points_buffer(named, Mesh_) is named.points
    inner = Holder([])
    inner.sub = Holder(["points"])
    assert R.points_buffer(inner, Mesh_) is inner.sub.points
    only = Holder(["coordinates"])
    assert R.points_buffer(only, Mesh_) is only.coordinates
    with pytest.raises(pytest.fail.Exception):
        R.points_buffer(Holder(["a", "b"]), Mesh_)
    table = torch.randn(3, 2, 4, dtype=DT)
    dofs = torch.tensor([[0, 1, 2, 3], [3, 4, 5, 0], [6, 2, 1, 7]])
    u = torch.randn(2, 8, dtype=DT)
    expected = torch.stack([torch.stack([table[e] @ u[b, dofs[e]] for e in range(3)]) for b in range(2)])
    close(R.contract(table, u, dofs), expected, what="scalar contraction")
    table = torch.randn(3, 2, 4, 3, dtype=DT)
    expected = torch.stack([table[e].transpose(1, 2) @ u[0, dofs[e]] for e in range(3)])
    close(R.contract(table, u[0], dofs), expected, what="vector contraction")


# catches: a wrong reference for the evaluator tests -- reference_evaluation must reproduce
# Transformation's x, JxW, shape values and shape gradients for mesh-order Lagrange, also at
# moved points
@pytest.mark.parametrize("name", ["tri6c", "tet10c", "tri", "dyadic-tet"])
def test_reference_evaluation_matches_transformation(name):
    mesh = R.fixture(name)
    et = mesh.default_element_type
    order = element_type2order[et]
    moved = mesh.points + 0.01 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(3), dtype=DT)
    for points in (None, moved):
        ref = R.reference_evaluation(mesh, "Lagrange", order, order=3, points=points)
        T = Transformation(mesh.points if points is None else points, mesh.cells[et], et, quadrature_order=3)
        coords = (mesh.points if points is None else points)[mesh.cells[et]]
        close(ref["x"], torch.einsum("qn,end->eqd", T.shape_val, coords), what="x")
        close(ref["JxW"], T.JxW, what="JxW")
        close(ref["basis"]["value"], T.shape_val[None].expand(coords.shape[0], -1, -1), what="values")
        close(ref["basis"]["grad"], T.shape_grad, what="gradients")


# catches: fixtures of the lifecycle tests that do not have the property they rely on: float32-
# exact points with |det J_K| = 1 (dyadic), zero cells with entities of zero counts (empty)
def test_reference_special_fixtures():
    for name in ("dyadic-tri", "dyadic-tet"):
        mesh = R.fixture(name)
        assert torch.equal(mesh.points.float().double(), mesh.points), "points not float32-exact"
        _, J = R.Geometry(mesh).map(torch.full((1, mesh.dim), 0.25, dtype=DT))
        close(torch.linalg.det(J).abs(), torch.ones(J.shape[:2], dtype=DT), what="|det J_K| = 1")
    for D in (2, 3):
        mesh = R.empty_mesh(D)
        ent = mesh.entities
        assert (ent.dim, ent.n_cell, ent.n_vertex, ent.n_edge, ent.n_facet) == (D, 0, 0, 0, 0)
        assert mesh.n_points > 0 and mesh.cells[mesh.default_element_type].shape == (0, D + 1)


# --------------------------------------------------------------------------------------
# quadrature and reference cells
# --------------------------------------------------------------------------------------
# catches: a wrong reference quadrature (every exact integral of the suite depends on it)
@pytest.mark.parametrize("n", [2, 3, 5])
def test_reference_quadrature_is_exact(n):
    r, w = R.gauss_01(n)
    for k in range(2 * n):
        assert abs(float((w * r ** k).sum()) - 1.0 / (k + 1)) < 1e-14, k
    pts, w = R.triangle_rule(n)
    for a in range(2 * n - 1):
        for b in range(2 * n - 1 - a):
            exact = math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
            got = float((w * pts[:, 0] ** a * pts[:, 1] ** b).sum())
            assert abs(got - exact) < 1e-15, (a, b)
    pts, w = R.tetra_rule(n)
    for a in range(2 * n - 2):
        for b in range(2 * n - 2 - a):
            for c in range(2 * n - 2 - a - b):
                exact = (math.factorial(a) * math.factorial(b) * math.factorial(c)
                         / math.factorial(a + b + c + 3))
                got = float((w * pts[:, 0] ** a * pts[:, 1] ** b * pts[:, 2] ** c).sum())
                assert abs(got - exact) < 1e-15, (a, b, c)


# catches: a misreading of the canonical normal (section 3.1) -- the design states that on
# the reference cells the canonical normals of facets 0, 1, 2(, 3) point outward, inward,
# outward(, inward); this is what makes the outward-normal RT convention wrong
@pytest.mark.parametrize("D", [2, 3])
def test_reference_canonical_normals_of_the_reference_cells(D):
    V = R.ref_vertices(D)
    centroid = V.mean(0)
    for m, verts in enumerate(R.local_facets(D)):
        assert list(verts) == sorted(verts) and m not in verts
        N = R.facet_reference_normal(D, verts)
        outward = float(N @ (V[list(verts)].mean(0) - centroid)) > 0
        assert outward == (m % 2 == 0), (m, verts, N.tolist())


# catches: reference Whitney / RT bases that are not dual to the circulation / flux
# functionals of section 3.3 (normalisation, sign (-1)^k, factor 2 in 3-D), and wrong
# reference curls / divergences (checked by central differences)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_bases_are_dual_on_the_reference_cell(D):
    V = R.ref_vertices(D)
    r, w = R.gauss_01(4)
    nE = len(R.local_edges(D))
    for i, (a, b) in enumerate(R.local_edges(D)):
        pts = V[a] + r[:, None] * (V[b] - V[a])
        val, _ = R.whitney_ref(D, pts)
        circ = ((val @ (V[b] - V[a])) * w[:, None]).sum(0)
        close(circ, torch.eye(nE, dtype=DT)[i], what="circulation along edge %s" % ((a, b),))
    fr, fw = (r[:, None], w) if D == 2 else R.triangle_rule(4)
    for k, verts in enumerate(R.local_facets(D)):
        pts = R.bary(fr) @ V[list(verts)]
        val, _ = R.rt_ref(D, pts)
        flux = ((val @ R.facet_reference_normal(D, verts)) * fw[:, None]).sum(0)
        close(flux, torch.eye(D + 1, dtype=DT)[k], what="flux through facet %s" % (verts,))
    eta = R.random_ref_points(D, 5, seed=1)
    h = 1e-6
    dv = [(R.whitney_ref(D, eta + h * e)[0] - R.whitney_ref(D, eta - h * e)[0]) / (2 * h)
          for e in torch.eye(D, dtype=DT)]
    if D == 2:
        curl = dv[0][..., 1] - dv[1][..., 0]
    else:
        curl = torch.stack([dv[1][..., 2] - dv[2][..., 1], dv[2][..., 0] - dv[0][..., 2],
                            dv[0][..., 1] - dv[1][..., 0]], -1)
    close(R.whitney_ref(D, eta)[1], curl, atol=1e-8, what="Whitney curl")
    dv = [(R.rt_ref(D, eta + h * e)[0] - R.rt_ref(D, eta - h * e)[0]) / (2 * h)
          for e in torch.eye(D, dtype=DT)]
    close(R.rt_ref(D, eta)[1], sum(dv[j][..., j] for j in range(D)), atol=1e-8, what="RT div")


# catches: mistakes in the nodal bases of "Lagrange" / "DG" (nodal property, partition of
# unity, gradients) and in the physical polynomials of the exactness tests
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_reference_nodal_bases(D, degree):
    basis = R.lagrange_basis(D, degree)
    nodes = R.lagrange_nodes(D, degree)
    val, grad = basis(nodes)
    close(val, torch.eye(nodes.shape[0], dtype=DT), what="nodal property")
    xi = R.random_ref_points(D, 6, seed=2)
    val, grad = basis(xi)
    close(val.sum(1), torch.ones(6, dtype=DT), what="partition of unity")
    h = 1e-6
    fd = torch.stack([(basis(xi + h * e)[0] - basis(xi - h * e)[0]) / (2 * h)
                      for e in torch.eye(D, dtype=DT)], -1)
    close(grad, fd, atol=1e-7, what="nodal gradients")
    p = R.Polynomial(D, 3, seed=4)
    x = torch.randn(5, D, dtype=DT)
    fd = torch.stack([(p(x + h * e) - p(x - h * e)) / (2 * h) for e in torch.eye(D, dtype=DT)], -1)
    close(p.grad(x), fd, atol=1e-6, what="polynomial gradient")


# --------------------------------------------------------------------------------------
# the degree-4 family of test 14
# --------------------------------------------------------------------------------------
# catches: a test family that is not what test 14 says (nodal property, the dual functionals
# matching the local order, P4 reproduction and gradients, sub-entity consistency: on every
# reference edge / face the functions not attached to its closure vanish)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_custom_family(D):
    fam = R.CUSTOM
    cell = R.cell_class(D)
    k = fam.dofs_per_entity(cell, 4)
    nodes = fam.nodes(cell)
    nb = nodes.shape[0]
    counts = (D + 1, len(R.local_edges(D)), len(R.local_faces(D)) if D == 3 else 1, 1)[:D + 1]
    assert nb == sum(kd * n for kd, n in zip(k, counts)) == len(R.exponents(D, 4))
    tab = fam.tabulate(cell, 4, nodes)
    assert set(tab) == {"value", "grad"} and tab["value"].dtype == DT
    assert tuple(tab["value"].shape) == (nb, nb) and tuple(tab["grad"].shape) == (nb, nb, D)
    close(tab["value"], torch.eye(nb, dtype=DT), what="nodal property")
    # the dual functionals, mapped onto the reference sub-entities in the order of the
    # Element tables, reproduce exactly the node list (hence the local order of 3.3)
    dual = fam.dual(cell, 4)
    assert len(dual) == D + 1
    V = R.ref_vertices(D)
    rows = []
    entities = [[(a,) for a in range(D + 1)], R.local_edges(D)] + ([R.local_faces(D)] if D == 3 else []) \
        + [[tuple(range(D + 1))]]
    for d, (pts, W) in enumerate(dual):
        assert tuple(pts.shape) == (W.shape[1], d if d < D else D) and W.shape[0] == k[d]
        for ent in entities[d]:
            if d == D:
                ref = pts
            else:
                ref = R.bary(pts) @ V[list(ent)] if d > 0 else V[list(ent)]
            rows.append(W @ ref)                        # point evaluations (W = identity)
    close(torch.cat(rows), nodes, what="dual points vs local order")
    p_hat = R.Polynomial(D, 4, seed=7)
    x = R.random_ref_points(D, 9, seed=8)
    tab = fam.tabulate(cell, 4, x)
    val, grad = tab["value"], tab["grad"]
    close(val @ p_hat(nodes), p_hat(x), what="P4 reproduction")
    close(torch.einsum("pnd,n->pd", grad, p_hat(nodes)), p_hat.grad(x), what="P4 gradients")
    # sub-entity consistency
    attached = {}
    idx = D + 1
    for e in R.local_edges(D):
        attached[e] = set(e) | set(range(idx, idx + 3))
        idx += 3
    face_idx = {}
    for f in R.local_faces(D):
        face_idx[f] = set(range(idx, idx + 3))
        idx += 3
    r = torch.tensor([0.1, 0.37, 0.8], dtype=DT)
    for e in R.local_edges(D):
        pts = V[e[0]] + r[:, None] * (V[e[1]] - V[e[0]])
        val = fam.tabulate(cell, 4, pts)["value"]
        others = [i for i in range(nb) if i not in attached[e]]
        close(val[:, others], torch.zeros(3, len(others), dtype=DT), what="trace on edge %s" % (e,))
    for f in R.local_faces(D):
        pts = R.bary(R.random_ref_points(2, 4, seed=9)) @ V[list(f)]
        val = fam.tabulate(cell, 4, pts)["value"]
        mine = set(f) | face_idx[f]
        for e in [(f[1], f[2]), (f[0], f[2]), (f[0], f[1])]:
            mine |= attached[e]
        others = [i for i in range(nb) if i not in mine]
        close(val[:, others], torch.zeros(4, len(others), dtype=DT), what="trace on face %s" % (f,))


# --------------------------------------------------------------------------------------
# geometry and the maps of section 3.2
# --------------------------------------------------------------------------------------
# catches: a geometry reference that is not TensorMesh's geometry map (node order of P2
# cells, curved cells), or a reference Jacobian with the layout of Transformation.jacobian
@pytest.mark.parametrize("name", R.MAIN + ["tri10", "tet20", "small-tet10c"])
def test_reference_geometry_matches_transformation(name):
    mesh = R.fixture(name)
    et = mesh.default_element_type
    T = Transformation(mesh.points, mesh.cells[et], et, quadrature_order=2)
    w, q = T.quadrature
    assert q.dtype == DT
    geom = R.Geometry(mesh)
    x, J = geom.map(q)
    close(x, torch.einsum("qn,end->eqd", T.shape_val, mesh.points[mesh.cells[et]]), what="x")
    close(J, T.jacobian.transpose(-1, -2), what="J = dx/dxi (transpose of Transformation.jacobian)")
    close(w * torch.linalg.det(J).abs(), T.JxW, what="JxW")
    h = 1e-6
    xi = R.random_ref_points(geom.D, 4, seed=3)
    fd = torch.stack([(geom.map(xi + h * e)[0] - geom.map(xi - h * e)[0]) / (2 * h)
                      for e in torch.eye(geom.D, dtype=DT)], -1)
    close(geom.map(xi)[1], fd, atol=1e-7, what="J by finite differences")


# catches: mistakes in my sorted frame (p, D sigma, eta = sigma^{-1}(xi)) and Piola maps, by
# comparison with the bases written directly in physical coordinates on straight cells:
# Whitney forms in the barycentric coordinates of the sorted vertices, the RT formula
# (-1)^k c (x - x_k) / det J~, and the degree-4 family evaluated at eta = J~^{-1}(x - x_s0)
@pytest.mark.parametrize("name", R.STRAIGHT_2D + R.STRAIGHT_3D)
def test_reference_mapped_bases_equal_the_physical_formulas(name):
    mesh = R.fixture(name)
    geom = R.Geometry(mesh)
    D = geom.D
    xi = R.random_ref_points(D, 7, seed=3)
    x, _ = geom.map(xi)
    n1, rt = R.mapped_n1curl(geom, xi), R.mapped_rt(geom, xi)
    cus = R.mapped_sorted_identity(geom, xi, R.CUSTOM)
    cell = R.cell_class(D)
    for K in range(geom.n_cell):
        Xs = R.sorted_corner_positions(mesh, K)
        v, c = R.whitney_phys(Xs, x[K])
        close(n1["value"][K], v, what="N1curl value, cell %d" % K)
        close(n1["curl"][K], c.expand(n1["curl"][K].shape), what="N1curl curl, cell %d" % K)
        v, d = R.rt_phys(Xs, x[K])
        close(rt["value"][K], v, what="RT value, cell %d" % K)
        close(rt["div"][K], d.expand(rt["div"][K].shape), what="RT div, cell %d" % K)
        Tinv = torch.linalg.inv((Xs[1:] - Xs[0]).T)
        tab = R.CUSTOM.tabulate(cell, 4, (x[K] - Xs[0]) @ Tinv.T)
        val, grad = tab["value"], tab["grad"]
        close(cus["value"][K], val, what="custom value, cell %d" % K)
        close(cus["grad"][K], torch.einsum("pnj,ji->pni", grad, Tinv), what="custom grad, cell %d" % K)


# catches: a wrong reference numbering (sorted_cell_dofs) or wrong canonical functionals:
# on every straight cell, the circulation of Whitney form j along global edge e (canonical
# direction, by global ids) is 1 iff e is the edge of local function j, and the same for the
# RT fluxes through the facets with canonical normals
@pytest.mark.parametrize("name", R.STRAIGHT_2D + R.STRAIGHT_3D)
def test_reference_duality_on_fixture_cells(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    pts = mesh.points.to(DT)
    r, w = R.gauss_01(3)
    fr, fw = (r[:, None], w) if D == 2 else R.triangle_rule(3)
    n1_dofs, rt_dofs = R.sorted_cell_dofs(mesh, "N1curl"), R.sorted_cell_dofs(mesh, "RT")
    ce = ent.cell_edges.cpu()
    cf = ent.cell_facets.cpu()
    for K in range(ent.n_cell):
        Xs = R.sorted_corner_positions(mesh, K)
        for e in ce[K].tolist():
            lo, hi = ent.edges[e].tolist()
            xs = pts[lo] + r[:, None] * (pts[hi] - pts[lo])
            v, _ = R.whitney_phys(Xs, xs)
            circ = ((v @ (pts[hi] - pts[lo])) * w[:, None]).sum(0)
            close(circ, (n1_dofs[K] == e).to(DT), what="cell %d, edge %d" % (K, e))
        for f in cf[K].tolist():
            verts = ent.facets[f].tolist()
            X = pts[verts]
            xs = R.bary(fr) @ X
            N = (torch.stack([X[1, 1] - X[0, 1], X[0, 0] - X[1, 0]]) if D == 2
                 else torch.linalg.cross(X[1] - X[0], X[2] - X[0]))
            v, _ = R.rt_phys(Xs, xs)
            flux = ((v @ N) * fw[:, None]).sum(0)
            close(flux, (rt_dofs[K] == f).to(DT), what="cell %d, facet %d" % (K, f))


# catches: wrong incidence matrices -- C G must vanish, and on these simply connected
# domains rank G = V - 1 and rank C = E - V + 1 (test 13)
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_incidence_matrices(name):
    ent = R.fixture(name).entities
    G, C = R.incidence(ent)
    assert int(torch.linalg.matrix_rank(G)) == ent.n_vertex - 1
    assert G.abs().sum(1).eq(2).all() and G.sum(1).eq(0).all()
    if ent.dim == 3:
        assert float((C @ G).abs().max()) == 0.0
        assert int(torch.linalg.matrix_rank(C)) == ent.n_edge - ent.n_vertex + 1


# catches: sign conventions of the reference that are inconsistent with each other -- the
# discrete de Rham identities of test 13 must hold for my own mapped bases on straight and
# curved cells: sum (G u)_e phi_e = grad of P1(u), curl of it = 0, sum (C w)_f psi_f =
# curl sum w_e phi_e, div of it = 0 (this pins C against the RT canonical normals)
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_de_rham_identities_per_cell(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    geom = R.Geometry(mesh)
    D = geom.D
    G, C = R.incidence(ent)
    xi = R.random_ref_points(D, 6, seed=5)
    n1 = R.mapped_n1curl(geom, xi)
    p1 = R.mapped_mesh_identity(geom, xi, R.lagrange_basis(D, 1))
    n1_dofs = R.sorted_cell_dofs(mesh, "N1curl")
    gen = torch.Generator().manual_seed(6)
    u = torch.randn(ent.n_vertex, generator=gen, dtype=DT)
    Gu = G @ u
    corner_dofs = ent.vertex_g2l.cpu()[geom.corners]
    lhs = torch.einsum("cpnd,cn->cpd", n1["value"], Gu[n1_dofs])
    close(lhs, torch.einsum("cpnd,cn->cpd", p1["grad"], u[corner_dofs]), what="N1curl(Gu) = grad P1(u)")
    curl = torch.einsum("cpn...,cn->cp...", n1["curl"], Gu[n1_dofs])
    close(curl, torch.zeros_like(curl), atol=1e-11 * float(n1["curl"].abs().max()), what="curl N1curl(Gu)")
    if D == 3:
        rt = R.mapped_rt(geom, xi)
        rt_dofs = R.sorted_cell_dofs(mesh, "RT")
        w = torch.randn(ent.n_edge, generator=gen, dtype=DT)
        Cw = C @ w
        close(torch.einsum("cpnd,cn->cpd", rt["value"], Cw[rt_dofs]),
              torch.einsum("cpnd,cn->cpd", n1["curl"], w[n1_dofs]), what="RT(Cw) = curl N1curl(w)")
        div = torch.einsum("cpn,cn->cp", rt["div"], Cw[rt_dofs])
        close(div, torch.zeros_like(div), atol=1e-11 * float(rt["div"].abs().max()), what="div RT(Cw)")


# catches: wrong matching points (facet_embed / EMBEDS, section 3.4), wrong facet geometry
# from the nodes, or reference bases that are not sub-entity consistent: on straight and
# curved meshes, both sides map the matching points to the facet's own point, N1curl has
# continuous tangential, RT continuous normal and the degree-4 family continuous traces,
# and on its own facet an RT function has phi . N_c = 1 (2-D) / 2 (3-D), the others 0
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_continuity_across_interior_facets(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    geom = R.Geometry(mesh)
    D = geom.D
    r = R.random_ref_points(D - 1, 4, seed=11)
    fi, groups = R.interior_facet_groups(mesh)
    xf, tangents, N = R.facet_frames(mesh, fi, r)
    for s, code, pos, cells in groups:
        x, _ = geom.map(R.embed_points(D, code, r), cells)
        close(x, xf[pos], what="matching points, side %d, embedding %d" % (s, code))
    gen = torch.Generator().manual_seed(12)
    cases = [("N1curl", lambda xi, c: R.mapped_n1curl(geom, xi, c), R.sorted_cell_dofs(mesh, "N1curl"), ent.n_edge),
             ("RT", lambda xi, c: R.mapped_rt(geom, xi, c), R.sorted_cell_dofs(mesh, "RT"), ent.n_facet),
             ("custom", lambda xi, c: R.mapped_sorted_identity(geom, xi, R.CUSTOM, c),
              R.custom_cell_dofs(mesh), R.custom_layout(ent)[2])]
    for family, tab, dofs, n in cases:
        U = torch.randn(3, n, generator=gen, dtype=DT)
        _, f = R.side_fields(mesh, tab, dofs, U, r)
        v = f["value"]
        if family == "N1curl":
            for t in tangents:
                tt = t[:, :, None, :]
                close((v[0] * tt).sum(-1), (v[1] * tt).sum(-1), what="N1curl tangential trace")
        elif family == "RT":
            nn_ = N[:, :, None, :]
            close((v[0] * nn_).sum(-1), (v[1] * nn_).sum(-1), what="RT normal trace")
        else:
            close(v[0], v[1], what="degree-4 trace")
    # the own facet of every RT function, from the minus side of every facet
    allf = torch.arange(ent.n_facet)
    _, _, Nall = R.facet_frames(mesh, allf, r)
    cells0 = ent.facet_cells.cpu()[:, 0]
    codes0 = ent.facet_embed.cpu()[:, 0]
    rt_dofs = R.sorted_cell_dofs(mesh, "RT")
    for code in torch.unique(codes0).tolist():
        sel = torch.nonzero(codes0 == code).reshape(-1)
        val = R.mapped_rt(geom, R.embed_points(D, code, r), cells0[sel])["value"]
        flux = torch.einsum("cqnd,cqd->cqn", val, Nall[sel])
        own = (rt_dofs[cells0[sel]] == sel[:, None]).to(DT)[:, None, :].expand_as(flux)
        close(flux, (1.0 if D == 2 else 2.0) * own, what="RT phi . N_c on its own facet")


# catches: a reference for test 11 that is wrong on curved edges: from every incident cell,
# at points of every edge, phi . t = 1 for the N1curl function of the edge and 0 for the
# others, with t = dx/dr from the edge's own nodes; the points coincide physically
@pytest.mark.parametrize("name", R.STRAIGHT_3D + R.CURVED_3D)
def test_reference_tangential_traces_on_edges(name):
    mesh = R.fixture(name)
    geom = R.Geometry(mesh)
    r = torch.tensor([0.13, 0.5, 0.86], dtype=DT)
    xe, te = R.edge_curve(mesh.points, R.edge_nodes(mesh), r)
    dofs = R.sorted_cell_dofs(mesh, "N1curl")
    seen = torch.zeros(mesh.entities.n_edge, dtype=torch.long)
    for m, forward, cells, edges in R.edge_occurrence_groups(mesh):
        xi = R.edge_ref_points(3, m, forward, r)
        x, _ = geom.map(xi, cells)
        close(x, xe[edges], what="edge points")
        val = R.mapped_n1curl(geom, xi, cells)["value"]
        tang = torch.einsum("cpnd,cpd->cpn", val, te[edges])
        own = (dofs[cells] == edges[:, None]).to(DT)[:, None, :].expand_as(tang)
        close(tang, own, what="phi . t, local edge %d" % m)
        seen[edges] += 1
    assert bool((seen >= 1).all())


# --------------------------------------------------------------------------------------
# reference pipelines: interpolation by my own functionals reproduces the spaces
# --------------------------------------------------------------------------------------
# catches: inconsistent references for tests 8 and 14 -- my own interpolation (circulations,
# fluxes, nodal values at custom_node_positions) followed by my own mapped bases with
# sorted_cell_dofs / custom_cell_dofs reproduces a + b x x / a + c x and P4 polynomials on
# straight meshes
@pytest.mark.parametrize("name", R.STRAIGHT_2D + R.STRAIGHT_3D)
def test_reference_interpolation_pipeline(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    geom = R.Geometry(mesh)
    D = geom.D
    xi = R.random_ref_points(D, 5, seed=13)
    x, _ = geom.map(xi)
    gen = torch.Generator().manual_seed(14)
    a, b = torch.randn(D, generator=gen, dtype=DT), torch.randn(3 if D == 3 else 1, generator=gen, dtype=DT)
    if D == 3:
        g = lambda y: a + torch.linalg.cross(b.expand_as(y), y)
    else:
        g = lambda y: a + b * torch.stack([-y[:, 1], y[:, 0]], -1)
    r, w = R.gauss_01(3)
    u = R.circulations(mesh, g, r, w)
    field = torch.einsum("cpnd,cn->cpd", R.mapped_n1curl(geom, xi)["value"], u[R.sorted_cell_dofs(mesh, "N1curl")])
    close(field, g(x.reshape(-1, D)).reshape(x.shape), what="N1curl interpolant")
    c = torch.randn(1, generator=gen, dtype=DT)
    g2 = lambda y: a + c * y
    fr, fw = (r[:, None], w) if D == 2 else R.triangle_rule(3)
    u = R.fluxes(mesh, g2, fr, fw)
    field = torch.einsum("cpnd,cn->cpd", R.mapped_rt(geom, xi)["value"], u[R.sorted_cell_dofs(mesh, "RT")])
    close(field, g2(x.reshape(-1, D)).reshape(x.shape), what="RT interpolant")
    p = R.Polynomial(D, 4, seed=15)
    u = p(R.custom_node_positions(mesh))
    assert u.shape[0] == R.custom_layout(ent)[2]
    tab = R.mapped_sorted_identity(geom, xi, R.CUSTOM)
    cd = R.custom_cell_dofs(mesh)
    close(torch.einsum("cpn,cn->cp", tab["value"], u[cd]), p(x.reshape(-1, D)).reshape(x.shape[:2]),
          atol=1e-9, what="degree-4 interpolant")
    close(torch.einsum("cpnd,cn->cpd", tab["grad"], u[cd]), p.grad(x.reshape(-1, D)).reshape(x.shape),
          atol=1e-9, what="degree-4 interpolant gradient")


# --------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------
# catches: fixtures that would make feature tests vacuous -- local orders that do not cover
# PERMS, only one sign of det J_K or det J~, symmetric (axis-aligned) Jacobians, curved
# meshes whose mid-edge nodes are not displaced or whose cells fold, contiguous corner ids,
# generator meshes without their lower-dimensional blocks, embeddings not covered
@pytest.mark.parametrize("name", list(R.BUILDERS))
def test_fixture_properties(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D, order, curved = R.facts(name)
    et = mesh.default_element_type
    assert isinstance(et, str) and element_type2order[et] == order and ent.dim == D
    n_perm = len(R.perms(D))
    values = set(ent.cell_perm.tolist())
    assert values == set(range(n_perm)) if ent.n_cell >= n_perm else len(values) == ent.n_cell
    geom = R.Geometry(mesh)
    centre = torch.full((1, D), 1.0 / (D + 1), dtype=DT)
    _, J = geom.map(centre)
    J = J[:, 0]
    det = torch.linalg.det(J)
    _, Ds = R.sorted_frame(geom.corners)
    det_sorted = torch.linalg.det(J @ Ds)
    assert bool((det > 0).any() and (det < 0).any()), "det J_K must take both signs"
    assert bool((det_sorted > 0).any() and (det_sorted < 0).any()), "det J~ must take both signs"
    asym = torch.linalg.matrix_norm(J - J.transpose(1, 2)) / torch.linalg.matrix_norm(J)
    assert float((asym > 0.05).double().mean()) >= 0.6, "Jacobians too close to symmetric"
    if curved:
        en = R.edge_nodes(mesh)
        pts = mesh.points.to(DT)
        h = (pts[en[:, 1]] - pts[en[:, 0]]).norm(dim=1)
        shift = (pts[en[:, 2]] - (pts[en[:, 0]] + pts[en[:, 1]]) / 2).norm(dim=1)
        assert float((shift > 2e-3 * h).double().mean()) >= 0.95, "mid-edge nodes not displaced"
        xi = torch.cat([R.simplex_rule(D, 4)[0], R.ref_vertices(D), R.random_ref_points(D, 20, seed=1)])
        _, Jq = geom.map(xi)
        dq = torch.linalg.det(Jq)
        assert bool((dq * det[:, None] > 0).all()), "a curved cell folds"
        assert float((dq / det[:, None]).min()) > 0.05, "a curved cell nearly folds"
    if order >= 2:
        assert ent.vertices.tolist() != list(range(ent.n_vertex)) or name.startswith("gen"), \
            "corner ids of a hand-built higher-order mesh must not be contiguous"
    if name.startswith("gen") and D == 2:
        assert len(list(mesh.cells.keys())) >= 2, "generator mesh without its gmsh line block"
    if not name.startswith("gen"):
        assert len(list(mesh.cells.keys())) == 2
    if name in ("tri", "tet", "tri6c", "tet10c"):
        codes = ent.facet_embed[ent.interior_facets].reshape(-1)
        assert set(codes.tolist()) == set(range(len(R.embeds(D)))), "facet_embed not covered"


# catches: Lagrange node tables that disagree between the cells of an edge (checked inside
# lagrange_mesh_nodes) or that are not in the canonical direction: on straight meshes the
# k-th node of an edge sits at lo + k / order (hi - lo)
@pytest.mark.parametrize("name", ["tri10", "tet20", "tri6c", "tet10c", "gen-tri6c", "gen-tet10c"])
def test_reference_lagrange_node_tables(name):
    mesh = R.fixture(name)
    nodes = R.lagrange_mesh_nodes(mesh)
    order = R.facts(name)[1]
    ent = mesh.entities
    pts = mesh.points.to(DT)
    lo, hi = ent.edges[:, 0], ent.edges[:, 1]
    assert tuple(nodes["edges"].shape) == (ent.n_edge, order - 1)
    if not R.is_curved(name):
        for k in range(order - 1):
            close(pts[nodes["edges"][:, k]], pts[lo] + (k + 1) / order * (pts[hi] - pts[lo]),
                  what="edge node %d" % k)
    else:
        assert torch.equal(nodes["edges"][:, 0], R.edge_nodes(mesh)[:, 2])


# catches: test 9b being vacuous -- on the curved fixtures the circulations and fluxes of the
# 9b fields along the curved entities differ from the straight-chord values by orders of
# magnitude more than the test tolerance (1e-10 relative); and my exact values are converged
# (two rule sizes agree)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D)
def test_reference_curved_controls_for_test_9b(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    g = R.linear_field(D, seed=21)
    r, w = R.gauss_01(8)
    exact = R.circulations(mesh, g, r, w)
    close(R.circulations(mesh, g, *R.gauss_01(3)), exact, what="circulation converged")
    chord = R.circulations(mesh, g, r, w, straight=True)
    scale = float(exact.abs().max())
    assert float(((exact - chord).abs() > 1e-6 * scale).double().mean()) > 0.8
    fr, fw = (r[:, None], w) if D == 2 else R.triangle_rule(8)
    fr3, fw3 = (R.gauss_01(3)[0][:, None], R.gauss_01(3)[1]) if D == 2 else R.triangle_rule(4)
    for field in ([g] if D == 2 else [g, R.linear_field(D, seed=22, constant=True)]):
        exact = R.fluxes(mesh, field, fr, fw)
        close(R.fluxes(mesh, field, fr3, fw3), exact, what="flux converged")
        flat = R.fluxes(mesh, field, fr, fw, straight=True)
        scale = float(exact.abs().max())
        assert float(((exact - flat).abs() > 1e-6 * scale).double().mean()) > 0.8


# catches: test 10 being vacuous -- the grid fixtures have interior edges whose two endpoints
# are boundary vertices (a vertex-flag test would select them), and the 3-D grid interior
# faces whose three vertices are boundary vertices
@pytest.mark.parametrize("name", ["tri", "tet", "tri6c", "tet10c"])
def test_reference_boundary_closure_controls(name):
    ent = R.fixture(name).entities
    verts, edges, faces = R.closure(ent, ent.boundary_facets)
    on_boundary = torch.zeros(ent.n_vertex, dtype=torch.bool)
    on_boundary[verts] = True
    g2l = ent.vertex_g2l.cpu()
    in_closure = torch.zeros(ent.n_edge, dtype=torch.bool)
    in_closure[edges] = True
    both = on_boundary[g2l[ent.edges[:, 0]]] & on_boundary[g2l[ent.edges[:, 1]]]
    assert int((both & ~in_closure).sum()) > 0
    if ent.dim == 3:
        all3 = on_boundary[g2l[ent.faces]].all(1)
        interior = torch.ones(ent.n_face, dtype=torch.bool)
        interior[ent.boundary_facets] = False
        assert int((all3 & interior).sum()) > 0


# --------------------------------------------------------------------------------------
# traces (section 3.4, second half): the references of test_trace.py / test_trace_state.py
# --------------------------------------------------------------------------------------
# catches: a wrong facet rule in the trace references -- another element or interval, weights
# that do not sum to the reference facet measure (1 on [0, 1], 1/2 on the triangle), a rule
# below the exactness asked for (section 3.4: get_quadrature(order) of Line / Triangle)
@pytest.mark.parametrize("order", [1, 2, 3, 4, 7, 10])
def test_reference_facet_rules(order):
    w, r = R.facet_rule(2, order)
    assert w.dtype == DT and tuple(r.shape) == (len(w), 1) and bool(((r > 0) & (r < 1)).all())
    for k in range(order + 1):
        assert abs(float((w * r[:, 0] ** k).sum()) - 1.0 / (k + 1)) < 1e-14, k
    w, r = R.facet_rule(3, order)
    assert w.dtype == DT and tuple(r.shape) == (len(w), 2)
    for a in range(order + 1):
        for b in range(order + 1 - a):
            exact = math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
            got = float((w * r[:, 0] ** a * r[:, 1] ** b).sum())
            assert abs(got - exact) < 1e-13, (a, b)


# catches: a wrong reference for the trace geometry (tests 20, 21, 23): on both sides F_K at the
# matching points facet_xi(facet_embed) is the facet's own point at r_q (straight and curved);
# J_K^{-T} N_out is normal to the curved facet; FxW = w_q |N_c| from the nodes equals the formula
# of 3.4, w_q sqrt(det(J_f^T J_f)) with J_f = J_K D iota; the normal is unit and points away from
# the centroid of the minus cell and towards that of the plus cell; the orientation equals the
# formula of 3.4, (-1)^k sign(det J~) of the minus cell at every facet point (k =
# facet_sorted_local), and takes both signs; sigma_K^{-1}(xi_q) is the sorted-frame point
# sum_a lambda_a(r_q) v_{s[a]} of 3.4 (s: the sorted vertices other than k), on both sides
@pytest.mark.parametrize("name", R.MAIN)
@pytest.mark.parametrize("order", [1, 2, 4])
def test_reference_trace_geometry(name, order):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    facets = torch.arange(ent.n_facet)
    ref = R.trace_geometry(mesh, facets, order)
    r, w = ref["r"], ref["w"]
    close(ref["x_cell"], ref["x"], what="minus side: F_K(xi_q) = x(r_q)")
    geom = R.Geometry(mesh)
    fc, fe, fs = ent.facet_cells.cpu(), ent.facet_embed.cpu(), ent.facet_sorted_local.cpu()
    centre = torch.full((1, D), 1.0 / (D + 1), dtype=DT)
    for s, sel in ((0, facets), (1, ent.interior_facets.cpu())):
        xi = R.facet_xi(D, fe[sel, s], r)
        x, J = geom.map(xi, fc[sel, s])
        close(x, ref["x"][sel], what="side %d: F_K(xi_q) = x(r_q)" % s)
        c, _ = geom.map(centre, fc[sel, s])
        away = ((ref["x"][sel] - c) * ref["normal"][sel]).sum(-1)
        assert bool((away > 0).all() if s == 0 else (away < 0).all()), "side %d: normal not out of the minus cell" % s
        p, Ds = R.sorted_frame(geom.corners[fc[sel, s]])
        k = fs[sel, s]
        rest = torch.tensor([[a for a in range(D + 1) if a != int(kk)] for kk in k.tolist()],
                            dtype=torch.long).reshape(len(sel), D)
        eta = torch.einsum("qa,fad->fqd", R.bary(r), R.ref_vertices(D)[rest])
        close(R.eta_of(xi, p), eta, what="side %d: sigma^{-1}(xi_q) = sum_a lambda_a(r_q) v_s[a]" % s)
        if s == 0:
            det = torch.linalg.det(J @ Ds[:, None])
            formula = (1 - 2 * (k % 2)).to(DT)[:, None] * torch.sign(det)
            close(formula, ref["orientation"][:, None].expand_as(formula), what="orientation = (-1)^k sign(det J~)")
            loc = torch.tensor(R.embeds(D), dtype=torch.long)[fe[:, 0]]
            Vl = R.ref_vertices(D)[loc]
            Jf = J @ (Vl[:, 1:] - Vl[:, :1]).transpose(1, 2)[:, None]
            close(w * torch.sqrt(torch.linalg.det(Jf.transpose(-1, -2) @ Jf)), ref["FxW"],
                  what="FxW = w_q sqrt(det(J_f^T J_f))")
    close(ref["out_dir"] / ref["out_dir"].norm(dim=-1, keepdim=True), ref["normal"],
          what="J_K^{-T} N_out is the normal of the facet")
    close(ref["normal"].norm(dim=-1), torch.ones_like(ref["FxW"]), what="unit normal")
    for t in ref["tangents"]:
        close((ref["normal"] * t).sum(-1), torch.zeros_like(ref["FxW"]), atol=1e-12, what="normal . tangent")
    assert set(ref["orientation"].tolist()) == {-1.0, 1.0}, "control: both orientations must occur"
    assert set(ent.facet_local.cpu()[:, 0].tolist()) == set(range(D + 1)), \
        "control: every local facet must be a minus-side facet somewhere (facet 0: the slanted one)"


# catches: inconsistent per-side references: side_tables (grouped by embedding code, the way the
# tests call V.tabulate) equals trace_basis (one set of points per facet) on both sides
@pytest.mark.parametrize("name", ["tri6c", "gen-tri", "tet", "tet10c"])
def test_reference_trace_basis_matches_side_tables(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    _, r = R.facet_rule(D, 2)
    for family, degree in (("Lagrange", R.facts(name)[1]), ("DG", 2), ("N1curl", 1), ("RT", 1), ("custom", 4)):
        der = R.derivative_name(family)
        for side, facets in (("minus", R.shuffled(torch.arange(ent.n_facet), seed=1)),
                             ("plus", R.shuffled(ent.interior_facets, seed=2))):
            ref, _ = R.trace_basis(mesh, family, degree, facets, side, 2, custom=R.CUSTOM)
            grouped = R.side_tables(mesh, lambda xi, c: R.reference_tabulate(mesh, family, degree, xi, c, custom=R.CUSTOM),
                                    facets, side, r, keys=("value", der))
            for key in ("value", der):
                close(grouped[key], ref[key], atol=1e-9, what="%s %s, %s side" % (family, key, side))


# catches: references of test 21 that are wrong: with my own geometry the sum over the facets of
# every cell of +-int normal dS vanishes on straight and curved cells (the order-2 rule integrates
# N_c of a P2 facet exactly); per cell, the divergence theorem holds for my own RT basis (both
# integrands are constant in the reference coordinates) and for mesh-order Lagrange vector fields
# with rules of order degree + 2 (exact for both integrands on P2 cells)
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_closure_and_divergence_theorem(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    cf, sign = R.cell_facet_signs(ent)
    facets, inner = torch.arange(ent.n_facet), ent.interior_facets.cpu()
    ref = R.trace_geometry(mesh, facets, 2)
    flux = (ref["normal"] * ref["FxW"][..., None]).sum(1)
    per_cell = (flux[cf] * sign[..., None]).sum(1)
    close(per_cell, torch.zeros_like(per_cell), atol=1e-13, what="sum of the outward int n over each cell")
    gen = torch.Generator().manual_seed(17)
    order_m = R.facts(name)[1]
    for family, degree, order in (("RT", 1, 2), ("Lagrange", order_m, order_m + 2)):
        if family == "RT":
            cell_dofs, U = R.sorted_cell_dofs(mesh, "RT"), torch.randn(ent.n_facet, generator=gen, dtype=DT)
        else:
            cell_dofs = mesh.cells[mesh.default_element_type].cpu()
            U = torch.randn(D, mesh.n_points, generator=gen, dtype=DT)
        cell = R.reference_evaluation(mesh, family, degree, order)
        if family == "RT":
            div = R.contract(cell["basis"]["div"], U, cell_dofs)
        else:
            grads = R.contract(cell["basis"]["grad"], U, cell_dofs)            # [D, E, Q, D]
            div = sum(grads[i, ..., i] for i in range(D))
        lhs = (div * cell["JxW"]).sum(-1)
        fluxes = []
        for side, fs in (("minus", facets), ("plus", inner)):
            geo = R.trace_geometry(mesh, fs, order)
            tab, cells = R.trace_basis(mesh, family, degree, fs, side, order)
            v = R.contract(tab["value"], U, cell_dofs[cells])
            v = v if family == "RT" else v.permute(1, 2, 0)
            f = torch.zeros(ent.n_facet, dtype=DT)
            f[fs] = ((v * geo["normal"]).sum(-1) * geo["FxW"]).sum(-1)
            fluxes.append(f)
        rhs = torch.where(sign > 0, fluxes[0][cf], -fluxes[1][cf]).sum(1)
        close(rhs, lhs, what="divergence theorem, %s" % family)


# catches: references of test 20 that are wrong, or a test 20 that cannot pass: the measures are
# exact on straight facets (chord length, flat triangle area); on curved ones they are converged
# (12 and 16 points agree), my own order-16 facet rule is within 1e-10 of them (test 20 asks 1e-9
# of tr.FxW at order 16; order 10 is off by 5e-9 on a facet of gen-tri6c), and the straight chord
# / flat triangle differs by more than 1e-5 on most facets (a straight-facet formula cannot pass)
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_facet_measures(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    m = R.facet_measures(mesh)
    X = mesh.points.to(DT)[ent.facets.cpu()]
    if ent.dim == 2:
        flat = (X[:, 1] - X[:, 0]).norm(dim=-1)
    else:
        flat = 0.5 * torch.linalg.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]).norm(dim=-1)
    if not R.is_curved(name):
        close(m, flat, what="straight facets")
        return
    close(R.facet_measures(mesh, n=16), m, rtol=1e-12, atol=1e-14, what="converged")
    close(R.trace_geometry(mesh, torch.arange(ent.n_facet), 16)["FxW"].sum(1), m, rtol=1e-10, atol=1e-13,
          what="the order-16 facet rule")
    assert float(((m - flat).abs() > 1e-5 * m).double().mean()) > 0.8, "control: the facets are curved"


# catches: a vacuous test 22a: my per-cell polynomials, set as DG DOFs through the nodal property,
# are reproduced with their gradients on both sides by my own trace basis (straight: physical
# polynomials; curved: reference ones) and jump across every interior facet by far more than the
# tolerance; for random N1curl / RT fields the full one-sided vectors differ between the sides on
# most facets, so a plus side evaluated with the minus cell's data cannot pass
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_one_sided_controls(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    curved = R.is_curved(name)
    inner = ent.interior_facets.cpu()
    geom = R.Geometry(mesh)
    _, r = R.facet_rule(D, 3)
    x = R.trace_geometry(mesh, inner, 3)["x"]
    for degree in (1, 2):
        polys = R.CellPolynomials(D, degree, ent.n_cell, seed=300 + degree)
        nb = math.comb(degree + D, D)
        cell_dofs = torch.arange(ent.n_cell * nb).reshape(ent.n_cell, nb)
        u = R.dg_dofs(mesh, degree, polys, cell_dofs, ent.n_cell * nb, reference=curved)
        values = []
        for side in ("minus", "plus"):
            tab, cells = R.trace_basis(mesh, "DG", degree, inner, side, 3)
            if curved:
                xi = R.facet_xi(D, ent.facet_embed.cpu()[inner, R.SIDE_INDEX[side]], r)
                val, g_ref = polys(cells, xi)
                _, J = geom.map(xi, cells)
                grad = torch.einsum("fqji,fqj->fqi", torch.linalg.inv(J), g_ref)
            else:
                val, grad = polys(cells, x)
            close(R.contract(tab["value"], u, cell_dofs[cells]), val, what="DG%d value, %s side" % (degree, side))
            close(R.contract(tab["grad"], u, cell_dofs[cells]), grad, what="DG%d gradient, %s side" % (degree, side))
            values.append(val)
        jump = (values[0] - values[1]).abs().amax(1)
        assert bool((jump > 1e-3 * float(values[0].abs().max())).all()), "control: the DG field jumps on every facet"
    gen = torch.Generator().manual_seed(18)
    for family, n in (("N1curl", ent.n_edge), ("RT", ent.n_facet)):
        cell_dofs, U = R.sorted_cell_dofs(mesh, family), torch.randn(n, generator=gen, dtype=DT)
        v = []
        for side in ("minus", "plus"):
            tab, cells = R.trace_basis(mesh, family, 1, inner, side, 3)
            v.append(R.contract(tab["value"], U, cell_dofs[cells]))
        diff = (v[0] - v[1]).norm(dim=-1).amax(1)
        assert float((diff > 1e-3 * float(v[0].norm(dim=-1).max())).double().mean()) > 0.9, \
            "control: the full one-sided %s vectors differ between the sides" % family


# catches: a wrong reference for test 9b through the trace: orientation (g . normal) FxW =
# w_q g . N_c pointwise, so that its sum is my own flux with the same rule; in 2-D also
# orientation (g . rot(normal)) FxW = w_q g . t, the circulation (rot: +90 degrees)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D + ["tri", "tet"])
def test_reference_trace_flux_identities(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    g = R.linear_field(D, seed=19)
    for order in (1, 2, 4):
        geo = R.trace_geometry(mesh, torch.arange(ent.n_facet), order)
        x = geo["x"]
        gx = g(x.reshape(-1, D)).reshape(x.shape)
        flux = geo["orientation"] * ((gx * geo["normal"]).sum(-1) * geo["FxW"]).sum(-1)
        close(flux, R.fluxes(mesh, g, geo["r"], geo["w"]), what="flux identity, order %d" % order)
        if D == 2:
            n = geo["normal"]
            t = torch.stack([-n[..., 1], n[..., 0]], -1)
            circ = geo["orientation"] * ((gx * t).sum(-1) * geo["FxW"]).sum(-1)
            close(circ, R.circulations(mesh, g, geo["r"][:, 0], geo["w"]), what="circulation identity, order %d" % order)


# catches: a FacetRuleFamily (test 9b) that is not a valid protocol family: dual[d] is None
# exactly where it has no DOF, the weights sum to the facet measure, and its basis is dual to its
# own functionals on the reference cell (flux through every facet with N_c / circulation along
# every edge with t, by the facet rule)
@pytest.mark.parametrize("kind, D", [("RT", 2), ("RT", 3), ("N1curl", 2)])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_reference_facet_rule_family(kind, D, order):
    fam = R.FacetRuleFamily(kind, D, order)
    cell = R.cell_class(D)
    dual = fam.dual(cell, 1)
    k = fam.dofs_per_entity(cell, 1)
    assert len(dual) == D + 1 and all((dual[d] is None) == (k[d] == 0) for d in range(D + 1))
    assert fam.supports(cell, 1) and not fam.supports(cell, 2)
    V = R.ref_vertices(D)
    if kind == "RT":
        pts, W = dual[D - 1]
        assert abs(float(W.sum()) - (1.0 if D == 2 else 0.5)) < 1e-13
        for j, verts in enumerate(R.local_facets(D)):
            val = fam.tabulate(cell, 1, R.bary(pts) @ V[list(verts)])["value"]
            close(torch.einsum("q,qn->n", W[0], val @ R.facet_reference_normal(D, verts)), torch.eye(D + 1, dtype=DT)[j],
                  what="flux through facet %d" % j)
    else:
        pts, W = dual[1]
        assert abs(float(W.sum()) - 1.0) < 1e-13
        for i, (a, b) in enumerate(R.local_edges(D)):
            t = V[b] - V[a]
            val = fam.tabulate(cell, 1, V[a] + pts * t)["value"]
            close(torch.einsum("q,qn->n", W[0, :, 0], val @ t), torch.eye(3, dtype=DT)[i], what="circulation along edge %d" % i)


# catches: wrong cell-facet signs for test 21: every interior facet is listed by its two cells,
# with +1 by its minus cell and -1 by its plus cell; every boundary facet once, with +1
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_cell_facet_signs(name):
    ent = R.fixture(name).entities
    cf, sign = R.cell_facet_signs(ent)
    fc = ent.facet_cells.cpu()
    own = torch.arange(ent.n_cell)[:, None].expand_as(cf)
    assert torch.equal(torch.where(sign > 0, fc[cf, 0], fc[cf, 1]), own)
    assert bool((torch.bincount(cf[sign > 0], minlength=ent.n_facet) == 1).all())
    assert torch.equal(torch.bincount(cf[sign < 0], minlength=ent.n_facet), (fc[:, 1] >= 0).long())


# catches: references of the reflection part of test 21: with the points reflected through a
# coordinate plane every orientation flips, the normals and points are the reflected ones and
# the weights are unchanged
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_reference_reflection_flips_the_orientation(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    P = torch.eye(D, dtype=DT)
    P[0, 0] = -1.0
    facets = torch.arange(mesh.entities.n_facet)
    before = R.trace_geometry(mesh, facets, 2)
    after = R.trace_geometry(mesh, facets, 2, points=mesh.points.to(DT) @ P.T)
    close(after["orientation"], -before["orientation"], what="orientation flips")
    close(after["normal"], before["normal"] @ P.T, what="reflected normals")
    close(after["x"], before["x"] @ P.T, what="reflected points")
    close(after["FxW"], before["FxW"], what="unchanged weights")


# catches: helpers of the trace tests that are wrong: shuffled keeps the set of ids (plus the
# repeats) and changes their order; CellPolynomials returns values and gradients per listed cell
def test_reference_trace_helpers():
    ids = torch.arange(10, 30)
    s = R.shuffled(ids, seed=3, repeats=4)
    assert len(s) == 24 and set(s.tolist()) == set(ids.tolist()) and not torch.equal(s[:20], ids)
    assert len(R.shuffled(ids, seed=3, repeats=0)) == 20 and len(R.shuffled(torch.zeros(0), seed=1)) == 0
    vals, grads = R.CellPolynomials(2, 2, 3, seed=1)(torch.tensor([2, 0]), torch.rand(2, 5, 2, dtype=DT))
    assert tuple(vals.shape) == (2, 5) and tuple(grads.shape) == (2, 5, 2)


# --------------------------------------------------------------------------------------
# unit 2: the reference assembler of the SpaceAssembler tests (assembler design, draft 3)
# --------------------------------------------------------------------------------------
# catches: a dense reference placement that swaps rows (test DOFs) and columns (trial DOFs), drops
# repeated entries, lifts components component-major instead of node-major (dof * c + k), or a dense
# copy of a SparseMatrix that does not sum repeated triplets; block layouts in another order
def test_reference_place_lift_dense_and_blocks():
    from tensormesh.sparse import SparseMatrix
    local = torch.arange(12, dtype=DT).reshape(2, 2, 3)
    rows, cols = torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1, 2], [2, 3, 0]])
    A = R.place(local, rows, cols, (3, 4))
    expected = torch.zeros(3, 4, dtype=DT)
    for e in range(2):
        for i in range(2):
            for j in range(3):
                expected[rows[e, i], cols[e, j]] += local[e, i, j]
    close(A, expected, what="placement")
    assert float(A[1, 2]) == float(local[0, 1, 2] + local[1, 0, 0]), "repeated entries are summed"
    assert torch.equal(R.lift(torch.tensor([[3, 1]]), 2), torch.tensor([[6, 7, 2, 3]]))
    assert torch.equal(R.lift(torch.tensor([[3, 1]]), 1), torch.tensor([[3, 1]]))
    loc5 = torch.arange(16, dtype=DT).reshape(1, 2, 2, 2, 2)
    flat = R.flatten_local(loc5)
    for i in range(2):
        for j in range(2):
            for a in range(2):
                for b in range(2):
                    assert float(flat[0, 2 * i + a, 2 * j + b]) == float(loc5[0, i, j, a, b])
    K = SparseMatrix(torch.tensor([1.0, 2.0, 3.0], dtype=DT), torch.tensor([0, 0, 1]), torch.tensor([1, 1, 0]),
                     shape=(2, 2))
    close(R.dense(K), torch.tensor([[0.0, 3.0], [3.0, 0.0]], dtype=DT), what="dense sums repeated triplets")
    close(R.place_vector(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=DT), torch.tensor([[0, 2], [2, 1]]), 3),
          torch.tensor([1.0, 4.0, 5.0], dtype=DT), what="vector placement")
    assert R.field_offsets(["b", "a"], {"a": 2, "b": 3}) == {"b": 0, "a": 3}
    blk = R.block_matrix(["b", "a"], {"a": 1, "b": 2},
                         {("a", "b"): torch.tensor([[5.0, 6.0]], dtype=DT), ("b", "b"): torch.eye(2, dtype=DT)})
    close(blk, torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [5.0, 6.0, 0]], dtype=DT), what="block matrix")
    close(R.block_vector(["b", "a"], {"a": 1, "b": 2}, {"a": torch.tensor([7.0], dtype=DT)}),
          torch.tensor([0.0, 0.0, 7.0], dtype=DT))
    assert R.asymmetry(torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=DT)) == 1.0
    assert R.asymmetry(torch.eye(3, dtype=DT)) == 0.0


# catches: my own rules not exact to the degree own_rule_for promises; per-cell tables whose JxW do
# not sum to the cell measures (curved cells too) or that are not reference_evaluation at the
# library's points (itself checked against Transformation above)
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_reference_tables(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    for degree in (1, 3, 5, 7):
        xi, w = R.own_rule_for(D, degree)
        for e in R.exponents(D, degree):
            exact = math.prod(math.factorial(k) for k in e) / math.factorial(sum(e) + D)
            got = float((w * torch.prod(xi ** torch.tensor(e, dtype=DT), -1)).sum())
            assert abs(got - exact) < 1e-14, (degree, e)
    for family, degree in (("N1curl", 1), ("RT", 1), ("Lagrange", 1), ("DG", 0), ("DG", 2)):
        t = R.tables(mesh, family, degree, R.own_rule(D, 4))
        close(t["JxW"].sum(1), R.cell_volumes(mesh), what="sum of JxW")
        ref = R.reference_evaluation(mesh, family, degree, order=3)
        t3 = R.tables(mesh, family, degree, R.library_rule(D, 3))
        close(t3["x"], ref["x"])
        close(t3["JxW"], ref["JxW"])
        close(t3["value"], ref["basis"]["value"])
        close(t3["der"], ref["basis"][R.derivative_name(family)])


# catches: point data interpolated with a basis other than the geometry basis, or its gradient with
# the transposed Jacobian / in the wrong axis order [D, *S]: the coordinates interpolate to x with
# gradient I (exact on P2 and P3 geometry), a linear field a + B x (B not symmetric) to its value and
# gradient B[s, d]
@pytest.mark.parametrize("name", ["tri", "tri6c", "tri10", "tet10c"])
def test_reference_point_data_tables(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    rule = R.own_rule(D, 3)
    x = R.tables(mesh, "DG", 0, rule)["x"]
    value, grad = R.point_data_tables(mesh, mesh.points, rule)
    close(value, x, what="interpolated coordinates")
    close(grad, torch.eye(D, dtype=DT).expand(grad.shape), what="gradient of the coordinates")
    gen = torch.Generator().manual_seed(5)
    B, a = torch.randn(D, D, generator=gen, dtype=DT), torch.randn(D, generator=gen, dtype=DT)
    value, grad = R.point_data_tables(mesh, mesh.points @ B.T + a, rule)
    close(value, x @ B.T + a, what="a linear field")
    close(grad, B.expand(grad.shape), what="its gradient [component, direction]")
    s, gs = R.point_data_tables(mesh, mesh.points[:, 0] * 2.0 - 1.0, rule)
    close(s, 2 * x[..., 0] - 1, what="scalar point data")
    close(gs, (2 * torch.eye(D, dtype=DT)[0]).expand(gs.shape), what="its gradient")
    t = R.tables(mesh, "N1curl", 1, rule)
    u = torch.randn(mesh.entities.n_edge, generator=gen, dtype=DT)
    close(R.field_tables(t["value"], u, R.sorted_cell_dofs(mesh, "N1curl")),
          R.contract(t["value"], u, R.sorted_cell_dofs(mesh, "N1curl")), what="field_tables = contract")


def _whitney_field(D, seed):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(D, generator=gen, dtype=DT)
    b = torch.randn(3 if D == 3 else 1, generator=gen, dtype=DT)

    def g(x):
        if D == 3:
            return a.to(x.dtype) + torch.linalg.cross(b.to(x.dtype).expand_as(x), x)
        return a.to(x.dtype) + b.to(x.dtype) * torch.stack([-x[:, 1], x[:, 0]], -1)
    curl = 2 * b if D == 3 else 2 * b[0]
    return g, curl


# catches: a reference assembler whose Gram matrices are not those of the bases (orientation, Piola
# maps, placement by the numbering rules of 3.3): for fields in the lowest-order spaces, with DOFs
# from my own functionals, u^T M u = int |g|^2 and u^T K u = int |curl g|^2, int (div g)^2, and the
# identity M_N1 G of test 7 (P1 gradients in N1curl) holds for my reference blocks
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_reference_gram_matrices_reproduce_known_integrals(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    rule = R.own_rule(D, 4)
    vol = float(R.cell_volumes(mesh).sum())
    # N1curl
    cd, n = R.sorted_cell_dofs(mesh, "N1curl"), ent.n_edge
    t = R.tables(mesh, "N1curl", 1, rule)
    w, P, C = t["JxW"], t["value"], t["der"]
    M = R.place(torch.einsum("eq,eqid,eqjd->eij", w, P, P), cd, cd, (n, n))
    K = R.place(torch.einsum("eq,eqi,eqj->eij", w, C, C) if D == 2 else torch.einsum("eq,eqid,eqjd->eij", w, C, C),
                cd, cd, (n, n))
    g, curl = _whitney_field(D, seed=6)
    r, wr = R.gauss_01(3)
    u = R.circulations(mesh, g, r, wr)
    gx = g(t["x"].reshape(-1, D)).reshape(t["x"].shape)
    close(u @ M @ u, ((gx * gx).sum(-1) * w).sum(), what="N1curl: u^T M u")
    close(u @ K @ u, torch.as_tensor(float((curl * curl).sum()) * vol, dtype=DT), what="N1curl: u^T K u")
    # the M_N1 G identity of test 7 with my own P1 tables (all points are corners here)
    assert ent.n_vertex == mesh.n_points
    tp = R.tables(mesh, "Lagrange", 1, rule)
    cells = mesh.cells[mesh.default_element_type].cpu().long()
    B = R.place(torch.einsum("eq,eqjd,eqid->eij", w, tp["der"], P), cd, cells, (n, mesh.n_points))
    G, _ = R.incidence(ent)
    close(B, M @ G[:, ent.vertex_g2l.cpu()], what="(grad phi_j, w_i) = (M G)_ij")
    # RT
    cdr, nf = R.sorted_cell_dofs(mesh, "RT"), ent.n_facet
    t = R.tables(mesh, "RT", 1, rule)
    w, P, Dv = t["JxW"], t["value"], t["der"]
    M = R.place(torch.einsum("eq,eqid,eqjd->eij", w, P, P), cdr, cdr, (nf, nf))
    Kd = R.place(torch.einsum("eq,eqi,eqj->eij", w, Dv, Dv), cdr, cdr, (nf, nf))
    a, c = torch.tensor([0.3, -0.8, 0.5][:D], dtype=DT), 0.7

    def h(x):
        return a.to(x.dtype) + c * x
    if D == 2:
        fr, fw = R.gauss_01(3)
        fr = fr[:, None]
    else:
        fr, fw = R.triangle_rule(3)
    q = R.fluxes(mesh, h, fr, fw)
    hx = h(t["x"].reshape(-1, D)).reshape(t["x"].shape)
    close(q @ M @ q, ((hx * hx).sum(-1) * w).sum(), what="RT: u^T M u")
    close(q @ Kd @ q, torch.as_tensor((c * D) ** 2 * vol, dtype=DT), what="RT: u^T K u")
    # DG 1 with cell polynomials
    polys = R.CellPolynomials(D, 1, ent.n_cell, seed=7)
    nd = ent.n_cell * (D + 1)
    cdd = torch.arange(nd).reshape(ent.n_cell, D + 1)
    ud = R.dg_dofs(mesh, 1, polys, cdd, nd)
    t = R.tables(mesh, "DG", 1, rule)
    Md = R.place(torch.einsum("eq,eqi,eqj->eij", t["JxW"], t["value"], t["value"]), cdd, cdd, (nd, nd))
    pv, _ = polys(torch.arange(ent.n_cell), t["x"])
    close(ud @ Md @ ud, (pv * pv * t["JxW"]).sum(), what="DG1: u^T M u")


# catches: wrong closed forms of the manufactured solutions (tests 4 and 6) -- curl E, curl curl E =
# pi^2 E, u = -grad p, f = div u, p = 0 on the boundary of the mapped unit square / cube -- against
# autograd, and a wrong cavity reference list (validation catalog G-1, G-2)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_manufactured_solutions(D):
    gen = torch.Generator().manual_seed(8)
    x = torch.rand(7, D, generator=gen, dtype=DT).requires_grad_(True)
    sol = R.MaxwellSolution(D)

    def jac(fn, x):
        y = fn(x)
        return torch.stack([torch.autograd.grad(y[:, k].sum(), x, create_graph=True)[0] for k in range(D)], 1)

    def curl_of(fn, x):
        J = jac(fn, x)                                       # J[n, k, d] = d f_k / d x_d
        if D == 2:
            return J[:, 1, 0] - J[:, 0, 1]
        return torch.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], -1)
    close(curl_of(sol.E, x), sol.curl(x), what="curl E")
    if D == 2:
        cc = jac(lambda y: sol.curl(y)[:, None].expand(-1, 2), x)
        cc = torch.stack([cc[:, 0, 1], -cc[:, 0, 0]], -1)    # vector curl of the scalar curl
    else:
        cc = curl_of(sol.curl, x)
    close(cc, math.pi ** 2 * sol.E(x), what="curl curl E = pi^2 E")
    close(sol.f(x), (1 + math.pi ** 2) * sol.E(x), what="f")
    for kind in ("sheared", "rotated"):
        mp = R.MixedPoissonSolution(D, kind)
        grad = torch.autograd.grad(mp.p(x).sum(), x, create_graph=True)[0]
        close(mp.u(x), -grad, what="u = -grad p (%s)" % kind)
        div = sum(torch.autograd.grad(mp.u(x)[:, d].sum(), x, create_graph=True)[0][:, d] for d in range(D))
        close(mp.f(x), div, what="f = div u (%s)" % kind)
        A, b = R.UNIT_MAPS[kind, D]
        s = torch.rand(9, D, generator=gen, dtype=DT)
        s[:, 0] = torch.tensor([0.0, 1.0] * 4 + [0.0], dtype=DT)
        xb = s @ torch.tensor(A, dtype=DT).T + torch.tensor(b, dtype=DT)
        close(mp.p(xb), torch.zeros(9, dtype=DT), atol=1e-14, what="p = 0 on the boundary")
    assert R.cavity_eigenvalues(2, 12) == [1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10]
    assert R.cavity_eigenvalues(3, 17) == [2, 2, 2, 3, 3] + [5] * 6 + [6] * 6


# catches: refinement meshes that are not the mapped unit square / cube (volume |det A|, (k - 1)^D
# interior vertices, boundary vertices on the image of the boundary), that are not shuffled and
# permuted, or whose "rotated" variant is sheared; error_norm that does not vanish for a field in the
# space and does not give the norm of the exact field for u = 0; the rate helper
@pytest.mark.parametrize("D, k", [(2, 4), (3, 2)])
@pytest.mark.parametrize("kind", ["rotated", "sheared"])
def test_reference_unit_grids_and_norms(D, k, kind):
    mesh = R.unit_grid(D, k, seed=9, kind=kind)
    A, b = R.UNIT_MAPS[kind, D]
    close(R.cell_volumes(mesh).sum(), torch.tensor(abs(np.linalg.det(A)), dtype=DT), what="domain measure")
    assert R.interior_vertex_count(mesh) == (k - 1) ** D
    s = (mesh.points.double() - torch.tensor(b, dtype=DT)) @ torch.tensor(np.linalg.inv(A), dtype=DT).T
    on = ((s.abs() < 1e-12) | ((s - 1).abs() < 1e-12)).any(1)
    ent = mesh.entities
    verts, _, _ = R.closure(ent, ent.boundary_facets)
    assert torch.equal(on[ent.vertices[verts]], torch.ones(len(verts), dtype=torch.bool))
    assert int(on.sum()) == len(verts)
    G = torch.tensor(A.T @ A, dtype=DT)
    assert (kind == "rotated") == bool(torch.allclose(G, torch.eye(D, dtype=DT), atol=1e-12))
    assert len(set(ent.cell_perm.tolist())) == len(R.perms(D))
    g, curl = _whitney_field(D, seed=10)
    r, wr = R.gauss_01(3)
    u = R.circulations(mesh, g, r, wr)
    cd = R.sorted_cell_dofs(mesh, "N1curl")
    rule = R.own_rule(D, 4)
    assert R.error_norm(mesh, "N1curl", 1, cd, u, g, rule) < 1e-12
    assert R.error_norm(mesh, "N1curl", 1, cd, u, lambda x: curl.expand((x.shape[0],) + curl.shape), rule,
                        key="der") < 1e-12
    t = R.tables(mesh, "N1curl", 1, rule)
    gx = g(t["x"].reshape(-1, D)).reshape(t["x"].shape)
    norm = float(torch.sqrt(((gx * gx).sum(-1) * t["JxW"]).sum()))
    assert abs(R.error_norm(mesh, "N1curl", 1, cd, torch.zeros_like(u), g, rule) - norm) < 1e-12 * norm
    assert abs(R.rate(4.0, 1.0) - 2.0) < 1e-14


# catches: a warped curved family (test 4) that is not the image of the straight P2 grid under
# R.warp, folds cells, or flips their orientation
@pytest.mark.parametrize("D, k", [(2, 6), (3, 3)])
def test_reference_warped_grids(D, k):
    straight = R.unit_grid(D, k, seed=11, kind="sheared", order=2)
    warped = R.unit_grid(D, k, seed=11, kind="sheared", order=2, curved="warp")
    et = straight.default_element_type
    assert warped.default_element_type == et and torch.equal(warped.cells[et], straight.cells[et])
    close(warped.points, R.warp(straight.points), what="warped nodes")
    xi, _ = R.own_rule(D, 3)
    _, J0 = R.Geometry(straight).map(xi)
    _, J1 = R.Geometry(warped).map(xi)
    d0, d1 = torch.linalg.det(J0), torch.linalg.det(J1)
    assert torch.equal(torch.sign(d0), torch.sign(d1)), "orientation kept"
    ratio = d1.abs() / d0.abs()
    assert float(ratio.min()) > 0.6 and float(ratio.max()) < 1.6, (float(ratio.min()), float(ratio.max()))
    assert float((J1 - J0).abs().max()) > 1e-3, "control: the cells are curved"


# ======================================================================================
# unit 3: the references of the facet assembler (facet-forms design, draft 3)
# ======================================================================================
# catches: my own facet rules not exact to the degree they promise (every own-rule comparison of the
# facet tests relies on them), a library facet rule that is not facet_rule with points and weights
# in the documented roles
@pytest.mark.parametrize("D", [2, 3])
def test_reference_own_and_library_facet_rules(D):
    for degree in range(0, 9):
        r, w = R.own_facet_rule(D, degree)
        assert r.dtype == DT and tuple(r.shape) == (len(w), D - 1)
        for e in R.exponents(D - 1, degree):
            got = float((w * torch.prod(r ** torch.tensor(e, dtype=DT), -1)).sum())
            exact = 1.0 / (e[0] + 1) if D == 2 else \
                math.factorial(e[0]) * math.factorial(e[1]) / math.factorial(e[0] + e[1] + 2)
            assert abs(got - exact) < 1e-14, (degree, e)
    for order in (1, 2, 3, 4, 6):
        r, w = R.library_facet_rule(D, order)
        w2, r2 = R.facet_rule(D, order)
        assert torch.equal(r, r2) and torch.equal(w, w2) and tuple(r.shape) == (len(w), D - 1)


# catches: a facet geometry for an explicit rule that differs from the trace reference of the
# foundation tests (trace_geometry, self-tested above) at the library's points -- points, the curved
# surface measure, the outward normal at every point -- with facets in a shuffled order; x = F_K(xi) of
# the cell behind not the facet's own curve / surface; the sum of FxW over my own rule not the facet
# measure; a normal that does not point away from the cell behind the facet, or that is constant
# along a curved facet (control: it varies on the curved fixtures)
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_facet_geometry(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    bf = R.shuffled(ent.boundary_facets, seed=5, repeats=0)
    for order in (1, 2, 4):
        geo = R.facet_geometry(mesh, bf, R.library_facet_rule(D, order))
        ref = R.trace_geometry(mesh, bf, order)
        for key in ("x", "N", "FxW", "normal"):
            close(geo[key], ref[key], what="%s at order %d" % (key, order))
        assert torch.equal(geo["cells"], ent.facet_cells.cpu()[bf, 0])
    # a rule as fine as the one of facet_measures: the measure of a curved facet is not a polynomial
    # integral, and how curved the generated fixtures are depends on the platform (gmsh)
    geo = R.facet_geometry(mesh, bf, R.own_facet_rule(D, 23))
    xf, _, _ = R.facet_frames(mesh, bf, geo["r"])
    close(geo["x"], xf, what="F_K(xi) = the facet's own point")
    close(geo["FxW"].sum(1), R.facet_measures(mesh)[bf], rtol=1e-7, atol=1e-9, what="sum FxW = |f|")
    centre = torch.full((1, D), 1.0 / (D + 1), dtype=DT)
    c, _ = R.Geometry(mesh).map(centre, geo["cells"])
    assert bool((((geo["x"] - c) * geo["normal"]).sum(-1) > 0).all()), "normal not out of the cell behind"
    spread = float((geo["normal"] - geo["normal"][:, :1]).norm(dim=-1).max())
    assert (spread > 1e-3) == R.is_curved(name), "control: the normal varies along curved facets only (%.2e)" % spread
    empty = R.facet_geometry(mesh, torch.zeros(0, dtype=torch.long), R.library_facet_rule(D, 2))
    assert tuple(empty["x"].shape) == (0, len(R.library_facet_rule(D, 2)[1]), D)


# catches: facet tables that are not the per-cell tables at the matching points of the cell behind
# (facet_space_tables against trace_basis, minus side, every family); the geometry basis that does not
# interpolate the points; point data x[0] whose gradient is not e_0 and a . x whose gradient is not a,
# on straight and curved cells (the exact values test 13 relies on); facet_field that is not the
# contraction of the table with the DOFs of the cell behind (with components: [c] and [c, D])
@pytest.mark.parametrize("name", R.MAIN)
def test_reference_facet_tables_and_point_data(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    bf = R.shuffled(ent.boundary_facets, seed=6, repeats=0)
    rule = R.library_facet_rule(D, 2)
    for family, degree in (("Lagrange", R.facts(name)[1]), ("DG", 2), ("N1curl", 1), ("RT", 1)):
        t = R.facet_space_tables(mesh, family, degree, bf, rule)
        ref, cells = R.trace_basis(mesh, family, degree, bf, "minus", 2)
        assert torch.equal(t["cells"], cells)
        close(t["value"], ref["value"], what="%s value" % family)
        close(t["der"], ref[R.derivative_name(family)], what="%s derivative" % family)
    geo = R.facet_geometry(mesh, bf, rule)
    value, grad = R.facet_point_data(mesh, mesh.points, bf, rule)
    close(value, geo["x"], what="the geometry basis interpolates the points")
    close(grad, torch.eye(D, dtype=DT).expand_as(grad), what="grad x = I")
    a = torch.randn(D, generator=torch.Generator().manual_seed(7), dtype=DT)
    v, g = R.facet_point_data(mesh, mesh.points.detach().to(DT) @ a, bf, rule)
    close(v, geo["x"] @ a, what="a . x")
    close(g, a.expand_as(g), what="grad (a . x) = a")
    cd = mesh.cells[mesh.default_element_type].cpu()
    t = R.facet_space_tables(mesh, "Lagrange", R.facts(name)[1], bf, rule)
    u = torch.randn(mesh.n_points, generator=torch.Generator().manual_seed(8), dtype=DT)
    loop = torch.stack([(t["value"][f] * u[cd[t["cells"][f]]]).sum(-1) for f in range(len(bf))])
    close(R.facet_field(t["value"], u, cd, t["cells"]), loop, what="facet_field")
    U = torch.randn(mesh.n_points, 3, generator=torch.Generator().manual_seed(9), dtype=DT)
    close(R.facet_field(t["value"], U, cd, t["cells"]),
          torch.stack([R.facet_field(t["value"], U[:, k], cd, t["cells"]) for k in range(3)], -1), what="[c]")
    close(R.facet_field(t["der"], U, cd, t["cells"]),
          torch.stack([R.facet_field(t["der"], U[:, k], cd, t["cells"]) for k in range(3)], -2), what="[c, D]")


# catches: a tangential trace with the wrong sign or rotation (2-D: n[0] E[1] - n[1] E[0] equals E . t
# for the tangent t = (-n[1], n[0]); 3-D: n x E, orthogonal to n, with |n x E|^2 = |E|^2 - (n . E)^2),
# and placements that put rows / columns of the wrong cell
def test_reference_tangential_and_facet_placement():
    gen = torch.Generator().manual_seed(10)
    for D in (2, 3):
        n = torch.randn(5, D, generator=gen, dtype=DT)
        n = n / n.norm(dim=-1, keepdim=True)
        E = torch.randn(5, D, generator=gen, dtype=DT)
        t = R.tangential(n, E)
        if D == 2:
            close(t, (E * torch.stack([-n[:, 1], n[:, 0]], -1)).sum(-1), what="2-D tangential = E . t")
        else:
            close((t * n).sum(-1), torch.zeros(5, dtype=DT), atol=1e-14)
            close((t * t).sum(-1), (E * E).sum(-1) - (n * E).sum(-1) ** 2, what="|n x E|^2")
        Ec = E + 1j * torch.randn(5, D, generator=gen, dtype=DT)
        assert R.tangential(n, Ec).dtype == torch.complex128
    local = torch.randn(3, 2, 4, generator=gen, dtype=DT)
    rd = torch.tensor([[0, 1], [2, 3], [4, 0]])
    cd = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [0, 2, 4, 1]])
    cells = torch.tensor([2, 0])
    close(R.facet_place(local[:2], rd, cd, cells, (5, 5)), R.place(local[:2], rd[cells], cd[cells], (5, 5)))
    close(R.facet_place_vector(local[:2, :, 0], rd, cells, 5), R.place_vector(local[:2, :, 0], rd[cells], 5))


# catches: wrong parallelotope faces for test 6: on the grid fixtures (x = A s + b) the faces' measures
# sum to my own measure of the mesh boundary, sum_f |f| n_f = 0, and the boundary facets whose normal is
# a face's outward normal add up to that face's measure
@pytest.mark.parametrize("name, sizes", [("tri", (4, 3)), ("tet", (2, 2, 2)), ("dyadic-tri", (3, 2))])
def test_reference_parallelotope_faces(name, sizes):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    A = R.DYADIC[D][0] if name.startswith("dyadic") else R.AFFINE[D][0]
    faces = R.parallelotope_faces(A, sizes)
    assert len(faces) == 2 * D
    bf = ent.boundary_facets.cpu()
    measures = R.facet_measures(mesh)[bf]
    close(sum(f[0] for f in faces), measures.sum(), what="boundary measure")
    close(sum(f[0] * f[1] for f in faces), torch.zeros(D, dtype=DT), atol=1e-12, what="sum |f| n_f")
    normals = R.facet_geometry(mesh, bf, R.library_facet_rule(D, 1))["normal"][:, 0]
    for measure, nrm, tangents in faces:
        on = (normals - nrm).norm(dim=-1) < 1e-9
        assert bool(on.any())
        close(measures[on].sum(), measure, what="measure of a face")
        for t in tangents:
            assert abs(float(t @ nrm)) < 1e-12


# catches: rotated boxes that are not the box [0, L_0] x ... : every boundary facet centroid lies on one
# of the planes y_i in {0, L_i}; the faces y_0 = 0 and y_0 = L_0 have the measures L_1 (2-D), L_1 L_2
# (3-D); Q orthogonal with det 1; local vertex orders cover every permutation (det J_K of both signs)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_box_grids(D):
    lengths = (1.5, 0.6) if D == 2 else (1.2, 0.8, 0.5)
    n = (6, 3) if D == 2 else (2,)
    mesh, Q, b = R.box_grid(D, n, lengths, seed=12)
    close(Q.T @ Q, torch.eye(D, dtype=DT), atol=1e-14)
    assert abs(float(torch.linalg.det(Q)) - 1.0) < 1e-14
    y = (R.facet_centroids(mesh, mesh.entities.boundary_facets) - b) @ Q
    L = torch.tensor(lengths, dtype=DT)
    on = ((y.abs() < 1e-9) | ((y - L).abs() < 1e-9)).any(-1)
    assert bool(on.all()), "a boundary facet off the box"
    measures = R.facet_measures(mesh)
    for side in (0.0, lengths[0]):
        f = R.boundary_facets_where(mesh, lambda c, s=side: (c[:, 0] - s).abs() < 1e-9, Q, b)
        port = lengths[1] if D == 2 else lengths[1] * lengths[2]
        close(measures[f].sum(), torch.tensor(port, dtype=DT), what="port measure")
    xi, _ = R.own_rule(D, 2)
    _, J = R.Geometry(mesh).map(xi)
    assert set(torch.sign(torch.linalg.det(J[:, 0])).tolist()) == {-1.0, 1.0}


def _fba_conventions_form(self, u, v, gradv, n, rho, gradrho):
    # FacetBilinearAssembler's arguments: u (rows, by the control below), v (columns)
    return rho * u * v + (gradv @ n) * u + 0.5 * (gradrho @ gradv) * u


# catches: references of test 1 that cannot be established: that FacetBilinearAssembler's u indexes the
# rows (a non-symmetric form against my reference with the row index on u; the transpose is far), that
# its default quadrature order is 2, that it integrates with the curved surface measure, the outward
# normal at every point and point data from the geometry basis (curved fixtures, at the library's
# points of the same order), on the whole boundary and on a side set; and that FacetAssembler's vector
# equals my reference likewise
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c", "gen-tri6c"])
def test_reference_facet_bilinear_assembler_conventions(name):
    from tensormesh.assemble import FacetAssembler, FacetBilinearAssembler
    fba_cls = type("FBAControl", (FacetBilinearAssembler,), {"forward": _fba_conventions_form})
    fa_cls = type("FAControl", (FacetAssembler,), {
        "forward": lambda self, v, gradv, n, x, rho: rho * v + x[0] * (gradv @ n)})
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    order_m = R.facts(name)[1]
    cd = mesh.cells[mesh.default_element_type].cpu()
    N = mesh.n_points
    rho = torch.randn(N, generator=torch.Generator().manual_seed(13), dtype=DT)
    for selector, facets in ((None, ent.boundary_facets), ("boundary_part", ent.side_set_facets("boundary_part"))):
        for order in (None, 3):
            q = 2 if order is None else order
            kw = {} if order is None else {"quadrature_order": order}
            t = R.facet_space_tables(mesh, "Lagrange", order_m, facets, R.library_facet_rule(D, q))
            rv, rg = R.facet_point_data(mesh, rho, facets, R.library_facet_rule(D, q))
            w, P, G, nrm = t["FxW"], t["value"], t["der"], t["normal"]
            local = (torch.einsum("fq,fq,fqi,fqj->fij", w, rv, P, P)
                     + torch.einsum("fq,fqjd,fqd,fqi->fij", w, G, nrm, P)
                     + 0.5 * torch.einsum("fq,fqd,fqjd,fqi->fij", w, rg, G, P))          # i: u (row), j: v
            A_ref = R.facet_place(local, cd, cd, t["cells"], (N, N))
            assert R.asymmetry(A_ref) > 1e-3
            A = R.dense(fba_cls.from_mesh(mesh, boundary_mask=selector, **kw)(point_data={"rho": rho}))
            close(A, A_ref, rtol=1e-12, atol=1e-12, what="FacetBilinearAssembler, %s, order %s" % (selector, order))
            b_local = torch.einsum("fq,fq,fqi->fi", w, rv, P) + torch.einsum("fq,fq,fqid,fqd->fi", w, t["x"][..., 0], G, nrm)
            b = fa_cls.from_mesh(mesh, boundary_mask=selector, **kw)(point_data={"rho": rho})
            close(b, R.facet_place_vector(b_local, cd, t["cells"], N), rtol=1e-12, atol=1e-12,
                  what="FacetAssembler, %s, order %s" % (selector, order))


# ======================================================================================
# unit 4 (em-slice design, draft 3): the reference machinery of test_forms.py, test_ports.py and
# test_waveguide_example.py
# ======================================================================================
# catches: a comparison helper that cannot compare a lazily conjugated tensor (x.conj(), as autograd returns for
# some complex gradients: view_as_real raises on it) or that drops the conjugation when it resolves it
def test_reference_close_accepts_conjugate_views():
    z = torch.tensor([1 + 2j, -0.5 + 0.25j], dtype=torch.complex128)
    zc = torch.tensor([1 - 2j, -0.5 - 0.25j], dtype=torch.complex128)
    assert z.conj().is_conj()
    close(z.conj(), zc, rtol=0, atol=0)
    close(zc, z.conj(), rtol=0, atol=0)
    close(z.conj(), z.conj(), rtol=0, atol=0)
    with pytest.raises(AssertionError):
        close(z.conj(), z)


# catches: a component formula of the tangential trace with another sign or order: against torch.linalg.cross in
# 3-D, and in 2-D against the third component of the cross product of the embedded vectors and the existing
# reference (n[0] E[1] - n[1] E[0] = E . t, t = (-n[1], n[0])); tan_point the same at one point
def test_reference_tangential_components():
    gen = torch.Generator().manual_seed(500)
    n3, E3 = torch.randn(7, 3, generator=gen, dtype=DT), torch.randn(7, 3, generator=gen, dtype=DT)
    close(R.tangential_components(n3, E3), torch.linalg.cross(n3, E3), rtol=1e-15, atol=1e-15)
    close(R.tan_point(n3[0], E3[0]), torch.linalg.cross(n3[0], E3[0]), rtol=1e-15, atol=1e-15)
    n2, E2 = torch.randn(7, 2, generator=gen, dtype=DT), torch.randn(7, 2, generator=gen, dtype=DT)
    z = torch.zeros(7, 1, dtype=DT)
    close(R.tangential_components(n2, E2), torch.linalg.cross(torch.cat([n2, z], 1), torch.cat([E2, z], 1))[:, 2],
          rtol=1e-15, atol=1e-15)
    close(R.tangential_components(n2, E2), R.tangential(n2, E2), rtol=1e-15, atol=1e-15)
    close(R.tan_point(n2[0], E2[0]), R.tangential(n2[0], E2[0]), rtol=1e-15, atol=1e-15)


_TE_Q = torch.tensor(R._rotation((1.0, -2.0, 0.5), 0.9), dtype=DT)
_TE_CORNER = torch.tensor([0.3, -0.2, 0.5], dtype=DT)


# catches: a TE_mn reference profile without the properties the feature tests demand of rectangular_te --
# tangential to the plane, the component along each wall zero on that wall, divergence-free in the plane and
# -lap e = kc^2 e by the central differences of test_ports.py (here to 1e-5 of the scales, the tests use 1e-3: the
# differences themselves are that accurate), the values TE10 = -(1/a) sin(pi s/a) v^ and TE11(a/4, b/4) =
# (1/(2b)) u^ - (1/(2a)) v^; and controls: the profile with the relative sign flipped has a divergence of the order
# kc max|e| (so the property test fixes the sign), the formula with a and b swapped violates a wall condition
@pytest.mark.parametrize("m, n", [(1, 0), (0, 1), (2, 0), (1, 1), (2, 1)])
def test_reference_te_profile(m, n):
    a, b = 0.7, 0.45
    e, kc, (c0, uh, vh, a_, b_) = R.te_profile(m, n, _TE_CORNER, a * _TE_Q[:, 0], b * _TE_Q[:, 1])
    assert abs(a_ - a) < 1e-15 and abs(b_ - b) < 1e-15 and abs(kc - math.hypot(m * math.pi / a, n * math.pi / b)) < 1e-13
    gen = torch.Generator().manual_seed(501)
    s, t = 0.01 + (a - 0.02) * torch.rand(200, generator=gen, dtype=DT), 0.01 + (b - 0.02) * torch.rand(200, generator=gen,
                                                                                                         dtype=DT)
    x = c0 + s[:, None] * uh + t[:, None] * vh
    vals = e(x)
    scale = float(vals.abs().max())
    close(vals @ _TE_Q[:, 2], torch.zeros(200, dtype=DT), atol=1e-15, what="tangential to the plane")
    for ss, tt, comp in ((0 * s, t, vh), (a + 0 * s, t, vh), (s, 0 * t, uh), (s, b + 0 * t, uh)):
        close(e(c0 + ss[:, None] * uh + tt[:, None] * vh) @ comp, torch.zeros(200, dtype=DT), atol=1e-14,
              what="the wall component")
    h = 1e-3 * min(a, b)
    div, lap = R.plane_fd(e, x, uh, vh, h)
    assert float(div.abs().max()) <= 1e-5 * kc * scale, float(div.abs().max()) / (kc * scale)
    close(-lap, kc ** 2 * vals, rtol=0, atol=1e-5, what="-lap e = kc^2 e")
    if (m, n) == (1, 0):
        close(e(c0 + 0.5 * a * uh + 0.3 * b * vh), -(1 / a) * vh, rtol=1e-14, atol=1e-15, what="TE10 at s = a/2")
    if (m, n) == (1, 1):
        close(e(c0 + 0.25 * a * uh + 0.25 * b * vh), (0.5 / b) * uh - (0.5 / a) * vh, rtol=1e-14, atol=1e-15,
              what="TE11 at (a/4, b/4)")
    if m and n:
        flipped = lambda y: e(y) - 2 * (e(y) @ vh)[..., None] * vh      # noqa: E731  (the + variant of the formula)
        div_f, _ = R.plane_fd(flipped, x, uh, vh, h)
        assert float(div_f.abs().max()) > 0.1 * kc * scale, "control: the flipped sign is not divergence-free"

    def swapped(y):
        sy, ty = (y - c0) @ uh, (y - c0) @ vh
        return ((n / a) * torch.cos(m * math.pi * sy / b) * torch.sin(n * math.pi * ty / a))[..., None] * uh \
            - ((m / b) * torch.sin(m * math.pi * sy / b) * torch.cos(n * math.pi * ty / a))[..., None] * vh
    walls = [(swapped(c0 + a * uh + t[:, None] * vh) @ vh).abs().max(), (swapped(c0 + s[:, None] * uh + b * vh) @ uh).abs().max()]
    assert max(float(w) for w in walls) > 1e-2, "control: a and b swapped violate a wall condition"


# catches: closed-form S-parameters that differ from an independent solve of the four interface conditions
# (plug_sparams_by_matching) at real, lossy, gain and evanescent plugs, off-centre; that are not lossless for a
# real eps_r or do not lose power for Im eps_r < 0; an empty guide that is not (0, e^{-i beta1 L}) or differs from
# eps_r = 1; and controls for the feature tests: the principal branch overflows for a thick evanescent plug
# (alpha d > 710) where mine is finite with S21 = 0 and |S11| = 1; the factor of a centred plug, c = 3e8 and float32
# frequencies give values that differ from mine far beyond the tolerances of the tests
def test_reference_plug_sparams():
    a, L = 0.02, 0.03
    freqs = [8.1e9, 9e9, 10e9, 11e9]
    for eps_r, plug in ((1.5, (0.005, 0.015)), (1.5 - 0.4j, (0.005, 0.015)), (0.3, (0.005, 0.015)),
                        (4.0, (0.002, 0.021)), (1.5 + 0.2j, (0.012, 0.027)), (2.2, (0.004, 0.009))):
        S11, S21 = R.plug_sparams(a, L, freqs, eps_r, plug)
        assert S11.dtype == torch.complex128 and S21.dtype == torch.complex128
        for i, f in enumerate(freqs):
            m11, m21 = R.plug_sparams_by_matching(a, L, f, eps_r, plug)
            close(S11[i], torch.tensor(m11, dtype=torch.complex128), rtol=1e-10, atol=1e-12,
                  what="S11 vs the interface conditions, eps_r %s" % eps_r)
            close(S21[i], torch.tensor(m21, dtype=torch.complex128), rtol=1e-10, atol=1e-12,
                  what="S21 vs the interface conditions, eps_r %s" % eps_r)
        p = R.power(S11, S21)
        if isinstance(eps_r, float):
            close(p, torch.ones(len(freqs), dtype=DT), rtol=1e-12, atol=1e-12, what="lossless")
        elif eps_r.imag < 0:
            assert bool((p < 1).all())
        else:
            assert bool((p > 1).all())
    E11, E21 = R.plug_sparams(a, L, freqs)
    k0 = 2 * math.pi * torch.tensor(freqs, dtype=DT) / R.C0
    beta1 = torch.sqrt(k0 ** 2 - (math.pi / a) ** 2)
    close(E11, torch.zeros(len(freqs), dtype=torch.complex128), atol=0)
    close(E21, torch.exp(-1j * beta1 * L), rtol=1e-14, atol=1e-14)
    U11, U21 = R.plug_sparams(a, L, freqs, 1.0, (0.005, 0.015))
    close(U11, E11, atol=1e-14)
    close(U21, E21, rtol=1e-13, atol=1e-13)
    Lg, plug, f = 12.0, (1.0, 11.0), 8e9
    S11, S21 = R.plug_sparams(a, Lg, [f], 0.1, plug)
    assert bool(torch.isfinite(torch.view_as_real(S11)).all()) and float(S21.abs()) == 0.0
    close(S11.abs(), torch.ones(1, dtype=DT), rtol=1e-14, atol=1e-14)
    k0, kc = 2 * math.pi * f / R.C0, math.pi / a
    principal = torch.sqrt(torch.tensor(complex(0.1 * k0 ** 2 - kc ** 2), dtype=torch.complex128))
    assert principal.imag > 0, "control: the principal root of a negative radicand has Im > 0"
    P = torch.exp(-1j * principal * (plug[1] - plug[0]))
    assert not bool(torch.isfinite(torch.view_as_real(P)).all()), "control: the principal branch overflows"
    z1, z2 = 0.005, 0.015
    S11, S21 = R.plug_sparams(a, L, freqs, 1.5, (z1, z2))
    centred = S11 * torch.exp(2j * beta1 * z1) * torch.exp(-1j * beta1 * (L - (z2 - z1)))
    assert float((centred - S11).abs().max()) > 1e-2, "control: the factor of a centred plug differs"
    k3 = 2 * math.pi * torch.tensor(freqs, dtype=DT) / 3e8
    b3 = torch.sqrt(k3 ** 2 - (math.pi / a) ** 2)
    assert float((torch.exp(-1j * b3 * L) - E21).abs().max()) > 1e-4, "control: c = 3e8 differs"
    F11, F21 = R.plug_sparams(a, L, torch.tensor(freqs, dtype=torch.float32), 1.5, (z1, z2))
    assert float((F21 - S21).abs().max()) > 1e-9, "control: float32 frequencies differ"


# catches: an autograd path through my closed form that differs from central finite differences (the branch
# selection by torch.where must keep the derivative), for a real and a complex eps_r
@pytest.mark.parametrize("eps0", [1.5, 1.5 - 0.4j, 0.3])
def test_reference_plug_sparams_gradient(eps0):
    a, L, freqs, plug = 0.02, 0.03, [9e9, 10e9], (0.005, 0.015)
    dtype = torch.complex128 if isinstance(eps0, complex) else DT
    eps = torch.tensor(eps0, dtype=dtype, requires_grad=True)
    S11, S21 = R.plug_sparams(a, L, freqs, eps, plug)
    g, = torch.autograd.grad((S21.abs() ** 2).sum() + S11.real.sum(), eps)

    def at(e):
        s11, s21 = R.plug_sparams(a, L, freqs, torch.tensor(e, dtype=dtype), plug)
        return float((s21.abs() ** 2).sum() + s11.real.sum())
    h = 1e-6
    fd = (at(eps0 + h) - at(eps0 - h)) / (2 * h)
    if dtype.is_complex:
        fd = complex(fd, (at(eps0 + 1j * h) - at(eps0 - 1j * h)) / (2 * h))
    close(g, torch.tensor(fd, dtype=dtype), rtol=1e-7, atol=1e-9, what="autograd vs finite differences")
    assert abs(fd) > 1e-2


# catches: a reference port vector or norm that is not int (n x e) . (n x phi) and int |n x e|^2: on the planar port
# y_0 = 0 of a rotated box (measure a b), for a linear profile e (exact at order 2): c . E_h = a b (n x e(centroid)) .
# (n x g) for the interpolant E_h of a constant g (constants are in N1curl), m = int |n x e|^2 in closed form; the
# TE10 norm b / (2 a) of the continuous mode approached under refinement; e + s n gives the same c and m
def test_reference_port_reference():
    lengths = (0.6, 1.0, 0.7)
    a, b = lengths[1], lengths[2]
    gen = torch.Generator().manual_seed(502)
    e0, G, g = (torch.randn(3, generator=gen, dtype=DT), torch.randn(3, 3, generator=gen, dtype=DT),
                torch.randn(3, generator=gen, dtype=DT))
    norms = []
    for k in (2, 4):
        mesh, Q, b0 = R.box_grid(3, (k,), lengths, seed=503 + k)
        port, _, _ = R.guide_facets(mesh, lengths[0], axis=0, frame=(Q, b0))
        V = R.api("FunctionSpace")(mesh, family="N1curl", degree=1)
        centroid = b0 + Q[:, 1] * a / 2 + Q[:, 2] * b / 2
        lin = lambda x: e0.to(x) + (x - centroid.to(x)) @ G.T.to(x)        # noqa: E731
        c, m = R.port_reference(mesh, V.cell_dofs, V.n_dofs, port, lin)
        nrm = -Q[:, 0]
        Eh = V.interpolate(lambda x: g.to(x).expand(x.shape[0], 3))
        close(c @ Eh, a * b * torch.linalg.cross(nrm, e0) @ torch.linalg.cross(nrm, g), rtol=1e-12, atol=1e-12,
              what="c . E_h for a linear profile")
        Nx = torch.linalg.cross(nrm.expand(3, 3), torch.eye(3, dtype=DT)).T             # Nx v = n x v
        second = a * b * (a ** 2 / 12 * torch.outer(Q[:, 1], Q[:, 1]) + b ** 2 / 12 * torch.outer(Q[:, 2], Q[:, 2]))
        m_exact = a * b * float(torch.linalg.cross(nrm, e0) @ torch.linalg.cross(nrm, e0)) \
            + float(torch.trace(G.T @ Nx.T @ Nx @ G @ second))
        close(m, torch.tensor(m_exact, dtype=DT), rtol=1e-12, atol=1e-12, what="m for a linear profile")
        s_fn = lambda x: torch.sin(2 * x[..., 1]) + 0.5                       # noqa: E731
        c2, m2 = R.port_reference(mesh, V.cell_dofs, V.n_dofs, port, lambda x: lin(x) + s_fn(x)[..., None] * nrm.to(x))
        close(c2, c, rtol=1e-13, atol=1e-13, what="c with a normal part")
        close(m2, m, rtol=1e-13, atol=1e-13, what="m with a normal part")
        te10 = R.te_profile(1, 0, b0, Q[:, 1] * a, Q[:, 2] * b)[0]
        norms.append(float(R.port_reference(mesh, V.cell_dofs, V.n_dofs, port, te10)[1]))
    exact = b / (2 * a)
    errors = [abs(v - exact) / exact for v in norms]
    assert errors[1] < errors[0] and errors[1] < 5e-2, errors


# catches: guide_facets, plug_cells, box_counts and kuhn_box that are not what the feature tests assume: on my own
# Kuhn box with the grid of box_counts (planes of a slab), the port facets are the 2 nx ny triangles of each end, the
# walls the remaining 4 (nx + ny) nz, each in its plane; plug_cells selects the 6 nx ny cells of each slab layer and
# rejects a slab whose planes cut cells; the box is conforming (4 (nx ny + nx nz + ny nz) boundary facets) with
# measure a b L, also shuffled; box_counts uses max(1, round(l n / a)) per interval
@pytest.mark.parametrize("seed", [None, 504])
def test_reference_kuhn_box_and_selections(seed):
    a, b, L, n, plug = 0.02, 0.01, 0.03, 4, (0.005, 0.015)
    nx, ny, zs = R.box_counts(a, b, L, n, plug)
    assert (nx, ny, len(zs) - 1) == (4, 2, 6)
    close(torch.tensor(zs, dtype=DT), torch.tensor([0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03], dtype=DT), atol=1e-15)
    assert R.box_counts(1.0, 2.5, 0.7, 2, (0.1, 0.4))[2] == [0.0, 0.1, 0.4, 0.7]
    mesh = R.kuhn_box(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), zs, seed=seed)
    ent = mesh.entities
    nz = len(zs) - 1
    assert ent.n_cell == 6 * nx * ny * nz
    assert len(ent.boundary_facets) == 4 * (nx * ny + nx * nz + ny * nz)
    close(R.cell_volumes(mesh).sum(), torch.tensor(a * b * L, dtype=DT), rtol=1e-12, atol=0)
    if seed is not None:
        xi, _ = R.own_rule(3, 2)
        _, J = R.Geometry(mesh).map(xi)
        assert set(torch.sign(torch.linalg.det(J[:, 0])).tolist()) == {-1.0, 1.0}
    p1, p2, walls = R.guide_facets(mesh, L, axis=2)
    assert len(p1) == len(p2) == 2 * nx * ny and len(walls) == 4 * (nx + ny) * nz
    corners = mesh.points.detach().to(DT)[ent.facets.cpu()]
    assert bool((corners[p1][..., 2].abs() < 1e-12).all()) and bool(((corners[p2][..., 2] - L).abs() < 1e-12).all())
    inside = R.plug_cells(mesh, plug[0], plug[1], L)
    assert int(inside.sum()) == 6 * nx * ny * 2
    with pytest.raises(AssertionError):
        R.plug_cells(mesh, 0.006, 0.015, L)


# catches: a hand-made pipeline that is not a valid discrete reference: on my own Kuhn boxes the plug S-parameters
# converge to my closed form (the errors decrease from n = 4 to 8, as test_plug_converges expects of the feature),
# the discrete power is <= 1 + 1e-10 for a real eps_r (section 3.4) and below the lossless value for a lossy plug;
# the result does not depend on the numbering or on the orientation of the cells (shuffled vs ordered box: equal to
# round-off, 1e-10)
@R.needs_facet
def test_reference_hand_made_pipeline():
    a, b, L, plug, freqs = 0.02, 0.01, 0.03, (0.005, 0.015), [9e9, 11e9]
    for eps_r in (1.5, 1.5 - 0.4j):
        R11, R21 = R.plug_sparams(a, L, freqs, eps_r, plug)
        errors = []
        for n in (4, 8):
            nx, ny, zs = R.box_counts(a, b, L, n, plug)
            mesh = R.kuhn_box(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), zs)
            S11, S21 = R.hand_made_sweep(mesh, a, b, L, freqs, eps_r, plug)
            if isinstance(eps_r, float):
                assert bool((R.power(S11, S21) <= 1 + 1e-10).all())
            else:
                assert bool((R.power(S11, S21) < 0.95).all())
            errors.append(max(float((S11 - R11).abs().max()), float((S21 - R21).abs().max())))
            if n == 4:
                T11, T21 = R.hand_made_sweep(R.kuhn_box(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), zs,
                                                        seed=505), a, b, L, freqs, eps_r, plug)
                close(torch.stack([T11, T21]), torch.stack([S11, S21]), rtol=1e-10, atol=1e-10,
                      what="shuffled vs ordered Kuhn box")
        print("[measure] hand-made pipeline, eps_r %s: max |S - S_analytic| at n = 4, 8: %s" % (eps_r, errors))
        # measured (job 4071741): real 1.00e-1 -> 2.38e-2, lossy 9.2e-2 -> 2.24e-2 (rate 2.1)
        assert errors[1] < 0.5 * errors[0] and errors[1] < 8e-2, errors


# --------------------------------------------------------------------------------------
# unit 5: load (the references of test_load.py)
# --------------------------------------------------------------------------------------
def _own_cell_dofs(mesh, family, degree):
    """(cell_dofs, n_dofs) by the numbering rules (section 3.3 of the foundation design), without the space."""
    E = mesh.entities.n_cell
    if family == "DG":
        nb = R.lagrange_nodes(mesh.entities.dim, degree).shape[0]
        return torch.arange(E * nb).reshape(E, nb), E * nb
    cd = R.sorted_cell_dofs(mesh, family)
    return cd, (mesh.entities.n_edge if family == "N1curl" else mesh.entities.n_facet)


# catches: a wrong reference for the load tests (test_load.py): dense_load of my own tables must be the
# transpose of my own evaluation (field_tables), for the value, the derivative and both, real and
# complex (no conjugation), batched, and with items listed twice (a repeated facet counts twice)
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tri6c", "DG", 2), ("tet10c", "RT", 1),
                                                  ("tet", "DG", 1)])
def test_reference_dense_load_is_the_transpose(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    cd, n_dofs = _own_cell_dofs(mesh, family, degree)
    tab = R.full_tables(mesh, family, degree, R.own_rule(D, 3))
    items = torch.cat([torch.arange(cd.shape[0]), torch.tensor([0, 1, 1])])          # repeats
    tab = {k: v[items] for k, v in tab.items()}
    dofs = cd[items]
    g = torch.Generator().manual_seed(17)
    for dtype in (DT, torch.complex128):
        def rnd(shape):
            x = torch.randn(tuple(shape), generator=g, dtype=DT)
            return x if dtype == DT else torch.complex(x, torch.randn(tuple(shape), generator=g, dtype=DT))
        u = rnd((2, n_dofs))
        w_val, w_der = rnd((2,) + tuple(tab["value"].shape[:2]) + tuple(tab["value"].shape[3:])), \
            rnd((2,) + tuple(tab["der"].shape[:2]) + tuple(tab["der"].shape[3:]))
        val = torch.stack([R.field_tables(tab["value"], u[b], dofs) for b in range(2)])
        der = torch.stack([R.field_tables(tab["der"], u[b], dofs) for b in range(2)])
        r = R.dense_load(tab, dofs, n_dofs, value=w_val, derivative=w_der)
        assert tuple(r.shape) == (2, n_dofs) and r.dtype == dtype
        for b in range(2):
            close((r[b] * u[b]).sum(), (w_val[b] * val[b]).sum() + (w_der[b] * der[b]).sum(), what="transpose")
        close(r, R.dense_load(tab, dofs, n_dofs, value=w_val) + R.dense_load(tab, dofs, n_dofs, derivative=w_der),
              what="value and derivative add")
        close(r[1], R.dense_load(tab, dofs, n_dofs, value=w_val[1], derivative=w_der[1]), what="batch entry")


# --------------------------------------------------------------------------------------
# unit 6: Nedelec (first kind) and Raviart-Thomas of degree 1 to 4 (high-order design, draft 3)
# --------------------------------------------------------------------------------------
HO_CASES = [(f, D, k) for f in R.HO_FAMILIES for D in (2, 3) for k in R.HO_DEGREES]


# catches: a test basis that is not the one of 2.3 / 9.1 -- the monomial order (2-D: 1; r1, r2; r1^2, r1 r2, r2^2;
# 3-D degree 2 exactly as listed in 2.3), the reference values of 9.1 (edge q_1 = sqrt3 (2r - 1), triangle q_1 =
# sqrt2 (3 r1 - 1), q_2 = sqrt6 (r1 + 2 r2 - 1); the next edge ones are the shifted Legendre polynomials), q_0 = 1 in
# every dimension, orthonormality under d! int p q (by my own quadrature, not by the Gram matrix the basis was built
# from), lower-triangular coefficients with a positive diagonal; and an exact moment formula
def test_reference_ho_test_bases():
    assert R.moment_exponents(2, 2) == [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    assert R.moment_exponents(3, 2)[4:] == [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
    assert R.moment_exponents(3, 1) == [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    assert R.moment_exponents(1, 3) == [(0,), (1,), (2,), (3,)]
    assert R.moment_exponents(2, 3)[6:] == [(3, 0), (2, 1), (1, 2), (0, 3)]
    assert R.moment_exponents(2, -1) == [] and R.moment_exponents(3, -1) == []
    for d, n in ((1, 6), (2, 6), (3, 6)):
        r, w = R.unit_simplex_rule(d, n)
        for a in R.moment_exponents(d, 4):
            got = float((w * R.power_table(r, [a])[:, 0]).sum())
            assert abs(got - float(R.simplex_moment(a))) < 1e-15, (d, a)
    x = torch.linspace(0, 1, 7, dtype=DT)
    s3, s5, s7 = math.sqrt(3), math.sqrt(5), math.sqrt(7)
    close(R.ortho_basis(1, 3)(x[:, None]),
          torch.stack([torch.ones_like(x), s3 * (2 * x - 1), s5 * (6 * x ** 2 - 6 * x + 1),
                       s7 * (20 * x ** 3 - 30 * x ** 2 + 12 * x - 1)], 1), rtol=1e-14, atol=1e-14, what="edge q_j")
    t = torch.cat([R.random_ref_points(2, 9, seed=601, margin=0.0), R.ref_vertices(2)])
    close(R.ortho_basis(2, 1)(t), torch.stack([torch.ones(t.shape[0], dtype=DT), math.sqrt(2) * (3 * t[:, 0] - 1),
                                               math.sqrt(6) * (t[:, 0] + 2 * t[:, 1] - 1)], 1),
          rtol=1e-14, atol=1e-14, what="triangle q_0, q_1, q_2 (9.1)")
    for d, mmax in ((1, 3), (2, 3), (3, 2)):
        rr, ww = R.unit_simplex_rule(d, 8)
        for m in range(mmax + 1):
            B = R.ortho_basis(d, m)
            qq = B(rr)
            gram = math.factorial(d) * torch.einsum("q,qi,qj->ij", ww, qq, qq)
            close(gram, torch.eye(len(B), dtype=DT), rtol=1e-13, atol=1e-13, what="orthonormal (d %d, m %d)" % (d, m))
            assert bool((torch.diagonal(B.coef) > 0).all()), "a test function with a negative leading coefficient"
            assert float(torch.triu(B.coef, 1).abs().max()) == 0.0, "coefficients beyond the own monomial"
            close(qq[:, 0], torch.ones(len(ww), dtype=DT), rtol=0, atol=1e-15, what="q_0 = 1 (d %d)" % d)


# catches: dimensions and counts of 2.1 to 2.3 that do not add up (my entity list, the table of 2.2, the dimension
# formulas), and spanning sets that do not span the space: the rank of each of my two spanning sets, sampled at many
# points, is dim R_k / dim D_k
@pytest.mark.parametrize("family, D, k", HO_CASES)
def test_reference_ho_counts_and_spanning_sets(family, D, k):
    kd = R.ho_dofs_per_entity(family, D, k)
    N = R.ho_dimension(family, D, k)
    assert sum(a * b for a, b in zip(kd, R.ho_local_counts(D))) == N
    ents = R.ho_entities(family, D, k)
    counts = [len(R.moment_exponents(d, m)) * (1 if c is None else c) for d, _, m, c in ents]
    assert sum(counts) == N == len(R.ho_owners(family, D, k))
    for d in range(D + 1):
        per = [n for (dd, _, _, _), n in zip(ents, counts) if dd == d]
        assert per == [kd[d]] * (R.ho_local_counts(D)[d] if kd[d] else 0), (d, per, kd)
    eta = R.random_ref_points(D, 6 * N, seed=602, margin=0.0)
    for span in (R.span_bary, R.span_monomial):
        v, _ = span(family, D, k, eta)
        sv = torch.linalg.svdvals(v.permute(0, 2, 1).reshape(-1, v.shape[1]))
        assert int((sv > 1e-10 * sv[0]).sum()) == N, (span.__name__, sv.tolist())


# catches: my construction disagreeing with the closed forms of degree 1 (3.3 of the foundation design, validated in
# test_reference_bases_are_dual_on_the_reference_cell): at k = 1 my dual basis -- from both spanning sets -- equals
# the Whitney forms / the RT basis, values and derivatives, also at points with zero coordinates
@pytest.mark.parametrize("family", R.HO_FAMILIES)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_ho_degree_one(family, D):
    eta = torch.cat([R.random_ref_points(D, 7, seed=603), R.ho_zero_points(D)])
    v, d = R.whitney_ref(D, eta) if family == "N1curl" else R.rt_ref(D, eta)
    der = "curl" if family == "N1curl" else "div"
    for spanning in ("bary", "monomial"):
        tab = R.ho_basis(family, D, 1, spanning).tabulate(eta)
        close(tab["value"], v, rtol=1e-13, atol=1e-13, what="%s degree-1 values (%s)" % (family, spanning))
        close(tab[der], d, rtol=1e-13, atol=1e-13, what="%s degree-1 %s (%s)" % (family, der, spanning))


# catches: an inaccurate dual basis of mine (an inaccurate solve, functionals of my own that are not exact): A C = I to
# round-off (measured, job 4073221: at most 1.3e-13 with my barycentric spanning set, whose matrix has a condition
# number of at most 1.5e3; up to 3.5e-12 with the monomial set of 2.4, condition number up to 6.5e4 at k = 4 in 3-D),
# the duality ell_i(phi_j) = delta_ij re-checked with rules of about twice as many points, and the two spanning sets
# (barycentric, and the monomial one of 2.4) giving the same functions, values and derivatives, at interior points and
# at points with zero coordinates (to 1e-10: the monomial construction carries its larger condition number); the
# condition numbers of the matrices A are printed
@pytest.mark.parametrize("family, D, k", HO_CASES)
def test_reference_ho_duality_and_two_constructions(family, D, k):
    B, Bm = R.ho_basis(family, D, k), R.ho_basis(family, D, k, "monomial")
    print("[measure] %s D=%d k=%d: nb %d, cond(A) barycentric %.3e, monomial %.3e; max |A C - I| %.1e, %.1e"
          % (family, D, k, B.nb, B.cond, Bm.cond, B.residual, Bm.residual))
    assert B.nb == Bm.nb == R.ho_dimension(family, D, k)
    assert B.residual < 1e-12 and Bm.residual < 1e-10
    fine = R.ho_dual(family, D, k, n=2 * k + 6)
    for basis, tol in ((B, 1e-12), (Bm, 1e-10)):
        L = R.apply_dual(family, D, fine, lambda eta: basis.tabulate(eta)["value"])
        close(L, torch.eye(basis.nb, dtype=DT), rtol=tol, atol=tol, what="duality (%s)" % basis.spanning)
    eta = torch.cat([R.random_ref_points(D, 11, seed=604), R.ho_zero_points(D)])
    a, b = B.tabulate(eta), Bm.tabulate(eta)
    assert set(a) == set(b) == {"value", B.derivative}
    for key in a:
        assert bool(torch.isfinite(a[key]).all())
        close(a[key], b[key], rtol=1e-10, atol=1e-10, what="the two constructions agree: %s" % key)


# catches: an analytic derivative of my construction that is not the derivative of its values: the curl / div from
# the five-point stencil of the values (exact for degree <= 4 up to round-off), with a stencil that stays in the cell
@pytest.mark.parametrize("family, D, k", HO_CASES)
def test_reference_ho_derivatives(family, D, k):
    B = R.ho_basis(family, D, k)
    eta = R.random_ref_points(D, 6, seed=605, margin=0.3)
    jac = R.fd5_jacobian(lambda e: B.tabulate(e)["value"], eta, 0.03)                  # [P, nb, D, D]
    fd = R.curl_of(jac) if family == "N1curl" else R.div_of(jac)
    close(B.tabulate(eta)[B.derivative], fd, rtol=1e-9, atol=1e-9, what="derivative vs the five-point stencil")


# catches: a basis of mine that does not span the space or is not attached to its entities: my interpolation (my
# functionals, then my basis) reproduces every function of the spanning set of 2.4 (P_{k-1}^D, rot(eta) P~_{k-1},
# eta x P~_{k-1}^3, eta P~_{k-1}); the tangential (N1curl) / normal (RT) trace of a basis function vanishes on every
# reference edge, face or facet whose closure does not hold its entity, and the attached ones do have a trace
@pytest.mark.parametrize("family, D, k", HO_CASES)
def test_reference_ho_span_and_traces(family, D, k):
    B = R.ho_basis(family, D, k)
    eta = R.random_ref_points(D, 9, seed=606, margin=0.0)
    A = R.apply_dual(family, D, R.ho_dual(family, D, k), lambda e: R.span_monomial(family, D, k, e)[0])
    rep = torch.einsum("pni,nm->pmi", B.tabulate(eta)["value"], A)
    close(rep, R.span_monomial(family, D, k, eta)[0], rtol=1e-11, atol=1e-11, what="the space is reproduced")
    owners = R.ho_owners(family, D, k)
    if family == "N1curl":
        entities = [(1, e) for e in R.local_edges(D)] + [(2, f) for f in R.local_faces(D)]
    else:
        entities = [(D - 1, f) for f in R.local_facets(D)]
    for d, verts in entities:
        origin, Je = R.entity_map(D, verts)
        r = R.random_ref_points(d, 5, seed=607)
        val = B.tabulate(origin + r @ Je.T)["value"]                                   # [Q, nb, D]
        tr = val @ Je if family == "N1curl" else (val @ R.canonical_normal(Je))[..., None]
        attached = [j for j, o in enumerate(owners) if set(o) <= set(verts)]
        others = [j for j in range(len(owners)) if j not in attached]
        close(tr[:, others], torch.zeros_like(tr[:, others]), rtol=1e-11, atol=1e-11,
              what="trace of the functions not attached to %s" % (verts,))
        assert attached and float(tr[:, attached].abs().max()) > 0.1, "control: attached functions have a trace"


# catches: mapped bases, numbering or entity integrals of mine that disagree with each other: at k = 1 my own DOFs
# (own_dofs) are the circulations / fluxes of the earlier units (straight and curved); on straight fixtures my own DOFs
# of a field of P_{k-1}^D, contracted with my mapped tables through my cell_dofs, give back the field; on one curved
# cell my own DOFs of my mapped basis functions (located by Newton) are the unit vectors (Piola invariance of my
# functionals on curved entities, both orientations of the sorted frame)
@pytest.mark.parametrize("family", R.HO_FAMILIES)
@pytest.mark.parametrize("D", [2, 3])
def test_reference_ho_mapped_bases_and_own_dofs(family, D):
    for name in (("tri", "tri6c") if D == 2 else ("tet", "tet10c")):
        mesh = R.fixture(name)
        g = R.linear_field(D, seed=608)
        r, w = R.gauss_01(5)
        expected = R.circulations(mesh, g, r, w) if family == "N1curl" else \
            R.fluxes(mesh, g, *((r[:, None], w) if D == 2 else R.triangle_rule(5)))
        close(R.own_dofs(mesh, family, 1, g), expected, rtol=1e-12, atol=1e-12, what="degree 1 (%s)" % name)
    mesh = R.fixture("tri" if D == 2 else "tet")
    for k in (2, 3):
        g = R.PolyField(D, k - 1, seed=609)
        u = R.own_dofs(mesh, family, k, g)
        t = R.tables(mesh, family, k, R.own_rule(D, 4))
        field = R.field_tables(t["value"], u, R.ho_cell_dofs(mesh, family, k))
        close(field, g(t["x"].reshape(-1, D)).reshape(field.shape), rtol=1e-11, atol=1e-11,
              what="P_{k-1} reproduced, k = %d" % k)
    for seed in (610, 611):
        cmesh = R.single_cell_mesh(D, seed)
        for k in (2, 3):
            cd = R.ho_cell_dofs(cmesh, family, k)
            nb = cd.shape[1]
            assert sorted(cd[0].tolist()) == list(range(nb))
            memo = {}

            def g_all(x):
                key = (tuple(x.shape), float(x.sum()))
                if key not in memo:
                    where = (torch.zeros(x.shape[0], dtype=torch.long), R.invert_cell(cmesh, x))
                    memo[key] = R.field_at(cmesh, family, k, cd, torch.eye(nb, dtype=DT), x, where=where)
                return memo[key]
            dofs = torch.stack([R.own_dofs(cmesh, family, k, lambda x, j=j: g_all(x)[j]) for j in range(nb)], 1)
            close(dofs, torch.eye(nb, dtype=DT), rtol=1e-11, atol=1e-11,
                  what="own DOFs of my mapped basis on a curved cell (seed %d, k %d)" % (seed, k))


# catches: unit-6 meshes without the properties the tests rely on: random_id_mesh covers every relative position of a
# shared facet (all (D + 1)^2 pairs, my ranks equal to MeshEntities.facet_sorted_local) and both signs of det J~;
# single_cell_mesh is a valid, genuinely curved cell whose sorted frame is not the mesh frame; locate finds points
# mapped from known reference points in a cell that holds them; invert_cell inverts the curved map
@pytest.mark.parametrize("D", [2, 3])
def test_reference_ho_meshes(D):
    for curved in (False, True):
        mesh = R.random_id_mesh(D, (4, 3) if D == 2 else (2,), order=2 if curved else 1, seed=620 + D, curved=curved)
        assert R.covers_relative_positions(mesh)
        ranks, signs = R.relative_positions(mesh)
        ent = mesh.entities
        assert torch.equal(ranks, ent.facet_sorted_local.cpu()[ent.interior_facets.cpu()])
    mesh = R.fixture("tri" if D == 2 else "tet")
    geom = R.Geometry(mesh)
    xi = R.random_ref_points(D, 4, seed=621)
    x, _ = geom.map(xi)                                                    # [E, 4, D]
    cells, xi_found = R.locate(mesh, x.reshape(-1, D))
    y, _ = geom.map(xi_found[:, None, :], cells)
    close(y[:, 0], x.reshape(-1, D), rtol=1e-12, atol=1e-12, what="located points map back")
    assert bool((R.bary(xi_found) > -1e-9).all())
    for seed in (610, 611):
        cmesh = R.single_cell_mesh(D, seed)
        cgeom = R.Geometry(cmesh)
        p, _ = R.sorted_frame(cgeom.corners)
        assert not torch.equal(p[0], torch.arange(D + 1)), "control: the sorted frame is not the mesh frame"
        q, _ = R.simplex_rule(D, 4)
        _, J = cgeom.map(torch.cat([q, R.ref_vertices(D)]))
        det = torch.linalg.det(J)
        assert bool((det > 0).all()) or bool((det < 0).all()), "a folded cell"
        assert float((det.max() - det.min()).abs() / det.abs().max()) > 1e-2, "control: the cell is curved"
        xq, _ = cgeom.map(q)
        close(R.invert_cell(cmesh, xq[0]), q, rtol=1e-12, atol=1e-12, what="Newton inverse")
