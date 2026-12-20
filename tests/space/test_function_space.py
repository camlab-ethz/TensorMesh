"""Tests of ``FunctionSpace``, the family protocol and the registry.

Specification: sections 3.2 and 3.3 of the foundation design (draft 5), and from section 6
tests 6 (counts, numbering, constructor and registry errors), 7 (duality through
``interpolate``), 9 (complex ``fn``, dtype rule), 9b (interpolation on curved meshes) and
10 (``boundary_dofs``), plus the nodal part of 6b. Written from the specification only:
every expected value comes from ``_reference.py`` (barycentric formulas, brute-force
numbering, my own quadrature and curved geometry), never from ``tensormesh.space``.

The whole module is skipped while ``tensormesh.space`` does not exist; once it exists,
every test runs, and a missing export fails instead of skipping.
"""
import math
import uuid

import pytest
import torch
import torch.nn as nn

import tensormesh
from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle, element_type2element, element_type2order

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space

FAMILY_FACTS = {  # name: (frame, mapping, derivative, vector-valued)
    "Lagrange": ("mesh", "identity", "grad", False),
    "DG": ("mesh", "identity", "grad", False),
    "N1curl": ("sorted", "covariant", "curl", True),
    "RT": ("sorted", "contravariant", "div", True),
}

space = R.space


def mesh_order(mesh):
    return element_type2order[mesh.default_element_type]


def n_entities(ent):
    return [ent.n_vertex, ent.n_edge] + ([ent.n_face] if ent.dim == 3 else []) + [ent.n_cell]


def expected_counts(mesh, family, degree):
    """(nb, n_dofs, DOFs per entity of each dimension) from section 3.3."""
    ent = mesh.entities
    D, order = ent.dim, mesh_order(mesh)
    dimP = math.comb(degree + D, D)
    if family == "DG":
        return dimP, ent.n_cell * dimP, [0] * D + [dimP]
    if family == "N1curl":
        return len(R.local_edges(D)), ent.n_edge, [0, 1] + [0] * (D - 1)
    if family == "RT":
        return D + 1, ent.n_facet, [0] * (D - 1) + [1, 0]
    assert family == "Lagrange"
    if degree == order:      # mesh-node numbering, as today: every mesh point is a DOF
        nb = mesh.cells[mesh.default_element_type].shape[1]
        k = [1, order - 1] + ([(order - 1) * (order - 2) // 2] if D == 2 else [0, 0])
        return nb, mesh.n_points, k
    if degree == 1:          # compact corner numbering on a higher-order mesh
        return D + 1, ent.n_vertex, [1] + [0] * D
    if D == 2:
        k = [1, degree - 1, (degree - 1) * (degree - 2) // 2]
    else:
        assert degree == 2
        k = [1, 1, 0, 0]
    return dimP, sum(kd * n for kd, n in zip(k, n_entities(ent))), k


# ======================================================================================
# module, exports, registry, shipped families
# ======================================================================================
# catches: missing exports or module paths, names added to the top-level namespace, a
# FunctionSpace that is an nn.Module (its float64 cache would follow .float()), an evaluator
# that is not an nn.Module
def test_exports_and_namespaces():
    for name in ("FunctionSpace", "SpaceEvaluator", "TraceEvaluator", "ElementFamily", "register_family",
                 "get_family"):
        api(name)
        assert name not in vars(tensormesh), "%s must not be added to the top-level namespace" % name
    assert isinstance(api("TraceEvaluator"), type) and issubclass(api("TraceEvaluator"), nn.Module)
    from tensormesh.mesh import MeshEntities  # noqa: F401  (section 3.3 imports)
    V = space("tri", "N1curl", 1)
    assert not isinstance(V, nn.Module), "FunctionSpace is a plain Python object"
    ev = V.evaluator()
    assert isinstance(ev, api("SpaceEvaluator")) and isinstance(ev, nn.Module)


# catches: shipped families registered under other names or with other attributes
@pytest.mark.parametrize("family", list(FAMILY_FACTS))
def test_shipped_family_attributes(family):
    fam = api("get_family")(family)
    frame, mapping, derivative, vector = FAMILY_FACTS[family]
    assert fam.name == family
    assert (fam.frame, fam.mapping, fam.derivative) == (frame, mapping, derivative)
    assert tuple(fam.value_shape) == (("D",) if vector else ())


def _int_tuple(value):
    return isinstance(value, tuple) and all(type(v) is int for v in value)


# catches: space attributes of 3.3 missing or of the wrong type -- V.mesh not the mesh,
# V.degree not the int given, value_shape / derivative_shape not tuples of ints resolved for
# the cell (("D",) left unresolved, a 2-D curl of shape (1,) or (2,), a div of shape (1,))
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("Lagrange", 2), ("DG", 0), ("DG", 2),
                                            ("N1curl", 1), ("RT", 1)])
def test_space_attributes(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    frame, mapping, derivative, vector = FAMILY_FACTS[family]
    assert V.mesh is mesh
    assert type(V.degree) is int and V.degree == degree
    assert V.family is api("get_family")(family) and V.family.name == family
    assert (V.frame, V.mapping, V.derivative) == (frame, mapping, derivative)
    assert _int_tuple(V.value_shape) and V.value_shape == ((D,) if vector else ()), V.value_shape
    expected = {"grad": (D,), "curl": (3,) if D == 3 else (), "div": ()}[derivative]
    assert _int_tuple(V.derivative_shape) and V.derivative_shape == expected, V.derivative_shape


# catches: reference bases of the shipped lowest-order families that differ from the
# Whitney forms / the RT formula with (-1)^k (the outward-normal convention flips odd k), a
# wrong derivative, wrong supported degrees, wrong DOF counts per entity, DG not nodal at
# get_basis(degree) / not constant for degree 0
@pytest.mark.parametrize("D", [2, 3])
def test_shipped_reference_bases(D):
    get = api("get_family")
    cell = R.cell_class(D)
    eta = R.random_ref_points(D, 7, seed=1)
    n1 = get("N1curl")
    assert n1.supports(cell, 1) and not n1.supports(cell, 5) and not n1.supports(cell, 0)
    assert tuple(n1.dofs_per_entity(cell, 1)) == tuple([0, 1] + [0] * (D - 1))
    tab = n1.tabulate(cell, 1, eta)
    assert set(tab) == {"value", "curl"}
    v, c = R.whitney_ref(D, eta)
    assert tab["value"].dtype == DT
    close(tab["value"], v, what="N1curl reference values")
    close(tab["curl"], c, what="N1curl reference curls")
    rt = get("RT")
    assert rt.supports(cell, 1) and not rt.supports(cell, 5) and not rt.supports(cell, 0)
    assert tuple(rt.dofs_per_entity(cell, 1)) == tuple([0] * (D - 1) + [1, 0])
    tab = rt.tabulate(cell, 1, eta)
    assert set(tab) == {"value", "div"}
    v, d = R.rt_ref(D, eta)
    close(tab["value"], v, what="RT reference values (sign (-1)^k, factor 2 in 3-D)")
    close(tab["div"], d, what="RT reference divergences")
    dg = get("DG")
    for degree in (0, 1, 2):
        nb = math.comb(degree + D, D)
        assert dg.supports(cell, degree)
        assert tuple(dg.dofs_per_entity(cell, degree)) == tuple([0] * D + [nb])
        tab = dg.tabulate(cell, degree, eta)
        assert set(tab) == {"value", "grad"}
        val, grad = R.lagrange_basis(D, degree)(eta)
        close(tab["value"], val, what="DG%d values" % degree)
        close(tab["grad"], grad, what="DG%d gradients" % degree)


# catches: dual functionals of the shipped families with the wrong shapes or normalisation
# (N1curl circulation weights summing to 1, RT flux weights to 1 / 1/2), points outside the
# entity, or functionals that are not dual to the family's own reference basis under the
# entity-intrinsic pull-backs of 3.3 (J_e^T g on edges, N_c . g on facets, point values)
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("family, degree", [("N1curl", 1), ("RT", 1), ("DG", 0), ("DG", 1), ("DG", 2)])
def test_shipped_dual_functionals(D, family, degree):
    fam = api("get_family")(family)
    cell = R.cell_class(D)
    dual = fam.dual(cell, degree)
    k = tuple(fam.dofs_per_entity(cell, degree))
    assert len(dual) == D + 1
    for d in range(D + 1):
        if k[d] == 0:
            assert dual[d] is None, "dimension %d has no DOF: dual[%d] must be None" % (d, d)
    V = R.ref_vertices(D)
    if family == "N1curl":
        pts, W = (torch.as_tensor(t).to(DT) for t in dual[1])
        assert pts.dim() == 2 and pts.shape[1] == 1 and tuple(W.shape) == (1, pts.shape[0], 1)
        assert abs(float(W.sum()) - 1.0) < 1e-12 and bool(((pts >= 0) & (pts <= 1)).all())
        for i, (a, b) in enumerate(R.local_edges(D)):
            t = V[b] - V[a]
            val = fam.tabulate(cell, 1, V[a] + pts * t)["value"]       # [Q, nE, D]
            dofs = torch.einsum("q,qn->n", W[0, :, 0], val @ t)
            close(dofs, torch.eye(len(R.local_edges(D)), dtype=DT)[i], what="edge %d functionals" % i)
    elif family == "RT":
        pts, W = (torch.as_tensor(t).to(DT) for t in dual[D - 1])
        assert tuple(pts.shape) == (W.shape[1], D - 1) and tuple(W.shape) == (1, pts.shape[0])
        assert abs(float(W.sum()) - (1.0 if D == 2 else 0.5)) < 1e-12
        assert bool((R.bary(pts) >= -1e-14).all())
        for k_, verts in enumerate(R.local_facets(D)):
            val = fam.tabulate(cell, 1, R.bary(pts) @ V[list(verts)])["value"]
            dofs = torch.einsum("q,qn->n", W[0], val @ R.facet_reference_normal(D, verts))
            close(dofs, torch.eye(D + 1, dtype=DT)[k_], what="facet %d functionals" % k_)
    else:
        pts, W = (torch.as_tensor(t).to(DT) for t in dual[D])
        close(pts, R.lagrange_nodes(D, degree), what="DG functionals: points = get_basis(degree) / barycentre")
        close(W, torch.eye(pts.shape[0], dtype=DT), what="DG functionals: point evaluations")


# catches: register_family that silently overwrites a name, that refuses replace=True, that
# requires an ElementFamily subclass (the protocol is duck-typed), or a get_family that does
# not return the registered object
def test_register_family_and_get_family():
    register, get = api("register_family"), api("get_family")
    tag = uuid.uuid4().hex[:8]
    first = R.SortedLagrange4(name="verifier-registry-" + tag)
    register(first)
    assert get(first.name) is first
    second = R.SortedLagrange4(name=first.name)
    with pytest.raises(ValueError):
        register(second)
    assert get(first.name) is first, "a refused registration must not change the registry"
    register(second, replace=True)
    assert get(first.name) is second
    builtin = get("RT")
    with pytest.raises(ValueError):
        register(R.SortedLagrange4(name="RT"))
    assert get("RT") is builtin


# catches: a family object not accepted directly, V.family not being that object, or a
# registered family not found by name
def test_family_objects_and_names():
    FS = api("FunctionSpace")
    mesh = R.fixture("tri")
    obj = R.SortedLagrange4(name="verifier-direct-" + uuid.uuid4().hex[:8])
    V = FS(mesh, family=obj, degree=4)
    assert V.family is obj and V.family.name == obj.name
    name = R.register_custom()
    V = FS(mesh, family=name, degree=4)
    assert V.family is R.CUSTOM
    for family in FAMILY_FACTS:
        assert space("tri", family, 1).family is api("get_family")(family)


# catches: an ElementFamily base class that cannot be subclassed to implement the protocol
def test_element_family_can_be_subclassed():
    base = api("ElementFamily")
    inner = R.SortedLagrange4()

    class Sub(base):
        name = "verifier-subclass-" + uuid.uuid4().hex[:8]
        frame, mapping, value_shape, derivative = "sorted", "identity", (), "grad"

        def __init__(self):
            pass

        def supports(self, cell, degree):
            return inner.supports(cell, degree)

        def dofs_per_entity(self, cell, degree):
            return inner.dofs_per_entity(cell, degree)

        def tabulate(self, cell, degree, points):
            return inner.tabulate(cell, degree, points)

        def dual(self, cell, degree):
            return inner.dual(cell, degree)

    fam = Sub()
    api("register_family")(fam)
    V = api("FunctionSpace")(R.fixture("tet"), family=fam.name, degree=4)
    assert V.n_dofs == R.custom_layout(R.fixture("tet").entities)[2]


# catches: constructor errors of 3.3 not raised, or raised with the wrong type; a bool degree
# accepted as an integer (True == 1, False == 0 in Python)
def test_constructor_errors():
    FS = api("FunctionSpace")
    tri, tet = R.fixture("tri"), R.fixture("tet")
    with pytest.raises(KeyError):
        FS(tri, family="no-such-family-" + uuid.uuid4().hex[:8], degree=1)
    for bad in (-1, 1.5, "1", True, False):
        for family in ("Lagrange", "N1curl", "RT", "DG"):
            with pytest.raises(ValueError):
                FS(tri, family=family, degree=bad)
    for mesh in (tri, tet):
        for family, degree in (("N1curl", 0), ("N1curl", 5), ("RT", 0), ("RT", 5), ("Lagrange", 0)):
            with pytest.raises(NotImplementedError):
                FS(mesh, family=family, degree=degree)
    R.register_custom()
    with pytest.raises(NotImplementedError):
        FS(tri, family=R.CUSTOM.name, degree=3)
    quad = Mesh.gen_rectangle(chara_length=0.5, element_type="quad")
    for family in ("N1curl", "RT", "DG"):
        with pytest.raises(NotImplementedError):
            FS(quad, family=family, degree=1)


# catches: Lagrange of degree >= 5 accepted on tetrahedra, whose reference nodes
# (Tetrahedron.get_basis) exist up to degree 4, whatever the mesh order (linear, tetra10,
# tetra20); degrees 3 and 4 work on all of them (tests/space/test_lagrange_tetrahedra.py)
@pytest.mark.parametrize("name", ["tet", "tet10c", "tet20"])
def test_lagrange_degree_five_or_more_raises_in_3d(name):
    for degree in (3, 4):
        V = api("FunctionSpace")(R.fixture(name), family="Lagrange", degree=degree)
        assert V.nb == math.comb(degree + 3, 3)
    for degree in (5, 6):
        with pytest.raises(NotImplementedError):
            api("FunctionSpace")(R.fixture(name), family="Lagrange", degree=degree)


# catches: "DG" of degree >= 5 accepted on tetrahedra, whose DOFs would be the reference nodes of
# Tetrahedron.get_basis, which has none above degree 4 (FunctionSpace failed with an IndexError
# inside get_basis); degrees 0 to 4 on tetrahedra and higher degrees on triangles still work
def test_dg_degree_five_or_more_raises_on_tetrahedra():
    FS, dg = api("FunctionSpace"), api("get_family")("DG")
    tet, tri = R.fixture("tet"), R.fixture("tri")
    for degree in range(5):
        assert dg.supports(R.cell_class(3), degree)
        assert FS(tet, family="DG", degree=degree).nb == math.comb(degree + 3, 3)
    for degree in (5, 6, 8):
        assert not dg.supports(R.cell_class(3), degree)
        with pytest.raises(NotImplementedError, match="degree %d on Tetrahedron" % degree):
            FS(tet, family="DG", degree=degree)
    for degree in (5, 8):
        assert dg.supports(R.cell_class(2), degree)
        assert FS(tri, family="DG", degree=degree).nb == math.comb(degree + 2, 2)


# catches (3.3, 3.4): V.trace(facets, quadrature_order=2) not returning a TraceEvaluator (an
# nn.Module) for every family, or not over the facets given; skipped while V.trace raises
# NotImplementedError (feature not implemented yet). The trace itself: test_trace.py
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("DG", 0), ("N1curl", 1), ("RT", 1)])
def test_trace_returns_a_trace_evaluator(family, degree):
    V = space("tri", family, degree)
    facets = R.fixture("tri").entities.interior_facets.cpu()[:4]
    tr = R.get_trace(V, facets)
    assert isinstance(tr, api("TraceEvaluator")) and isinstance(tr, nn.Module)
    assert torch.equal(tr.facets.cpu(), facets)
    assert isinstance(V.trace(facets, quadrature_order=3), api("TraceEvaluator"))


# ======================================================================================
# test 6: counts and numbering
# ======================================================================================
COUNT_CASES = [
    ("tri", "Lagrange", 1), ("tri", "Lagrange", 2), ("tri", "Lagrange", 3), ("tri", "DG", 0),
    ("tri", "DG", 1), ("tri", "DG", 2), ("tri", "N1curl", 1), ("tri", "RT", 1),
    ("tri-orphan", "Lagrange", 1),
    ("tri6c", "Lagrange", 1), ("tri6c", "Lagrange", 2), ("tri6c", "Lagrange", 3),
    ("tri6c", "DG", 1), ("tri6c", "N1curl", 1), ("tri6c", "RT", 1),
    ("tri10", "Lagrange", 1), ("tri10", "Lagrange", 3),
    ("gen-tri", "Lagrange", 1), ("gen-tri", "N1curl", 1), ("gen-tri", "RT", 1),
    ("gen-tri6c", "Lagrange", 2), ("gen-tri6c", "DG", 2),
    ("tet", "Lagrange", 1), ("tet", "Lagrange", 2), ("tet", "DG", 0), ("tet", "DG", 1),
    ("tet", "DG", 2), ("tet", "N1curl", 1), ("tet", "RT", 1),
    ("tet10c", "Lagrange", 1), ("tet10c", "Lagrange", 2), ("tet10c", "DG", 2),
    ("tet10c", "N1curl", 1), ("tet10c", "RT", 1),
    ("tet20", "Lagrange", 1), ("tet20", "Lagrange", 2),
    ("gen-tet", "Lagrange", 2), ("gen-tet", "N1curl", 1), ("gen-tet", "RT", 1),
    ("gen-tet10c", "Lagrange", 1), ("gen-tet10c", "DG", 0),
]


# catches: wrong n_dofs / nb / cell_dofs / entity_dofs shapes (test 6) -- for Lagrange of the
# mesh order, of degree 1 on a higher-order mesh and of another degree, DG 0-2, N1curl, RT;
# index tensors that are not long CPU tensors; DOFs on no entity or on two
@pytest.mark.parametrize("name, family, degree", COUNT_CASES)
def test_counts_and_entity_dofs(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, family, degree)
    nb, n_dofs, k = expected_counts(mesh, family, degree)
    assert isinstance(V.n_dofs, int) and V.n_dofs == n_dofs, (V.n_dofs, n_dofs)
    assert isinstance(V.nb, int) and V.nb == nb, (V.nb, nb)
    cd = V.cell_dofs
    assert isinstance(cd, torch.Tensor) and cd.dtype == torch.long and cd.device.type == "cpu"
    assert tuple(cd.shape) == (ent.n_cell, nb)
    assert int(cd.min()) >= 0 and int(cd.max()) < n_dofs
    assert all(len(set(row)) == nb for row in cd.tolist()), "a cell lists a DOF twice"
    rows = []
    for d, (n, kd) in enumerate(zip(n_entities(ent), k)):
        e = V.entity_dofs(d)
        assert isinstance(e, torch.Tensor) and e.dtype == torch.long and e.device.type == "cpu"
        assert tuple(e.shape) == (n, kd), "entity_dofs(%d): %s, expected %s" % (d, tuple(e.shape), (n, kd))
        rows.append(e.reshape(-1))
    on_entities = torch.cat(rows)
    assert len(torch.unique(on_entities)) == len(on_entities), "a DOF belongs to two entities"
    assert set(on_entities.tolist()) == set(cd.reshape(-1).tolist()), \
        "the DOFs of the entities are not the DOFs of the cells"
    if name != "tri-orphan":
        assert len(on_entities) == n_dofs
    else:  # mesh-node numbering: the orphan point stays a (cell-less) DOF, as today
        assert len(on_entities) == n_dofs - 1


# catches: a bad entity dimension not rejected
@pytest.mark.parametrize("name", ["tri", "tet"])
@pytest.mark.parametrize("family", ["Lagrange", "DG", "N1curl", "RT"])
def test_entity_dofs_rejects_bad_dimensions(name, family):
    V = space(name, family, 1)
    D = R.fixture(name).entities.dim
    for dim in (-1, D + 1, D + 2):
        with pytest.raises(ValueError):
            V.entity_dofs(dim)


# catches: a global numbering other than dof = offset[d] + entity_id * k_d + j, and a local
# order other than that of 3.3 read on the sorted reference cell (N1curl local j = sorted
# edge Element.edge[j], RT local j = facet opposite sorted vertex j; DG arange)
@pytest.mark.parametrize("name", ["tri", "tri6c", "gen-tri", "gen-tri6c", "tet", "tet10c", "gen-tet"])
def test_numbering_rule_of_the_protocol_families(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "N1curl", 1)
    assert torch.equal(V.entity_dofs(1)[:, 0], torch.arange(ent.n_edge))
    assert torch.equal(V.cell_dofs, R.sorted_cell_dofs(mesh, "N1curl"))
    V = space(name, "RT", 1)
    assert torch.equal(V.entity_dofs(D - 1)[:, 0], torch.arange(ent.n_facet))
    assert torch.equal(V.cell_dofs, R.sorted_cell_dofs(mesh, "RT"))
    for degree in (0, 1, 2):
        V = space(name, "DG", degree)
        nb = math.comb(degree + D, D)
        expected = torch.arange(ent.n_cell * nb).reshape(ent.n_cell, nb)
        assert torch.equal(V.cell_dofs, expected) and torch.equal(V.entity_dofs(D), expected)


# catches: Lagrange of the mesh order that does not keep the mesh-node numbering, and
# entity_dofs(1) not in the canonical direction on edges a cell traverses backwards (test 6,
# P3 on triangle10); interior DOFs of triangle10 not on their cell
@pytest.mark.parametrize("name", ["tri", "tri-orphan", "tri6c", "tri10", "gen-tri6c", "tet", "tet10c", "gen-tet10c"])
def test_lagrange_of_the_mesh_order_keeps_the_mesh_numbering(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    et = mesh.default_element_type
    order = mesh_order(mesh)
    V = space(name, "Lagrange", order)
    assert V.n_dofs == mesh.n_points
    assert torch.equal(V.cell_dofs, mesh.cells[et].cpu())
    nodes = R.lagrange_mesh_nodes(mesh)
    assert torch.equal(V.entity_dofs(0)[:, 0], ent.vertices.cpu())
    assert torch.equal(V.entity_dofs(1), nodes["edges"]), "edge DOFs must follow the canonical direction"
    if ent.dim == 2:
        assert [sorted(r) for r in V.entity_dofs(2).tolist()] == [sorted(r) for r in nodes["interior"].tolist()]
    if order >= 3:  # control: the fixture has edges traversed backwards
        corners = mesh.cells[et][:, :3]
        backwards = sum(int((corners[:, a] > corners[:, b]).sum()) for a, b in R.local_edges(2))
        assert backwards > 0


# catches: degree 1 on a higher-order mesh that numbers mesh points instead of the compact
# corner numbering of ``vertices``
@pytest.mark.parametrize("name", ["tri6c", "tri10", "gen-tri6c", "tet10c", "tet20", "gen-tet10c"])
def test_lagrange_degree_one_on_higher_order_meshes(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "Lagrange", 1)
    assert V.n_dofs == ent.n_vertex and V.nb == ent.dim + 1
    corners = mesh.cells[mesh.default_element_type][:, :ent.dim + 1].cpu()
    assert torch.equal(V.cell_dofs, ent.vertex_g2l.cpu()[corners])
    assert torch.equal(V.entity_dofs(0)[:, 0], torch.arange(ent.n_vertex))


# catches: Lagrange of another degree (lagrange_dofmap) whose cell_dofs are not the entity
# DOFs in the order of the reference nodes, with the edge DOFs reversed where a cell
# traverses an edge backwards
@pytest.mark.parametrize("name, degree", [("tri", 2), ("tri", 3), ("gen-tri", 3), ("tri6c", 3),
                                          ("tet", 2), ("gen-tet", 2), ("tet20", 2)])
def test_lagrange_of_other_degrees_is_numbered_through_its_entities(name, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    V = space(name, "Lagrange", degree)
    slots, _ = R.cell_class(D).classify_nodes(degree)
    corners = mesh.cells[mesh.default_element_type][:, :D + 1].cpu()
    g2l, ce = ent.vertex_g2l.cpu(), ent.cell_edges.cpu()
    E0, E1, ED = V.entity_dofs(0)[:, 0], V.entity_dofs(1), V.entity_dofs(D)
    cd = V.cell_dofs
    rows = torch.arange(ent.n_cell)
    for i, (kind, a, j) in enumerate(slots):
        if kind == "vertex":
            assert torch.equal(cd[:, i], E0[g2l[corners[:, a]]]), "vertex slot %d" % i
        elif kind == "edge":
            x, y = R.local_edges(D)[a]
            pos = torch.where(corners[:, x] < corners[:, y], torch.tensor(j - 1), torch.tensor(degree - j - 1))
            assert torch.equal(cd[:, i], E1[ce[:, a], pos]), "edge slot %d" % i
        else:
            assert bool((ED[rows] == cd[:, i:i + 1]).any(1).all()), "interior slot %d" % i


# ======================================================================================
# interpolation: nodal families (6b), duality (test 7)
# ======================================================================================
def smooth(x):
    """A smooth non-polynomial scalar field, in the dtype of x."""
    return torch.sin(1.3 * x[:, 0] - 0.7 * x[:, 1]) + x[:, -1] ** 3 + 0.5


# catches: nodal interpolation at the wrong points (Lagrange of every kind, DG of degrees
# 0-2: value at F_K(node), the barycentre for DG0), on straight and curved meshes, from every
# cell that shares the DOF
@pytest.mark.parametrize("name, family, degree", [
    ("tri", "Lagrange", 1), ("tri", "Lagrange", 3), ("tri6c", "Lagrange", 1), ("tri6c", "Lagrange", 2),
    ("tri6c", "Lagrange", 3), ("tri10", "Lagrange", 3), ("tri", "DG", 0), ("tri6c", "DG", 2),
    ("tet", "Lagrange", 2), ("tet10c", "Lagrange", 1), ("tet10c", "Lagrange", 2), ("gen-tet10c", "Lagrange", 2),
    ("tet", "DG", 1), ("tet10c", "DG", 0), ("tet10c", "DG", 2)])
def test_nodal_interpolation_evaluates_at_the_nodes(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    x, _ = R.Geometry(mesh).map(R.lagrange_nodes(D, degree))
    u = V.interpolate(smooth)
    assert u.dtype == DT and tuple(u.shape) == (V.n_dofs,)
    close(u[V.cell_dofs], smooth(x.reshape(-1, D)).reshape(x.shape[:2]), what="nodal values")


DUALITY_MESHES = ["tri", "gen-tri", "tet", "gen-tet"]


# catches (test 7): N1curl / RT functionals or bases that are not dual -- sign of the
# canonical tangent / normal, the RT sign (-1)^k and the signed det J~ (cells with det J~ < 0),
# the outward-normal convention, the local ordering, a functional evaluated from the
# incident cell interpolate did not pick (every cell is tested)
@pytest.mark.parametrize("name", DUALITY_MESHES)
@pytest.mark.parametrize("family", ["N1curl", "RT"])
def test_duality_of_the_lowest_order_families(name, family):
    mesh = R.fixture(name)
    E = mesh.entities.n_cell
    V = space(name, family, 1)
    basis = R.whitney_phys if family == "N1curl" else R.rt_phys
    cells = range(E) if E <= 60 else range(0, E, max(1, E // 40))
    eye = torch.eye(V.nb, dtype=DT)
    for K in cells:
        Xs = R.sorted_corner_positions(mesh, K)
        for j in range(V.nb):
            def g(x, Xs=Xs, j=j):
                return basis(Xs, x)[0][:, j].to(x.dtype)
            u = V.interpolate(g)
            close(u[V.cell_dofs[K]], eye[j], what="%s, cell %d, local function %d" % (family, K, j))


# ======================================================================================
# test 9: complex fn and the dtype rule
# ======================================================================================
def fields(D, vector):
    """Two real fields for interpolate, with the value shape of the space."""
    if vector:
        return (lambda x: torch.stack([torch.sin(x[:, 0]) + x[:, -1], x[:, 0] * x[:, 1]] + ([torch.cos(x[:, 2])] if D == 3 else []), -1),
                lambda x: torch.stack([x[:, 1] ** 2, torch.exp(0.3 * x[:, 0])] + ([x[:, 0] - x[:, 2]] if D == 3 else []), -1))
    return smooth, (lambda x: x[:, 0] * x[:, 1] - torch.cos(x[:, -1]))


SPACE_CASES = [("Lagrange", 1), ("Lagrange", 2), ("DG", 1), ("N1curl", 1), ("RT", 1)]


# catches (test 9): a complex fn whose imaginary part is dropped or that is not the complex
# combination of the real interpolants; points handed to fn in another dtype or shape
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
@pytest.mark.parametrize("family, degree", SPACE_CASES)
def test_interpolate_complex_fn(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    f1, f2 = fields(D, FAMILY_FACTS[family][3])
    seen = []

    def spy(x):
        seen.append((x.dtype, tuple(x.shape), x.device))
        return f1(x)
    u1 = V.interpolate(spy)
    assert seen and all(dt == DT and len(s) == 2 and s[1] == D for dt, s, _ in seen)
    u2 = V.interpolate(f2)
    uc = V.interpolate(lambda x: f1(x) + 1j * f2(x))
    assert u1.dtype == DT and uc.dtype == torch.complex128
    close(uc, u1 + 1j * u2, what="complex interpolant")


# catches (test 9): the dtype rule of 3.3 -- the result has the precision of mesh.points
# (float32 mesh: float32 / complex64 whatever fn returns; float64 mesh: float64 / complex128
# also for a float32 / complex64 fn), fn receives points in the dtype of mesh.points
@pytest.mark.parametrize("name", ["tri", "tet10c"])
@pytest.mark.parametrize("family, degree", SPACE_CASES)
def test_interpolate_dtype_rule(name, family, degree):
    FS = api("FunctionSpace")
    D = R.facts(name)[0]
    f1, _ = fields(D, FAMILY_FACTS[family][3])
    ref = space(name, family, degree).interpolate(f1)
    mesh32 = R.fresh(name)
    mesh32.float()
    V32 = FS(mesh32, family=family, degree=degree)
    seen = []

    def f64(x):
        seen.append(x.dtype)
        return f1(x.to(DT))
    u = V32.interpolate(f64)
    assert set(seen) == {torch.float32}, "fn must receive points in the dtype of mesh.points"
    assert u.dtype == torch.float32
    close(u, ref, rtol=1e-4, atol=1e-4, what="float32 interpolant")
    uc = V32.interpolate(lambda x: f1(x.to(DT)) * (1 + 1j))
    assert uc.dtype == torch.complex64
    V64 = space(name, family, degree)
    assert V64.interpolate(lambda x: f1(x).float()).dtype == DT
    assert V64.interpolate(lambda x: (f1(x) * (1 + 1j)).to(torch.complex64)).dtype == torch.complex128


# ======================================================================================
# test 9b: interpolation on curved meshes
# ======================================================================================
def _dual_rule(family, D):
    fam = api("get_family")(family)
    pts, W = (torch.as_tensor(t).to(DT) for t in fam.dual(R.cell_class(D), 1)[1 if family == "N1curl" else D - 1])
    return pts, (W[0, :, 0] if family == "N1curl" else W[0])


# catches (test 9b): N1curl functionals evaluated on straight chords or with straight
# tangents on curved meshes: the DOF of every edge equals sum_q w_q g(x(r_q)) . t(r_q) of the
# family's own rule along the curved edge (x, t from the edge's nodes)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D)
def test_n1curl_interpolation_uses_curved_edges(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "N1curl", 1)
    g = R.linear_field(D, seed=31)
    pts, w = _dual_rule("N1curl", D)
    u = V.interpolate(g)
    close(u[V.entity_dofs(1)[:, 0]], R.circulations(mesh, g, pts[:, 0], w), what="N1curl DOFs (family rule)")


# catches (test 9b, literal): DOFs that are not the circulation along the curved edge -- the
# exact one, by my own Gauss rule; this also requires the family's rule to integrate the
# cubic integrand of a linear field on a P2 edge exactly (at least two Gauss points)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D)
def test_n1curl_dofs_are_the_circulations_along_curved_edges(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "N1curl", 1)
    g = R.linear_field(D, seed=31)
    close(V.interpolate(g)[V.entity_dofs(1)[:, 0]], R.circulations(mesh, g, *R.gauss_01(8)),
          what="N1curl DOFs (exact circulation)")


# catches (test 9b): RT functionals evaluated on flat facets or with flat normals: the DOF of
# every facet equals sum_q w_q g(x(r_q)) . N_c(r_q) of the family's own rule on the curved
# facet (x, N_c = dx/dr1 x dx/dr2 or (t_y, -t_x) from the facet's nodes)
@pytest.mark.parametrize("name", R.CURVED_2D + R.CURVED_3D)
def test_rt_interpolation_uses_curved_facets(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "RT", 1)
    g = R.linear_field(D, seed=32)
    pts, w = _dual_rule("RT", D)
    close(V.interpolate(g)[V.entity_dofs(D - 1)[:, 0]], R.fluxes(mesh, g, pts, w), what="RT DOFs (family rule)")


# catches (test 9b, literal): DOFs that are not the flux through the curved facet, by my own
# exact rule. A constant field already distinguishes curved from flat faces in 3-D (degree-2
# integrand); a linear field needs the family's rule to be exact for degree 3 (2-D) / 4 (3-D)
@pytest.mark.parametrize("name, constant", [(n, False) for n in R.CURVED_2D + R.CURVED_3D]
                         + [(n, True) for n in R.CURVED_3D])
def test_rt_dofs_are_the_fluxes_through_curved_facets(name, constant):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "RT", 1)
    g = R.linear_field(D, seed=33, constant=constant)
    r, w = (R.gauss_01(8)[0][:, None], R.gauss_01(8)[1]) if D == 2 else R.triangle_rule(8)
    close(V.interpolate(g)[V.entity_dofs(D - 1)[:, 0]], R.fluxes(mesh, g, r, w), what="RT DOFs (exact flux)")


# ======================================================================================
# test 10: boundary_dofs
# ======================================================================================
def expected_boundary_mask(V, mesh, family, degree, facets):
    """The DOFs of the closure of ``facets``: the facets, their edges (face_edges) and their
    vertices (vertex_g2l), placed with my own DOF tables where the numbering is fixed by the
    specification, through entity_dofs for Lagrange of another degree."""
    ent = mesh.entities
    D = ent.dim
    verts, edges, faces = R.closure(ent, facets)
    mask = torch.zeros(V.n_dofs, dtype=torch.bool)
    if family == "N1curl":
        mask[edges] = True
    elif family == "RT":
        mask[edges if D == 2 else faces] = True
    elif family == "Lagrange":
        order = mesh_order(mesh)
        if degree == order:
            nodes = R.lagrange_mesh_nodes(mesh)
            mask[nodes["vertices"][verts]] = True
            mask[nodes["edges"][edges].reshape(-1)] = True
        elif degree == 1:
            mask[verts] = True
        else:
            mask[V.entity_dofs(0)[verts].reshape(-1)] = True
            mask[V.entity_dofs(1)[edges].reshape(-1)] = True
            if D == 3:
                mask[V.entity_dofs(2)[faces].reshape(-1)] = True
    return mask


BOUNDARY_CASES = [("tri", "N1curl", 1), ("tri", "RT", 1), ("tri", "Lagrange", 1), ("tri", "Lagrange", 3),
                  ("tri", "DG", 1), ("tri6c", "Lagrange", 1), ("tri6c", "Lagrange", 2), ("tri6c", "N1curl", 1),
                  ("gen-tri6c", "RT", 1), ("tet", "N1curl", 1), ("tet", "RT", 1), ("tet", "Lagrange", 2),
                  ("tet", "DG", 0), ("tet10c", "Lagrange", 2), ("tet10c", "Lagrange", 1), ("tet10c", "RT", 1),
                  ("gen-tet", "N1curl", 1)]


# catches (test 10): boundary DOFs not of the closure of the selected facets (missing edges /
# vertices, extra entities), any selector form handled differently (None, side-set name,
# boolean mask, long tensor of ids), interior facets rejected, a DG space that selects its
# cell DOFs, a mask of the wrong dtype / shape / device
@pytest.mark.parametrize("name, family, degree", BOUNDARY_CASES)
def test_boundary_dofs_select_the_closure(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, family, degree)
    m = V.boundary_dofs()
    assert isinstance(m, torch.Tensor) and m.dtype == torch.bool and m.device.type == "cpu"
    assert tuple(m.shape) == (V.n_dofs,)
    assert torch.equal(m, expected_boundary_mask(V, mesh, family, degree, ent.boundary_facets))
    gen = torch.Generator().manual_seed(51)
    picked = torch.randperm(ent.n_facet, generator=gen)[:max(3, ent.n_facet // 5)]
    assert bool(torch.isin(picked, ent.interior_facets.cpu()).any())
    bool_mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    bool_mask[picked] = True
    selectors = [("boundary_part", ent.side_set_facets("boundary_part")),
                 ("interface", ent.side_set_facets("interface")),
                 (bool_mask, picked), (picked, picked), (ent.interior_facets.cpu(), ent.interior_facets)]
    for selector, facets in selectors:
        got = V.boundary_dofs(selector)
        assert got.dtype == torch.bool and tuple(got.shape) == (V.n_dofs,)
        assert torch.equal(got, expected_boundary_mask(V, mesh, family, degree, facets)), \
            "selector %s" % (selector if isinstance(selector, str) else type(selector).__name__)


# catches (test 10): DOFs selected by testing whether an entity's vertices are all flagged:
# interior edges (3-D: also faces) whose vertices all lie on the boundary are not selected
@pytest.mark.parametrize("name", ["tri", "tri6c", "tet", "tet10c"])
def test_boundary_dofs_skip_interior_entities_with_boundary_vertices(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    verts, edges, faces = R.closure(ent, ent.boundary_facets)
    on = torch.zeros(ent.n_vertex, dtype=torch.bool)
    on[verts] = True
    g2l = ent.vertex_g2l.cpu()
    in_closure = torch.zeros(ent.n_edge, dtype=torch.bool)
    in_closure[edges] = True
    trap = torch.nonzero(on[g2l[ent.edges[:, 0]]] & on[g2l[ent.edges[:, 1]]] & ~in_closure).reshape(-1)
    assert len(trap) > 0, "control: the fixture must have such edges"
    m = space(name, "N1curl", 1).boundary_dofs()
    assert not bool(m[trap].any()), "interior edges with two boundary vertices were selected"
    if R.facts(name)[1] == 2:
        m = space(name, "Lagrange", 2).boundary_dofs()
        assert not bool(m[R.lagrange_mesh_nodes(mesh)["edges"][trap, 0]].any())
    if ent.dim == 3:
        interior = torch.ones(ent.n_face, dtype=torch.bool)
        interior[ent.boundary_facets] = False
        trap = torch.nonzero(on[g2l[ent.faces]].all(1) & interior).reshape(-1)
        assert len(trap) > 0
        assert not bool(space(name, "RT", 1).boundary_dofs()[trap].any())


# catches (test 10): P1 on a triangle6 mesh that does not select exactly the boundary
# corners; mesh-order Lagrange that disagrees with the library's topological boundary mask
@pytest.mark.parametrize("name", ["tri6c", "gen-tri6c", "tet10c"])
def test_lagrange_boundary_dofs_match_the_topological_boundary(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    nodes_mask = mesh.topological_boundary_mask().cpu()
    m1 = space(name, "Lagrange", 1).boundary_dofs()
    assert torch.equal(m1, nodes_mask[ent.vertices.cpu()]), "P1: exactly the boundary corners"
    m2 = space(name, "Lagrange", R.facts(name)[1]).boundary_dofs()
    assert torch.equal(m2, nodes_mask)


# catches (test 10): selector errors not raised as specified -- unknown side set (KeyError),
# mask of the wrong length (ValueError), facet ids out of range, negative ones included
# (IndexError, never wrapped around), selectors that are neither boolean nor integer: float
# ids or a float mask of the right length (TypeError)
@pytest.mark.parametrize("name, family", [("tri", "N1curl"), ("tet", "RT"), ("tet10c", "Lagrange"), ("tri", "DG")])
def test_boundary_dofs_errors(name, family):
    ent = R.fixture(name).entities
    V = space(name, family, 1)
    with pytest.raises(KeyError):
        V.boundary_dofs("no_such_side_set")
    for n in (ent.n_facet - 1, ent.n_facet + 1):
        with pytest.raises(ValueError):
            V.boundary_dofs(torch.zeros(n, dtype=torch.bool))
    for ids in ([ent.n_facet], [0, -1], [-ent.n_facet - 1], [0, ent.n_facet + 7]):
        with pytest.raises(IndexError):
            V.boundary_dofs(torch.tensor(ids, dtype=torch.long))
    for selector in (torch.tensor([0.0, 1.0]), torch.zeros(ent.n_facet, dtype=DT),
                     torch.tensor([1.0 + 0j])):
        with pytest.raises(TypeError):
            V.boundary_dofs(selector)


# catches (test 10): an empty selection that is not an all-False mask (or that raises)
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tet", "RT", 1),
                                                  ("tet10c", "Lagrange", 2), ("tri", "Lagrange", 3)])
def test_boundary_dofs_of_an_empty_selection(name, family, degree):
    ent = R.fixture(name).entities
    V = space(name, family, degree)
    for selector in (torch.zeros(0, dtype=torch.long), torch.zeros(ent.n_facet, dtype=torch.bool)):
        m = V.boundary_dofs(selector)
        assert m.dtype == torch.bool and tuple(m.shape) == (V.n_dofs,) and m.device.type == "cpu"
        assert not bool(m.any())


# ======================================================================================
# zero-cell meshes
# ======================================================================================
EMPTY_CASES = [(D, family, degree) for D in (2, 3)
               for family, degree in (("Lagrange", 1), ("Lagrange", 2), ("Lagrange", 3), ("Lagrange", 4),
                                      ("DG", 0), ("DG", 1), ("N1curl", 1), ("RT", 1))]


def _empty_expectations(mesh, family, degree):
    """(n_dofs, nb, DOFs per entity) of a space on a mesh without cells: Lagrange of the mesh
    order keeps the mesh-node numbering (every point a DOF), the others, Lagrange of a higher
    degree included, have no DOF."""
    D = mesh.dim
    nb = {"Lagrange": math.comb(degree + D, D), "DG": math.comb(degree + D, D),
          "N1curl": len(R.local_edges(D)), "RT": D + 1}[family]
    k = {"DG": [0] * D + [nb], "N1curl": [0, 1] + [0] * (D - 1), "RT": [0] * (D - 1) + [1, 0]}.get(family)
    if family == "Lagrange":                                    # the interior lattice points
        k = [math.comb(degree - 1, d) for d in range(D + 1)]
    nodes = family == "Lagrange" and degree == 1                     # the meshes are linear
    return (mesh.n_points if nodes else 0), nb, k


# catches: spaces that fail on a mesh without cells (empty reshapes such as reshape(0, -1) in
# the entity numbering of Lagrange of degree >= 2, max of empty tensors) or
# give the wrong shapes: cell_dofs [0, nb], entity_dofs [0, k], an all-False boundary mask;
# interpolate whose result dtype does not follow fn when there is nothing to evaluate (fn
# must still be asked, on [0, D] points), tabulate of shape [0, P, nb, ...]
@pytest.mark.parametrize("D, family, degree", EMPTY_CASES)
def test_spaces_on_a_mesh_without_cells(D, family, degree):
    mesh = R.empty_mesh(D)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    n_dofs, nb, k = _empty_expectations(mesh, family, degree)
    assert V.n_dofs == n_dofs and V.nb == nb
    assert V.cell_dofs.dtype == torch.long and tuple(V.cell_dofs.shape) == (0, nb)
    for d in range(D + 1):
        e = V.entity_dofs(d)
        assert e.dtype == torch.long and tuple(e.shape) == (0, k[d]), (d, tuple(e.shape))
    m = V.boundary_dofs()
    assert m.dtype == torch.bool and tuple(m.shape) == (n_dofs,) and not bool(m.any())
    vs = R.value_shape(family, D)
    seen = []

    def f(x):
        seen.append((x.dtype, tuple(x.shape[1:])))
        return torch.ones((x.shape[0],) + vs, dtype=x.dtype) * x.sum()
    u = V.interpolate(f)
    assert tuple(u.shape) == (n_dofs,) and u.dtype == DT
    assert all(dt == DT and s == (D,) for dt, s in seen)
    uc = V.interpolate(lambda x: f(x) * (1 + 1j))
    assert tuple(uc.shape) == (n_dofs,) and uc.dtype == torch.complex128, "the result dtype follows fn"
    xi = R.random_ref_points(D, 3, seed=1)
    tab = V.tabulate(xi)
    assert set(tab) == {"value", V.derivative}
    assert tuple(tab["value"].shape) == (0, 3, nb) + vs and tab["value"].dtype == DT
    assert tuple(tab[V.derivative].shape) == (0, 3, nb) + R.derivative_shape(family, D)
