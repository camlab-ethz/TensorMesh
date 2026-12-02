"""Tests of tensormesh.space on periodic meshes (unit 7a): traces, N1curl / RT, registered families.

Specification: ``periodic-topology-design.md`` (draft 4), sections 2.3 (what follows downstream), 3.2
(traces), 3.4 (N1curl / RT) and 4 items 4 and 5, with sections 7 and 8. Written from the specification:
the plus-side positions come from the plus cell's own nodes (my geometry map, my canonical embedding from
the representatives), the DOFs of a field from my own functionals on the quotient entities (evaluated in
the entity's first cell), the numbering from my brute-force entities, the bases from my own reference
(``tests/space/_reference.py``, re-oriented in the frame sorted by representatives). Meshes are built
from connectivity (no gmsh) and made periodic with ``make_periodic``.

While ``tensormesh.Mesh`` has no ``make_periodic`` every test here skips with a reason that starts with
"feature not implemented yet:".
"""
import importlib.util
import math
import os
import sys

import meshio
import numpy as np
import pytest
import torch

from . import _reference as R


def _load_reference():
    name = "_periodic_reference"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mesh",
                            "_periodic_reference.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


P = _load_reference()
DT = torch.float64
needs_periodic = P.needs_periodic


def FunctionSpace(*args, **kwargs):
    from tensormesh.space import FunctionSpace as FS
    return FS(*args, **kwargs)


# ======================================================================================
# periodic meshes
# ======================================================================================
#: name -> (D, n, order, periodic, seed, warp: None / "periodic" / "channel")
MESHES = {
    "tri-xy": (2, (3, 4), 1, (0, 1), 301, None),
    "tri-x": (2, (4, 3), 1, (0,), 302, None),
    "tri6-xy-curved": (2, (3, 4), 2, (0, 1), 303, "periodic"),
    "tri10-x-curved": (2, (3, 3), 3, (0,), 304, "channel"),
    "tet-xyz": (3, (3, 3, 3), 1, (0, 1, 2), 305, None),
    "tet-xy": (3, (3, 3, 3), 1, (0, 1), 306, None),
    "tet10-yz-curved": (3, (3, 3, 3), 2, (1, 2), 307, "channel"),
    "tet10-xyz-curved": (3, (3, 3, 3), 2, (0, 1, 2), 308, "periodic"),
    "tet20-xy": (3, (3, 3, 3), 3, (0, 1), 309, None),
}
_CACHE = {}


def periodic_mesh(name, n=None, cache=True):
    """(Built, reference representatives, translations) of a fixture made periodic by make_periodic."""
    key = (name, n)
    if cache and key in _CACHE:
        return _CACHE[key]
    D, n0, order, periodic, seed, warp = MESHES[name]
    n = n or n0
    w = None
    if warp == "periodic":
        w = P.periodic_warp(n, 0.06 * min(n) / 3)
    elif warp == "channel":
        w = P.channel_warp(n, 0.05 * min(n) / 3, periodic)
    b = P.box(D, n, order=order, seed=seed, warp=w)
    T = []
    for d in periodic:
        a = [0.0] * D
        a[d] = float(n[d])
        T.append(a)
    b.mesh.make_periodic(*T)
    rep = P.grid_rep(b, n, periodic)
    P.assert_image(b.mesh, rep)
    out = (b, rep, T)
    if cache:
        _CACHE[key] = out
    return out


def quotient(b, rep):
    Q = P.quotient_of(b, rep)
    ent = b.mesh.entities
    assert ent.periodic_facets.cpu().tolist() == Q.periodic_facets.tolist(), "periodic_facets"
    assert ent.boundary_facets.cpu().tolist() == Q.boundary_facets.tolist(), "boundary_facets"
    return Q


# ======================================================================================
# my numbering, bases and DOFs on the quotient
# ======================================================================================
def dofs_per_entity(family, D, k):
    return R.ho_dofs_per_entity(family, D, k)


def layout(Q, family, k):
    D = Q.dim
    kd = dofs_per_entity(family, D, k)
    counts = [Q.n_vertex, Q.n_edge] + ([Q.n_face] if D == 3 else []) + [Q.n_cell]
    offsets, total = [], 0
    for a, c in zip(kd, counts):
        offsets.append(total)
        total += a * c
    return offsets, kd, total


def my_cell_dofs(Q, rep, corners, family, k):
    """The numbering rule of the protocol on my quotient: local order on the cell sorted by
    representatives (vertices, Element.edge, Tetrahedron.face, cell), dof = offset[d] + id k_d + j."""
    D = Q.dim
    offsets, kd, _ = layout(Q, family, k)
    vid = {int(v): i for i, v in enumerate(Q.vertices.tolist())}
    rows = []
    for K in range(len(corners)):
        c = sorted(int(rep[p]) for p in corners[K])
        row = []
        if kd[0]:
            row += [offsets[0] + kd[0] * vid[c[a]] + j for a in range(D + 1) for j in range(kd[0])]
        if kd[1]:
            for a, b in P.local_edges(D):
                e = Q.edge_id[(c[a], c[b])]
                row += [offsets[1] + kd[1] * e + j for j in range(kd[1])]
        if D == 3 and kd[2]:
            for f in P.local_faces(D):
                fid = Q.face_id[tuple(c[i] for i in f)]
                row += [offsets[2] + kd[2] * fid + j for j in range(kd[2])]
        row += [offsets[D] + kd[D] * K + j for j in range(kd[D])]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def my_tabulate(b, rep, family, k, xi, cells):
    """The mapped basis of 'N1curl' / 'RT' of degree k (section 3.2 of the foundation design) in the frame
    sorted by representatives, my geometry: xi [C, P, D] mesh reference points of the cells [C]."""
    D = b.D
    geo = P.GeometryMap(D, b.order)
    X = torch.as_tensor(b.points, dtype=DT)
    cells = torch.as_tensor(cells, dtype=torch.long)
    nodes = torch.as_tensor(b.cells, dtype=torch.long)[cells]
    x, J = geo.map(X[nodes], xi)                                          # [C, P, D], [C, P, D, D]
    rc = torch.as_tensor(np.asarray(rep)[b.corners], dtype=torch.long)[cells]
    p = torch.argsort(rc, dim=1)
    Vp = P.ref_vertices(D)[p]
    Ds = (Vp[:, 1:] - Vp[:, :1]).transpose(1, 2)                          # [C, D, D]
    Jt = J @ Ds[:, None]                                                  # J~ = J_K D sigma
    eta = R.eta_of(xi, p)
    C, Pn = xi.shape[:2]
    tab = R.ho_reference_tabulate(family, D, k, eta.reshape(-1, D))
    nb = tab["value"].shape[1]
    v = tab["value"].reshape(C, Pn, nb, D)
    det = torch.linalg.det(Jt)
    if family == "N1curl":
        value = torch.einsum("cpji,cpnj->cpni", torch.linalg.inv(Jt), v)
    else:
        value = torch.einsum("cpij,cpnj->cpni", Jt, v) / det[..., None, None]
    return {"value": value, "x": x}


def my_dofs(b, rep, Q, family, k, g, n_rule=None):
    """My DOFs of a field g (x [N, D] -> [N, D]) by the functionals of 2.3 (high-order design) on the
    quotient entities, each evaluated in the entity's first cell (Q.edge_cell, Q.facet_cells[:, 0]) along
    its canonical frame (representatives ascending), with my geometry and my own rules."""
    D = b.D
    geo = P.GeometryMap(D, b.order)
    X = torch.as_tensor(b.points, dtype=DT)
    cells = torch.as_tensor(b.cells, dtype=torch.long)
    V = P.ref_vertices(D)
    rc = np.asarray(rep)[b.corners]
    offsets, kd, total = layout(Q, family, k)
    n_rule = n_rule or (k + 6)
    u = torch.zeros(total, dtype=DT)
    if kd[1]:
        r, w = R.unit_simplex_rule(1, n_rule)
        q = R.ortho_basis(1, k - 1)(r)                                     # [Q, k]
        for e in range(Q.n_edge):
            K, m = int(Q.edge_cell[e]), int(Q.edge_local[e])
            a, c = P.local_edges(D)[m]
            if rc[K, a] > rc[K, c]:
                a, c = c, a
            xi = (1 - r) * V[a] + r * V[c]
            x, J = geo.map(X[cells[K]][None], xi)
            t = J[0] @ (V[c] - V[a])
            gx = g(x[0]).to(DT)
            if family == "N1curl":
                val = (gx * t).sum(-1)
            else:
                val = (gx * torch.stack([t[:, 1], -t[:, 0]], -1)).sum(-1)
            u[offsets[1] + e * kd[1]: offsets[1] + (e + 1) * kd[1]] = (w[:, None] * q * val[:, None]).sum(0)
    if D == 3 and kd[2]:
        r, w = R.unit_simplex_rule(2, n_rule)
        m_deg = k - 2 if family == "N1curl" else k - 1
        q = R.ortho_basis(2, m_deg)(r)
        for f in range(Q.n_face):
            K = int(Q.facet_cells[f, 0])
            loc = list(Q.facet_loc[f][0])
            xi = P.bary(r) @ V[loc]
            x, J = geo.map(X[cells[K]][None], xi)
            d1, d2 = J[0] @ (V[loc[1]] - V[loc[0]]), J[0] @ (V[loc[2]] - V[loc[0]])
            gx = g(x[0]).to(DT)
            if family == "N1curl":
                gh = torch.stack([(gx * d1).sum(-1), (gx * d2).sum(-1)], -1)         # [Q, 2]
                vals = torch.einsum("q,qs,qi->si", w, q, gh).reshape(-1)
            else:
                gh = (gx * torch.linalg.cross(d1, d2, dim=-1)).sum(-1)
                vals = torch.einsum("q,qs,q->s", w, q, gh)
            u[offsets[2] + f * kd[2]: offsets[2] + (f + 1) * kd[2]] = vals
    if kd[D]:
        r, w = R.unit_simplex_rule(D, n_rule)
        m_deg = k - 3 if (family == "N1curl" and D == 3) else k - 2
        q = R.ortho_basis(D, m_deg)(r)
        for K in range(Q.n_cell):
            p = torch.as_tensor(np.argsort(rc[K], kind="stable"), dtype=torch.long)
            xi = P.bary(r) @ V[p]
            x, J = geo.map(X[cells[K]][None], xi)
            Ds = (V[p][1:] - V[p][:1]).T
            Jt = J[0] @ Ds
            gx = g(x[0]).to(DT)
            if family == "N1curl":
                gh = torch.einsum("qia,qi->qa", Jt, gx)
            else:
                gh = torch.einsum("qij,qj->qi", R.adjugate_matrix(Jt), gx)
            vals = torch.einsum("q,qs,qi->si", w, q, gh).reshape(-1)
            u[offsets[D] + K * kd[D]: offsets[D] + (K + 1) * kd[D]] = vals
    return u


def linear_field(D, seed):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(D, generator=gen, dtype=DT)
    B = torch.randn(D, D, generator=gen, dtype=DT)
    return lambda x: a.to(dtype=x.dtype, device=x.device) + x @ B.to(dtype=x.dtype, device=x.device).T


def periodic_field(lengths):
    L = [float(v) for v in lengths]
    D = len(L)

    def g(x):
        s = [2 * math.pi * x[:, d] / L[d] for d in range(D)]
        if D == 2:
            return torch.stack([torch.sin(s[1]) + 0.5 * torch.cos(s[0]), torch.cos(s[1]) * torch.sin(s[0])], -1)
        return torch.stack([torch.sin(s[1]) + 0.5 * torch.cos(s[2]), torch.cos(s[2]) * torch.sin(s[0]),
                            torch.sin(s[0] + s[1]) + 0.3], -1)
    return g


# ======================================================================================
# self-tests of my references against the unit-6 reference on plain meshes (no feature needed)
# ======================================================================================
def as_built(mesh):
    et = mesh.default_element_type
    from tensormesh.element import element_type2element, element_type2order
    D, order = element_type2element(et).dim, element_type2order[et]
    cells = mesh.cells[et].cpu().numpy()
    points = mesh.points.detach().cpu().numpy().astype(np.float64)
    return P.Built(mesh, points, cells, np.arange(len(points)), None, D, order)


@pytest.mark.parametrize("fixture, family, k", [("tri", "N1curl", 3), ("tri6c", "RT", 2), ("tri6c", "N1curl", 1),
                                                ("tet", "RT", 2), ("tet10c", "N1curl", 2), ("tet", "N1curl", 1)])
def test_reference_my_space_references_on_plain_meshes(fixture, family, k):
    """Without identification my numbering, bases and DOFs equal those of tests/space/_reference.py
    (self-tested there against the mathematics) on straight and curved fixtures."""
    mesh = R.fixture(fixture)
    b = as_built(mesh)
    rep = np.arange(b.n_points)
    Q = P.quotient_of(b, rep)
    P.assert_rows("my cell_dofs", my_cell_dofs(Q, rep, b.corners, family, k).tolist(),
                  R.ho_cell_dofs(mesh, family, k).tolist())
    g = R.PolyField(b.D, 2 if b.D == 2 else 1, seed=11)
    P.close(my_dofs(b, rep, Q, family, k, g), R.own_dofs(mesh, family, k, g), atol=1e-11, what="my DOFs")
    xi = R.random_ref_points(b.D, 4, seed=5)
    cells = torch.arange(b.cells.shape[0])
    mine = my_tabulate(b, rep, family, k, xi[None].expand(len(cells), -1, -1), cells)["value"]
    theirs = R.reference_tabulate(mesh, family, k, xi)["value"]
    P.close(mine, theirs, atol=1e-11, what="my mapped basis")


# ======================================================================================
# traces on periodic facets (3.2)
# ======================================================================================
@pytest.mark.parametrize("name", ["tri-xy", "tri6-xy-curved", "tri10-x-curved", "tet-xyz", "tet10-yz-curved",
                                  "tet20-xy"])
@needs_periodic
def test_trace_on_periodic_facets(name):
    """At every quadrature point, in the order of the trace: x (from the minus cell) is my minus-side point,
    the plus side evaluates at x_plus(q) = x_minus(q) - d_f (computed from the plus cell's own nodes; the
    DG coordinate functions of the mesh order are exact there), d_f is constant along the facet and one of
    the translations up to sign, the two copies have equal measures (FxW = w |J_f| on either side) and
    opposite outward normals, on straight and curved glued facets."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    D, m = b.D, b.order
    facets = Q.periodic_facets.tolist()
    assert facets
    order = 2 * m + 1
    V = FunctionSpace(b.mesh, "DG", m)
    tr = V.trace(torch.tensor(facets), quadrature_order=order)
    w, r = P.facet_rule(D, order)
    xm, dm, nm = P.side_geometry(b.points, b.cells, D, m, Q, facets, 0, r)
    xp, dp, np_ = P.side_geometry(b.points, b.cells, D, m, Q, facets, 1, r)
    scale = float(np.abs(b.points).max())
    P.close(tr.x, xm, atol=1e-12, what="tr.x is the minus-side point at the canonical facet parameters")
    d = xm - xp
    P.close(d, d[:, :1].expand_as(d), atol=1e-12, what="x_minus - x_plus is constant along each facet")
    shifts = torch.tensor(np.array([s * np.asarray(a) for a in T for s in (1.0, -1.0)]), dtype=DT)
    for f in range(len(facets)):
        dist = (shifts - d[f, 0]).abs().amax(-1)
        assert float(dist.min()) < 1e-10 * scale, ("d_f of facet %d is not a translation" % facets[f], d[f, 0])
    for i in range(D):
        u = V.interpolate(lambda x, i=i: x[:, i])
        P.close(tr.value(u, "minus"), xm[..., i], atol=1e-11, what="DG coordinate %d, minus side" % i)
        P.close(tr.value(u, "plus"), xp[..., i], atol=1e-11,
                what="DG coordinate %d, plus side: the plus cell evaluates at x_plus(q)" % i)
    P.close(tr.FxW, w * dm, atol=1e-12, what="FxW (minus side)")
    P.close(tr.FxW, w * dp, atol=1e-11, what="the plus copy has the same measure density")
    P.close(tr.normal, nm, atol=1e-11, what="the normal out of the minus cell")
    P.close(tr.normal, -np_, atol=1e-11, what="n_plus = -n_minus")


@pytest.mark.parametrize("name", ["tri-xy", "tet10-xyz-curved"])
@needs_periodic
def test_trace_on_ordinary_interior_facets_of_a_periodic_mesh(name):
    """On the interior facets that are not glued both sides reach the same physical points."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    facets = sorted(set(Q.interior_facets.tolist()) - set(Q.periodic_facets.tolist()))
    D, m = b.D, b.order
    V = FunctionSpace(b.mesh, "DG", m)
    tr = V.trace(torch.tensor(facets), quadrature_order=2 * m + 1)
    _, r = P.facet_rule(D, 2 * m + 1)
    xm, _, _ = P.side_geometry(b.points, b.cells, D, m, Q, facets, 0, r)
    xp, _, np_ = P.side_geometry(b.points, b.cells, D, m, Q, facets, 1, r)
    P.close(xm, xp, atol=1e-12, what="my two sides of an ordinary facet")
    P.close(tr.x, xm, atol=1e-12, what="tr.x")
    for i in range(D):
        u = V.interpolate(lambda x, i=i: x[:, i])
        P.close(tr.value(u, "plus"), xm[..., i], atol=1e-11, what="plus side")
    P.close(tr.normal, -np_, atol=1e-11, what="n_plus = -n_minus")


# ======================================================================================
# N1curl / RT (3.4): DOF counts, numbering, jumps, interpolation
# ======================================================================================
CASES_2D = [(f, k) for f in ("N1curl", "RT") for k in (1, 2, 3)]
CASES_3D = [(f, k) for f in ("N1curl", "RT") for k in (1, 2)]


@pytest.mark.parametrize("name", ["tri-xy", "tri6-xy-curved", "tri-x"])
@pytest.mark.parametrize("family, k", CASES_2D)
@needs_periodic
def test_dof_count_and_numbering_2d(name, family, k):
    _numbering(name, family, k)


@pytest.mark.parametrize("name", ["tet-xyz", "tet10-yz-curved", "tet-xy"])
@pytest.mark.parametrize("family, k", CASES_3D)
@needs_periodic
def test_dof_count_and_numbering_3d(name, family, k):
    _numbering(name, family, k)


def _numbering(name, family, k):
    """n_dofs = sum over d of (entities of dimension d) x (DOFs per entity), and cell_dofs by the
    numbering rule on the quotient (an entity on a glued side carries one set of DOFs)."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    _, kd, total = layout(Q, family, k)
    assert tuple(V.dofs_per_entity) == tuple(kd)
    assert V.n_dofs == total
    expected = my_cell_dofs(Q, rep, b.corners, family, k)
    P.assert_rows("cell_dofs", V.cell_dofs.cpu().tolist(), expected.tolist())


@pytest.mark.parametrize("name, family, k", [("tri-xy", f, k) for f, k in CASES_2D]
                         + [("tri6-xy-curved", f, k) for f, k in CASES_2D]
                         + [("tet-xyz", f, k) for f, k in CASES_3D]
                         + [("tet10-xyz-curved", f, k) for f, k in CASES_3D])
@needs_periodic
def test_jumps_vanish_on_periodic_facets(name, family, k):
    """Tangential (N1curl) and normal (RT) traces of any function of the space agree from both sides of
    every periodic facet (the facet Jacobians of the two copies are equal under translations)."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    gen = torch.Generator().manual_seed(17 * k + len(family))
    u = torch.randn(3, V.n_dofs, generator=gen, dtype=DT)
    tr = V.trace(Q.periodic_facets, quadrature_order=2 * k + 1)
    vm, vp, n = tr.value(u, "minus"), tr.value(u, "plus"), tr.normal       # [3, F, Qf, D]
    jump = vm - vp
    if family == "RT":
        comp = (jump * n).sum(-1)
    elif b.D == 2:
        comp = jump[..., 0] * n[..., 1] - jump[..., 1] * n[..., 0]
    else:
        comp = torch.linalg.cross(n.expand_as(jump), jump, dim=-1)
    size = float(vm.abs().max())
    P.measure("jump %s %s k=%d" % (name, family, k), float(comp.abs().max()) / max(size, 1.0), 1e-11)
    assert float(comp.abs().max()) < 1e-11 * max(size, 1.0), float(comp.abs().max())
    # the full jump does not vanish (the test sees both sides)
    assert float(jump.abs().max()) > 1e-6 * size


@pytest.mark.parametrize("name, family, k", [("tri-xy", f, k) for f, k in CASES_2D]
                         + [("tri6-xy-curved", f, k) for f, k in CASES_2D]
                         + [("tet-xyz", f, k) for f, k in CASES_3D]
                         + [("tet10-xyz-curved", f, k) for f, k in CASES_3D]
                         + [("tet-xy", f, k) for f, k in CASES_3D])
@needs_periodic
def test_interpolation_dofs_against_my_functionals(name, family, k):
    """V.interpolate of a linear field that is not periodic equals my functionals evaluated in the first
    cell of every entity along its canonical frame (representatives ascending): this pins the orientation
    of every edge and face touching a glued side (2.3; the representative comparison of
    _embedding_groups for the edges of tetrahedra)."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    g = linear_field(b.D, 5 + k)
    mine = my_dofs(b, rep, Q, family, k, g)
    got = V.interpolate(g)
    P.close(got, mine, atol=1e-10, rtol=1e-10, what="DOFs of a linear field")


@pytest.mark.parametrize("name, family, k", [("tri-xy", f, k) for f, k in CASES_2D]
                         + [("tri-x", f, k) for f, k in CASES_2D]
                         + [("tet-xyz", f, k) for f, k in CASES_3D]
                         + [("tet-xy", f, k) for f, k in CASES_3D])
@needs_periodic
def test_interpolation_reproduces_constant_fields(name, family, k):
    """On straight periodic meshes (constant fields are in the space there; on curved cells they are not)
    the interpolant of a constant field is that field everywhere, also next to the glued sides."""
    b, rep, T = periodic_mesh(name)
    V = FunctionSpace(b.mesh, family, k)
    c = torch.tensor([0.7, -1.3, 0.4][:b.D], dtype=DT)
    u = V.interpolate(lambda x: c.to(x.dtype).expand(x.shape[0], b.D))
    ev = V.evaluator(quadrature_order=2 * k + 2)
    P.close(ev.value(u), c.expand(*ev.value(u).shape), atol=1e-11, what="interpolant of a constant field")


@pytest.mark.parametrize("name, family, k", [("tri-xy", f, k) for f, k in CASES_2D]
                         + [("tet-xyz", f, k) for f, k in CASES_3D]
                         + [("tet-xy", f, k) for f, k in CASES_3D])
@needs_periodic
def test_interpolation_reproduces_functions_of_the_space(name, family, k):
    """A random function of the periodic space (my numbering, my basis) evaluated pointwise and
    interpolated gives its DOFs back (straight meshes: my point location)."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    cd = my_cell_dofs(Q, rep, b.corners, family, k)
    gen = torch.Generator().manual_seed(31 + k)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)

    def field(x):
        xc = x.detach().cpu().to(DT)
        cells, xi = R.locate(b.mesh, xc)
        tab = my_tabulate(b, rep, family, k, xi[:, None, :], cells)
        val = torch.einsum("cpnd,cn->cpd", tab["value"], u[cd[cells]])[:, 0]
        return val.to(dtype=x.dtype, device=x.device)
    got = V.interpolate(field)
    P.close(got, u, atol=1e-9, rtol=1e-9, what="interpolant of a function of the space")


def _l2_error(V, u, g, order):
    ev = V.evaluator(quadrature_order=order)
    x = ev.x
    diff = ev.value(u) - g(x.reshape(-1, x.shape[-1])).reshape(ev.value(u).shape)
    return float(((diff ** 2).sum(-1) * ev.JxW).sum().sqrt())


@pytest.mark.parametrize("D, name, family, k", [(2, "tri-xy", f, k) for f, k in CASES_2D]
                         + [(2, "tri6-xy-curved", f, k) for f in ("N1curl", "RT") for k in (1, 2)]
                         + [(3, "tet-xyz", f, k) for f, k in CASES_3D])
@needs_periodic
def test_interpolation_converges_for_smooth_periodic_fields(D, name, family, k):
    """The L2 interpolation error of a smooth periodic field decreases at order k (meshes n and 2n)."""
    errors = []
    # one wavelength per box: (4, 8) cells per wavelength gave rates 0.8 (k = 1) and 2.1 (k = 3) in 2-D
    if D == 2:
        sizes = [(8, 8), (16, 16)]
    else:
        sizes = [(4, 4, 4), (8, 8, 8)]
    for n in sizes:
        b, rep, T = periodic_mesh(name, n=n, cache=False)
        V = FunctionSpace(b.mesh, family, k)

        def gs(x, n=n):                               # the same field on every mesh: scale to [0, 1]^D
            return periodic_field([1.0] * D)(x / float(n[0]))
        errors.append(_l2_error(V, V.interpolate(gs), gs, 2 * k + 4) / float(n[0]) ** (D / 2))
    rate = math.log(errors[0] / errors[1], 2)
    print("%s %s k=%d errors %s rate %.3f" % (name, family, k, errors, rate))
    P.measure("interpolation rate deficit %s %s k=%d (k - rate + 1)" % (name, family, k), k - rate + 1, 1.35)
    assert rate > k - 0.35, (errors, rate)


# ======================================================================================
# the kernel of curl-curl on fully periodic meshes (3.4)
# ======================================================================================
def _curlcurl_kernel(b, rep, k):
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, "N1curl", k)
    ev = V.evaluator(quadrature_order=2 * k)
    basis = ev.basis()
    c = basis["curl"].detach().cpu().to(DT)
    jxw = ev.JxW.detach().cpu().to(DT)
    if c.dim() == 3:
        local = torch.einsum("eq,eqi,eqj->eij", jxw, c, c)
    else:
        local = torch.einsum("eq,eqid,eqjd->eij", jxw, c, c)
    cd = V.cell_dofs.cpu()
    A = R.place(local, cd, cd, (V.n_dofs, V.n_dofs))
    ev_ = torch.linalg.eigvalsh(0.5 * (A + A.T))
    tol = 1e-9 * float(ev_.abs().max())
    ker = ev_.abs() < tol
    if bool(ker.any()) and bool((~ker).any()):
        P.measure("curl-curl kernel: largest kernel eigenvalue / max", float(ev_.abs()[ker].max()) / float(ev_.abs().max()), 1e-9)
        P.measure("curl-curl kernel: smallest other eigenvalue / max (inverse margin)", 1e-9, float(ev_.abs()[~ker].min()) / float(ev_.abs().max()))
    return int((ev_.abs() < tol).sum()), Q, ev_


@pytest.mark.parametrize("k", [1, 2, 3])
@needs_periodic
def test_curl_curl_kernel_2d(k):
    b, rep, T = periodic_mesh("tri-xy")
    dim_ker, Q, eig = _curlcurl_kernel(b, rep, k)
    V_, E_, C_ = Q.n_vertex, Q.n_edge, Q.n_cell
    expected = V_ + (k - 1) * E_ + (k - 1) * (k - 2) // 2 * C_ + 1
    assert dim_ker == expected, (dim_ker, expected, eig[:expected + 2])


@pytest.mark.parametrize("k", [1, 2])
@needs_periodic
def test_curl_curl_kernel_3d(k):
    b, rep, T = periodic_mesh("tet-xyz")
    dim_ker, Q, eig = _curlcurl_kernel(b, rep, k)
    expected = (Q.n_vertex + (k - 1) * Q.n_edge + (k - 1) * (k - 2) // 2 * Q.n_face
                + (k - 1) * (k - 2) * (k - 3) // 6 * Q.n_cell + 2)
    assert dim_ker == expected, (dim_ker, expected, eig[:expected + 2])


# ======================================================================================
# Lagrange, boundary DOFs, registered families
# ======================================================================================
@needs_periodic
def test_lagrange_raises_on_periodic_meshes():
    b, rep, T = periodic_mesh("tri-xy")
    for degree in (1, 2):
        with pytest.raises(NotImplementedError):
            FunctionSpace(b.mesh, "Lagrange", degree)


@pytest.mark.parametrize("name, family, k", [("tri-x", "N1curl", 1), ("tri-x", "N1curl", 3), ("tri-x", "RT", 2),
                                             ("tet-xy", "N1curl", 2), ("tet-xy", "RT", 2),
                                             ("tet10-yz-curved", "N1curl", 1)])
@needs_periodic
def test_boundary_dofs_on_a_partially_periodic_mesh(name, family, k):
    """boundary_dofs sees only the facets left in boundary_facets (the walls): their DOFs, the DOFs of
    their edges (3-D) and nothing on the glued sides."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    offsets, kd, total = layout(Q, family, k)
    expected = torch.zeros(total, dtype=torch.bool)
    D = b.D
    for f in Q.boundary_facets.tolist():
        if kd[D - 1]:
            expected[offsets[D - 1] + f * kd[D - 1]: offsets[D - 1] + (f + 1) * kd[D - 1]] = True
        if D == 3 and kd[1]:
            for e in Q.face_edges[f].tolist():
                expected[offsets[1] + e * kd[1]: offsets[1] + (e + 1) * kd[1]] = True
    got = V.boundary_dofs()
    assert got.dtype == torch.bool and got.shape == (total,)
    P.assert_rows("boundary_dofs", got.tolist(), expected.tolist())


@pytest.mark.parametrize("name", ["tri-xy", "tet-xy"])
@needs_periodic
def test_registered_family_with_vertex_dofs(name):
    """A registered sorted-frame family with DOFs on vertices, edges, faces and cells (the degree-4 nodal
    family of tests/space/_reference.py): numbered from the quotient (vertex DOFs through the class of each
    corner), continuous across periodic facets."""
    b, rep, T = periodic_mesh(name)
    Q = quotient(b, rep)
    fam = R.register_custom()
    V = FunctionSpace(b.mesh, fam, 4)
    D = b.D
    kd = (1, 3, 3) if D == 2 else (1, 3, 3, 1)
    counts = [Q.n_vertex, Q.n_edge] + ([Q.n_face] if D == 3 else []) + [Q.n_cell]
    assert V.n_dofs == sum(a * c for a, c in zip(kd, counts))
    # my numbering: offsets per dimension, local order on the representative-sorted cell
    offsets, total = [], 0
    for a, c in zip(kd, counts):
        offsets.append(total)
        total += a * c
    vid = {int(v): i for i, v in enumerate(Q.vertices.tolist())}
    rows = []
    for K in range(Q.n_cell):
        c = sorted(int(rep[p]) for p in b.corners[K])
        row = [offsets[0] + vid[v] for v in c]
        for a, bb in P.local_edges(D):
            row += [offsets[1] + 3 * Q.edge_id[(c[a], c[bb])] + j for j in range(3)]
        for f in P.local_faces(D):
            row += [offsets[2] + 3 * Q.face_id[tuple(c[i] for i in f)] + j for j in range(3)]
        row += [offsets[D] + kd[D] * K + j for j in range(kd[D])]
        rows.append(row)
    P.assert_rows("cell_dofs", V.cell_dofs.cpu().tolist(), rows)
    gen = torch.Generator().manual_seed(3)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    tr = V.trace(Q.interior_facets, quadrature_order=6)
    P.close(tr.value(u, "plus"), tr.value(u, "minus"), atol=1e-10, what="continuity across every facet")


# ======================================================================================
# assemblers on the remaining walls of a partially periodic mesh
# ======================================================================================
@needs_periodic
def test_space_assembler_on_a_periodic_mesh():
    """An N1curl mass matrix on a mesh periodic in x: [n_dofs, n_dofs] on the quotient DOFs, symmetric, and
    the interpolant of a constant field c has the energy |c|^2 |Omega|."""
    b, rep, T = periodic_mesh("tri-x")
    V = FunctionSpace(b.mesh, "N1curl", 2)
    Mass = R.form_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum())
    A = R.dense(Mass.from_spaces({"E": V})())
    assert tuple(A.shape) == (V.n_dofs, V.n_dofs)
    P.close(A, A.T, atol=1e-13, what="symmetry")
    c = torch.tensor([0.6, -0.8], dtype=DT)
    u = V.interpolate(lambda x: c.to(x.dtype).expand(x.shape[0], 2))
    area = float(np.prod(MESHES["tri-x"][1]))
    assert float(u @ A @ u) == pytest.approx(float(c @ c) * area, rel=1e-11)


@needs_periodic
def test_space_facet_assembler_on_the_remaining_walls():
    """Over boundary=None the facet assembler integrates over the walls only (the facets left in
    boundary_facets): the linear form of 1 on a DG space sums to the wall length; a side set on a glued side
    is rejected (its facets are interior)."""
    D, n, order, periodic, seed, _ = MESHES["tri-x"]
    b = P.box(D, n, seed=seed)
    Q0 = P.quotient_of(b)
    left = [f for f in Q0.boundary_facets.tolist() if all(abs(b.points[p, 0]) < 1e-12 for p in Q0.facets[f].tolist())]
    b.mesh.register_side_set("left", {b.element_type: torch.tensor(
        [[int(Q0.facet_cells[f, 0]), int(Q0.facet_local[f, 0])] for f in left])})
    b.mesh.make_periodic([float(n[0]), 0.0])
    rep = P.grid_rep(b, n, periodic)
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, "DG", 1)
    Load = R.facet_form_class([R.sfield("u", "v")], forward_vector=lambda self, v: v)
    asm = Load.from_spaces({"u": V})
    assert sorted(asm.facets.cpu().tolist()) == Q.boundary_facets.tolist()
    vec = asm.assemble_vector()
    assert float(vec.sum()) == pytest.approx(2.0 * n[0], rel=1e-12)
    with pytest.raises(ValueError):
        Load.from_spaces({"u": V}, facets="left")


# ======================================================================================
# gradients with respect to the points
# ======================================================================================
@needs_periodic
def test_gradients_with_respect_to_the_points():
    """A scalar of the plus-side values of an RT field on the periodic facets (plus-side geometry) and of
    the cell values: autograd against central finite differences, for points on both copies of a glued
    side and an interior point."""
    b, rep, T = periodic_mesh("tri6-xy-curved")
    Q = quotient(b, rep)
    V = FunctionSpace(b.mesh, "RT", 2)
    gen = torch.Generator().manual_seed(7)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    tr = V.trace(Q.periodic_facets, quadrature_order=5)
    ev = V.evaluator(quadrature_order=4)

    def J(points):
        tr.update_points(points)
        ev.update_points(points)
        vp = tr.value(u, "plus")
        return ((vp ** 2).sum(-1) * tr.FxW).sum() + ((ev.value(u) ** 2).sum(-1) * ev.JxW).sum()
    x0 = b.mesh.points.detach().clone().to(DT)
    pts = x0.clone().requires_grad_(True)
    grad, = torch.autograd.grad(J(pts), pts)
    D, n = b.D, MESHES["tri6-xy-curved"][1]
    pick = []
    for v, idx in enumerate(b.index):
        if idx in ((0, 1), (n[0], 1), (1, 2), (2, 0), (2, n[1])):
            pick.append(int(b.pid[v]))
    h = 1e-6
    for p in pick:
        for i in range(D):
            e = torch.zeros_like(x0)
            e[p, i] = h
            with torch.no_grad():
                fd = (J(x0 + e) - J(x0 - e)) / (2 * h)
            P.measure("space gradient FD vs autograd", float(abs(fd - grad[p, i])) / max(1.0, float(abs(fd))), 1e-6)
            assert float(abs(fd - grad[p, i])) < 1e-6 * max(1.0, float(abs(fd))), (p, i, float(fd), float(grad[p, i]))
    tr.update_points(b.mesh.points)
    ev.update_points(b.mesh.points)


# ======================================================================================
# CUDA
# ======================================================================================
@P.needs_cuda
@pytest.mark.parametrize("name, family, k", [("tri6-xy-curved", "N1curl", 2), ("tet-xyz", "RT", 1),
                                             ("tet10-xyz-curved", "N1curl", 1)])
@needs_periodic
def test_traces_and_interpolation_on_cuda(name, family, k):
    """On a CUDA mesh: the periodic traces' jumps vanish and the interpolant of a linear field equals my
    functionals (on the CPU)."""
    D, n, order, periodic, seed, warp = MESHES[name]
    b0, rep, T = periodic_mesh(name)
    b = P.remesh(b0)
    b.mesh.cuda()
    b.mesh.make_periodic(*T)
    P.assert_image(b.mesh, rep)
    Q = P.quotient_of(b, rep)
    V = FunctionSpace(b.mesh, family, k)
    g = linear_field(D, 9)
    P.close(V.interpolate(g).cpu(), my_dofs(b, rep, Q, family, k, g), atol=1e-10, what="DOFs on CUDA")
    u = torch.randn(V.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(1)).cuda()
    tr = V.trace(Q.periodic_facets.cuda(), quadrature_order=2 * k + 1)
    jump = tr.value(u, "minus") - tr.value(u, "plus")
    n_ = tr.normal
    comp = (jump * n_).sum(-1) if family == "RT" else (
        jump[..., 0] * n_[..., 1] - jump[..., 1] * n_[..., 0] if D == 2 else torch.linalg.cross(n_, jump, dim=-1))
    assert float(comp.abs().max()) < 1e-10
