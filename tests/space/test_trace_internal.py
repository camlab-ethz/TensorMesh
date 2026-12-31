"""White-box tests of :class:`tensormesh.space.TraceEvaluator` internals that the interface tests do not reach.

* The facet tables (:func:`~tensormesh.space.tables.facet_tables`): for every
  permutation ``p`` and rank ``k``, the sorted-frame point ``η_q`` of ``k`` is
  mapped by ``σ_p`` onto the mesh-frame point ``ξ_q`` of the embedding
  ``loc = p[s]`` (the identity that lets one ``[D + 1]`` table serve every
  cell), with ``Dι``, ``Dσ``, ``det Dσ`` and the reference outward normals.
* The grouping of the facets by embedding (geometry) and by table row
  (contraction): several groups with and without reordering, a single group,
  no facet; only the copy of the rows a plan reads is kept.
* The geometry paths: the affine shortcut (one Jacobian per facet and side)
  against the general path on the same straight cells given as a P2 mesh; a
  subset of facets computed with per-facet tables against the rows of the
  full geometry; ``J̃ = J_K Dσ`` of the sorted frame.
* A trace with a boundary facet plans no plus side, so no index array holds
  the ``-1`` of a missing cell.
* The cache: the map and the facet frame share the minus-side geometry in
  both frames (the sorted frame derives ``FxW``, the normal and the
  orientation from ``J̃``, which equals the ``J_K`` formulas); a subset never
  writes it; nothing is cached under inference mode.
* Cost and kinds of tensors: building a trace converts or copies no array of
  the size of the mesh; the contraction promotes the gathered DOFs, not the
  whole vector; under inference mode both evaluators keep ordinary index
  buffers and ordinary copies of ordinary points (inference points stay
  inference tensors), also through casts and moves.
"""
import itertools

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.space import FunctionSpace
from tensormesh.space.tables import (embed, embeds, facet_tables, geometry, perms, tabulate_family,
                                     to_mesh)

DT = torch.float64
GEO = ("_geo_x", "_geo_FxW", "_geo_normal", "_geo_orientation", "_geo_minus_Jt", "_geo_minus_K",
       "_geo_minus_det", "_geo_plus_Jt", "_geo_plus_K", "_geo_plus_det")


def _close(a, b, tol=1e-12):
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _grid(dim, n):
    ids, pts, cells = {}, [], []
    for v in itertools.product(range(n + 1), repeat=dim):
        ids[v] = len(pts)
        pts.append(tuple(c / n for c in v))
    for base in itertools.product(range(n), repeat=dim):
        if dim == 2:
            i, j = base
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
            continue
        for axes in itertools.permutations(range(3)):
            v = list(base)
            tet = [ids[tuple(v)]]
            for ax in axes:
                v[ax] += 1
                tet.append(ids[tuple(v)])
            cells.append(tet)
    return np.array(pts, dtype=float), np.array(cells, dtype=np.int64)


def _mesh(dim, order=1, n=2, seed=0, curved=False):
    """Shuffled cells, random local vertex orders, sheared; mid-edge nodes appended (displaced if curved)."""
    rng = np.random.default_rng(seed)
    pts, cells = _grid(dim, n)
    cells = cells[rng.permutation(len(cells))]
    cells = np.array([c[rng.permutation(dim + 1)] for c in cells])
    coords = list(pts)
    if order == 2:
        element = Triangle if dim == 2 else Tetrahedron
        slots, _ = element.classify_nodes(2)
        edges = element.edge.tolist()
        mid, conn = {}, []
        for c in cells:
            row = []
            for kind, a, _ in slots:
                if kind == "vertex":
                    row.append(int(c[a]))
                    continue
                lo, hi = sorted((int(c[edges[a][0]]), int(c[edges[a][1]])))
                if (lo, hi) not in mid:
                    bump = rng.normal(size=dim) * 0.04 / n if curved else 0.0
                    mid[lo, hi] = len(coords)
                    coords.append(0.5 * (pts[lo] + pts[hi]) + bump)
                row.append(mid[lo, hi])
            conn.append(row)
        cells = np.array(conn, dtype=np.int64)
        etype = "triangle6" if dim == 2 else "tetra10"
    else:
        etype = "triangle" if dim == 2 else "tetra"
    A = np.eye(dim)
    A[0, 1] = 0.6
    A[-1, 0] = -0.3
    return Mesh(meshio.Mesh(points=np.array(coords) @ A.T, cells=[(etype, cells)]))


def _cached(tr):
    return [name for name in GEO if tr._buffers.get(name) is not None]


# ----------------------------------------------------------------------------
# facet tables
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family,degree", [("N1curl", 1), ("DG", 2)])
def test_facet_tables(dim, family, degree):
    V = FunctionSpace(_mesh(dim, order=2, seed=1), family, degree)
    t = facet_tables(V, 3)
    cell, table = V.cell, embeds(dim)
    w, r = cell.get_facet_type().get_quadrature(3, DT)
    assert torch.equal(t["w"], w) and torch.equal(t["r"], r)
    assert t["xi"].shape == (len(table), w.shape[0], dim) and t["eta"].shape == (dim + 1, w.shape[0], dim)
    for c, loc in enumerate(table):
        xi, jac = embed(cell, loc, r)
        assert torch.equal(t["xi"][c], xi) and torch.equal(t["jac"][c], jac)
    # η of rank k, mapped by σ_p, is ξ of the embedding loc[a] = p[s[a]] (s: the ranks other than k)
    for k in range(dim + 1):
        s = [a for a in range(dim + 1) if a != k]
        for p in perms(dim):
            _close(to_mesh(cell, p, t["eta"][k]), t["xi"][table.index(tuple(p[a] for a in s))], 1e-15)
    # the family at ξ (mesh frame) or at η (sorted frame), nothing folded in
    points = t["xi"] if V.frame == "mesh" else t["eta"]
    value, deriv = tabulate_family(V, points.reshape(-1, dim))
    assert torch.equal(t["value"], value.reshape(points.shape[:2] + value.shape[1:]))
    assert torch.equal(t["deriv"], deriv.reshape(points.shape[:2] + deriv.shape[1:]))
    # Dσ, its determinant (the parity of p) and the unit outward normal of local facet m
    vertices = cell.points.to(DT)
    for code, p in enumerate(perms(dim)):
        parity = (-1) ** sum(p[i] > p[j] for i in range(dim + 1) for j in range(i + 1, dim + 1))
        assert t["perm_det"][code] == parity
        _close(t["perm_jac"][code], (vertices[list(p[1:])] - vertices[p[0]]).T, 0)
    for m in range(dim + 1):
        facet = vertices[[a for a in range(dim + 1) if a != m]]
        n = t["normal"][m]
        _close(n.norm(), torch.tensor(1.0, dtype=DT), 1e-15)
        _close((facet[1:] - facet[:1]) @ n, torch.zeros(dim - 1, dtype=DT), 1e-15)
        assert float(n @ (vertices[m] - facet[0])) < 0


# ----------------------------------------------------------------------------
# grouping
# ----------------------------------------------------------------------------
def test_grouping_paths():
    mesh = _mesh(3, seed=3)
    ent = mesh.entities
    V = FunctionSpace(mesh, "N1curl", 1)
    gen = torch.Generator().manual_seed(4)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    inner = ent.interior_facets
    shuffled = inner[torch.randperm(inner.shape[0], generator=gen)]
    tr = V.trace(shuffled, 2)
    for prefix in ("nodes_minus", "dofs_minus", "nodes_plus", "dofs_plus"):
        name, groups, reorder = tr._plans[prefix]
        assert reorder and len(groups) > 1
        assert f"_{prefix}_rows" not in tr._buffers and name in tr._buffers
    # the rows of chosen facets, read back through the plan
    pos = torch.tensor([4, 0, 4, 7])
    elements = mesh.elements()
    assert torch.equal(tr._rows("nodes_plus", pos), elements[ent.facet_cells[shuffled[pos], 1]])
    assert torch.equal(tr._rows("dofs_minus", pos), V.cell_dofs[ent.facet_cells[shuffled[pos], 0]])
    # the same facets ordered by their minus embedding: several groups, no reordering
    order = torch.argsort(ent.facet_embed[shuffled, 0], stable=True)
    ordered = V.trace(shuffled[order], 2)
    name, groups, reorder = ordered._plans["nodes_minus"]
    assert not reorder and len(groups) > 1 and name == "_nodes_minus_rows"
    _close(ordered.x, tr.x[order], 1e-15)
    _close(ordered.value(u, "minus"), tr.value(u, "minus")[order], 1e-15)
    _close(ordered.curl(u, "plus"), tr.curl(u, "plus")[order], 1e-15)
    # one embedding only: a single group
    codes = ent.facet_embed[inner, 0]
    same = inner[codes == torch.mode(codes).values]
    one = V.trace(same, 2)
    name, groups, reorder = one._plans["nodes_minus"]
    assert len(groups) == 1 and not reorder
    position = {int(f): i for i, f in enumerate(shuffled.tolist())}
    rows = torch.tensor([position[int(f)] for f in same])
    _close(one.x, tr.x[rows], 1e-15)
    _close(one.FxW, tr.FxW[rows], 1e-15)
    _close(one.value(u, "plus"), tr.value(u, "plus")[rows], 1e-15)
    # no facet: no group, the right trailing shapes, a graph for u
    empty = V.trace(torch.zeros(0, dtype=torch.long), 2)
    assert all(not empty._plans[p][1] for p in ("nodes_minus", "dofs_minus", "nodes_plus", "dofs_plus"))
    ug = u.clone().requires_grad_()
    empty.value(ug, "plus").sum().backward()
    assert ug.grad is not None
    assert empty._jacobians("plus").shape == (0, 1, 3, 3)


# ----------------------------------------------------------------------------
# geometry paths
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", ["RT", "N1curl", "DG"])
def test_affine_shortcut_against_the_general_path(dim, family):
    linear = _mesh(dim, order=1, seed=5)
    quadratic = _mesh(dim, order=2, seed=5)            # the same cells and corners, straight edges
    degree = 1
    V1, V2 = FunctionSpace(linear, family, degree), FunctionSpace(quadratic, family, degree)
    assert torch.equal(V1.cell_dofs, V2.cell_dofs)
    ent = linear.entities
    facets = torch.cat([ent.interior_facets, ent.boundary_facets])
    t1, t2 = V1.trace(facets, 3), V2.trace(facets, 3)
    assert t1._working()["dN"].shape[0] == 1 and t1._jacobians("minus").shape[1] == 1
    assert t2._working()["dN"].dim() == 4 and t2._jacobians("minus").shape[1] == t2.n_quadrature
    for name in ("x", "FxW", "normal", "orientation"):
        _close(getattr(t1, name), getattr(t2, name), 1e-13)
    u = torch.randn(V1.n_dofs, generator=torch.Generator().manual_seed(6), dtype=DT)
    _close(t1.value(u, "minus"), t2.value(u, "minus"), 1e-12)
    _close(getattr(t1, V1.derivative)(u, "minus"), getattr(t2, V2.derivative)(u, "minus"), 1e-12)
    b1, b2 = t1.basis("minus", torch.tensor([2, 1])), t2.basis("minus", torch.tensor([2, 1]))
    for key in b1:
        _close(b1[key], b2[key], 1e-12)


@pytest.mark.parametrize("family", ["N1curl", "DG"])
def test_subset_geometry_and_the_sorted_jacobian(family):
    mesh = _mesh(3, order=2, seed=7, curved=True)
    ent = mesh.entities
    V = FunctionSpace(mesh, family, 1)
    facets = torch.cat([ent.boundary_facets[:5], ent.interior_facets[:9]])
    tr = V.trace(facets, 2)
    pos = torch.tensor([5, 0, 5, 2, 13])
    sub = tr._map_geometry("minus", pos)                  # per-facet tables, the cache is not written
    assert not _cached(tr)
    full = tr._map_geometry("minus")
    assert "_geo_minus_det" in _cached(tr)
    for a, b in zip(sub, full):
        _close(a, b[pos], 1e-14)
    for a, b in zip(tr._map_geometry("minus", pos), full):   # now read from the cache
        assert torch.equal(a, b[pos])
    Jt = tr._jacobians("minus")
    K = geometry(Jt)
    if V.frame == "sorted":
        # J̃ = J_K Dσ: transposed Dσ^T Jt, det J̃ = det J_K det Dσ, J̃^{-T} = J_K^{-T} Dσ^{-T}
        t = facet_tables(V, 2)
        dsigma = t["perm_jac"][tr._minus_perm]
        _close(full.Jt, dsigma.transpose(-1, -2)[:, None] @ Jt, 1e-14)
        _close(full.det, K.det * t["perm_det"][tr._minus_perm][:, None], 1e-14)
        _close(full.K, K.K @ torch.linalg.inv(dsigma).transpose(-1, -2)[:, None], 1e-13)
    else:
        for a, b in zip(full, K):
            _close(a, b, 0)


def test_no_plus_side_with_boundary_facets():
    mesh = _mesh(2, order=2, seed=8, curved=True)
    ent = mesh.entities
    for family, degree in (("RT", 1), ("Lagrange", 2)):
        V = FunctionSpace(mesh, family, degree)
        tr = V.trace(torch.cat([ent.interior_facets, ent.boundary_facets[-1:]]), 2)
        assert not tr._has_plus
        assert "dofs_plus" not in tr._plans and "nodes_plus" not in tr._plans
        assert not [name for name, buffer in tr._buffers.items() if "plus" in name and buffer is not None]
        for name, buffer in tr._buffers.items():
            if buffer is not None and buffer.dtype == torch.long:
                assert bool((buffer >= 0).all()), name
        with pytest.raises(ValueError):
            tr.value(torch.zeros(V.n_dofs, dtype=DT), "plus")
        inner = V.trace(ent.interior_facets, 2)
        assert inner._has_plus and "dofs_plus" in inner._plans


# ----------------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------------
def test_cache_sharing_and_inference_mode():
    mesh = _mesh(3, order=1, seed=9)
    ent = mesh.entities
    u = torch.randn(ent.n_cell, dtype=DT, generator=torch.Generator().manual_seed(10))
    # mesh frame: the facet frame reuses (and caches) the minus-side map geometry
    dg = FunctionSpace(mesh, "DG", 0).trace(ent.interior_facets, 2)
    dg.FxW
    assert {"_geo_FxW", "_geo_normal", "_geo_orientation", "_geo_minus_det"} <= set(_cached(dg))
    assert "_geo_x" not in _cached(dg) and "_geo_plus_det" not in _cached(dg)
    dg.value(u, "plus")                                  # identity: values need no geometry
    assert "_geo_plus_det" not in _cached(dg)
    dg.grad(u, "plus")
    assert "_geo_plus_det" in _cached(dg)
    # sorted frame: the frame is derived from J̃, the geometry that maps the values
    V = FunctionSpace(mesh, "RT", 1)
    rt = V.trace(ent.interior_facets, 2)
    w = torch.randn(V.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(11))
    rt.basis("minus", torch.tensor([1, 0]))
    assert not _cached(rt)                               # a subset never writes the cache
    rt.normal
    assert set(_cached(rt)) == {"_geo_FxW", "_geo_normal", "_geo_orientation", "_geo_minus_Jt",
                                "_geo_minus_K", "_geo_minus_det"}
    calls = []
    jacobians = rt._jacobians
    rt._jacobians = lambda *args: calls.append(args) or jacobians(*args)
    rt.value(w, "minus"), rt.FxW, rt.div(w, "minus")
    assert not calls                                     # one Jacobian pass served the frame and the map
    rt.update_points(mesh.points.clone())
    assert not _cached(rt)
    rt.FxW, rt.value(w, "minus")
    assert len(calls) == 1
    del rt._jacobians
    rt.update_points(mesh.points.clone())
    with torch.inference_mode():
        rt.value(w, "plus"), rt.FxW, rt.x, rt.basis("plus")
        assert not _cached(rt)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", ["N1curl", "RT"])
def test_sorted_frame_derived_from_the_sorted_jacobian(dim, family):
    """FxW, normal, orientation from J̃ equal the formulas with J_K, Dι, N̂_out(m), det Dσ."""
    mesh = _mesh(dim, order=2, seed=12, curved=True)
    ent = mesh.entities
    V = FunctionSpace(mesh, family, 1)
    facets = torch.cat([ent.boundary_facets[:4], ent.interior_facets])
    tr = V.trace(facets, 3)
    t = facet_tables(V, 3)
    geo = geometry(tr._jacobians("minus"))                     # J_K, mesh frame
    tangents = torch.einsum("nia,nqij->nqaj", t["jac"][tr._minus_embed], geo.Jt)
    if dim == 2:
        measure = tangents[..., 0, :].norm(dim=-1)
    else:
        measure = torch.linalg.cross(tangents[..., 0, :], tangents[..., 1, :]).norm(dim=-1)
    _close(tr.FxW, t["w"] * measure, 1e-13)
    n = (geo.K @ t["normal"][tr._minus_local][:, None, :, None])[..., 0]
    _close(tr.normal, n / n.norm(dim=-1, keepdim=True), 1e-13)
    sign = torch.where(geo.det.sum(-1) < 0, -1.0, 1.0).to(DT)
    parity = torch.tensor([(-1.0) ** k for k in range(dim + 1)], dtype=DT)[tr._minus_sorted]
    assert torch.equal(tr.orientation, parity * t["perm_det"][tr._minus_perm] * sign)
    for k in range(dim + 1):                                  # Dι̃ = ∂η/∂r of the facet of rank k
        s = [a for a in range(dim + 1) if a != k]
        assert torch.equal(t["eta_jac"][k], embed(V.cell, s, t["r"])[1])


# ----------------------------------------------------------------------------
# construction cost, promotion, kinds of tensors under inference mode
# ----------------------------------------------------------------------------
def test_building_a_trace_copies_no_array_of_the_mesh(monkeypatch):
    mesh = _mesh(3, order=2, seed=13, curved=True)
    ent = mesh.entities
    sizes = {ent.n_cell, ent.n_facet, ent.n_edge, mesh.n_points}
    assert len(sizes) == 4
    spaces = [FunctionSpace(mesh, family, degree) for family, degree in (("N1curl", 1), ("Lagrange", 2), ("DG", 1))]
    for V in spaces:
        V.trace(ent.boundary_facets[:1], 2)                   # facet tables of the space, built once
    seen = []
    for method in ("cpu", "cuda", "to", "long", "clone", "double", "float"):
        original = getattr(torch.Tensor, method)

        def record(self, *args, _original=original, _method=method, **kwargs):
            if self.dim() and self.shape[0] in sizes:
                seen.append((_method, tuple(self.shape)))
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(torch.Tensor, method, record)
    facets = torch.stack([ent.boundary_facets[0], ent.interior_facets[3], ent.boundary_facets[-1]])
    for V in spaces:
        V.trace(facets, 2)
    assert not seen, seen


def test_contraction_promotes_the_gathered_dofs(monkeypatch):
    mesh = _mesh(3, order=1, seed=14)
    ent = mesh.entities
    V = FunctionSpace(mesh, "N1curl", 1)
    tr, ev = V.trace(ent.interior_facets[:5], 2), V.evaluator(2)
    u = torch.randn(3, V.n_dofs, generator=torch.Generator().manual_seed(15), dtype=torch.float32)
    reference = (tr.value(u.double(), "plus"), ev.curl(u.double()))
    seen = []
    original = torch.Tensor.to

    def record(self, *args, **kwargs):
        seen.append(tuple(self.shape))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", record)
    values = (tr.value(u, "plus"), ev.curl(u))
    monkeypatch.undo()
    assert not [shape for shape in seen if shape[-1:] == (V.n_dofs,)], seen
    for a, b in zip(values, reference):
        assert a.dtype == DT
        _close(a, b, 0)


def test_tensors_kept_under_inference_mode_keep_the_kind_of_their_source():
    mesh = _mesh(2, order=1, seed=16)
    mesh.points = mesh.points.T.contiguous().T              # ordinary, not contiguous: every buffer is a copy
    ent = mesh.entities
    V = FunctionSpace(mesh, "RT", 1)
    u = torch.randn(V.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(17))

    def kinds(module):
        return {name: b.is_inference() for name, b in module._buffers.items() if b is not None}

    with torch.inference_mode():
        tr, ev = V.trace(ent.interior_facets, 2), V.evaluator(2)
    for module in (tr, ev):
        assert not any(kinds(module).values()), kinds(module)
        module.update_points(mesh.points)
        with torch.inference_mode():
            module.update_points(mesh.points)                # a contiguous copy of ordinary points
            module.float()                                   # casts and moves under inference mode
            module.double()
            module.update_points(mesh.points)
        assert not any(kinds(module).values()), kinds(module)
        ug = u.clone().requires_grad_()
        value = module.value(ug, "minus") if module is tr else module.value(ug)
        value.sum().backward()
        assert ug.grad is not None
        p = mesh.points.detach().clone().requires_grad_()
        module.update_points(p)
        (module.FxW if module is tr else module.JxW).sum().backward()
        assert p.grad is not None
        # inference points stay inference tensors, also through the contiguous copy and a cast
        with torch.inference_mode():
            q = mesh.points.T.clone().T                      # an inference tensor, not contiguous
            assert q.is_inference() and not q.is_contiguous()
            module.update_points(q)
            assert module.points.is_inference() and module.points is not q
            module.float()
            assert module.points.is_inference()
        assert not any(b.is_inference() for name, b in module._buffers.items() if name != "points" and b is not None)
        module.double()
        assert module.points.is_inference()
        module.update_points(mesh.points)
        assert not module.points.is_inference()
