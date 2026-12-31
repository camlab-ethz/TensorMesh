"""White-box tests of :mod:`tensormesh.space` internals that the interface tests do not reach.

* :func:`~tensormesh.space.tables.fold_sorted`: the sorted-frame tables with
  ``Dσ`` folded in, mapped with the mesh Jacobian ``J_K``, equal the raw
  reference basis mapped with ``J̃ = J_K Dσ``, for every
  permutation and for the identity, covariant and contravariant mappings;
  ``σ`` and its inverse map the reference vertices as specified.
* The dual pull-backs that no shipped family uses, written here from their
  definitions with an independent P2 geometry map and its Jacobians by
  automatic differentiation: covariant face moments (both components, with
  their order and sign, from another incident cell than the one
  ``interpolate`` uses), and covariant and contravariant cell moments of
  families with a non-constant basis and non-constant weights on curved
  cells, where reading the dual points at ``r`` instead of ``σ_K(r)`` would
  be wrong; the values of those families at the quadrature points against
  the same independent maps.
* The grouping of the contraction by ``cell_perm``: cells already in
  permutation order (several groups, no reordering), a single group, zero
  cells (the empty result keeps the graph).
* The geometry cache and the cast and move semantics: kept for the same
  unmodified points, dropped after an in-place change (also of an inference
  tensor, which is never cached), never filled while the points require grad,
  under inference mode (where it is read) or by a chunked :meth:`basis`, and
  nothing built during a first use under inference mode blocks autograd
  later; every cast drops the cached geometry and the working tables instead
  of converting them, and leaves a contiguous real points buffer of its own.
* The dual cache does not alias the tensors a family returns.
* :func:`~tensormesh.space.tables.adjugate`, :func:`~tensormesh.space.tables.matvec`
  and the per-row path of :func:`~tensormesh.space.tables.jacobian` against
  dense linear algebra.
"""
import itertools

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.space import ElementFamily, FunctionSpace, register_family
from tensormesh.space.tables import (adjugate, cell_tables, geometry, geometry_tables, jacobian, matvec,
                                     permutation_jacobian, perms, push_derivative, push_value,
                                     reference_vertices, tabulate_family, to_mesh, to_sorted)

DT = torch.float64


def _close(a, b, tol=1e-12):
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _grid(dim, n):
    ids, pts, cells = {}, [], []
    if dim == 2:
        for j in range(n + 1):
            for i in range(n + 1):
                ids[i, j] = len(pts)
                pts.append((i / n, j / n))
        for j in range(n):
            for i in range(n):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
                cells += [[a, b, d], [a, d, c]]
    else:
        for k in range(n + 1):
            for j in range(n + 1):
                for i in range(n + 1):
                    ids[i, j, k] = len(pts)
                    pts.append((i / n, j / n, k / n))
        for k in range(n):
            for j in range(n):
                for i in range(n):
                    for axes in itertools.permutations(range(3)):
                        v = [i, j, k]
                        tet = [ids[tuple(v)]]
                        for ax in axes:
                            v[ax] += 1
                            tet.append(ids[tuple(v)])
                        cells.append(tet)
    return np.array(pts, dtype=float), np.array(cells, dtype=np.int64)


def _mesh(dim, order=1, n=2, seed=0, curved=False):
    """Shuffled cells, random local vertex orders, sheared; P2 nodes displaced if ``curved``."""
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


def _reference_points(dim, n, seed):
    gen = torch.Generator().manual_seed(seed)
    lam = torch.rand(n, dim + 1, generator=gen, dtype=DT)
    lam = lam / lam.sum(-1, keepdim=True)
    return lam[:, 1:]


def _random_jacobians(n, dim, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.eye(dim, dtype=DT) + 0.4 * torch.randn(n, dim, dim, generator=gen, dtype=DT)


def _field(x):
    """A smooth, non-polynomial vector field."""
    return torch.stack([torch.sin(x[..., 0] + 2 * x[..., -1]), 1 + x[..., 0] * x[..., 1],
                        torch.cos(x[..., 1])][:x.shape[-1]], -1)


# ----------------------------------------------------------------------------
# independent geometry: the P2 map of one cell and the sorted frame, from scratch
# ----------------------------------------------------------------------------
def _vertices(dim):
    return torch.cat([torch.zeros(1, dim, dtype=DT), torch.eye(dim, dtype=DT)])


def _lam(point):
    return torch.cat([1 - point.sum().reshape(1), point])


def _p2_map(mesh, K):
    """``ξ ↦ x`` of cell ``K`` of a P2 mesh: λ_a(2λ_a - 1) at the corners, 4 λ_p λ_q at the edges."""
    cell = Triangle if mesh.points.shape[1] == 2 else Tetrahedron
    slots, _ = cell.classify_nodes(2)
    edges = cell.edge.tolist()
    X = mesh.points[mesh.elements()[K]]

    def x(xi):
        lam = _lam(xi)
        terms = [lam[a] * (2 * lam[a] - 1) if kind == "vertex" else 4 * lam[edges[a][0]] * lam[edges[a][1]]
                 for kind, a, _ in slots]
        return torch.stack(terms) @ X
    return x


def _sorted_vertex_order(mesh, K):
    """``p[a]``: local index of the vertex of ``K`` with the ``a``-th smallest id."""
    dim = mesh.points.shape[1]
    corners = mesh.elements()[K, :dim + 1].tolist()
    return sorted(range(dim + 1), key=lambda i: corners[i])


def _sorted_map(mesh, K):
    """``η ↦ x = F_K(σ_K(η))`` with ``σ_K(v̂_a) = v̂_{p[a]}``."""
    dim = mesh.points.shape[1]
    vertices = _vertices(dim)[_sorted_vertex_order(mesh, K)]
    x = _p2_map(mesh, K)
    return lambda eta: x(_lam(eta) @ vertices)


def _jac(fun, point):
    return torch.autograd.functional.jacobian(fun, point)            # [D, d]: ∂x_i / ∂r_j


class _FaceMoments(ElementFamily):
    """Two covariant moments per face with different non-constant weights (interpolation only)."""

    name = "internal-face-moments"
    frame, mapping, value_shape, derivative = "sorted", "covariant", ("D",), "curl"

    def supports(self, cell, degree):
        return cell is Tetrahedron and degree == 0

    def dofs_per_entity(self, cell, degree):
        return (0, 0, 2, 0)

    def tabulate(self, cell, degree, points):                     # not used by interpolate
        return {"value": torch.zeros(points.shape[0], 8, 3, dtype=DT),
                "curl": torch.zeros(points.shape[0], 8, 3, dtype=DT)}

    def dual(self, cell, degree):
        w, r = Triangle.get_quadrature(6, DT)
        W = torch.zeros(2, w.shape[0], 2, dtype=DT)
        W[0, :, 0] = w * (1 + r[:, 0])
        W[1, :, 1] = w * (1 + 2 * r[:, 1])
        return [None, None, (r, W), None]


register_family(_FaceMoments(), replace=True)


def test_covariant_face_moments_from_the_definition():
    mesh = _mesh(3, order=2, curved=True, seed=21)
    ent = mesh.entities
    V = FunctionSpace(mesh, "internal-face-moments", 0)
    dofs = V.interpolate(_field)[V.entity_dofs(2)]                  # [n_face, 2]
    r, W = V.family.dual(Tetrahedron, 0)[2]
    vertices = _vertices(3)
    elements = mesh.elements()
    for f, face in enumerate(ent.faces.tolist()):
        # the incident cell with the highest index: interpolate reads the lowest
        K = max(c for c in range(ent.n_cell) if set(face) <= set(elements[c, :4].tolist()))
        loc = [elements[K, :4].tolist().index(v) for v in face]     # canonical vertex a -> local vertex
        x_of = _p2_map(mesh, K)

        def face_map(rr):
            return x_of(_lam(rr) @ vertices[loc])
        expected = torch.zeros(2, dtype=DT)
        for q in range(r.shape[0]):
            J_e = _jac(face_map, r[q])                              # [3, 2], column a = ∂x/∂r_a
            ghat = J_e.T @ _field(face_map(r[q]))                   # (∂x/∂r_1 · g, ∂x/∂r_2 · g)
            expected += W[:, q, :] @ ghat
        _close(dofs[f], expected, 1e-12)


class _CellMoments(ElementFamily):
    r"""A vector family with ``φ̂_(i,m) = λ_m(η) e_i`` and the moments ``∫ ĝ_i λ_m`` in the cell."""

    value_shape = ("D",)

    def __init__(self, mapping, frame):
        self.mapping, self.frame = mapping, frame
        self.derivative = "curl" if mapping == "covariant" else "div"
        self.name = f"internal-cell-moments-{mapping}-{frame}"

    def supports(self, cell, degree):
        return degree == 1

    def dofs_per_entity(self, cell, degree):
        return (0,) * cell.dim + (cell.dim * (cell.dim + 1),)

    def tabulate(self, cell, degree, points):
        dim, n = cell.dim, points.shape[0]
        lam = torch.cat([1 - points.sum(-1, keepdim=True), points], -1)            # [P, D + 1]
        grad = torch.cat([-torch.ones(1, dim, dtype=DT), torch.eye(dim, dtype=DT)])  # ∇λ_m
        eye = torch.eye(dim, dtype=DT)
        value = (lam[:, None, :, None] * eye[None, :, None, :]).reshape(n, -1, dim)  # index i * (D+1) + m
        if self.derivative == "div":                                                # div(λ_m e_i) = ∂_i λ_m
            deriv = grad.T.reshape(-1).expand(n, -1).clone()
        elif dim == 3:                                                              # curl(λ_m e_i) = ∇λ_m × e_i
            deriv = torch.stack([torch.linalg.cross(grad[m], eye[i]) for i in range(dim)
                                 for m in range(dim + 1)]).expand(n, -1, 3).clone()
        else:                                                                       # 2-D: ∂_x φ_y - ∂_y φ_x
            deriv = torch.tensor([(-grad[m, 1] if i == 0 else grad[m, 0]) for i in range(dim)
                                  for m in range(dim + 1)], dtype=DT).expand(n, -1).clone()
        return {"value": value, self.derivative: deriv}

    def dual(self, cell, degree):
        dim = cell.dim
        w, r = cell.get_quadrature(4, DT)
        lam = torch.cat([1 - r.sum(-1, keepdim=True), r], -1)
        W = torch.zeros(dim, dim + 1, w.shape[0], dim, dtype=DT)
        for i in range(dim):
            for m in range(dim + 1):
                W[i, m, :, i] = w * lam[:, m]
        return [None] * dim + [(r, W.reshape(dim * (dim + 1), w.shape[0], dim))]


def _pulled_back(mapping, J, g):
    if mapping == "covariant":
        return J.T @ g                                               # J̃^T g
    return torch.linalg.det(J) * torch.linalg.solve(J, g)           # det(J̃) J̃^{-1} g


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("mapping", ["covariant", "contravariant"])
@pytest.mark.parametrize("frame", ["sorted", "mesh"])
def test_cell_moments_from_the_definition(dim, mapping, frame):
    family = register_family(_CellMoments(mapping, frame), replace=True)
    mesh = _mesh(dim, order=2, curved=True, seed=30 + dim)
    ent = mesh.entities
    V = FunctionSpace(mesh, family.name, 1)
    cell = V.cell
    r, W = family.dual(cell, 1)[dim]
    u = V.interpolate(_field)
    ev = V.evaluator(3)
    w_q, xi_q = cell.get_quadrature(3, DT)
    value, deriv = ev.value(u), getattr(ev, V.derivative)(u)
    vertices = _vertices(dim)
    for K in range(ent.n_cell):
        if frame == "sorted":
            frame_map = _sorted_map(mesh, K)
            p = _sorted_vertex_order(mesh, K)
            eta_q = torch.stack([_lam(xi)[p[1:]] for xi in xi_q])    # σ_K^{-1}(ξ_q)
        else:
            frame_map, eta_q = _p2_map(mesh, K), xi_q
        # the functionals: ĝ(r_q) at x(σ_K(r_q)), with J̃ = ∂x/∂η by differentiation
        expected = torch.zeros(V.nb, dtype=DT)
        for q in range(r.shape[0]):
            J = _jac(frame_map, r[q])
            expected += (W[:, q, :] * _pulled_back(mapping, J, _field(frame_map(r[q])))).sum(-1)
        _close(u[V.cell_dofs[K]], expected, 1e-12)
        # the mapped basis at the quadrature points, the same maps
        coef = u[V.cell_dofs[K]].reshape(dim, dim + 1)              # [i, m]
        tab = family.tabulate(cell, 1, eta_q)
        for q in range(xi_q.shape[0]):
            J = _jac(frame_map, eta_q[q])
            ref = (coef * _lam(eta_q[q])[None, :]).sum(-1)          # Σ_m u_(i,m) λ_m: the reference field
            phys = torch.linalg.solve(J.T, ref) if mapping == "covariant" else J @ ref / torch.linalg.det(J)
            _close(value[K, q], phys, 1e-12)
            d_ref = (u[V.cell_dofs[K]][:, None] * tab[V.derivative][q].reshape(V.nb, -1)).sum(0)
            if mapping == "contravariant":
                d_phys = d_ref / torch.linalg.det(J)
            elif dim == 3:
                d_phys = J @ d_ref / torch.linalg.det(J)
            else:
                d_phys = d_ref / torch.linalg.det(J)
            _close(deriv[K, q].reshape(-1), d_phys.reshape(-1), 1e-12)


# ----------------------------------------------------------------------------
# table algebra
# ----------------------------------------------------------------------------
class _SortedScalar(ElementFamily):
    """A sorted-frame scalar family with monomial "basis" (P2): only for the table algebra."""

    name = "internal-sorted-scalar"
    frame = "sorted"
    mapping = "identity"
    value_shape = ()
    derivative = "grad"

    def supports(self, cell, degree):
        return degree == 2

    def dofs_per_entity(self, cell, degree):
        return (1, 1, 0) if cell.dim == 2 else (1, 1, 0, 0)

    def tabulate(self, cell, degree, points):
        exps = [e for e in itertools.product(range(3), repeat=cell.dim) if sum(e) <= 2]
        value = torch.stack([torch.prod(points ** torch.tensor(e, dtype=DT), -1) for e in exps], -1)
        grad = torch.zeros(points.shape[0], len(exps), cell.dim, dtype=DT)
        for m, e in enumerate(exps):
            for d in range(cell.dim):
                if e[d]:
                    lower = list(e)
                    lower[d] -= 1
                    grad[:, m, d] = e[d] * torch.prod(points ** torch.tensor(lower, dtype=DT), -1)
        return {"value": value, "grad": grad}

    def dual(self, cell, degree):
        raise NotImplementedError


register_family(_SortedScalar(), replace=True)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family,degree", [("N1curl", 1), ("RT", 1), ("internal-sorted-scalar", 2)])
def test_fold_sorted_equals_the_map_with_the_sorted_jacobian(dim, family, degree):
    V = FunctionSpace(_mesh(dim), family, degree)
    xi = _reference_points(dim, 7, seed=dim)
    value, deriv = cell_tables(V, xi)
    assert value.shape[0] == len(perms(dim)) == deriv.shape[0]
    geo_K = geometry(_random_jacobians(7, dim, seed=10 + dim))       # Jt_K at the points
    vertices = reference_vertices(V.cell)
    extra = 1 + V._grad_extra
    for code, p in enumerate(perms(dim)):
        _close(to_mesh(V.cell, p, vertices), vertices[list(p)], 0)    # σ(v̂_a) = v̂_{p[a]}
        _close(to_sorted(p, to_mesh(V.cell, p, xi)), xi)
        raw_value, raw_deriv = tabulate_family(V, to_sorted(p, xi))
        jac, inv, det = permutation_jacobian(V.cell, p)
        assert abs(abs(float(det)) - 1) == 0 and torch.equal(jac @ inv, torch.eye(dim, dtype=DT))
        geo_S = geometry(jac.T @ geo_K.Jt)                            # J̃ = J_K Dσ, stored transposed
        _close(push_value(V.mapping, value[code], geo_K, extra=1),
               push_value(V.mapping, raw_value, geo_S, extra=1))
        _close(push_derivative(V.derivative, deriv[code], geo_K, dim, extra=extra),
               push_derivative(V.derivative, raw_deriv, geo_S, dim, extra=extra))


# ----------------------------------------------------------------------------
# grouped contraction
# ----------------------------------------------------------------------------
def test_contraction_grouping_paths():
    mesh = _mesh(3, n=2, seed=8)
    V = FunctionSpace(mesh, "N1curl", 1)
    ev = V.evaluator(2)
    _, groups, reorder = ev._plans["cells"]
    assert reorder and len(groups) > 1
    gen = torch.Generator().manual_seed(9)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    # the same cells, sorted by permutation code: several groups and no reordering
    order = torch.argsort(mesh.entities.cell_perm, stable=True)
    ordered = Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=[("tetra", mesh.elements()[order].numpy())]))
    W = FunctionSpace(ordered, "N1curl", 1)
    assert W.n_dofs == V.n_dofs                     # entity ids depend on the vertex ids only
    ew = W.evaluator(2)
    _, groups, reorder = ew._plans["cells"]
    assert not reorder and len(groups) > 1
    for name in ("value", "curl"):
        _close(getattr(ew, name)(u), getattr(ev, name)(u)[order], 1e-13)
        basis = ew.basis()[name]
        coef = u[W.cell_dofs]
        _close(getattr(ew, name)(u), (coef[:, None, :, None] * basis).sum(2), 1e-13)
    # a single cell: one group
    single = Mesh(meshio.Mesh(points=np.array([[0, 0, 0], [1, 0.2, 0], [0, 1, 0.1], [0.3, 0, 1.0]]),
                              cells=[("tetra", np.array([[2, 0, 3, 1]]))]))
    S = FunctionSpace(single, "RT", 1)
    es = S.evaluator(3)
    _, groups, reorder = es._plans["cells"]
    assert len(groups) == 1 and not reorder
    us = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=DT)
    _close(es.value(us), (us[S.cell_dofs][:, None, :, None] * es.basis()["value"]).sum(2), 1e-14)
    # zero cells: no group at all, and the empty results keep the graph
    empty = Mesh(meshio.Mesh(points=np.zeros((3, 3)), cells=[("tetra", np.zeros((0, 4), dtype=np.int64))]))
    for family in ("N1curl", "RT", "DG", "Lagrange"):
        Z = FunctionSpace(empty, family, 1)
        ez = Z.evaluator(2)
        uz = torch.zeros(Z.n_dofs, dtype=DT, requires_grad=True)
        value, deriv = ez.value(uz), getattr(ez, Z.derivative)(uz)
        assert value.shape == (0, ez.n_quadrature) + Z.value_shape
        assert deriv.shape == (0, ez.n_quadrature) + Z.derivative_shape
        (value.sum() + deriv.sum()).backward()
        assert uz.grad is not None and uz.grad.shape == uz.shape
        assert ez.x.shape == (0, ez.n_quadrature, 3) and ez.JxW.shape == (0, ez.n_quadrature)


# ----------------------------------------------------------------------------
# geometry cache, casts and moves
# ----------------------------------------------------------------------------
def _cached(ev):
    """The geometry a read of ``ev`` is served from: the names in its memo of the tensors it holds now."""
    return set(ev._cached_geometry())


def _kept(ev):
    """The names of all geometry ``ev`` keeps, of whatever tensors (what a negative check must look at)."""
    return set(ev._memo.values)


def test_geometry_cache_rules():
    mesh = _mesh(2, seed=12)
    V = FunctionSpace(mesh, "RT", 1)
    ev = V.evaluator(2)
    p = mesh.points.clone()
    ev.update_points(p)
    jxw = ev.JxW.clone()
    assert {"JxW", "map"} <= _cached(ev)
    ev.update_points(p)                              # the same unmodified tensor keeps the cache
    assert "JxW" in _cached(ev)
    p.mul_(2.0)                                      # an in-place change is noticed on the next read
    _close(ev.JxW, 4 * jxw, 1e-14)
    q = p.clone().requires_grad_()
    ev.update_points(q)
    assert not _kept(ev)
    ev.JxW.sum().backward()
    assert not _kept(ev)                             # nothing cached while the points require grad
    ev.JxW.sum().backward()                          # so a second graph can be built and run
    with torch.no_grad():
        ev.JxW
    assert "JxW" in _cached(ev)                      # cached again without grad mode
    _close(ev.JxW, 4 * jxw, 1e-14)
    # a chunked basis() neither needs nor writes the full geometry
    ev.update_points(p.clone())
    assert not _kept(ev)
    part = ev.basis(torch.tensor([3, 0]))
    assert not _kept(ev)
    full = ev.basis()
    assert "map" in _cached(ev)
    for key in part:
        _close(part[key], full[key][torch.tensor([3, 0])], 1e-15)
    # inference tensors cannot be tracked: nothing is cached, in-place changes are seen
    with torch.inference_mode():
        r = mesh.points.clone()
        ev.update_points(r)
        j0 = ev.JxW.clone()
        assert not _kept(ev)
        r.mul_(2.0)
        _close(ev.JxW, 4 * j0, 1e-14)
    assert not _kept(ev)
    # a first use under inference mode leaves nothing that autograd cannot use afterwards
    W = FunctionSpace(mesh, "RT", 1)
    ew = W.evaluator(3)
    u = torch.randn(W.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(2))
    scale = torch.tensor(1.5, dtype=DT, requires_grad=True)
    with torch.inference_mode():
        ew.value(u), ew.div(u), ew.JxW
        W.interpolate(lambda x: x)
        assert not _kept(ew)
    ug = u.clone().requires_grad_()
    ((ew.value(ug) ** 2).sum(-1) * ew.JxW).sum().backward()
    assert ug.grad is not None and "JxW" in _cached(ew)
    jxw_cached = ew._memo.values["JxW"]
    with torch.inference_mode():
        assert ew.JxW is jxw_cached                  # read, not recomputed, under inference mode
    W.interpolate(lambda x: scale * x).sum().backward()
    assert scale.grad is not None


@pytest.mark.parametrize("cast", ["float", "double", "complex128", "complex64", "half-then-double"])
def test_casts_drop_derived_state(cast):
    mesh = _mesh(3, order=2, curved=True, seed=13)
    V = FunctionSpace(mesh, "N1curl", 1)
    ev = V.evaluator(2)
    u = torch.randn(V.n_dofs, dtype=DT, generator=torch.Generator().manual_seed(1))
    ev.value(u), ev.x, ev.JxW
    assert {"x", "JxW", "map"} <= _cached(ev) and ev._work
    mesh.points.mul_(1.5)                            # in place on the held tensor, then a cast
    if cast == "half-then-double":
        ev.float()
        ev.JxW                                       # cached in float32
        assert "JxW" in _cached(ev)
        ev.double()
    else:
        ev.to({"float": torch.float32, "double": torch.float64, "complex128": torch.complex128,
               "complex64": torch.complex64}[cast])
    assert not _kept(ev) and not ev._work            # dropped, never converted
    points = ev.points
    assert not points.is_complex() and points.is_contiguous() and points._base is None
    assert all(not b.is_complex() for b in ev.buffers())
    fresh = V.evaluator(2)
    fresh.update_points(points.detach().double().clone())
    tol = 1e-13 if points.dtype == DT else 2e-5
    _close(ev.JxW.double(), fresh.JxW, tol)
    _close(ev.x.double(), fresh.x, tol)
    _close(ev.value(u).double(), fresh.value(u), tol)
    _close(ev.curl(u).double(), fresh.curl(u), tol)


def test_exact_points_give_exact_geometry_after_double():
    pts = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
    mesh = Mesh(meshio.Mesh(points=pts, cells=[("triangle", np.array([[0, 1, 2]]))]))
    ev = FunctionSpace(mesh, "RT", 1).evaluator(2)
    assert ev.JxW.dtype == torch.float32
    ev.double()
    assert torch.equal(ev.JxW, torch.full((1, 3), 1.0 / 6.0, dtype=DT))


class _OwnedDual(ElementFamily):
    """A DG0-like family whose dual returns tensors it keeps."""

    name = "internal-owned-dual"
    frame, mapping, value_shape, derivative = "mesh", "identity", (), "grad"

    def __init__(self):
        self.points = torch.full((1, 2), 1.0 / 3.0, dtype=DT)
        self.weights = torch.ones(1, 1, dtype=DT)

    def supports(self, cell, degree):
        return cell is Triangle and degree == 0

    def dofs_per_entity(self, cell, degree):
        return (0, 0, 1)

    def tabulate(self, cell, degree, points):
        n = points.shape[0]
        return {"value": torch.ones(n, 1, dtype=DT), "grad": torch.zeros(n, 1, 2, dtype=DT)}

    def dual(self, cell, degree):
        return [None, None, (self.points, self.weights)]


def test_dual_cache_does_not_alias_the_family():
    family = register_family(_OwnedDual(), replace=True)
    V = FunctionSpace(_mesh(2, seed=14), family.name, 0)
    a = V.interpolate(lambda x: x[:, 0] + 2 * x[:, 1])
    points, weights = V._dual()[2]
    assert points.data_ptr() != family.points.data_ptr()
    assert weights.data_ptr() != family.weights.data_ptr()
    family.points.zero_()
    family.weights.mul_(5.0)
    _close(V.interpolate(lambda x: x[:, 0] + 2 * x[:, 1]), a, 0)


# ----------------------------------------------------------------------------
# small linear algebra
# ----------------------------------------------------------------------------
def test_adjugate_matvec_and_jacobian():
    gen = torch.Generator().manual_seed(11)
    for dim in (2, 3):
        A = torch.randn(5, 4, dim, dim, generator=gen, dtype=DT)
        adj, det = adjugate(A)
        _close(det, torch.linalg.det(A))
        _close(A @ adj, det[..., None, None] * torch.eye(dim, dtype=DT))
        v = torch.complex(torch.randn(3, 5, 4, 7, dim, generator=gen, dtype=DT),
                          torch.randn(3, 5, 4, 7, dim, generator=gen, dtype=DT))
        expected = torch.einsum("abij,nabkj->nabki", A.to(v.dtype), v)
        _close(matvec(A, v, extra=1), expected)
        # one table for all rows, and one table per row
        cell = Triangle if dim == 2 else Tetrahedron
        coords = torch.randn(6, len(cell.get_basis(2)), dim, generator=gen, dtype=DT)
        xi = _reference_points(dim, 4, seed=dim)
        _, dN = geometry_tables(cell, 2, xi)
        shared = jacobian(coords, dN)
        per_row = jacobian(coords, dN.expand(6, *dN.shape))
        _close(per_row, shared, 1e-14)
        for e in range(6):
            _close(shared[e], torch.einsum("qib,bj->qij", dN, coords[e]), 1e-14)
    with pytest.raises(ValueError):
        adjugate(torch.eye(4, dtype=DT))
    with pytest.raises(ValueError):
        geometry(torch.zeros(2, 3, 3, dtype=DT))
