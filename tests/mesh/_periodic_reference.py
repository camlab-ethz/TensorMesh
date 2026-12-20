"""Reference machinery of the periodic-topology tests, written independently of the implementation.

Nothing in this module calls ``Mesh.identify_points``,
``Mesh.make_periodic``, ``Mesh.periodic_image`` or reads ``mesh.entities``: every expected value is
computed here by brute force from the raw connectivity, the coordinates the tests chose and the
representative map the tests derive themselves (grid indices, or my own quadratic matcher). The guard
below only records whether the feature exists, so that the self-tests of this module
(``test_reference_*`` in the test files) run before the feature does.

Contents
--------
* Guards: ``needs_periodic`` (skips every feature test while ``tensormesh.Mesh`` has no
  ``make_periodic``), ``needs_cuda``.
* Conventions: ``PERMS``, ``EMBEDS``, local entity tables, reference vertices and the
  outward normals of the reference facets.
* Meshes from connectivity (``build``): structured grids of triangles / Kuhn tetrahedra, orders 1 to 3,
  shared higher-order nodes, cells shuffled, local vertex orders permuted, point ids relabelled at random,
  a smooth warp applied to every node (curved glued facets that stay translates of each other when the
  warp commutes with the translations, and curved interior nodes), unused points, swapped edge nodes.
  Hand-made meshes for each validity check, the geometric checks and the warning about unglued facets.
* Classes: union-find, the identification from grid indices, the representative map (smallest id).
* ``Quotient``: every array of the quotient's entities by brute force over the cells, with representatives, plus
  ``periodic_facets`` and the raw corners of each side of each facet in the canonical frame.
* ``check_flags``: the validity checks of an identification evaluated one by one, by brute force (not with the
  tensor algorithms of the library), to verify each construction trips exactly the intended check. Its keys:
  ``C0``, a class holds corner points only or none; ``P1``, no cell has two corners in one class; ``P2``, the
  neighbours of a point lie in distinct classes; ``P3``, a facet has at most two cells; ``P3b``, no two cells
  have the same corner classes; ``T4a`` and ``T4b``, the corners and the edges of a class are connected through
  glued facets.
* The matcher of ``make_periodic`` by brute force (quadratic, exact float64 predicate) and the expected
  outcome of ``make_periodic`` (pairs, or which error), G1 (slot positions at the order-m lattice, the
  midrange shift, the outward normals) and G2 (the two-sided rule and, for comparison, a one-sided
  rule).
* My own geometry map of orders 1 to 3 (nodal basis on ``Element.get_basis`` nodes, my Vandermonde),
  facet points, measures and outward normals on either side of a facet from that side's own nodes.
"""
import itertools
import math
import os
from collections import defaultdict

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Line, Tetrahedron, Triangle

DT = torch.float64

# ======================================================================================
# guards
# ======================================================================================
HAVE_PERIODIC = hasattr(Mesh, "make_periodic")
NOT_YET = "feature not implemented yet: tensormesh.Mesh has no make_periodic (periodic topology)"
needs_periodic = pytest.mark.skipif(not HAVE_PERIODIC, reason=NOT_YET)
HAVE_CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not HAVE_CUDA, reason="needs CUDA")

ELEMENT_TYPE = {(2, 1): "triangle", (2, 2): "triangle6", (2, 3): "triangle10",
                (3, 1): "tetra", (3, 2): "tetra10", (3, 3): "tetra20"}

#: the cell types the two quotient tests compare, in the attribute names of MeshEntities
INT_NAMES = ["dim", "n_vertex", "n_edge", "n_face", "n_facet", "n_cell"]
ARRAY_NAMES = ["vertices", "vertex_g2l", "edges", "faces", "cell_edges", "cell_faces", "face_edges",
               "cell_perm", "edge_cell", "edge_local", "facets", "cell_facets", "facet_cells", "facet_local",
               "facet_embed", "facet_sorted_local", "interior_facets", "boundary_facets", "periodic_facets"]


# ======================================================================================
# conventions
# ======================================================================================
def perms(D):
    return list(itertools.permutations(range(D + 1)))


def embeds(D):
    return list(itertools.permutations(range(D + 1), D))


def cell_class(D):
    return Triangle if D == 2 else Tetrahedron


def facet_class(D):
    return Line if D == 2 else Triangle


def local_edges(D):
    return [tuple(int(v) for v in e) for e in cell_class(D).edge.tolist()]


def local_faces(D):
    return [tuple(int(v) for v in f) for f in Tetrahedron.face] if D == 3 else []


def local_facets(D):
    """Local facet m is opposite local vertex m (Element.edge in 2-D, Element.face in 3-D)."""
    return local_edges(D) if D == 2 else local_faces(D)


def ref_vertices(D):
    return torch.cat([torch.zeros(1, D, dtype=DT), torch.eye(D, dtype=DT)])


def bary(xi):
    return torch.cat([1 - xi.sum(-1, keepdim=True), xi], -1)


def ref_outward_normals(D):
    """[D + 1, D]: the unit outward normal of the reference facet opposite vertex m."""
    n = torch.zeros(D + 1, D, dtype=DT)
    n[0] = 1.0 / math.sqrt(D)
    for m in range(1, D + 1):
        n[m, m - 1] = -1.0
    return n


def facet_rule(D, order):
    """(w [Qf], r [Qf, D - 1]): the facet rule of a trace of quadrature order ``order`` (the
    get_quadrature of the facet element), in the canonical parameters of a facet."""
    w, r = facet_class(D).get_quadrature(order, DT)
    return w.detach().clone(), r.detach().clone().reshape(-1, D - 1)


def simplex_lattice(d, m):
    """The equispaced points of order m of the reference d-simplex, [n, d] (any fixed order)."""
    pts = []
    for alpha in itertools.product(range(m + 1), repeat=d):
        if sum(alpha) <= m:
            pts.append([a / m for a in alpha])
    return torch.tensor(pts, dtype=DT).reshape(-1, d)


# ======================================================================================
# my own geometry map (orders 1 to 3), nodal on Element.get_basis(order)
# ======================================================================================
def _exponents(D, k):
    return [e for t in range(k + 1) for e in itertools.product(range(t + 1), repeat=D) if sum(e) == t]


def _monomials(x, exps):
    N, D = x.shape
    vals, grads = [], []
    for e in exps:
        v = torch.ones(N, dtype=x.dtype)
        for d, k in enumerate(e):
            if k:
                v = v * x[:, d] ** k
        vals.append(v)
        g = []
        for d in range(D):
            if e[d] == 0:
                g.append(torch.zeros(N, dtype=x.dtype))
                continue
            w = torch.full((N,), float(e[d]), dtype=x.dtype)
            if e[d] > 1:
                w = w * x[:, d] ** (e[d] - 1)
            for dd, k in enumerate(e):
                if dd != d and k:
                    w = w * x[:, dd] ** k
            g.append(w)
        grads.append(torch.stack(g, -1))
    return torch.stack(vals, 1), torch.stack(grads, 1)


class GeometryMap:
    """F_K of order 1 to 3: x(xi) = sum_b N_b(xi) X_b with my nodal basis at the rows of
    Element.get_basis(order) (inverse monomial Vandermonde in float64). J[c, p, i, j] = dx_i / dxi_j."""

    _cache = {}

    def __init__(self, D, order):
        self.D, self.order = D, order
        key = (D, order)
        if key not in GeometryMap._cache:
            nodes = cell_class(D).get_basis(order, DT).detach().clone().to(DT)
            exps = _exponents(D, order)
            V, _ = _monomials(nodes, exps)
            GeometryMap._cache[key] = (nodes, exps, torch.linalg.inv(V))
        self.nodes, self.exps, self.coef = GeometryMap._cache[key]

    def shape(self, xi):
        """N [P, nb], dN [P, nb, D] at reference points xi [P, D]."""
        v, g = _monomials(xi.to(DT), self.exps)
        return v @ self.coef, torch.einsum("pmd,mn->pnd", g, self.coef)

    def map(self, X, xi):
        """X [C, nb, D] node coordinates; xi [P, D] (shared) or [C, P, D] -> x [C, P, D], J [C, P, D, D]."""
        X = X.to(DT)
        xi = xi.to(DT)
        if xi.dim() == 2:
            N, dN = self.shape(xi)
            return torch.einsum("pn,cnd->cpd", N, X), torch.einsum("pnj,cni->cpij", dN, X)
        C, P = xi.shape[:2]
        N, dN = self.shape(xi.reshape(-1, self.D))
        nb = N.shape[1]
        N, dN = N.reshape(C, P, nb), dN.reshape(C, P, nb, self.D)
        return torch.einsum("cpn,cnd->cpd", N, X), torch.einsum("cpnj,cni->cpij", dN, X)


# ======================================================================================
# meshes from connectivity
# ======================================================================================
class Built:
    """A mesh built from connectivity, with what the tests know about it.

    ``points`` [n, D] float64 numpy, ``cells`` [E, nb] numpy (TensorMesh node order), ``pid[v]`` the point
    id of the v-th corner of the construction (before relabelling), ``index[v]`` its grid index (or None),
    ``D``, ``order``, ``element_type``, ``mesh``."""

    def __init__(self, mesh, points, cells, pid, index, D, order):
        self.mesh, self.points, self.cells = mesh, points, cells
        self.pid, self.index, self.D, self.order = pid, index, D, order
        self.element_type = ELEMENT_TYPE[D, order]

    @property
    def n_points(self):
        return self.points.shape[0]

    @property
    def corners(self):
        """[E, D + 1] numpy raw corner ids in the cells' local order."""
        return self.cells[:, :self.D + 1]


def grid(D, n, lengths=None, origin=None, diagonal="alternate"):
    """Corner coordinates [V, D], cells (corner ids, lists) and grid indices of a structured grid of
    n_1 x ... x n_D boxes: two triangles per square ('alternate' or 'uniform' diagonals) or six Kuhn
    tetrahedra per cube (the chains from the lowest to the highest corner)."""
    n = tuple(int(v) for v in n)
    lengths = tuple(float(v) for v in (lengths if lengths is not None else n))
    origin = tuple(float(v) for v in (origin if origin is not None else (0.0,) * D))
    ids, coords, index = {}, [], []
    for idx in itertools.product(*[range(m + 1) for m in n]):
        ids[idx] = len(coords)
        coords.append([origin[d] + lengths[d] * idx[d] / n[d] for d in range(D)])
        index.append(idx)
    cells = []
    if D == 2:
        nx, ny = n
        for i in range(nx):
            for j in range(ny):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
                if diagonal == "uniform" or (i + j) % 2 == 0:
                    cells += [[a, b, d], [a, d, c]]
                else:
                    cells += [[a, b, c], [b, d, c]]
    else:
        for base in itertools.product(*[range(m) for m in n]):
            for axes in itertools.permutations(range(3)):
                v = list(base)
                tet = [ids[tuple(v)]]
                for ax in axes:
                    v[ax] += 1
                    tet.append(ids[tuple(v)])
                cells.append(tet)
    return np.array(coords, dtype=np.float64), cells, index


def build(D, order, coords, cells, seed=None, warp=None, dtype=np.float64, unused=0, index=None,
          shuffle_points=True, shuffle_cells=True, permute_local=True, extra_blocks=()):
    """A Mesh of order 1 to 3 from corner coordinates and corner cells.

    Higher-order nodes are placed on the straight cell at the reference nodes of Element.get_basis and
    shared by their edge (key: the two corner ids and the position from the lower id), face (3-D, order
    3: one node per face) or cell; ``warp(points) -> points`` (numpy [N, D]) then moves every node.
    With a ``seed``: cells shuffled, local corner orders permuted at random (higher-order nodes follow),
    all point ids relabelled at random. ``unused`` points (used by no cell) are appended at (9, ..., 9)."""
    assert order in (1, 2, 3)
    rng = np.random.default_rng(seed) if seed is not None else None
    coords = np.asarray(coords, dtype=np.float64)
    cells = [list(int(v) for v in c) for c in cells]
    if rng is not None and shuffle_cells:
        cells = [cells[i] for i in rng.permutation(len(cells))]
    if rng is not None and permute_local:
        cells = [[c[i] for i in rng.permutation(D + 1)] for c in cells]
    V = len(coords)
    positions = [coords[v] for v in range(V)]
    element = cell_class(D)
    edges = local_edges(D)
    rows = []
    if order == 1:
        rows = [list(c) for c in cells]
    else:
        ref = element.get_basis(order, DT).numpy()
        slots, _ = element.classify_nodes(order)
        shared = {}
        for K, c in enumerate(cells):
            Xc = coords[c]
            row = []
            for s, (kind, a, j) in enumerate(slots):
                if kind == "vertex":
                    row.append(c[a])
                    continue
                lam = np.concatenate([[1.0 - ref[s].sum()], ref[s]])
                pos = lam @ Xc
                if kind == "edge":
                    ga, gb = c[edges[a][0]], c[edges[a][1]]
                    k = j if ga < gb else order - j
                    key = ("edge", min(ga, gb), max(ga, gb), k)
                elif D == 3:
                    zero = [i for i in range(4) if abs(lam[i]) < 1e-12]
                    assert len(zero) == 1 and order == 3, "only the face nodes of tetra20 are supported"
                    key = ("face",) + tuple(sorted(c[i] for i in range(4) if i != zero[0]))
                else:
                    key = ("cell", K, s)
                if key not in shared:
                    shared[key] = len(positions)
                    positions.append(pos)
                row.append(shared[key])
            rows.append(row)
    for _ in range(unused):
        positions.append(np.full(D, 9.0))
    points = np.array(positions, dtype=np.float64).reshape(-1, D)
    if warp is not None:
        points = np.asarray(warp(points), dtype=np.float64)
    rows = np.array(rows, dtype=np.int64).reshape(len(rows), -1)
    n_total = points.shape[0]
    relabel = rng.permutation(n_total) if (rng is not None and shuffle_points) else np.arange(n_total)
    new_points = np.empty_like(points)
    new_points[relabel] = points
    rows = relabel[rows] if rows.size else rows
    pid = relabel[:V]
    blocks = [(ELEMENT_TYPE[D, order], rows)]
    for kind, conn in extra_blocks:
        blocks.append((kind, relabel[np.asarray(conn, dtype=np.int64)]))
    mesh = Mesh(meshio.Mesh(points=new_points.astype(dtype), cells=blocks))
    return Built(mesh, new_points, rows, pid, index, D, order)


def remesh(built, cells=None, points=None, dtype=None):
    """A new Mesh with the same (or the given) connectivity and points; the cells must keep their order."""
    cells = built.cells if cells is None else np.asarray(cells, dtype=np.int64)
    points = built.points if points is None else np.asarray(points, dtype=np.float64)
    dtype = np.float64 if dtype is None else dtype
    mesh = Mesh(meshio.Mesh(points=points.astype(dtype), cells=[(built.element_type, cells)]))
    return Built(mesh, points, cells, built.pid, built.index, built.D, built.order)


def box(D, n, order=1, periodic_lengths=None, seed=0, warp=None, dtype=np.float64, origin=None, lengths=None,
        diagonal="alternate", unused=0):
    """A structured box (grid + build) with its grid indices."""
    coords, cells, index = grid(D, n, lengths=lengths, origin=origin, diagonal=diagonal)
    return build(D, order, coords, cells, seed=seed, warp=warp, dtype=dtype, index=index, unused=unused)


# ======================================================================================
# classes
# ======================================================================================
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, a):
        root = a
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[a] != root:
            self.parent[a], a = root, self.parent[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def rep_from_pairs(n_points, pairs):
    """The representative (smallest id of its class) of every point, classes generated by ``pairs``."""
    uf = UnionFind(n_points)
    for a, b in pairs:
        uf.union(int(a), int(b))
    return np.array([uf.find(i) for i in range(n_points)], dtype=np.int64)


def rep_from_image(image):
    """Classes generated by the edges i -- image[i]."""
    image = np.asarray(image, dtype=np.int64)
    return rep_from_pairs(len(image), [(i, int(j)) for i, j in enumerate(image) if i != j])


def merge_reps(*reps):
    n = len(reps[0])
    pairs = []
    for r in reps:
        pairs += [(i, int(r[i])) for i in range(n) if r[i] != i]
    return rep_from_pairs(n, pairs)


def grid_rep(built, n, periodic):
    """The identification of a structured box from grid indices: corners with grid index i ~ i mod n in
    the periodic directions; every other point (higher-order nodes, unused points) a singleton."""
    classes = defaultdict(list)
    for v, idx in enumerate(built.index):
        key = tuple(idx[d] % n[d] if d in periodic else idx[d] for d in range(built.D))
        classes[key].append(int(built.pid[v]))
    pairs = [(members[0], m) for members in classes.values() for m in members[1:]]
    return rep_from_pairs(built.n_points, pairs)


def class_sizes(rep, points=None):
    sizes = defaultdict(int)
    idx = range(len(rep)) if points is None else points
    for i in idx:
        sizes[int(rep[i])] += 1
    return sizes


# ======================================================================================
# the quotient entities by brute force
# ======================================================================================
class Quotient:
    """Every array of the quotient's entities by brute force over the cells.

    ``corners``: per cell the raw corner ids in the cell's own local order; ``rep`` [n_points] the
    representative of every point (identity without identification). Attributes carry the names of
    MeshEntities; in addition ``facet_raw[f][s]`` (the raw corners of side s of facet f read in the
    canonical frame), ``facet_loc[f][s]`` (EMBEDS tuple), ``edge_raw[e]`` (raw corners of the edge in its
    first cell, canonical order)."""

    def __init__(self, corners, rep, n_points, D):
        nv = D + 1
        corners = [tuple(int(v) for v in c[:nv]) for c in np.asarray(corners).tolist()]
        rep = [int(v) for v in rep]
        rc = [tuple(rep[v] for v in c) for c in corners]
        assert all(len(set(c)) == nv for c in rc), "a cell has two corners in one class"
        self.D, self.corners, self.rep, self.rc = D, corners, rep, rc
        PERM, EMB = perms(D), embeds(D)
        ledges, lfaces = local_edges(D), local_faces(D)
        lfacets = ledges if D == 2 else lfaces

        def key(K, local):
            return tuple(sorted(rc[K][i] for i in local))

        vertices = sorted({v for c in rc for v in c})
        vid = {v: i for i, v in enumerate(vertices)}
        vertex_g2l = [-1] * n_points
        for c in corners:
            for p in c:
                vertex_g2l[p] = vid[rep[p]]
        edges = sorted({key(K, e) for K in range(len(corners)) for e in ledges})
        edge_id = {e: i for i, e in enumerate(edges)}
        cell_edges = [[edge_id[key(K, e)] for e in ledges] for K in range(len(corners))]
        faces = cell_faces = face_edges = None
        face_id = None
        if D == 3:
            faces = sorted({key(K, f) for K in range(len(corners)) for f in lfaces})
            face_id = {f: i for i, f in enumerate(faces)}
            cell_faces = [[face_id[key(K, f)] for f in lfaces] for K in range(len(corners))]
            face_edges = [[edge_id[(b, c)], edge_id[(a, c)], edge_id[(a, b)]] for a, b, c in faces]
        cell_perm = [PERM.index(tuple(sorted(range(nv), key=lambda i: rc[K][i]))) for K in range(len(corners))]
        incident = defaultdict(list)
        for K, row in enumerate(cell_edges):
            for m, e in enumerate(row):
                incident[e].append((K, m))
        edge_cell = [min(incident[e])[0] for e in range(len(edges))]
        edge_local = [min(incident[e])[1] for e in range(len(edges))]
        facets = edges if D == 2 else faces
        facet_id = edge_id if D == 2 else face_id
        cells_of = defaultdict(list)
        for K in range(len(corners)):
            for m, local in enumerate(lfacets):
                cells_of[facet_id[key(K, local)]].append((K, m))
        fc, fl, fe, fs = [], [], [], []
        self.facet_raw, self.facet_loc, self.facet_count = [], [], []
        for f, verts in enumerate(facets):
            occ = sorted(cells_of[f])
            self.facet_count.append(len(occ))
            rows = [[-1, -1], [-1, -1], [-1, -1], [-1, -1]]
            raws, locs = [], []
            for s, (K, m) in enumerate(occ[:2]):
                c = rc[K]
                loc = tuple(c.index(v) for v in verts)
                rows[0][s], rows[1][s] = K, m
                rows[2][s] = EMB.index(loc)
                rows[3][s] = sorted(c).index(c[m])
                raws.append(tuple(corners[K][i] for i in loc))
                locs.append(loc)
            for out, row in zip((fc, fl, fe, fs), rows):
                out.append(row)
            self.facet_raw.append(raws)
            self.facet_loc.append(locs)
        assert max(self.facet_count, default=0) <= 2, "a facet with more than two cells"
        interior = [f for f in range(len(facets)) if fc[f][1] != -1]
        boundary = [f for f in range(len(facets)) if fc[f][1] == -1]
        periodic = [f for f in interior if self.facet_raw[f][0] != self.facet_raw[f][1]]
        self.edge_raw = []
        for e in range(len(edges)):
            K, m = edge_cell[e], edge_local[e]
            a, b = ledges[m]
            pa, pb = corners[K][a], corners[K][b]
            self.edge_raw.append((pa, pb) if rep[pa] < rep[pb] else (pb, pa))

        def t(x, *shape):
            return torch.tensor(x, dtype=torch.long).reshape(*shape)

        E = len(corners)
        self.dim, self.n_cell = D, E
        self.n_vertex, self.n_edge = len(vertices), len(edges)
        self.n_face = 0 if D == 2 else len(faces)
        self.n_facet = len(facets)
        self.vertices = t(vertices, -1)
        self.vertex_g2l = t(vertex_g2l, n_points)
        self.edges = t(edges, len(edges), 2)
        self.faces = None if D == 2 else t(faces, len(faces), 3)
        self.cell_edges = t(cell_edges, E, len(ledges))
        self.cell_faces = None if D == 2 else t(cell_faces, E, 4)
        self.face_edges = None if D == 2 else t(face_edges, len(faces), 3)
        self.cell_perm = t(cell_perm, E)
        self.edge_cell = t(edge_cell, len(edges))
        self.edge_local = t(edge_local, len(edges))
        self.facets = self.edges if D == 2 else self.faces
        self.cell_facets = self.cell_edges if D == 2 else self.cell_faces
        self.facet_cells = t(fc, len(facets), 2)
        self.facet_local = t(fl, len(facets), 2)
        self.facet_embed = t(fe, len(facets), 2)
        self.facet_sorted_local = t(fs, len(facets), 2)
        self.interior_facets = t(interior, -1)
        self.boundary_facets = t(boundary, -1)
        self.periodic_facets = t(periodic, -1)
        self.facet_id = facet_id
        self.edge_id = edge_id
        self.face_id = face_id

    def euler(self):
        if self.dim == 2:
            return self.n_vertex - self.n_edge + self.n_cell
        return self.n_vertex - self.n_edge + self.n_face - self.n_cell


def quotient_of(built, rep=None):
    rep = np.arange(built.n_points) if rep is None else rep
    return Quotient(built.corners, rep, built.n_points, built.D)


# ======================================================================================
# the validity checks, one by one, by brute force
# ======================================================================================
CHECKS = ["C0", "P1", "P2", "P3", "P3b", "T4a", "T4b"]


def check_flags(corners, rep, n_points, D):
    """{check: True (passes) / False (fails) / None (not evaluable: a previous structural failure)}."""
    nv = D + 1
    corners = [tuple(int(v) for v in c[:nv]) for c in np.asarray(corners).tolist()]
    rep = [int(v) for v in rep]
    out = {}
    corner_set = {p for c in corners for p in c}
    members = defaultdict(set)
    for p in range(n_points):
        members[rep[p]].add(p)
    out["C0"] = all((m <= corner_set) or not (m & corner_set) for m in members.values())
    rc = [tuple(rep[p] for p in c) for c in corners]
    out["P1"] = all(len(set(c)) == nv for c in rc)
    neighbours = defaultdict(set)
    for c in corners:
        for a in c:
            for b in c:
                if a != b:
                    neighbours[a].add(b)
    out["P2"] = all(len({rep[b] for b in nb}) == len(nb) for nb in neighbours.values())
    if not out["P1"]:
        out.update(P3=None, P3b=None, T4a=None, T4b=None)
        return out
    lfacets = local_facets(D)
    count = defaultdict(int)
    for c in rc:
        for local in lfacets:
            count[tuple(sorted(c[i] for i in local))] += 1
    out["P3"] = max(count.values()) <= 2
    out["P3b"] = len({tuple(sorted(c)) for c in rc}) == len(rc)
    if not out["P3"]:
        out.update(T4a=None, T4b=None)
        return out
    Q = Quotient(corners, rep, n_points, D)
    uf = UnionFind(n_points)
    glued_edges = []
    for f in Q.periodic_facets.tolist():
        raw_m, raw_p = Q.facet_raw[f]
        for a in range(D):
            uf.union(raw_m[a], raw_p[a])
        if D == 3:
            for a, b in ((0, 1), (0, 2), (1, 2)):
                glued_edges.append((tuple(sorted((raw_m[a], raw_m[b]))), tuple(sorted((raw_p[a], raw_p[b])))))
    roots = {uf.find(p) for p in corner_set}
    out["T4a"] = len(roots) == Q.n_vertex
    if D == 3:
        raw_edges = sorted({tuple(sorted((c[a], c[b]))) for c in corners for a, b in local_edges(3)})
        eid = {e: i for i, e in enumerate(raw_edges)}
        uf2 = UnionFind(len(raw_edges))
        for e1, e2 in glued_edges:
            uf2.union(eid[e1], eid[e2])
        out["T4b"] = len({uf2.find(i) for i in range(len(raw_edges))}) == Q.n_edge
    else:
        out["T4b"] = True
    return out


def first_failure(flags):
    for name in CHECKS:
        if flags.get(name) is False:
            return name
    return None


# ======================================================================================
# candidates, matcher, G1, G2
# ======================================================================================
def raw_boundary_corners(corners, D):
    """The corner points of the facets with one cell in the mesh without identification, ascending."""
    count = defaultdict(int)
    for c in np.asarray(corners).tolist():
        for local in local_facets(D):
            count[tuple(sorted(c[i] for i in local))] += 1
    return sorted({p for f, k in count.items() if k == 1 for p in f})


def match(points, candidates, a, tol):
    """All pairs (i, j) of candidates with max_d |(x_j - x_i)_d - a_d| <= tol, by brute force (float64)."""
    X = np.asarray(points, dtype=np.float64)[candidates]
    a = np.asarray(a, dtype=np.float64)
    cand = np.asarray(candidates)
    pairs = []
    for s in range(0, len(cand), 512):
        d = np.abs((X[None, :, :] - X[s:s + 512, None, :]) - a).max(-1)      # [chunk, n]
        ii, jj = np.nonzero(d <= tol)
        pairs += list(zip(cand[s + ii].tolist(), cand[jj].tolist()))
    return pairs


def default_tol(points, dtype):
    """eps^{3/4} * max(diagonal of the bounding box, largest absolute coordinate)."""
    eps = torch.finfo(dtype).eps
    X = np.asarray(points, dtype=np.float64)
    diag = float(np.linalg.norm(X.max(0) - X.min(0))) if X.size else 0.0
    largest = float(np.abs(X).max()) if X.size else 0.0
    return eps ** 0.75 * max(diag, largest)


def expected_make_periodic(points, corners, D, translations, tol):
    """('ok', rep, pairs_by_translation) or ('error', kind): the matcher's rules by brute force,
    kinds 'no-pair', 'two-plus', 'two-minus', 'both', 'pre-check' (|a|_inf <= 2 tol)."""
    cand = raw_boundary_corners(corners, D)
    n = len(points)
    if not cand:
        return ("error", "no-pair")
    all_pairs, by_t = [], []
    for a in translations:
        if np.abs(np.asarray(a, dtype=np.float64)).max() <= 2 * tol:
            return ("error", "pre-check")
    for a in translations:
        pairs = match(points, cand, a, tol)
        if not pairs:
            return ("error", "no-pair")
        plus, minus = defaultdict(list), defaultdict(list)
        for i, j in pairs:
            plus[i].append(j)
            minus[j].append(i)
        if any(len(v) > 1 for v in plus.values()):
            return ("error", "two-plus")
        if any(len(v) > 1 for v in minus.values()):
            return ("error", "two-minus")
        if set(plus) & set(minus):
            return ("error", "both")
        by_t.append(pairs)
        all_pairs += pairs
    return ("ok", rep_from_pairs(n, all_pairs), by_t)


def slot_table(D, m):
    """[len(EMBEDS), n_lattice]: for every embedding, the index of the reference node of the order-m cell
    at each lattice point of the canonical facet (simplex_lattice(D - 1, m))."""
    nodes = cell_class(D).get_basis(m, DT).to(DT)
    r = simplex_lattice(D - 1, m)
    V = ref_vertices(D)
    table = []
    for loc in embeds(D):
        xi = bary(r) @ V[list(loc)]
        d = torch.cdist(xi, nodes)
        j = d.argmin(1)
        assert bool((d.min(1).values < 1e-12).all()), "a lattice point is not a reference node"
        table.append(j.tolist())
    return table


def g1_reference(points, cells, D, order, Q, tol):
    """For every periodic facet of Q: (position ok, normal ok, d_f). Position ok: the node slots of its two copies
    at the order-m lattice differ by one translation d_f (the midrange of their differences) to within 2 tol, and
    d_f is not zero; normal ok: the outward normals of the two sides at the facet centroid point in opposite
    directions."""
    X = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells)
    table = slot_table(D, order)
    geo = GeometryMap(D, order)
    out = {}
    for f in Q.periodic_facets.tolist():
        (K0, K1), (e0, e1) = Q.facet_cells[f].tolist(), Q.facet_embed[f].tolist()
        x0 = X[cells[K0][table[e0]]]
        x1 = X[cells[K1][table[e1]]]
        d = x0 - x1
        df = 0.5 * (d.max(0) + d.min(0))
        pos = bool(np.abs(d - df).max() <= 2 * tol) and bool(np.abs(df).max() > 2 * tol)
        normals = []
        for K, s in ((K0, 0), (K1, 1)):
            loc = Q.facet_loc[f][s]
            (mm,) = [i for i in range(D + 1) if i not in loc]
            centroid = ref_vertices(D)[list(loc)].mean(0, keepdim=True)
            _, J = geo.map(torch.tensor(X[cells[K]], dtype=DT)[None], centroid)
            nrm = torch.linalg.solve(J[0, 0].T, ref_outward_normals(D)[mm])
            normals.append(nrm / nrm.norm())
        out[f] = (pos, bool(float(normals[0] @ normals[1]) < 0), df)
    return out


def g2_reference(Q, pairs_by_t):
    """(two-sided flagged facet ids, one-sided flagged facet ids) over all translations."""
    two, one = set(), set()
    bnd = Q.boundary_facets.tolist()
    for pairs in pairs_by_t:
        plus = {i: j for i, j in pairs}
        minus = {j: i for i, j in pairs}
        corners_of = {f: Q.facet_raw[f][0] for f in bnd}
        pm = {f for f in bnd if all(p in plus for p in corners_of[f])}
        mm = {f for f in bnd if all(p in minus for p in corners_of[f])}
        in_minus = {p for f in mm for p in corners_of[f]}
        in_plus = {p for f in pm for p in corners_of[f]}
        for f in pm:
            one.add(f)
            if all(plus[p] in in_minus for p in corners_of[f]):
                two.add(f)
        for f in mm:
            one.add(f)
            if all(minus[p] in in_plus for p in corners_of[f]):
                two.add(f)
    return sorted(two), sorted(one)


# ======================================================================================
# facet points, measures and normals on either side, from that side's own nodes
# ======================================================================================
def side_geometry(points, cells, D, order, Q, facets, side, r):
    """At the canonical facet parameters r [Q, D - 1]: x [F, Q, D], the facet tangents (columns of
    J_K D iota), the measure density [F, Q] and the outward unit normal [F, Q, D] of the cell on ``side``
    (0 minus, 1 plus) of each facet, all from that cell's own nodes and its own canonical embedding
    (representatives ascending)."""
    geo = GeometryMap(D, order)
    X = torch.as_tensor(np.asarray(points), dtype=DT)
    cells = torch.as_tensor(np.asarray(cells), dtype=torch.long)
    V = ref_vertices(D)
    xs, dens, nrms = [], [], []
    for f in facets:
        K = int(Q.facet_cells[f, side])
        loc = Q.facet_loc[f][side]
        (mm,) = [i for i in range(D + 1) if i not in loc]
        xi = bary(r.to(DT)) @ V[list(loc)]
        x, J = geo.map(X[cells[K]][None], xi)
        Di = (V[list(loc[1:])] - V[loc[0]]).T                         # [D, D - 1]
        T = J[0] @ Di                                                 # [Q, D, D - 1]
        if D == 2:
            den = T[..., 0].norm(dim=-1)
        else:
            den = torch.linalg.cross(T[..., 0], T[..., 1], dim=-1).norm(dim=-1)
        nrm = torch.linalg.solve(J[0].transpose(-1, -2), ref_outward_normals(D)[mm].expand(J.shape[1], D))
        nrm = nrm / nrm.norm(dim=-1, keepdim=True)
        xs.append(x[0])
        dens.append(den)
        nrms.append(nrm)
    if not facets:
        return (torch.zeros(0, r.shape[0], D, dtype=DT), torch.zeros(0, r.shape[0], dtype=DT),
                torch.zeros(0, r.shape[0], D, dtype=DT))
    return torch.stack(xs), torch.stack(dens), torch.stack(nrms)


# ======================================================================================
# hand-made meshes
# ======================================================================================
def mesh_from(D, points, cells, order=1, dtype=np.float64, element_type=None):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, D)
    conn = np.asarray(cells, dtype=np.int64).reshape(len(cells), -1)
    et = element_type or ELEMENT_TYPE[D, order]
    mesh = Mesh(meshio.Mesh(points=pts.astype(dtype), cells=[(et, conn)]))
    return Built(mesh, pts, conn, np.arange(len(pts)), None, D, order)


def kuhn_cells(ids, base):
    """The six Kuhn tetrahedra of the cube with lowest corner ``base`` (ids: grid index -> point id)."""
    out = []
    for axes in itertools.permutations(range(3)):
        v = list(base)
        tet = [ids[tuple(v)]]
        for ax in axes:
            v[ax] += 1
            tet.append(ids[tuple(v)])
        out.append(tet)
    return out


def centre_split_cells(ids, base, centre, flip=()):
    """Twelve tetrahedra of the cube at ``base`` around the point ``centre``: every face split by the Kuhn
    diagonal (its lowest to its highest corner), or by the other diagonal for the faces in ``flip``
    ((axis, side) pairs)."""
    out = []
    i0 = list(base)
    for axis in range(3):
        for side in (0, 1):
            others = [d for d in range(3) if d != axis]
            corner = {}
            for u in (0, 1):
                for w in (0, 1):
                    v = list(i0)
                    v[axis] += side
                    v[others[0]] += u
                    v[others[1]] += w
                    corner[u, w] = ids[tuple(v)]
            if (axis, side) in flip:
                tris = [(corner[1, 0], corner[0, 0], corner[0, 1]), (corner[1, 0], corner[1, 1], corner[0, 1])]
            else:
                tris = [(corner[0, 0], corner[1, 0], corner[1, 1]), (corner[0, 0], corner[0, 1], corner[1, 1])]
            for a, b, c in tris:
                out.append([a, b, c, centre])
    return out


def cube_box(n, centre_split=None, lengths=None):
    """A box of n_1 x n_2 x n_3 unit cubes, Kuhn-split except the cubes in ``centre_split`` ({base: flips}),
    which are split around an added centre point. Returns (coords, cells, index of the grid points)."""
    centre_split = centre_split or {}
    lengths = lengths or n
    ids, coords, index = {}, [], []
    for idx in itertools.product(*[range(m + 1) for m in n]):
        ids[idx] = len(coords)
        coords.append([lengths[d] * idx[d] / n[d] for d in range(3)])
        index.append(idx)
    cells = []
    for base in itertools.product(*[range(m) for m in n]):
        if base in centre_split:
            c = len(coords)
            coords.append([lengths[d] * (base[d] + 0.5) / n[d] for d in range(3)])
            index.append(None)
            cells += centre_split_cells(ids, base, c, centre_split[base])
        else:
            cells += kuhn_cells(ids, base)
    return np.array(coords, dtype=np.float64), cells, index


def c0_case(D):
    """C0 fails first (a class holds corner points only or none): an order-1 box with one unused point
    identified with a corner."""
    b = box(D, (3,) * D, seed=11, unused=1)
    unused = sorted(set(range(b.n_points)) - set(int(v) for v in b.cells.reshape(-1)))[0]
    image = np.arange(b.n_points)
    image[unused] = int(b.corners[0, 0])
    return b, image


def c0_case_high_order(D):
    """C0 fails first (a class holds corner points only or none): an order-2 box with a mid-edge node
    identified with a corner."""
    b = box(D, (3,) * D, order=2, seed=12)
    mid = int(b.cells[0, D + 1])
    image = np.arange(b.n_points)
    image[mid] = int(b.corners[0, 0])
    return b, image


def _side_image(b, n, pairs_of):
    image = np.arange(b.n_points)
    for v, idx in enumerate(b.index):
        partner = pairs_of(idx)
        if partner is not None:
            image[int(b.pid[v])] = int(b.pid[b.index.index(partner)])
    return image


def p1_case(D):
    """P1 fails first (no cell has two corners in one class): a box one cell wide in x with x = 0 identified
    with x = 1."""
    n = (1,) + (3,) * (D - 1)
    b = box(D, n, seed=21)
    return b, _side_image(b, n, lambda idx: (0,) + idx[1:] if idx[0] == 1 else None)


def p2_case(D):
    """P2 fails first (the neighbours of a point lie in distinct classes): a box two cells wide in x, periodic
    in x (a periodic direction two cells across)."""
    n = (2,) + (3,) * (D - 1)
    b = box(D, n, seed=22)
    return b, _side_image(b, n, lambda idx: (0,) + idx[1:] if idx[0] == 2 else None)


def p3_case(D):
    """P3 fails first (a facet has at most two cells): a box six cells long, the side x = 0 identified with the
    interior plane x = 3."""
    n = (6,) + (3,) * (D - 1)
    b = box(D, n, seed=23)
    return b, _side_image(b, n, lambda idx: (3,) + idx[1:] if idx[0] == 0 else None)


def p3b_case(D):
    """P3b fails first (no two cells have the same corner classes): two disjoint cells whose corners are
    identified pairwise."""
    nv = D + 1
    pts = np.concatenate([ref_vertices(D).numpy(), ref_vertices(D).numpy() + 5.0])
    b = mesh_from(D, pts, [list(range(nv)), list(range(nv, 2 * nv))])
    image = np.arange(2 * nv)
    image[nv:] = np.arange(nv)
    return b, image


def t4a_case(D):
    """T4a fails first (the corners of a class are connected through glued facets): a box three cells wide in x
    where only the corners of the box are matched in x (the intermediate nodes of the sides are not)."""
    n = (3,) * D
    b = box(D, n, seed=24)

    def partner(idx):
        if idx[0] == 3 and all(i in (0, n[d]) for d, i in enumerate(idx) if d > 0):
            return (0,) + idx[1:]
        return None
    return b, _side_image(b, n, partner)


def t4b_case():
    """T4b fails first (the edges of a class are connected through glued facets): two slabs [0, 1] x [0, 3]^2
    and [1, 2] x [0, 3]^2, each one cell wide and Kuhn-split,
    built as separate pieces; the slab faces x = 1 are identified with each other and the face x = 0 of the
    first with the face x = 2 of the second (a ring two cells around). Every raw star is injective (P2
    passes), every class is connected by glued facets (T4a passes), but the edge (0,0,0)-(1,0,0) of the
    first slab and the edge (1,0,0)-(2,0,0) of the second get the same representatives without being
    glued by any facet."""
    ids, coords, piece = {}, [], {}
    for s in (0, 1):
        for i in (0, 1):
            for j in range(4):
                for k in range(4):
                    ids[s, i, j, k] = len(coords)
                    coords.append([float(s + i), float(j), float(k)])
                    piece[len(coords) - 1] = (s, i, j, k)
    cells = []
    for s in (0, 1):
        sub = {(i, j, k): ids[s, i, j, k] for i in (0, 1) for j in range(4) for k in range(4)}
        for j in range(3):
            for k in range(3):
                cells += kuhn_cells(sub, (0, j, k))
    b = mesh_from(3, coords, cells)
    image = np.arange(len(coords))
    for j in range(4):
        for k in range(4):
            image[ids[1, 0, j, k]] = ids[0, 1, j, k]          # the faces x = 1 of the two slabs
            image[ids[1, 1, j, k]] = ids[0, 0, j, k]          # x = 2 of the second slab ~ x = 0 of the first
    return b, image


def valid_cases():
    """Valid identifications that every check passes: boxes three cells across, periodic in one, two
    and all directions."""
    out = []
    for D, n, periodic in ((2, (3, 3), (0,)), (2, (3, 4), (0, 1)), (3, (3, 3, 3), (0, 1)),
                           (3, (3, 3, 3), (0, 1, 2)), (3, (4, 3, 3), (2,))):
        b = box(D, n, seed=31 + len(out))
        out.append((b, grid_rep(b, n, periodic)))
    return out


INVALID_BUILDERS = {
    ("C0", 2): lambda: c0_case(2), ("C0", 3): lambda: c0_case(3),
    ("C0-ho", 2): lambda: c0_case_high_order(2), ("C0-ho", 3): lambda: c0_case_high_order(3),
    ("P1", 2): lambda: p1_case(2), ("P1", 3): lambda: p1_case(3),
    ("P2", 2): lambda: p2_case(2), ("P2", 3): lambda: p2_case(3),
    ("P3", 2): lambda: p3_case(2), ("P3", 3): lambda: p3_case(3),
    ("P3b", 2): lambda: p3b_case(2), ("P3b", 3): lambda: p3b_case(3),
    ("T4a", 2): lambda: t4a_case(2), ("T4a", 3): lambda: t4a_case(3),
    ("T4b", 3): t4b_case,
}


def corner_cut_mesh():
    """G1 (position only), straight 2-D: [0, 3]^2 without the corner triangles T1 = (0,0),(1,0),(0,1) and
    T2 = (3,1),(3,3),(1,3), periodic in x and y with period 3. Only (0,1) ~ (3,1) and (1,0) ~ (1,3) match,
    so the wall facets F1 = (0,1)-(1,0) and F2 = (3,1)-(1,3) are glued although they are not translates
    (shifts (-3, 0) and (0, -3)); their outward normals are opposite, so only the position test fails."""
    pts = [(1, 0), (2, 0), (3, 0), (3, 1), (1, 3), (0, 3), (0, 2), (0, 1),       # B1 .. B8 (0 .. 7)
           (1, 1), (2, 1), (1, 2), (1.9, 1.9)]                                   # I1, I2, I3, W (8 .. 11)
    B1, B2, B3, B4, B5, B6, B7, B8, I1, I2, I3, W = range(12)
    cells = [[B8, B1, I1], [B1, B2, I2], [B1, I2, I1], [B2, B3, B4], [B2, B4, I2], [B4, B5, W],
             [I2, B4, W], [I1, I2, I3], [I2, W, I3], [I3, W, B5], [B8, I1, B7], [I1, I3, B7],
             [B7, I3, B6], [I3, B5, B6]]
    return mesh_from(2, pts, cells), ([3.0, 0.0], [0.0, 3.0])


def two_boxes_mesh(D):
    """G1 (normal only): two unit boxes, [0, 1]^D and its translate by 3 e_1, each split around an interior
    centre point (4 triangles / 12 tetrahedra) with matching face triangulations, made periodic with the
    translation 3 e_1: every boundary facet of the first box is glued to its translate on the second,
    whose outward normal points the same way."""
    if D == 2:
        pts, cells = [], []
        for s in (0.0, 3.0):
            o = len(pts)
            pts += [(s, 0), (s + 1, 0), (s + 1, 1), (s, 1), (s + 0.5, 0.5)]
            cells += [[o, o + 1, o + 4], [o + 1, o + 2, o + 4], [o + 2, o + 3, o + 4], [o + 3, o, o + 4]]
        return mesh_from(2, pts, cells), ([3.0, 0.0],)
    pts, cells = [], []
    for s in (0.0, 3.0):
        ids = {}
        for idx in itertools.product((0, 1), repeat=3):
            ids[idx] = len(pts)
            pts.append((s + idx[0], idx[1], idx[2]))
        c = len(pts)
        pts.append((s + 0.5, 0.5, 0.5))
        cells += centre_split_cells(ids, (0, 0, 0), c)
    return mesh_from(3, pts, cells), ([3.0, 0.0, 0.0],)


def vnose_mesh():
    """A valid 2-D mesh periodic in x and y (period 4) with an obstacle straddling the periodic boundary:
    the triangle (4,1),(3,2),(4,3) whose back edge lies on x = 4 = 0. The left side has no vertex at
    (0, 2), so its wall facet (0,1)-(0,3) has both corners matched in +x; their partners (4,1), (4,3) lie
    on no -x-matched remaining facet (the nose facets end at the unmatched (3,2)). The two-sided rule
    flags nothing; the one-sided rule flags that wall facet."""
    pts = [(i, j) for i in range(5) for j in range(5) if (i, j) not in ((0, 2), (4, 2))]
    pid = {p: k for k, p in enumerate(pts)}
    cells = []
    for i in (1, 2):
        for j in range(4):
            a, b, c, d = pid[i, j], pid[i + 1, j], pid[i, j + 1], pid[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]] if (i + j) % 2 == 0 else [[a, b, c], [b, d, c]]
    for i in (0, 3):
        for j in (0, 3):
            a, b, c, d = pid[i, j], pid[i + 1, j], pid[i, j + 1], pid[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
    cells += [[pid[0, 1], pid[1, 1], pid[1, 2]], [pid[0, 1], pid[1, 2], pid[0, 3]],
              [pid[0, 3], pid[1, 2], pid[1, 3]]]
    cells += [[pid[3, 1], pid[4, 1], pid[3, 2]], [pid[3, 2], pid[4, 3], pid[3, 3]]]
    return mesh_from(2, pts, cells), ([4.0, 0.0], [0.0, 4.0])


#: the flipped squares of the G2 meshes: one square in the middle of a side of 3 x 3 squares, and a patch of
#: two squares touching at a vertex in a side of 4 x 4 (every edge of a flipped square is shared with an
#: unflipped one, so the classes and edges stay connected through glued facets: T4a and T4b pass)
FLIPPED_DIAGONAL = ([(1, 1)], (3, 3, 3))
MISMATCHED_PATCH = ([(1, 2), (2, 1)], (3, 4, 4))


def g2_box(flipped, n=(3, 3, 3), seed=None):
    """3-D Kuhn box periodic in x and y whose side x = n_1 has the diagonals of the squares ``flipped``
    ((j, k) of the cube (n_1 - 1, j, k)) flipped against the side x = 0, through centre-split cubes."""
    coords, cells, index = cube_box(n, {(n[0] - 1, j, k): ((0, 1),) for j, k in flipped})
    b = build(3, 1, coords, cells, seed=seed, index=index)
    return b, ([float(n[0]), 0.0, 0.0], [0.0, float(n[1]), 0.0])


def extrude(points2d, tris, zs):
    """Prisms over a 2-D triangulation split into 3 tetrahedra each, by the global vertex order (bottom of
    the lower id to the top of the higher id on every quad face): a conforming tetrahedral mesh."""
    nv = len(points2d)
    pts = [(x, y, z) for z in zs for (x, y) in points2d]
    cells = []
    for k in range(len(zs) - 1):
        for tri in tris:
            a, b, c = sorted(tri)
            lo = lambda v: k * nv + v
            hi = lambda v: (k + 1) * nv + v
            cells += [[lo(a), lo(b), lo(c), hi(c)], [lo(a), lo(b), hi(b), hi(c)], [lo(a), hi(a), hi(b), hi(c)]]
    return np.array(pts, dtype=np.float64), cells


def multilobe_cross_section():
    """The 2-D cross-section of a multi-lobe channel: zigzag sides
    p_k = (g_k, k), g = (-0.5, 0.5, -0.5, 0.5, -0.5), and q_k = p_k + (4, 0); left lobes F = (p1, p2, p3)
    (chord x = 0.5 from y = 1 to 3), H0 = (p0, c0, p1), H4 = (p3, c4, p4); right lobes G1 = (q0, q1, q2),
    G2 = (q2, q3, q4) (chords x = 3.5); a core between x = 0.5 (vertices at y = 0, 1, 3, 4) and x = 3.5
    (vertices at y = 0, 2, 4) with columns at x = 1.5 and 2.5. Periodic in x (4) and y (4)."""
    P = {}
    g = [-0.5, 0.5, -0.5, 0.5, -0.5]
    pts = []

    def add(name, xy):
        P[name] = len(pts)
        pts.append(xy)
    for k in range(5):
        add(("p", k), (g[k], float(k)))
    for k in range(5):
        add(("q", k), (g[k] + 4.0, float(k)))
    add("c0", (0.5, 0.0))
    add("c4", (0.5, 4.0))
    for x in (1.5, 2.5):
        for y in range(5):
            add((x, y), (x, float(y)))
    tris = [[P["p", 1], P["p", 2], P["p", 3]], [P["p", 0], P["c0"], P["p", 1]], [P["p", 3], P["c4"], P["p", 4]],
            [P["q", 0], P["q", 1], P["q", 2]], [P["q", 2], P["q", 3], P["q", 4]]]
    left = [P["c0"], P["p", 1], P["p", 3], P["c4"]]                  # x = 0.5 at y = 0, 1, 3, 4
    col1 = [P[1.5, y] for y in range(5)]
    # strip 0.5 .. 1.5
    tris += [[left[0], col1[0], col1[1]], [left[0], col1[1], left[1]], [left[1], col1[1], col1[2]],
             [left[1], col1[2], left[2]], [left[2], col1[2], col1[3]], [left[2], col1[3], col1[4]],
             [left[2], col1[4], left[3]]]
    col2 = [P[2.5, y] for y in range(5)]
    for y in range(4):
        tris += [[col1[y], col2[y], col2[y + 1]], [col1[y], col2[y + 1], col1[y + 1]]]
    right = [P["q", 0], P["q", 2], P["q", 4]]                         # x = 3.5 at y = 0, 2, 4
    tris += [[col2[0], right[0], col2[1]], [col2[1], right[0], right[1]], [col2[1], right[1], col2[2]],
             [col2[2], right[1], col2[3]], [col2[3], right[1], right[2]], [col2[3], right[2], col2[4]]]
    return np.array(pts, dtype=np.float64), tris


def multilobe_channel():
    """The multi-lobe channel: the cross-section extruded over z in {0, 1, 2, 3}, flat walls at
    y = 0, 4 and z = 0, 3, periodic in x with period 4. Valid; the two-sided rule flags the wall triangle F
    (on both walls z = 0 and z = 3). Not periodic in y: the vertex q2 = (3.5, 2) is a neighbour of both
    q0 and q4 through the lobe chords, which the neighbour check (P2) forbids for a period of 4 in y."""
    pts2, tris = multilobe_cross_section()
    pts, cells = extrude(pts2, tris, [0.0, 1.0, 2.0, 3.0])
    return mesh_from(3, pts, cells), ([4.0, 0.0, 0.0],)


def wavy_channel(order=1, n=(3, 3, 3), amplitude=0.25, seed=5):
    """A 3-D channel periodic in x and y with flat walls at z = 0 and z = 3 whose periodic sides are wavy
    (x -> x + A sin(2 pi y / 3) and y -> y + A sin(2 pi x / 3)), every node of a Kuhn box moved."""
    L = [float(v) for v in n]

    def warp(p):
        out = p.copy()
        out[:, 0] = p[:, 0] + amplitude * np.sin(2 * np.pi * p[:, 1] / L[1])
        out[:, 1] = p[:, 1] + amplitude * np.sin(2 * np.pi * p[:, 0] / L[0])
        return out
    b = box(3, n, order=order, seed=seed, warp=warp)
    return b, ([L[0], 0.0, 0.0], [0.0, L[1], 0.0])


def periodic_warp(lengths, amplitude):
    """A warp that commutes with the translations L_d e_d in every direction (smooth, periodic
    displacement) and moves interior nodes too: x_d -> x_d + A sin(2 pi x_e / L_e) for e = d + 1 (mod D)
    plus A/2 sin(2 pi x_d / L_d) sin(2 pi x_e / L_e)."""
    L = [float(v) for v in lengths]
    D = len(L)

    def warp(p):
        out = p.copy()
        for d in range(D):
            e = (d + 1) % D
            se = np.sin(2 * np.pi * p[:, e] / L[e])
            out[:, d] = p[:, d] + amplitude * se + 0.5 * amplitude * np.sin(2 * np.pi * p[:, d] / L[d]) * se
        return out
    return warp


def channel_warp(lengths, amplitude, periodic):
    """A warp for meshes periodic in the directions ``periodic`` only: wavy periodic sides (the
    displacement along a periodic direction d depends on the other coordinates), flat walls (no
    displacement along a non-periodic direction), interior nodes moved as well; commutes with the
    translations."""
    L = [float(v) for v in lengths]
    D = len(L)

    def warp(p):
        out = p.copy()
        for d in periodic:
            shift = 0.0
            for e in range(D):
                if e == d:
                    continue
                if e in periodic:
                    shift = shift + np.sin(2 * np.pi * p[:, e] / L[e])
                else:
                    shift = shift + np.sin(np.pi * p[:, e] / L[e])
            out[:, d] = p[:, d] + amplitude * shift * (1 + 0.5 * np.sin(2 * np.pi * p[:, d] / L[d]))
        return out
    return warp


# ======================================================================================
# comparison helpers
# ======================================================================================
def to_list(x):
    return None if x is None else x.detach().cpu().tolist()


def assert_rows(name, actual, expected):
    if actual == expected:
        return
    if len(actual) != len(expected):
        pytest.fail("%s: %d rows, expected %d" % (name, len(actual), len(expected)))
    bad = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
    i = bad[0]
    pytest.fail("%s: row %d is %s, expected %s (%d of %d rows differ)" % (name, i, actual[i], expected[i],
                                                                         len(bad), len(expected)))


def assert_entities(ent, ref, names=None):
    """Every count and array of the periodic entities (long tensors, shapes, values) against the brute force."""
    for name in INT_NAMES:
        got, want = getattr(ent, name), getattr(ref, name)
        assert isinstance(got, int) and not isinstance(got, bool), "%s is %r" % (name, type(got))
        assert got == want, "%s = %s, expected %s" % (name, got, want)
    for name in (names or ARRAY_NAMES):
        want = getattr(ref, name)
        got = getattr(ent, name)
        if want is None:
            assert got is None, "%s must be None in 2-D" % name
            continue
        assert isinstance(got, torch.Tensor) and got.dtype == torch.long, "%s: %r" % (name, got)
        assert tuple(got.shape) == tuple(want.shape), "%s.shape %s, expected %s" % (
            name, tuple(got.shape), tuple(want.shape))
        assert_rows(name, to_list(got), to_list(want))


MEASURE = bool(os.environ.get("TM_VERIFY_MEASURE"))


def measure(what, value, bound):
    """With TM_VERIFY_MEASURE set: print a measured quantity next to the bound a test applies to it."""
    if MEASURE:
        print("[measure] %s: %.3e (bound %.3e, margin %.1fx)" % (what, value, bound,
                                                                 bound / value if value > 0 else float("inf")))


def close(actual, expected, rtol=1e-12, atol=1e-12, what=""):
    """|actual - expected| <= atol * max(1, max|expected|) + rtol * |expected| entrywise; reports the worst."""
    a = torch.as_tensor(actual).detach().cpu().to(DT)
    b = torch.as_tensor(expected).detach().cpu().to(DT)
    assert tuple(a.shape) == tuple(b.shape), "%s: shape %s, expected %s" % (what, tuple(a.shape), tuple(b.shape))
    if a.numel() == 0:
        return
    assert bool(torch.isfinite(a).all()), "%s: non-finite entries" % what
    scale = max(float(b.abs().max()), 1.0)
    err = (a - b).abs()
    tol = atol * scale + rtol * b.abs()
    if MEASURE:
        worst = float((err / (atol * scale + rtol * b.abs())).max())
        print("[measure] close %s: max|diff| %.3e, scale %.3e, atol %.0e rtol %.0e, worst diff/tol %.3e"
              % (what, float(err.max()), scale, atol, rtol, worst))
    bad = ~(err <= tol)
    if bool(bad.any()):
        i = int(torch.argmax(torch.where(bad, err - tol, torch.full_like(err, -1.0)).reshape(-1)))
        idx = np.unravel_index(i, tuple(a.shape))
        raise AssertionError("%s: %d of %d entries differ; worst at %s: %r vs expected %r (|diff| %.3e)"
                             % (what, int(bad.sum()), bad.numel(), tuple(int(v) for v in idx),
                                a.reshape(-1)[i].item(), b.reshape(-1)[i].item(), err.reshape(-1)[i].item()))


def image_tensor(rep):
    return torch.as_tensor(np.asarray(rep), dtype=torch.long)


def assert_image(mesh, rep, what="periodic_image"):
    """mesh.periodic_image is a long tensor [n_points] equal to the representatives ``rep``."""
    got = mesh.periodic_image
    assert isinstance(got, torch.Tensor), "%s is %r, expected a long tensor" % (what, type(got))
    assert got.dtype == torch.long and tuple(got.shape) == (mesh.n_points,), "%s: %s %s" % (
        what, got.dtype, tuple(got.shape))
    g = got.detach().cpu()
    assert bool((g[g] == g).all()) and bool((g <= torch.arange(g.shape[0])).all()), \
        "%s: not a representative map (image[image] == image, image[i] <= i)" % what
    assert_rows(what, g.tolist(), [int(v) for v in rep])
