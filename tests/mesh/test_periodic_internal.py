"""White-box tests of periodic meshes: ``Mesh.identify_points``, ``Mesh.make_periodic`` and the quotient entities.

The internals of :mod:`tensormesh.mesh.entities` (the component search, the checks of a point
identification) and of :mod:`tensormesh.mesh._periodic` (the argument readers, the candidates, the matcher,
the slot table and the normals of the translation check, the warning about unglued facets), on meshes built
from connectivity: structured grids of triangles (two per square) and of Kuhn tetrahedra (six per cube),
shuffled (points, cells and the local order of the corners, so that curved cells of both orientations
occur), of order 1 to 4, straight and curved, plus small hand-made complexes that isolate one check.
Error messages are matched from their start: ``invalid point identification:`` for the checks of a gluing,
``make_periodic:`` for everything else ``make_periodic`` raises.
"""
import copy
import importlib.util
import io
import itertools
import math
import os
import pickle
import warnings

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.mesh import MeshEntities
from tensormesh.mesh import _periodic as P
from tensormesh.mesh import entities as E

DT = torch.float64
CUDA = torch.cuda.is_available()
TYPES = {(2, 1): "triangle", (2, 2): "triangle6", (2, 3): "triangle10",
         (3, 1): "tetra", (3, 2): "tetra10", (3, 3): "tetra20", (3, 4): "tetra35"}
#: the errors of the checks of a gluing, and every other error of make_periodic
INVALID = r"(?s)^invalid point identification: .*"
MAKE = r"(?s)^make_periodic: .*"
NO_PAIR = MAKE + "translation without any pair"


# ======================================================================================
# meshes from connectivity
# ======================================================================================
def grid_cells(n):
    """Corners of the structured grid of ``n = (n_1, .., n_D)`` boxes: the Kuhn simplices of every box
    (two triangles per square, six tetrahedra per cube), and the integer grid position of every vertex."""
    D = len(n)
    shape = tuple(k + 1 for k in n)
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    base = np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing="ij"), -1).reshape(-1, D)
    cells = []
    for axes in itertools.permutations(range(D)):
        corner = base.copy()
        path = [idx[tuple(corner.T)]]
        for ax in axes:
            corner[:, ax] += 1
            path.append(idx[tuple(corner.T)])
        cells.append(np.stack(path, 1))
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, D)
    return np.concatenate(cells), grid


def lagrange_mesh(corner_cells, corner_grid, order):
    """Integer lattice positions (units of ``1 / order`` of a box) and connectivity of order ``order``: the nodes
    are the images of the reference nodes under the corners in their local order, shared through exact
    positions."""
    D = corner_grid.shape[1]
    cell = Triangle if D == 2 else Tetrahedron
    ref = cell.get_basis(order, torch.float64).numpy()
    lam = np.rint(np.concatenate([1 - ref.sum(1, keepdims=True), ref], 1) * order).astype(np.int64)
    X = np.einsum("bv,evd->ebd", lam, corner_grid[corner_cells])
    keys, inverse = np.unique(X.reshape(-1, D), axis=0, return_inverse=True)
    return keys, np.asarray(inverse).reshape(len(corner_cells), -1)


def grid_mesh(n, order=1, L=None, origin=None, deform=None, seed=None, local_shuffle=True, dtype=np.float64):
    """A grid mesh of ``n`` boxes on ``origin + [0, L]``, order ``order``; ``deform`` maps the points;
    ``seed`` shuffles the local order of the corners of every cell (before the higher-order nodes are
    placed, so that cells of both orientations occur at every order), the point ids and the cells. Returns
    the mesh and the integer lattice position of every point (units ``L / (n * order)``)."""
    D = len(n)
    corners, grid = grid_cells(n)
    rng = np.random.default_rng(seed) if seed is not None else None
    if rng is not None and local_shuffle:
        corners = np.take_along_axis(corners, np.argsort(rng.random(corners.shape), axis=1), axis=1)
    keys, conn = lagrange_mesh(corners, grid, order)
    L = np.ones(D) if L is None else np.asarray(L, dtype=np.float64)
    origin = np.zeros(D) if origin is None else np.asarray(origin, dtype=np.float64)
    points = origin + keys / (order * np.asarray(n, dtype=np.float64)) * L
    if deform is not None:
        points = deform(points, keys)
    if rng is not None:
        perm = rng.permutation(len(points))                # new id of every point
        points_new = np.empty_like(points)
        points_new[perm] = points
        keys_new = np.empty_like(keys)
        keys_new[perm] = keys
        points, keys, conn = points_new, keys_new, perm[conn]
        conn = conn[rng.permutation(len(conn))]
    mesh = Mesh(meshio.Mesh(points=points.astype(dtype), cells=[(TYPES[D, order], conn)]))
    return mesh, keys


def grid_image(keys, n, order, dirs):
    """The identification of a grid mesh from its lattice positions: the corner points whose positions
    agree modulo the box in the periodic directions ``dirs``; higher-order nodes are singletons."""
    keys = keys.copy()
    corner = (keys % order == 0).all(1)
    for d in dirs:
        keys[corner, d] %= n[d] * order
    image = np.arange(len(keys))
    ids = np.nonzero(corner)[0]
    _, group = np.unique(keys[ids], axis=0, return_inverse=True)
    group = np.asarray(group).reshape(-1)
    smallest = np.full(group.max() + 1 if len(group) else 0, np.iinfo(np.int64).max)
    np.minimum.at(smallest, group, ids)
    image[ids] = smallest[group]
    return torch.as_tensor(image)


def translations(n, dirs, L=None):
    L = np.ones(len(n)) if L is None else np.asarray(L, dtype=np.float64)
    out = []
    for d in dirs:
        a = np.zeros(len(n))
        a[d] = L[d]
        out.append(a.tolist())
    return out


def wavy(L):
    """A map of the box onto itself that commutes with the translations by the periods: wavy sides that are
    translates of each other, and curved interior nodes."""
    L = np.asarray(L, dtype=np.float64)

    def deform(points, keys):
        x = points.copy()
        D = x.shape[1]
        for d in range(D):
            other = (d + 1) % D
            x[:, d] = x[:, d] + 0.03 * L[d] * np.sin(2 * np.pi * points[:, other] / L[other])
        return x
    return deform


# ======================================================================================
# a brute-force quotient (the reference of the entity arrays)
# ======================================================================================
def quotient(mesh, image):
    """Every entity array of the quotient by brute force over the cells."""
    cell = Triangle if mesh.dim == 2 else Tetrahedron
    D, nv = cell.dim, cell.n_vertex
    corners = mesh.elements()[:, :nv].tolist()
    rep = image.tolist()
    rc = [[rep[v] for v in c] for c in corners]
    vertices = sorted({v for c in rc for v in c})
    g2l = [-1] * mesh.n_points
    for c in corners:
        for v in c:
            g2l[v] = vertices.index(rep[v])
    local_edges = cell.edge.tolist()
    edges = sorted({tuple(sorted((c[a], c[b]))) for c in rc for a, b in local_edges})
    edge_id = {e: i for i, e in enumerate(edges)}
    cell_edges = [[edge_id[tuple(sorted((c[a], c[b])))] for a, b in local_edges] for c in rc]
    edge_first = {}
    for e, row in enumerate(cell_edges):
        for j, i in enumerate(row):
            edge_first.setdefault(i, (e, j))                     # the cell of lowest index, then its column
    facet_local = [[v for v in range(nv) if v != m] for m in range(nv)]
    facets = sorted({tuple(sorted(c[i] for i in f)) for c in rc for f in facet_local})
    facet_id = {f: i for i, f in enumerate(facets)}
    cell_facets = [[facet_id[tuple(sorted(c[i] for i in f))] for f in facet_local] for c in rc]
    sides = {f: [] for f in facets}
    for e, c in enumerate(rc):
        for m, f in enumerate(facet_local):
            sides[tuple(sorted(c[i] for i in f))].append((e, m))
    perms = list(itertools.permutations(range(nv)))
    embeds = list(itertools.permutations(range(nv), nv - 1))
    facet_cells, facet_loc, facet_embed, facet_sorted, periodic = [], [], [], [], []
    for i, f in enumerate(facets):
        cells = sorted(sides[f])
        row, loc_row, emb, srt, raw = [-1, -1], [-1, -1], [-1, -1], [-1, -1], []
        for s, (e, m) in enumerate(cells):
            row[s], loc_row[s] = e, m
            loc = tuple(rc[e].index(v) for v in f)                  # local index of the a-th smallest class
            emb[s] = embeds.index(loc)
            srt[s] = sorted(rc[e]).index(rc[e][m])
            raw.append([corners[e][j] for j in loc])
        facet_cells.append(row)
        facet_loc.append(loc_row)
        facet_embed.append(emb)
        facet_sorted.append(srt)
        if len(raw) == 2 and raw[0] != raw[1]:
            periodic.append(i)
    out = dict(
        vertices=vertices, vertex_g2l=g2l, edges=[list(e) for e in edges], facets=[list(f) for f in facets],
        cell_edges=cell_edges, edge_cell=[edge_first[i][0] for i in range(len(edges))],
        edge_local=[edge_first[i][1] for i in range(len(edges))], cell_facets=cell_facets,
        facet_cells=facet_cells, facet_local=facet_loc, facet_embed=facet_embed, facet_sorted_local=facet_sorted,
        periodic_facets=periodic, cell_perm=[perms.index(tuple(sorted(range(nv), key=lambda i: c[i]))) for c in rc],
        interior_facets=[i for i, row in enumerate(facet_cells) if row[1] >= 0],
        boundary_facets=[i for i, row in enumerate(facet_cells) if row[1] < 0],
    )
    if D == 3:
        out["faces"] = out["facets"]
        out["cell_faces"] = cell_facets
        out["face_edges"] = [[edge_id[(b, c)], edge_id[(a, c)], edge_id[(a, b)]] for a, b, c in facets]
    return out


def assert_quotient(ent, ref):
    for name, value in ref.items():
        assert getattr(ent, name).tolist() == value, name
    if ent.dim == 2:
        assert ent.faces is None and ent.cell_faces is None and ent.face_edges is None
        assert ent.edges is ent.facets and ent.cell_edges is ent.cell_facets


def entity_arrays(ent):
    names = ["vertices", "vertex_g2l", "edges", "faces", "cell_edges", "cell_faces", "face_edges", "cell_perm",
             "edge_cell", "edge_local", "facet_cells", "facet_local", "facet_embed", "facet_sorted_local",
             "interior_facets", "boundary_facets"]
    return {name: getattr(ent, name) for name in names}


# ======================================================================================
# the component search
# ======================================================================================
def union_find(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [min(i for i in range(n) if find(i) == find(x)) for x in range(n)]


@pytest.mark.parametrize("seed", range(6))
def test_components_match_union_find(seed):
    g = torch.Generator().manual_seed(seed)
    n = 200
    m = [0, 30, 120, 199, 400, 1000][seed]
    src, dst = torch.randint(n, (m,), generator=g), torch.randint(n, (m,), generator=g)
    labels = E._components(n, src, dst)
    assert labels.tolist() == union_find(n, list(zip(src.tolist(), dst.tolist())))


def test_components_long_path_and_aliasing_case():
    # a path visited in an adversarial order needs O(log n) rounds; the 0 - 10 - 1 path is the case where
    # a check against an alias of the hooked tensor stops early
    n = 4097
    order = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    labels = E._components(n, order[:-1], order[1:])
    assert bool((labels == 0).all())
    labels = E._components(11, torch.tensor([0, 10]), torch.tensor([10, 1]))
    assert labels.tolist() == [0, 0] + list(range(2, 10)) + [0]
    assert E._components(5, torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)).tolist() == \
        list(range(5))


def test_components_rounds_are_logarithmic(monkeypatch):
    rounds = []
    original = E._scatter_amin_

    def counting(*args):
        rounds.append(1)
        return original(*args)
    monkeypatch.setattr(E, "_scatter_amin_", counting)
    n = 1 << 14
    E._components(n, torch.arange(1, n), torch.arange(0, n - 1))       # the path n-1 -> ... -> 0
    assert len(rounds) <= 2 * 14 + 2, len(rounds)


# ======================================================================================
# counts, arrays and the quotient
# ======================================================================================
@pytest.mark.parametrize("n, dirs", [((3, 4), (0, 1)), ((4, 3), (0,)), ((3, 3, 4), (0, 1, 2)), ((3, 4, 3), (0, 1)),
                                     ((3, 3, 3), (2,))])
def test_counts_euler_characteristic_and_brute_force(n, dirs):
    mesh, keys = grid_mesh(n, seed=len(n) + len(dirs))
    image = grid_image(keys, n, 1, dirs)
    mesh.identify_points(image)
    assert torch.equal(mesh.periodic_image, image)
    ent = mesh.entities
    N, D = int(np.prod(n)), len(n)
    full = len(dirs) == D
    if D == 2 and full:
        assert (ent.n_vertex, ent.n_edge, ent.n_cell) == (N, 3 * N, 2 * N)
        assert ent.boundary_facets.numel() == 0 and ent.n_vertex - ent.n_edge + ent.n_cell == 0
    if D == 3 and full:
        assert (ent.n_vertex, ent.n_edge, ent.n_face, ent.n_cell) == (N, 7 * N, 12 * N, 6 * N)
        assert ent.boundary_facets.numel() == 0
        assert ent.n_vertex - ent.n_edge + ent.n_face - ent.n_cell == 0
    if D == 2 and dirs == (0,):
        n1, n2 = n
        assert ent.n_vertex == n1 * (n2 + 1) and ent.n_edge == 3 * n1 * n2 + n1
        assert ent.boundary_facets.numel() == 2 * n1
    if n == (3, 4, 3) and dirs == (0, 1):          # walls at z = 0 and z = 3: counted by hand in the report
        assert (ent.n_vertex, ent.n_edge, ent.n_face, ent.n_cell) == (48, 288, 456, 216)
        assert ent.boundary_facets.numel() == 48 and ent.n_vertex - ent.n_edge + ent.n_face - ent.n_cell == 0
    assert_quotient(ent, quotient(mesh, image))


@pytest.mark.parametrize("D, order", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_higher_order_quotient_and_singleton_nodes(D, order):
    n = (3,) * D
    mesh, keys = grid_mesh(n, order=order, seed=5, deform=wavy([1.0] * D))
    mesh.make_periodic(*translations(n, range(D)))
    image = mesh.periodic_image
    assert torch.equal(image, grid_image(keys, n, order, range(D)))
    corner = (torch.as_tensor(keys) % order == 0).all(1)
    ids = torch.arange(mesh.n_points)
    assert torch.equal(image[~corner], ids[~corner]), "higher-order nodes are not identified"
    assert_quotient(mesh.entities, quotient(mesh, image))


@pytest.mark.parametrize("D, order", [(2, 2), (2, 3), (3, 2)])
def test_negatively_oriented_curved_cells(D, order):
    # the local order of the corners is shuffled before the higher-order nodes are placed: curved cells of
    # both orientations, also on the two sides of glued facets, where G1 takes the outward normals from each
    # cell's signed Jacobian. A sign error on a negatively oriented cell flips its normal, so a glued facet
    # between cells of opposite orientations would then "face the same way": the first seed from 21 on that
    # glues such a pair (a facet between two cells of one orientation would not see the error)
    from tensormesh.space import FunctionSpace
    n = (3,) * D
    for seed in range(21, 41):
        mesh, keys = grid_mesh(n, order=order, seed=seed, deform=wavy([1.0] * D))
        mesh.make_periodic(*translations(n, range(D)))
        ent = mesh.entities
        corners = mesh.points[mesh.elements()[:, :D + 1]]
        positive = torch.linalg.det(corners[:, 1:] - corners[:, :1]) > 0
        sides = positive[ent.facet_cells[ent.periodic_facets]]          # [F, 2]: the orientations of the two cells
        if bool((sides[:, 0] != sides[:, 1]).any()):
            break
    else:
        pytest.fail("no seed glues a positively to a negatively oriented cell")
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, order, range(D)))
    assert_quotient(ent, quotient(mesh, mesh.periodic_image))
    tr = FunctionSpace(mesh, "DG", 0).trace(ent.periodic_facets, 2 * order)
    rows, N, _ = tr._point_tables(side="plus")                 # the plus side, from its own nodes
    shift = tr.x - torch.einsum("nqb,nbd->nqd", N, tr.points[rows])
    assert float((shift - shift[:, :1]).abs().max()) < 1e-12
    assert float((shift[:, 0].abs().amax(-1) - 1).abs().max()) < 1e-12


def test_identity_image_gives_the_plain_arrays():
    for n in ((3, 4), (3, 3, 3)):
        mesh, _ = grid_mesh(n, seed=1)
        plain = MeshEntities(mesh)
        same = MeshEntities(mesh, _image=torch.arange(mesh.n_points))
        assert plain.periodic_facets.numel() == 0 and same.periodic_facets.numel() == 0
        for name, value in entity_arrays(plain).items():
            other = getattr(same, name)
            assert (value is None and other is None) or torch.equal(value, other), name


def test_periodic_facets_and_vertex_g2l_of_identified_corners():
    n = (3, 3)
    mesh, keys = grid_mesh(n, seed=2)
    mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    ent = mesh.entities
    image = mesh.periodic_image
    # every corner point, identified or not, maps to the vertex of its class
    assert bool((ent.vertex_g2l >= 0).all())
    assert torch.equal(ent.vertices[ent.vertex_g2l], image)
    # the periodic facets: the glued sides, 2 x 3 edges
    assert ent.periodic_facets.numel() == 6
    assert bool((ent.facet_cells[ent.periodic_facets, 1] >= 0).all())


# ======================================================================================
# the checks of a gluing, each isolated
# ======================================================================================
def raises(mesh, image, fragment):
    before = dict(mesh._buffers)
    with pytest.raises(ValueError, match=INVALID + fragment):
        mesh.identify_points(image)
    assert dict(mesh._buffers).keys() == before.keys() and mesh.periodic_image is None
    assert "_entities" not in mesh._modules


def test_check_classes_corner_with_other_point():
    mesh, keys = grid_mesh((3, 3), order=2)
    image = torch.arange(mesh.n_points)
    corner = (torch.as_tensor(keys) % 2 == 0).all(1)
    p = int(torch.nonzero(~corner)[0, 0])
    q = int(torch.nonzero(corner)[0, 0])
    image[max(p, q)] = min(p, q)
    raises(mesh, image, "not a corner of any cell")


def test_check_classes_with_the_other_point_below_the_corner():
    # the non-corner point has the smaller id, so it would be the representative of the class
    mesh, keys = grid_mesh((3, 3), order=2)
    k = torch.as_tensor(keys)
    p = int(torch.nonzero((k[:, 0] == 0) & (k[:, 1] == 1))[0, 0])       # a mid-edge node
    q = int(torch.nonzero((k[:, 0] == 0) & (k[:, 1] == 2))[0, 0])       # a corner
    assert p < q
    image = torch.arange(mesh.n_points)
    image[q] = p
    raises(mesh, image, f"point {p}, which is not a corner of any cell.*corner point {q}")


def test_check_cells_one_cell_wide():
    n = (1, 3)
    mesh, keys = grid_mesh(n)
    raises(mesh, grid_image(keys, n, 1, (0,)), "one cell wide")


def test_check_stars_two_cells_across():
    n = (2, 3)
    mesh, keys = grid_mesh(n, seed=4)
    raises(mesh, grid_image(keys, n, 1, (0,)), "overlap their own")


def test_check_facets_three_cells():
    # x = 0 identified with the interior line x = 3 of a 6 x 3 grid: facets with three cells
    n = (6, 3)
    mesh, keys = grid_mesh(n)
    image = torch.arange(mesh.n_points)
    k = torch.as_tensor(keys)
    left = torch.nonzero(k[:, 0] == 0).reshape(-1)
    middle = torch.nonzero(k[:, 0] == 3).reshape(-1)
    left = left[torch.argsort(k[left, 1])]
    middle = middle[torch.argsort(k[middle, 1])]
    image[torch.maximum(left, middle)] = torch.minimum(left, middle)
    raises(mesh, image, "more than two cells")


def test_facets_with_three_cells_without_identification_keep_their_message():
    points = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, -1]], dtype=np.float64)
    mesh = Mesh(meshio.Mesh(points=points, cells=[("triangle", np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]))]))
    with pytest.raises(ValueError, match=r"^1 facets are shared by more than two cells; MeshEntities needs a "
                                         r"conforming mesh in which every facet has one or two cells$"):
        mesh.entities


def test_check_distinct_cells():
    points = np.array([[0, 0], [1, 0], [0, 1], [3, 0], [4, 0], [3, 1]], dtype=np.float64)
    mesh = Mesh(meshio.Mesh(points=points, cells=[("triangle", np.array([[0, 1, 2], [3, 4, 5]]))]))
    raises(mesh, torch.tensor([0, 1, 2, 0, 1, 2]), "same classes of corners")


def test_check_vertex_gluing_corners_only():
    n = (3, 3)
    mesh, keys = grid_mesh(n, seed=7)
    image = torch.arange(mesh.n_points)
    k = torch.as_tensor(keys)
    box = torch.nonzero(((k == 0) | (k == 3)).all(1)).reshape(-1)          # the four box corners
    image[box] = box.min()
    raises(mesh, image, "no chain of glued facets")


def t4b_mesh():
    """Six tetrahedra: a ~ a' and b ~ b' through glued faces of two other pairs, while the edges (a, b) and
    (a', b') of two more tetrahedra share their classes without a glued face."""
    names = "a b c d a2 b2 e f p q r p2 q2 r2 s t u s2 t2 u2".split()
    i = {name: k for k, name in enumerate(names)}
    cells = [("a", "b", "c", "d"), ("a2", "b2", "e", "f"), ("a", "p", "q", "r"), ("a2", "p2", "q2", "r2"),
             ("b", "s", "t", "u"), ("b2", "s2", "t2", "u2")]
    conn = np.array([[i[v] for v in c] for c in cells])
    points = np.random.default_rng(0).random((len(names), 3))
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", conn)]))
    image = torch.arange(len(names))
    for x in ("a", "b", "p", "q", "s", "t"):
        image[i[x + "2"]] = i[x]
    return mesh, image


def test_check_edge_gluing():
    mesh, image = t4b_mesh()
    raises(mesh, image, r"edges .* become one edge")


def test_checks_run_in_the_documented_order():
    # a map that fails the star check also fails the vertex gluing: the star check is reported
    n = (2, 3)
    mesh, keys = grid_mesh(n)
    image = grid_image(keys, n, 1, (0,))
    k = torch.as_tensor(keys)
    p = int(torch.nonzero((k[:, 0] == 1) & (k[:, 1] == 1))[0, 0])
    q = int(torch.nonzero((k[:, 0] == 1) & (k[:, 1] == 3))[0, 0])
    image[max(p, q)] = min(p, q)                                                 # an extra, unglued pair
    raises(mesh, image, "overlap their own")


def test_no_check_without_identification(monkeypatch):
    called = []
    for name in ("_check_classes", "_check_cells", "_check_stars", "_check_distinct_cells", "_glue"):
        monkeypatch.setattr(E, name, lambda *args, _n=name: called.append(_n))
    mesh, _ = grid_mesh((3, 3, 3), seed=3)
    mesh.entities
    assert called == []


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gluing_errors_on_cuda():
    # the error paths of the connectivity checks of corner and edge classes take the min and max of int64 labels
    # with scatter_reduce_ on the device
    n = (3, 3)
    mesh, keys = grid_mesh(n, seed=7)
    image = torch.arange(mesh.n_points)
    k = torch.as_tensor(keys)
    box = torch.nonzero(((k == 0) | (k == 3)).all(1)).reshape(-1)
    image[box] = box.min()
    raises(mesh.to("cuda"), image.cuda(), "no chain of glued facets")
    mesh, image = t4b_mesh()
    raises(mesh.to("cuda"), image.cuda(), r"edges .* become one edge")


# ======================================================================================
# identify_points: inputs, accumulation, atomicity, storage
# ======================================================================================
def test_identify_points_accumulates_and_identity_is_a_no_op():
    n = (3, 4)
    mesh, keys = grid_mesh(n, seed=8)
    mesh.identify_points(torch.arange(mesh.n_points))
    assert mesh.periodic_image is None and "_periodic_image" not in mesh._buffers
    mesh.identify_points(grid_image(keys, n, 1, (0,)).numpy())
    mesh.identify_points(grid_image(keys, n, 1, (1,)).tolist())
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, (0, 1)))
    image = mesh.periodic_image
    assert torch.equal(image[image], image) and bool((image <= torch.arange(mesh.n_points)).all())


def test_identify_points_with_a_chain_pointing_upwards():
    # every member of a class names the next larger one (image[i] > i), a chain of several hops
    n = (3, 4)
    mesh, keys = grid_mesh(n, seed=22)
    target = grid_image(keys, n, 1, (0, 1))
    image = torch.arange(mesh.n_points)
    for r in torch.unique(target).tolist():
        members = torch.nonzero(target == r).reshape(-1).sort().values
        image[members[:-1]] = members[1:]
    assert int((image > torch.arange(mesh.n_points)).sum()) == int((target != torch.arange(mesh.n_points)).sum())
    mesh.identify_points(image)
    assert torch.equal(mesh.periodic_image, target)


def test_identify_points_input_errors():
    mesh, _ = grid_mesh((3, 3))
    n = mesh.n_points
    with pytest.raises(TypeError):
        mesh.identify_points(torch.arange(n, dtype=torch.float64))
    with pytest.raises(TypeError):
        mesh.identify_points(torch.zeros(n, dtype=torch.bool))
    with pytest.raises(TypeError):
        mesh.identify_points(torch.zeros(0, dtype=torch.float32))
    with pytest.raises(ValueError):
        mesh.identify_points(torch.arange(n)[None])
    with pytest.raises(ValueError):
        mesh.identify_points([])
    with pytest.raises(IndexError):
        mesh.identify_points(torch.arange(n) - 1)
    mesh.entities
    with pytest.raises(RuntimeError):
        mesh.identify_points(torch.arange(n))
    quad = Mesh(meshio.Mesh(points=np.array([[0., 0], [1, 0], [1, 1], [0, 1]]), cells=[("quad", np.array([[0, 1, 2, 3]]))]))
    quad.identify_points(torch.arange(4))                         # the identity: nothing happens
    with pytest.raises(NotImplementedError):
        quad.identify_points(torch.tensor([0, 0, 2, 3]))
    assert quad.periodic_image is None


def test_booleans_among_integers_and_integers_beyond_int64():
    n = (3, 3)
    mesh, keys = grid_mesh(n)
    N = mesh.n_points
    rest = list(range(2, N))
    for bad in ([0, True] + rest, [np.bool_(False), 1] + rest, [0, torch.tensor(True)] + rest):
        with pytest.raises(TypeError, match="bool"):          # torch.as_tensor would read the boolean as 1
            mesh.identify_points(bad)
    # durations are integers to numbers.Integral; strings, floating and complex 0-d tensors
    for bad in ([np.timedelta64(0, "ns"), 1] + rest, np.arange(N).astype("timedelta64[ns]"),
                np.array([str(i) for i in range(N)]), [torch.tensor(0.0), 1] + rest, [torch.tensor(0j), 1] + rest):
        with pytest.raises(TypeError):
            mesh.identify_points(bad)
    for big in (2 ** 63, -2 ** 63 - 1, 2 ** 64):
        with pytest.raises(IndexError):                       # torch.as_tensor raises ValueError (overflow) here
            mesh.identify_points([0, big] + rest)
    with pytest.raises(IndexError):
        mesh.identify_points(np.array([0, 2 ** 63] + rest, dtype=np.uint64))
    # 0-d tensors among the integers are converted to Python integers before the range is checked (a comparison
    # of a tensor with 2 ** 64 overflows), in a list and in a NumPy object array that holds the tensor itself
    held = np.empty(N, dtype=object)
    for i in range(N):
        held[i] = i
    held[0], held[1] = torch.tensor(0), 2 ** 64
    for bad in ([torch.tensor(0), 2 ** 64] + rest, held):
        with pytest.raises(IndexError, match="max 18446744073709551616"):
            mesh.identify_points(bad)
    with pytest.raises(IndexError, match="min -1,"):
        mesh.identify_points([torch.tensor(-1, dtype=torch.int8), 1] + rest)
    assert mesh.periodic_image is None
    image = grid_image(keys, n, 1, (0,))
    mesh.identify_points(image.tolist())                      # a plain list of integers is still read
    assert torch.equal(mesh.periodic_image, image)
    other, _ = grid_mesh(n)                                   # and a list of 0-d integer tensors of any dtype
    other.identify_points([torch.tensor(v, dtype=torch.int32 if v % 2 else torch.int64) for v in image.tolist()])
    assert torch.equal(other.periodic_image, image)


def test_storage_copies_and_state_dict():
    n = (3, 3, 3)
    mesh, _ = grid_mesh(n, seed=9)
    keys_before = list(mesh.state_dict().keys())
    mesh.make_periodic(*translations(n, range(3)))
    image = mesh.periodic_image
    assert list(mesh.state_dict().keys()) == keys_before
    with pytest.raises(AttributeError):
        mesh.periodic_image = image
    clone = mesh.clone()
    assert torch.equal(clone.periodic_image, image) and clone.periodic_image.data_ptr() != image.data_ptr()
    for copied in (copy.deepcopy(mesh), pickle.loads(pickle.dumps(mesh))):
        assert torch.equal(copied.periodic_image, image)
        assert copied.entities.n_vertex == 27 and copied.entities.boundary_facets.numel() == 0
    buffer = io.BytesIO()
    torch.save(mesh, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert torch.equal(loaded.periodic_image, image)
    # load_state_dict in both directions, strict: the keys are equal and the maps stay as they are
    plain, _ = grid_mesh(n, seed=9)
    plain.load_state_dict(mesh.state_dict(), strict=True)
    mesh.load_state_dict(plain.state_dict(), strict=True)
    assert plain.periodic_image is None and torch.equal(mesh.periodic_image, image)
    # a mesh pickled before identifications existed
    old = copy.deepcopy(plain)
    old._buffers.pop("_periodic_image", None)
    assert pickle.loads(pickle.dumps(old)).periodic_image is None


def test_inference_mode_gives_normal_tensors():
    n = (3, 3)
    mesh, keys = grid_mesh(n)
    with torch.inference_mode():
        mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    assert not mesh.periodic_image.is_inference()
    assert not any(t.is_inference() for t in mesh.entities.buffers())
    other, _ = grid_mesh(n)
    with torch.inference_mode():
        other.identify_points(grid_image(keys, n, 1, (0,)))
    assert not other.periodic_image.is_inference()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_moves_and_clone():
    n = (3, 3, 3)
    mesh, keys = grid_mesh(n, seed=10)
    mesh = mesh.to("cuda")
    mesh.make_periodic(*translations(n, range(3)))
    image = mesh.periodic_image
    assert image.is_cuda and mesh.entities.vertices.is_cuda
    assert torch.equal(image.cpu(), grid_image(keys, n, 1, range(3)))
    clone = mesh.clone()
    assert clone.periodic_image.device == clone.device
    assert clone.entities.n_vertex == 27
    assert torch.equal(mesh.cpu().periodic_image, image.cpu())


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_zero_dim_tensors_in_sequences():
    # B1: 0-d CUDA tensors among the entries of a sequence (Tensor.__array__ fails on them), with and without grad
    n, L = (3, 3), (0.3, 1.0)
    for grad in (False, True):
        mesh, keys = grid_mesh(n, L=L)
        mesh = mesh.to("cuda")
        mesh.points.requires_grad_(grad)
        x = mesh.points
        Lx, Ly = x[:, 0].max() - x[:, 0].min(), x[:, 1].max() - x[:, 1].min()        # 0.3 and 1, float64
        assert Lx.dim() == 0 and Lx.is_cuda and Lx.requires_grad == grad
        mesh.make_periodic([Lx, 0.0], (0.0, Ly), tol=torch.tensor(1e-9, device="cuda", requires_grad=grad))
        assert torch.equal(mesh.periodic_image.cpu(), grid_image(keys, n, 1, (0, 1)))
    plain, _ = grid_mesh(n)
    for bad, kind in (([torch.tensor(True, device="cuda"), 0.0], "bool"),
                      ([torch.tensor(1j, device="cuda"), 0], "complex")):
        with pytest.raises(TypeError, match=MAKE + kind):
            plain.make_periodic(bad)
    # point ids: a list of 0-d integer tensors on the GPU, and an object array that mixes devices and dtypes
    mesh, keys = grid_mesh(n)
    mesh = mesh.to("cuda")
    image = grid_image(keys, n, 1, (0,))
    mesh.identify_points([torch.tensor(v, device="cuda") for v in image.tolist()])
    assert mesh.periodic_image.is_cuda and torch.equal(mesh.periodic_image.cpu(), image)
    held = np.empty(len(image), dtype=object)
    for i, v in enumerate(image.tolist()):
        held[i] = torch.tensor(v, device="cuda" if i % 2 else "cpu", dtype=torch.int32 if i % 3 else torch.int64)
    plain.identify_points(held)
    assert torch.equal(plain.periodic_image, image)
    other, _ = grid_mesh(n)
    with pytest.raises(TypeError, match="bool"):
        other.identify_points([torch.tensor(False, device="cuda")] + list(range(1, len(image))))
    with pytest.raises(IndexError, match="max 18446744073709551616"):
        other.identify_points([torch.tensor(0, device="cuda"), 2 ** 64] + list(range(2, len(image))))


# ======================================================================================
# make_periodic: arguments, candidates, matcher, G1, G2
# ======================================================================================
@pytest.mark.parametrize("case", ["0.3", "2pi", "1e-40", "1e40"])
def test_periods_given_as_python_sequences_are_read_in_float64(case):
    # through the default dtype (float32), 0.3 and 2 pi miss by 1e-8 and 2e-7, 1e-40 is a float32 subnormal
    # off by 5e-46 and 1e40 overflows; the tolerances are 1.9e-12, 2e-11, 2.6e-52 and 2.6e28
    if case == "0.3":
        n, L, T = (3, 3), (0.3, 1.0), ([0.3, 0.0], (0.0, 1.0))
    elif case == "2pi":
        L = (2 * math.pi,) * 3
        n, T = (3, 3, 3), ([2 * math.pi, 0, 0], (0, 2 * math.pi, 0), [0.0, 0.0, 2 * math.pi])
    else:
        s = float(case)
        n, L, T = (3, 3), (s, s), ([s, 0.0], (0.0, s))
    mesh, keys = grid_mesh(n, L=L, seed=24)
    mesh.make_periodic(*T)
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, range(len(n))))


def test_translation_tensors_keep_their_own_dtype():
    # a tensor, also a 0-d one in a sequence, and a NumPy scalar are read from their own dtype: float32 and
    # bfloat16 hold 0.30000001192092896 and 0.30078125, 1e-8 and 8e-4 away from the period (tol 1.9e-12)
    n, L = (3, 3), (0.3, 1.0)
    mesh, keys = grid_mesh(n, L=L)
    expected = grid_image(keys, n, 1, (0, 1))
    for bad in (torch.tensor([0.3, 0.0], dtype=torch.float32), [torch.tensor(0.3, dtype=torch.float32), 0.0],
                (torch.tensor(0.3, dtype=torch.bfloat16), 0), [np.float32(0.3), 0.0]):
        with pytest.raises(ValueError, match=NO_PAIR):
            mesh.make_periodic(bad, [0.0, 1.0])
    assert mesh.periodic_image is None
    for good in (torch.tensor([0.3, 0.0], dtype=DT), [torch.tensor(0.3, dtype=DT), 0.0], [np.float64(0.3), 0],
                 np.array([0.3, 0.0])):
        other, _ = grid_mesh(n, L=L)
        other.make_periodic(good, [np.float64(0.0), torch.tensor(1.0, dtype=DT)])
        assert torch.equal(other.periodic_image, expected)
    other, _ = grid_mesh(n, L=L)
    other.make_periodic(np.array([0.3, 0.0]), np.array([0, 1]))     # NumPy arrays: float64, also from integers
    assert torch.equal(other.periodic_image, expected)


def test_zero_dim_tensors_in_sequences():
    # B1: the leaves of a sequence are read one by one, a 0-d tensor through item(), exactly from its own dtype,
    # with or without grad; NumPy's array coercion would call Tensor.__array__ on it, which needs a CPU tensor
    # without grad of a dtype NumPy has (CUDA: test_cuda_zero_dim_tensors_in_sequences)
    t = torch.tensor(0.3, dtype=DT, requires_grad=True)
    shape, leaves = P._python_entries([t, 0.0])
    assert shape == (2,) and leaves[0] is t                    # the tensor itself reaches _entry_kinds
    assert P._python_entries(((t, 1), [2.0, np.float64(3.0)]))[0] == (2, 2)
    assert P._python_entries([[t, 1], [2.0]]) is None          # ragged
    assert P._python_entries([np.array([1, 2]), torch.tensor([3.0, 4.0])])[0] == (2, 2)
    assert P._python_entries(range(3)) == ((3,), [0, 1, 2])
    assert P._entry_kinds([torch.tensor(True), 1]) == {"bool", "integer"}
    assert P._entry_kinds([torch.tensor(1j), torch.tensor(1, dtype=torch.uint8), t]) == {"complex", "integer", "real"}
    assert P._entry_kinds([torch.tensor([1.0]), np.timedelta64(1, "s")]) == {"other"}
    n, L = (3, 3), (0.3, 1.0)
    for grad in (False, True):                                 # a length computed from the points of the mesh
        mesh, keys = grid_mesh(n, L=L)
        mesh.points.requires_grad_(grad)
        x = mesh.points
        Lx, Ly = x[:, 0].max() - x[:, 0].min(), x[:, 1].max() - x[:, 1].min()        # 0.3 and 1, float64
        assert Lx.dim() == 0 and Lx.requires_grad == grad
        mesh.make_periodic([Lx, 0.0], (0.0, Ly), tol=torch.tensor(1e-9, dtype=DT, requires_grad=grad))
        assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, (0, 1)))
    held = np.empty(2, dtype=object)                           # a NumPy object array that holds the tensor
    held[0], held[1] = t, 0.0
    mesh, keys = grid_mesh(n, L=L)
    mesh.make_periodic(held, (torch.zeros((), dtype=DT, requires_grad=True), torch.tensor(1.0, dtype=DT)))
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, (0, 1)))
    # other real dtypes on the unit square: bfloat16, integers
    for a in ([torch.tensor(1.0, dtype=torch.bfloat16), 0.0], [torch.tensor(1), 0],
              (torch.tensor(1, dtype=torch.uint8), torch.tensor(0, dtype=torch.int32))):
        mesh, keys = grid_mesh(n)
        mesh.make_periodic(a)
        assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, (0,)))
    mesh, _ = grid_mesh(n)
    for bad, kind in (([torch.tensor(True), 0.0], "bool"), ([torch.tensor(1.0), torch.tensor(False)], "bool"),
                      ([torch.tensor(1 + 0j), 0.0], "complex"), ([torch.tensor([1.0]), 0.0], "ragged")):
        with pytest.raises(TypeError, match=MAKE + kind):
            mesh.make_periodic(bad)
    assert mesh.periodic_image is None


def test_translations_of_dates_strings_and_records():
    # B2, B3: typed NumPy arrays that are not of numbers raise TypeError, also when empty (where a shape error
    # would otherwise come first); NumPy durations are integers to numbers.Integral, and are rejected too
    mesh, _ = grid_mesh((3, 3))
    for bad in (np.array([1, 0], dtype="timedelta64[ns]"), np.array([1, 0], dtype="datetime64[ns]"),
                np.array([1, 0], dtype="timedelta64[M]"), np.array(["1", "0"]), np.array([b"1", b"0"]),
                np.zeros(2, dtype="V8"), np.array([], dtype=str), np.empty((0, 2), dtype=str),
                np.array([], dtype="datetime64[D]"), np.array([], dtype=bool), np.array([True, False]),
                [np.timedelta64(1, "ns"), 0], (np.datetime64("2020-01-01"), 0.0), [np.str_("1"), 0.0]):
        with pytest.raises(TypeError, match=MAKE + "translation 0"):
            mesh.make_periodic(bad)
    for tol in (np.timedelta64(1, "ns"), np.datetime64("2020-01-01"), np.str_("1e-6")):
        with pytest.raises(TypeError, match=MAKE + "tol"):
            mesh.make_periodic([1.0, 0.0], tol=tol)
    assert mesh.periodic_image is None


def test_one_matrix_of_translations_gets_a_hint():
    mesh, _ = grid_mesh((3, 3))
    hint = MAKE + r"got one \[k, D\] = \[\d, 2\] matrix; pass every translation as an argument of its own"
    for matrix in ([[1.0, 0], [0, 1.0]], ((1.0, 0.0),), [[1.0, 0], [0, 1.0], [1.0, 1.0]], np.eye(2),
                   torch.eye(2, dtype=DT), [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]):
        with pytest.raises(ValueError, match=hint):
            mesh.make_periodic(matrix)
    with pytest.raises(ValueError, match=MAKE + r"translation 1 must have the shape \[D\] = \[2\], got \[1, 2\]"):
        mesh.make_periodic([1.0, 0.0], [[0.0, 1.0]])            # among other translations: no hint
    assert mesh.periodic_image is None


def test_boundary_corners_are_the_corners_of_boundary_facets():
    n = (3, 4)
    mesh, keys = grid_mesh(n, order=2, seed=11)
    corners = mesh.elements()[:, :3]
    got = P.boundary_corners(corners, mesh.n_points)
    k = torch.as_tensor(keys)
    expected = torch.nonzero(((k % 2) == 0).all(1) & ((k[:, 0] == 0) | (k[:, 0] == 6) | (k[:, 1] == 0)
                                                      | (k[:, 1] == 8))).reshape(-1)
    assert torch.equal(got, expected)


def test_matcher_predicate_is_symmetric_and_shift_free(monkeypatch):
    ids = torch.arange(2)
    # exactly representable numbers whose differences round differently forwards and backwards
    x = np.array([[2.0 ** -53], [1.0 - 2.0 ** -40]])
    with pytest.raises(ValueError, match=NO_PAIR):
        P.match(x, ids, torch.tensor([[1.0]], dtype=DT), 2.0 ** -40)
    # far from the origin, with tol = 1e-12 below ulp(1e8) = 1.5e-8: the KD-tree is built and queried on the
    # coordinates shifted by their minimum, so its query points and the distance bound tol + 16 eps S of the
    # queries are at the scale of the box (S = 1), not of the coordinates (S = 3e8, a bound of tol + 1.1e-6).
    # Decisions alone cannot see the shift: the predicate subtracts coordinates within a factor of 2 of each
    # other, exactly with or without it (Sterbenz), and the bound grows with S
    from scipy.spatial import cKDTree
    queries, bounds = [], []

    class Spy(cKDTree):
        def query(self, q, *args, distance_upper_bound=np.inf, **kwargs):
            queries.append(float(np.abs(q).max()))
            bounds.append(distance_upper_bound)
            return super().query(q, *args, distance_upper_bound=distance_upper_bound, **kwargs)
    monkeypatch.setattr("scipy.spatial.cKDTree", Spy)
    x = np.array([[1e8, -3e8], [1e8 + 0.25, -3e8], [1e8 + 0.5, -3e8 + 0.5]])      # exact
    pairs = P.match(x, torch.arange(3), torch.tensor([[0.5, 0.5]], dtype=DT), 1e-12)
    assert pairs[0][0].tolist() == [0] and pairs[0][1].tolist() == [2]
    assert max(queries) <= 1.0 and max(bounds) <= 1e-12 + 1e-13
    # the inexact fl(1e8 + 0.3) is 3e-9 away from 1e8 + 0.3, which no tol below that pairs, shift or not; the
    # difference of the coordinates, exact, pairs them
    x = np.array([[1e8], [1e8 + 0.3]])
    with pytest.raises(ValueError, match=NO_PAIR):
        P.match(x, ids, torch.tensor([[0.3]], dtype=DT), 1e-12)
    pairs = P.match(x, ids, torch.tensor([[x[1, 0] - x[0, 0]]], dtype=DT), 1e-12)
    assert pairs[0][0].tolist() == [0] and pairs[0][1].tolist() == [1]
    assert max(bounds) <= 1e-12 + 1e-13


def test_matcher_ambiguities():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    ids = torch.tensor([10, 11, 12])
    with pytest.raises(ValueError, match=MAKE + "both a"):              # 1 has a +a and a -a partner
        P.match(x, ids, torch.tensor([[1.0, 0.0]], dtype=DT), 1e-9)
    x = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.1]])
    with pytest.raises(ValueError, match=MAKE + r"two \+a partners"):
        P.match(x, ids, torch.tensor([[1.0, 0.0]], dtype=DT), 0.2)
    x = np.array([[0.0, 0.0], [0.0, 0.1], [1.0, 0.0]])
    with pytest.raises(ValueError, match=MAKE + "two -a partners"):
        P.match(x, ids, torch.tensor([[1.0, 0.0]], dtype=DT), 0.2)


def test_matcher_points_straddling_any_grid():
    # pairs found whatever the position relative to a grid of width tol or 2 tol
    tol = 1e-3
    rng = np.random.default_rng(12)
    m = 200
    # points 7 tol apart, each anywhere in its cell of a grid of width tol, partners within 0.9 tol
    left = np.stack([rng.uniform(-0.45, 0.45, m), 7 * np.arange(m) + 0.5 + rng.uniform(-0.49, 0.49, m)], 1) * tol
    right = left + np.array([1.0, 0.0]) + rng.uniform(-0.45, 0.45, (m, 2)) * tol
    x = np.concatenate([left, right])
    pairs = P.match(x, torch.arange(400), torch.tensor([[1.0, 0.0]], dtype=DT), tol)
    assert pairs[0][0].tolist() == list(range(200)) and pairs[0][1].tolist() == list(range(200, 400))


def _box_candidates(seed=13, L=(2.0, 3.0, 1.0), origin=(100.0, -7.0, 3.0)):
    n = (4, 5, 3)
    mesh, _ = grid_mesh(n, seed=seed, L=L, origin=origin)
    candidates = P.boundary_corners(mesh.elements()[:, :4], mesh.n_points)
    vectors = torch.tensor(translations(n, range(3), L=L), dtype=DT)
    return mesh.points[candidates].double().numpy(), candidates, vectors


def test_matcher_bound_changes_no_result(monkeypatch):
    # the distance bound of the queries only prunes candidates that cannot satisfy the predicate
    x, candidates, vectors = _box_candidates()
    bounded = P.match(x, candidates, vectors, 1e-9)
    from scipy.spatial import cKDTree

    class Unbounded(cKDTree):
        def query(self, *args, distance_upper_bound=np.inf, **kwargs):
            return super().query(*args, **kwargs)
    monkeypatch.setattr("scipy.spatial.cKDTree", Unbounded)
    unbounded = P.match(x, candidates, vectors, 1e-9)
    for (a, b), (c, d) in zip(bounded, unbounded):
        assert torch.equal(a, c) and torch.equal(b, d)


def test_matcher_chunks_change_no_result_and_fail_fast(monkeypatch):
    x, candidates, vectors = _box_candidates(seed=17, L=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    whole = P.match(x, candidates, vectors, 1e-9)
    for chunk in (7, x.shape[0] - 1):                  # the second leaves a last chunk of one row
        monkeypatch.setattr(P, "_QUERY_CHUNK", chunk)
        chunked = P.match(x, candidates, vectors, 1e-9)
        for (a, b), (c, d) in zip(whole, chunked):
            assert torch.equal(a, c) and torch.equal(b, d)
    # a tolerance far too large stops at the first chunk with an ambiguous point
    monkeypatch.setattr(P, "_QUERY_CHUNK", 7)
    from scipy.spatial import cKDTree
    calls = []

    class Counting(cKDTree):
        def query(self, *args, **kwargs):
            calls.append(1)
            return super().query(*args, **kwargs)
    monkeypatch.setattr("scipy.spatial.cKDTree", Counting)
    big, _ = grid_mesh((60, 3))
    candidates = P.boundary_corners(big.elements()[:, :3], big.n_points)
    with pytest.raises(ValueError, match=MAKE + r"two \+a partners"):
        P.match(big.points[candidates].double().numpy(), candidates, torch.tensor([[0.0, 1.0]], dtype=DT), 0.4)
    assert len(calls) <= 2


@pytest.mark.parametrize("D, order", [(2, 1), (2, 2), (2, 3), (2, 6), (2, 10), (3, 1), (3, 2), (3, 3), (3, 4)])
def test_lattice_slots_hold_the_embedded_lattice(D, order):
    cell = Triangle if D == 2 else Tetrahedron
    slots = P.lattice_slots(cell, order)
    ref = cell.get_basis(order, torch.float64)
    verts = cell.points.double()
    lattice = [k for k in itertools.product(range(order + 1), repeat=D) if sum(k) == order]
    for code, loc in enumerate(itertools.permutations(range(D + 1), D)):
        for q, k in enumerate(lattice):
            point = sum(k[a] / order * verts[loc[a]] for a in range(D))
            assert torch.allclose(ref[slots[code, q]], point, atol=1e-12)


def placeholder_tetra_mesh(order, monkeypatch):
    """A Kuhn box 3 x 3 x 3 of tetrahedra of ``order`` whose higher-order nodes are placeholders at the cell
    centres; the constructor's node-ordering check is bypassed, since it calls ``Tetrahedron.get_basis``, which
    raises ``IndexError`` for orders 5 to 10."""
    nb = (order + 1) * (order + 2) * (order + 3) // 6
    corners, grid = grid_cells((3, 3, 3))
    extra = nb - 4
    base = len(grid)
    rows = np.concatenate([corners, base + np.arange(len(corners) * extra).reshape(len(corners), extra)], 1)
    points = np.concatenate([grid.astype(np.float64), np.repeat(grid[corners].mean(1), extra, axis=0)])
    with monkeypatch.context() as patch:
        patch.setattr(Mesh, "check_node_ordering", lambda self, raise_on_error=True: {})
        mesh = Mesh(meshio.Mesh(points=points, cells=[(f"tetra{nb}", rows)]))
    image = torch.cat([grid_image(grid, (3, 3, 3), 1, (0, 1, 2)), torch.arange(base, len(points))])
    return mesh, image


@pytest.mark.parametrize("order", [5, 6, 7, 8, 9, 10])
def test_tetrahedra_of_order_5_and_above(order, monkeypatch):
    # make_periodic raises NotImplementedError, before the arguments are looked at; identify_points,
    # which reads the corners alone, works
    mesh, image = placeholder_tetra_mesh(order, monkeypatch)
    for args, kwargs in ((([3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]), {}), ((), {}), (([True, 0, 0],), {}),
                         (([3.0, 0, 0],), {"tol": "x"})):
        with pytest.raises(NotImplementedError, match=MAKE + "order"):
            mesh.make_periodic(*args, **kwargs)
    with pytest.raises(NotImplementedError, match=MAKE + "order"):       # the slot table refuses them itself
        P.lattice_slots(Tetrahedron, order)
    assert mesh.periodic_image is None and "_entities" not in mesh._modules
    mesh.identify_points(image)
    assert torch.equal(mesh.periodic_image, image)
    assert_quotient(mesh.entities, quotient(mesh, image))
    assert mesh.entities.n_vertex == 27 and mesh.entities.boundary_facets.numel() == 0


def test_g1_swapped_edge_nodes_of_order_three():
    n = (3, 3)
    mesh, keys = grid_mesh(n, order=3)
    conn = mesh.cells["triangle10"].clone()
    k = torch.as_tensor(keys)
    slots, _ = Triangle.classify_nodes(3)
    # a cell with an edge on the side x = 1 (lattice position 9): swap the two nodes of that edge
    for e in range(conn.shape[0]):
        on_side = [i for i, (kind, a, j) in enumerate(slots) if kind == "edge"
                   and bool((k[conn[e, Triangle.edge[a]], 0] == 9).all())]
        if on_side:
            i, j = on_side
            conn[e, [i, j]] = conn[e, [j, i]]
            break
    with pytest.warns(RuntimeWarning):
        bad = Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=[("triangle10", conn.numpy())]))
    with pytest.raises(ValueError, match=MAKE + "not translates"):
        bad.make_periodic([1.0, 0.0])
    assert bad.periodic_image is None and "_entities" not in bad._modules


@pytest.mark.parametrize("order", [2, 4])
def test_g1_swapped_nodes_on_a_facet_of_a_tetrahedron(order):
    # order 2: two mid-edge nodes of a face on the side x = 1; order 4: two of the three nodes inside it
    n = (3, 3, 3)
    mesh, keys = grid_mesh(n, order=order)
    element_type = TYPES[3, order]
    conn = mesh.cells[element_type].clone()
    k = torch.as_tensor(keys)
    side = n[0] * order
    slots, _ = Tetrahedron.classify_nodes(order)
    kind = "edge" if order == 2 else "interior"
    for e in range(conn.shape[0]):
        if int((k[conn[e, :4], 0] == side).sum()) != 3:
            continue
        on_face = [i for i, (what, _, _) in enumerate(slots) if what == kind and int(k[conn[e, i], 0]) == side]
        assert len(on_face) == 3
        i, j = on_face[:2]
        conn[e, [i, j]] = conn[e, [j, i]]
        break
    else:
        pytest.fail("no cell with a face on the side x = 1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # order 2: the node-ordering check notices one cell
        bad = Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=[(element_type, conn.numpy())]))
    with pytest.raises(ValueError, match=MAKE + "not translates"):
        bad.make_periodic([1.0, 0.0, 0.0])
    assert bad.periodic_image is None and "_entities" not in bad._modules
    mesh.make_periodic([1.0, 0.0, 0.0])                         # the unswapped mesh is fine


def test_g1_curved_copy_that_is_not_a_translate():
    n = (3, 3)
    mesh, keys = grid_mesh(n, order=2)
    points = mesh.points.clone()
    k = torch.as_tensor(keys)
    middle = torch.nonzero((k[:, 0] == 6) & (k[:, 1] % 2 == 1)).reshape(-1)[0]    # a mid-edge node on x = 1
    points[middle, 0] += 1e-4
    bad = Mesh(meshio.Mesh(points=points.numpy(), cells=[("triangle6", mesh.cells["triangle6"].numpy())]))
    with pytest.raises(ValueError, match=MAKE + "not translates"):
        bad.make_periodic([1.0, 0.0])
    bad.make_periodic([1.0, 0.0], tol=1e-4)          # within 2 tol: accepted
    assert bad.periodic_image is not None


def cracked_mesh():
    """A 4 x 3 grid of triangles cut along x = 2: the points of the cut are doubled for the cells right of it.
    Gluing the two sides of the cut back is a valid identification whose glued facets coincide."""
    corners, grid = grid_cells((4, 3))
    n_grid = len(grid)
    on_cut = grid[:, 0] == 2
    copy_of = np.full(n_grid, -1)
    copy_of[on_cut] = n_grid + np.arange(int(on_cut.sum()))
    right = grid[corners][:, :, 0].min(1) >= 2
    sub = corners[right]
    sub = np.where(on_cut[sub], copy_of[sub], sub)
    corners = corners.copy()
    corners[right] = sub
    points = np.concatenate([grid, grid[on_cut]]).astype(np.float64)
    image = np.arange(len(points))
    image[n_grid:] = np.nonzero(on_cut)[0]
    return Mesh(meshio.Mesh(points=points, cells=[("triangle", corners)])), torch.as_tensor(image)


def test_g1_coinciding_copies():
    # unreachable through make_periodic (two coinciding class members would be ambiguous partners): the
    # check itself, on a gluing that identify_points accepts
    mesh, image = cracked_mesh()
    mesh.identify_points(image)
    ent = mesh.entities
    assert ent.periodic_facets.numel() == 3 and ent.boundary_facets.numel() == 14
    with pytest.raises(ValueError, match=MAKE + "coincide"):
        P.check_translates(mesh, ent, Triangle, 1, 1e-9)


def two_boxes(D):
    """Two unit boxes, translates of each other by 3 e_1, each split from an interior centre point."""
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=D)))
    cells, points = [], []
    for shift in (0.0, 3.0):
        offset = len(points)
        box = corners + np.eye(D)[0] * shift
        points.extend(box.tolist())
        points.append((box.mean(0)).tolist())
        centre = offset + len(box)
        index = {tuple(c): offset + i for i, c in enumerate(corners.tolist())}
        if D == 2:
            for a, b in (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))):
                cells.append([index[tuple(map(float, a))], index[tuple(map(float, b))], centre])
        else:
            for d in range(3):
                for side in (0.0, 1.0):
                    face = [c for c in corners.tolist() if c[d] == side]
                    lo = min(face)
                    hi = max(face)
                    others = [c for c in face if c not in (lo, hi)]
                    for o in others:                                           # the min-max diagonal
                        cells.append([index[tuple(lo)], index[tuple(hi)], index[tuple(o)], centre])
    return Mesh(meshio.Mesh(points=np.array(points), cells=[("triangle" if D == 2 else "tetra", np.array(cells))]))


@pytest.mark.parametrize("D", [2, 3])
def test_g1_normals_of_two_disjoint_boxes(D):
    mesh = two_boxes(D)
    a = [3.0] + [0.0] * (D - 1)
    with pytest.raises(ValueError, match=MAKE + "face the same way"):
        mesh.make_periodic(a)
    assert mesh.periodic_image is None
    # the topology alone is a valid gluing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = torch.arange(mesh.n_points)
        half = mesh.n_points // 2
        image[half:half + 2 ** D] = torch.arange(2 ** D)
        mesh.identify_points(image)
    assert mesh.entities.periodic_facets.numel() == (4 if D == 2 else 12)


def flipped_layer_mesh(n=(3, 3, 3), flip=(1, 1)):
    """Kuhn cubes, except the layer next to x = n_1, split from cube centres, whose square (j, k) of the
    side x = n_1 is cut by the other diagonal."""
    corners, grid = grid_cells(n)
    shape = tuple(k + 1 for k in n)
    idx = np.arange(int(np.prod(shape))).reshape(shape)
    keep = grid[corners].max(1)[:, 0] <= n[0] - 1                       # Kuhn cells of the cubes i < n_1 - 1
    cells = [c for c in corners[keep].tolist()]
    points = grid.astype(np.float64).tolist()
    i = n[0] - 1
    for j in range(n[1]):
        for k in range(n[2]):
            centre = len(points)
            points.append([i + 0.5, j + 0.5, k + 0.5])
            cube = [(i + a, j + b, k + c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
            for d in range(3):
                for side in (0, 1):
                    face = [c for c in cube if c[d] == cube[0][d] + side]
                    lo, hi = min(face), max(face)
                    others = [c for c in face if c not in (lo, hi)]
                    if d == 0 and side == 1 and (j, k) == flip:
                        lo, hi = others
                        others = [min(face), max(face)]
                    for o in others:
                        cells.append([idx[lo], idx[hi], idx[o], centre])
    L = np.asarray(n, dtype=np.float64)
    return Mesh(meshio.Mesh(points=np.array(points), cells=[("tetra", np.array(cells))])), L


def test_g2_flipped_diagonal_warns():
    mesh, L = flipped_layer_mesh()
    with pytest.warns(UserWarning, match="not glued"):
        mesh.make_periodic([L[0], 0.0, 0.0])
    assert mesh.periodic_image is not None
    # without the flip, no warning
    plain, L = flipped_layer_mesh(flip=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain.make_periodic([L[0], 0.0, 0.0], [0.0, L[1], 0.0])


def test_make_periodic_input_errors_and_order():
    n = (3, 3)
    mesh, _ = grid_mesh(n)
    for bad, error in ((([1.0, 0.0, 0.0],), ValueError), ((), ValueError), (([0.0, 0.0],), ValueError),
                       (([float("nan"), 0.0],), ValueError), (([True, False],), TypeError),
                       (([True, 0.0],), TypeError), (([1, False],), TypeError), (((np.bool_(True), 0.0),), TypeError),
                       (([torch.tensor(True), 0.0],), TypeError), ((torch.tensor([True, False]),), TypeError),
                       (([1j, 0],), TypeError), ((np.array([1j, 0]),), TypeError), ((["a", "b"],), TypeError),
                       (([[1.0, 0], [0], [1.0]],), TypeError), (([10 ** 400, 0],), ValueError),
                       (([[1.0, 0], [0, 1.0]],), ValueError)):
        with pytest.raises(error, match=MAKE):
            mesh.make_periodic(*bad)
    for tol, error in ((True, TypeError), (1j, TypeError), ("1e-6", TypeError), (torch.tensor([1e-6]), TypeError),
                       (0.0, ValueError), (-1.0, ValueError), (float("inf"), ValueError), (float("nan"), ValueError),
                       (10 ** 400, ValueError)):
        with pytest.raises(error, match=MAKE + "tol"):
            mesh.make_periodic([1.0, 0.0], tol=tol)
    for tol, value in ((10 ** 400, "inf"), (-10 ** 400, "-inf"), (-2, "-2.0")):      # beyond float64: its sign
        with pytest.raises(ValueError, match=MAKE + f"tol must be a positive finite number, got {value}$"):
            mesh.make_periodic([1.0, 0.0], tol=tol)
    with pytest.raises(ValueError, match=MAKE + "2 tol"):
        mesh.make_periodic([1.0, 0.0], tol=0.5)
    quarter, _ = grid_mesh((4, 3))
    with pytest.raises(ValueError, match=MAKE + "fraction of the period"):
        quarter.make_periodic([0.5, 0.0], tol=1e-3)
    with pytest.raises(ValueError, match=NO_PAIR):
        mesh.make_periodic([1.0, 0.5])
    assert mesh.periodic_image is None
    mesh.make_periodic([1.0, 0.0], tol=torch.tensor(1e-6))
    with pytest.raises(RuntimeError, match=MAKE):
        mesh.make_periodic([0.0, 1.0])
    origin = Mesh(meshio.Mesh(points=np.zeros((3, 2)), cells=[("triangle", np.array([[0, 1, 2]]))]))
    with pytest.raises(ValueError, match=MAKE + "pass tol"):
        origin.make_periodic([1.0, 0.0])
    outside = Mesh(meshio.Mesh(points=np.zeros((3, 2)), cells=[("triangle", np.array([[0, 1, 2]]))]))
    outside.cells["triangle"][0, 2] = 7                           # a connectivity that leaves the points
    with pytest.raises(ValueError, match=MAKE + "outside"):
        outside.make_periodic([1.0, 0.0])
    degenerate, _ = grid_mesh(n)
    degenerate.cells["triangle"][4, 1] = degenerate.cells["triangle"][4, 0]     # an interior cell repeats a corner
    with pytest.raises(ValueError, match=MAKE + "repeat a corner vertex"):
        degenerate.make_periodic([1.0, 0.0])
    assert degenerate.periodic_image is None
    quad = Mesh(meshio.Mesh(points=np.array([[0., 0], [1, 0], [1, 1], [0, 1]]), cells=[("quad", np.array([[0, 1, 2, 3]]))]))
    with pytest.raises(NotImplementedError, match=MAKE):
        quad.make_periodic([True, 0.0])


def test_make_periodic_with_a_tiny_tolerance():
    n = (3, 3, 3)
    mesh, keys = grid_mesh(n, seed=23)
    mesh.make_periodic(*translations(n, range(3)), tol=1e-30)
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, range(3)))


def test_make_periodic_far_from_origin_float32_and_huge_tolerance():
    n = (4, 3)
    mesh, keys = grid_mesh(n, L=(2.0, 1.5), origin=(1e6, -3e5), seed=14)
    mesh.make_periodic([2.0, 0.0], [0.0, 1.5])
    assert torch.equal(mesh.periodic_image, grid_image(keys, n, 1, (0, 1)))
    fine = (40, 3)
    mesh, keys = grid_mesh(fine, L=(1.0, 1e-3), dtype=np.float32, seed=15)
    mesh.make_periodic([1.0, 0.0])
    assert torch.equal(mesh.periodic_image, grid_image(keys, fine, 1, (0,)))
    mesh, _ = grid_mesh((60, 3), L=(1.0, 1.0))
    with pytest.raises(ValueError, match=MAKE + "two"):
        mesh.make_periodic([0.0, 1.0], tol=0.4)


# ======================================================================================
# downstream: spaces and the example
# ======================================================================================
def test_lagrange_raises_before_the_entities():
    from tensormesh.space import FunctionSpace
    n = (3, 3)
    mesh, keys = grid_mesh(n)
    mesh.identify_points(grid_image(keys, n, 1, (0,)))
    with pytest.raises(NotImplementedError):
        FunctionSpace(mesh, "Lagrange", 1)
    assert "_entities" not in mesh._modules
    FunctionSpace(mesh, "DG", 1)


@pytest.mark.parametrize("family", ["N1curl", "RT"])
def test_edge_and_face_functionals_follow_the_representatives(family):
    # constant fields are reproduced exactly only if the orientation of every edge functional is the one of
    # the canonical frame (vertex_g2l), also next to the glued sides of a 3-D box
    from tensormesh.space import FunctionSpace
    n = (3, 3, 3)
    mesh, _ = grid_mesh(n, seed=16)
    mesh.make_periodic(*translations(n, range(3)))
    V = FunctionSpace(mesh, family, 2)
    c = torch.tensor([0.3, -1.1, 0.7], dtype=DT)
    u = V.interpolate(lambda x: c.expand(x.shape[0], 3))
    value = V.evaluator(quadrature_order=4).value(u)
    assert torch.allclose(value, c.expand_as(value), atol=1e-11)


def test_example_runs_in_a_periodic_box():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "fluid", "dg_euler", "isentropic_vortex.py")
    spec = importlib.util.spec_from_file_location("isentropic_vortex_periodic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = module.run(4, 1, t_end=0.5, periodic=True)
    assert out["steps"] > 0 and out["n_dofs"] == 2 * 16 * 3
    assert bool(torch.isfinite(out["error"]).all())
    x = torch.tensor([[9.9, -9.9], [-9.9, 9.9], [0.3, 0.2]], dtype=DT)
    # the wrapped vortex at t = 20 is the one at t = 0, and it is periodic
    assert torch.allclose(module.exact_periodic(x, 20.0), module.exact_periodic(x, 0.0), atol=1e-12)
    assert torch.allclose(module.exact_periodic(x + torch.tensor([20.0, 0.0], dtype=DT), 1.3),
                          module.exact_periodic(x, 1.3), atol=1e-12)
