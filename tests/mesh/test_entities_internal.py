"""White-box tests of the row grouping in :mod:`tensormesh.mesh.entities`.

:class:`~tensormesh.mesh.MeshEntities` numbers edges and faces by packing the
sorted vertex ids of each one into a single int64 key and sorting the keys
stably. The key of a face overflows only on meshes with more than 2 097 151
vertices; there the rows are compared through several keys, sorted one after
the other. These tests force that fallback on small inputs by lowering
``_INT64_MAX`` and compare it with the packed path and with a brute force,
including the stability the build relies on: the first occurrence of every
edge and facet is the one in the lowest cell.
"""
import itertools

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.mesh import MeshEntities
from tensormesh.mesh import entities as entities_module
from tensormesh.mesh.entities import _group, _pack


def _columns(rows):
    return [rows[:, j] for j in range(rows.shape[1])]


def _brute_force_groups(rows):
    """Unique rows in lexicographic order, first index and count of each, group of each row."""
    rows = [tuple(r) for r in rows.tolist()]
    unique = sorted(set(rows))
    group = {r: g for g, r in enumerate(unique)}
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(r, i)
    return (unique, [first[r] for r in unique], [rows.count(r) for r in unique],
            [group[r] for r in rows])


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("columns_per_key", [None, 2, 1])
def test_pack_keys_compare_rows_lexicographically(monkeypatch, width, columns_per_key):
    base = 7
    if columns_per_key is not None:
        monkeypatch.setattr(entities_module, "_INT64_MAX", base ** columns_per_key - 1)
    rows = torch.randint(base, (300, width), generator=torch.Generator().manual_seed(width))
    original = rows.clone()
    keys = _pack(_columns(rows), base)
    assert torch.equal(rows, original)              # the columns are not modified
    per_key = width if columns_per_key is None else columns_per_key
    assert len(keys) == -(-width // per_key)
    by_keys = sorted(range(len(rows)), key=lambda i: tuple(int(k[i]) for k in keys))
    by_rows = sorted(range(len(rows)), key=lambda i: tuple(rows[i].tolist()))
    assert by_keys == by_rows


@pytest.mark.parametrize("width", [2, 3])
def test_group_fallback_matches_packed_path_and_brute_force(monkeypatch, width):
    base = 5                                        # few distinct rows: many repeats
    rows = torch.randint(base, (400, width), generator=torch.Generator().manual_seed(10 + width))
    keys = _pack(_columns(rows), base)
    assert len(keys) == 1
    packed = _group(keys)
    assert keys == []                               # the caller's keys are released
    monkeypatch.setattr(entities_module, "_INT64_MAX", base - 1)
    keys = _pack(_columns(rows), base)
    assert len(keys) == width                       # one key per column: the fallback
    fallback = _group(keys)
    assert keys == []
    for a, b in zip(packed, fallback):
        assert torch.equal(a, b)

    order, starts, counts, inverse = fallback
    unique, first, count, group = _brute_force_groups(rows)
    assert rows[order[starts]].tolist() == [list(r) for r in unique]
    assert order[starts].tolist() == first          # the first occurrence opens its group
    assert counts.tolist() == count
    assert inverse.tolist() == group
    for s, c in zip(starts.tolist(), counts.tolist()):
        within = order[s:s + c]
        assert bool((within[1:] > within[:-1]).all())   # stable: indices ascending in a group


def test_group_empty_input(monkeypatch):
    empty = torch.zeros((0, 3), dtype=torch.long)
    for limit in (None, 4):
        if limit is not None:
            monkeypatch.setattr(entities_module, "_INT64_MAX", limit)
        order, starts, counts, inverse = _group(_pack(_columns(empty), 5))
        assert order.shape == starts.shape == counts.shape == inverse.shape == (0,)


def _scrambled(points, cells, element_type, seed):
    rng = np.random.default_rng(seed)
    cells = cells[rng.permutation(len(cells))]
    cells = np.take_along_axis(cells, np.argsort(rng.random(cells.shape), axis=1), axis=1)
    return Mesh(meshio.Mesh(points=points, cells=[(element_type, cells)]))


def _triangle_mesh():
    n = 6
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return _scrambled(np.stack([x.ravel(), y.ravel()], 1), cells, "triangle", 0)


def _tetrahedron_mesh():
    n = 3                                           # Kuhn subdivision, 6 tetrahedra per cube
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    i, j, k = (g.ravel() for g in np.meshgrid(*(np.arange(n),) * 3, indexing="ij"))
    cells = []
    for axes in itertools.permutations(range(3)):
        step = np.zeros(3, dtype=int)
        path = [idx[i, j, k]]
        for axis in axes:
            step[axis] = 1
            path.append(idx[i + step[0], j + step[1], k + step[2]])
        cells.append(np.stack(path, 1))
    x = np.linspace(0, 1, n + 1)
    points = np.stack([g.ravel() for g in np.meshgrid(x, x, x, indexing="ij")], 1)
    return _scrambled(points, np.concatenate(cells), "tetra", 1)


BUFFERS = ["vertices", "vertex_g2l", "edges", "faces", "cell_edges", "cell_faces", "face_edges",
           "cell_perm", "edge_cell", "edge_local", "facet_cells", "facet_local", "facet_embed",
           "facet_sorted_local", "interior_facets", "boundary_facets"]


@pytest.mark.parametrize("make, columns_per_key", [(_triangle_mesh, 1), (_tetrahedron_mesh, 2),
                                                   (_tetrahedron_mesh, 1)])
def test_build_through_the_fallback(monkeypatch, make, columns_per_key):
    mesh = make()
    packed = MeshEntities(mesh)
    n = packed.n_vertex
    widths = []

    def recording_group(keys):
        widths.append(len(keys))
        return _group(keys)

    monkeypatch.setattr(entities_module, "_group", recording_group)
    monkeypatch.setattr(entities_module, "_INT64_MAX", n ** columns_per_key - 1)
    fallback = MeshEntities(mesh)
    # keys per grouping: the facets (edges) in 2-D; the edges, then the faces in 3-D
    widths_expected = [-(-w // columns_per_key) for w in ([2] if packed.dim == 2 else [2, 3])]
    assert widths == widths_expected and max(widths) > 1
    for name in BUFFERS:
        a, b = getattr(packed, name), getattr(fallback, name)
        assert (a is None and b is None) or torch.equal(a, b), name

    # stability against a brute force: lowest cell first, for edges and facets
    conn = mesh.elements().tolist()
    local_edges = (Triangle if packed.dim == 2 else Tetrahedron).edge.tolist()
    first_edge, facet_sides = {}, {}
    for e, cell in enumerate(conn):
        for j, (a, b) in enumerate(local_edges):
            first_edge.setdefault(tuple(sorted((cell[a], cell[b]))), (e, j))
        for m in range(len(cell)):
            facet = tuple(sorted(v for i, v in enumerate(cell) if i != m))
            facet_sides.setdefault(facet, []).append((e, m))
    for edge, e, j in zip(fallback.edges.tolist(), fallback.edge_cell.tolist(),
                          fallback.edge_local.tolist()):
        assert first_edge[tuple(edge)] == (e, j)
    assert len(first_edge) == fallback.n_edge and len(facet_sides) == fallback.n_facet
    for facet, cells, local in zip(fallback.facets.tolist(), fallback.facet_cells.tolist(),
                                   fallback.facet_local.tolist()):
        sides = [(c, m) for c, m in zip(cells, local) if c >= 0]
        assert facet_sides[tuple(facet)] == sides
