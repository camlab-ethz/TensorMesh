"""White-box tests of :mod:`tensormesh.space.facet_assembler` and its helpers that the interface tests do not reach.

* The fold helper (:func:`tensormesh.space._fold.coo_positions`): the first of
  repeated target entries in storage order, a key beyond the last one and a
  target without entries reported as missing (the position is clamped before
  it is compared), the first missing entry named, nothing for an empty query,
  ``ValueError`` where the int64 keys would overflow.
* The facet selection function: the kinds ``"interior"`` and ``"any"`` that
  the boundary assembler does not use (``None`` selects every facet of the
  kind), an unknown kind, a new tensor rather than an alias of the entity
  arrays.
* The trace helpers for selected positions (``_x_at``, ``_frame_at``,
  ``_point_tables``, ``_mesh_geometry``): equal to the rows of the
  whole-trace quantities, reading a warm cache and never writing a partial
  result; the mesh-frame geometry of a sorted-frame trace, derived from its
  map geometry, equals the map geometry of a mesh-frame trace on the same
  facets.
* Chunked assembly with points that require grad forms no Jacobian of more
  facets than a chunk; ``point_data`` gradients reuse the cached geometry:
  the Jacobians of a mesh-frame trace are computed once over repeated calls,
  and a sorted-frame trace alone computes none after the first call.
* ``load_state_dict`` copies into points of the assembler's own: neither
  ``mesh.points`` nor a tensor given to ``update_points`` nor the points
  shared with the other assembler after ``from_assembler`` are written, also
  for points that require grad; ``assign=True`` adopts the loaded tensor.
* The ``like`` cache: a stale entry under the signature of ``K`` whose weak
  references do not give back the tensors of ``K`` is replaced (the guard
  against a freed pattern's address being reused), the most recently used
  entry survives eviction, a cast keeps the cache and a move empties it.
* The index tensors: per (test, trial) pair from the DOFs of the cells behind
  the facets, non-persistent, with the optional ``sides`` key kept apart;
  every basis table carries the facet axis, also for Lagrange and DG.
* The probe evaluates the facets at positions ``0``, ``F // 2`` and
  ``F - 1``; ``point_data`` uses a mesh-frame trace when one is declared.
"""
import itertools
import weakref

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Tetrahedron, Triangle
from tensormesh.sparse import SparseMatrix
from tensormesh.space import FunctionSpace, SpaceAssembler, SpaceFacetAssembler, SpaceField
from tensormesh.space import facet_assembler as facet_module
from tensormesh.space import trace as trace_module
from tensormesh.space._fold import coo_positions
from tensormesh.space.tables import geometry

DT = torch.float64
GEO = ("_geo_x", "_geo_FxW", "_geo_normal", "_geo_orientation", "_geo_minus_Jt", "_geo_minus_K",
       "_geo_minus_det")


def _close(a, b, tol=1e-12):
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _mesh(dim, order=1, n=2, seed=0, curved=False):
    """Shuffled cells, random local vertex orders, sheared; mid-edge nodes appended (displaced if curved)."""
    rng = np.random.default_rng(seed)
    ids, pts, cells = {}, [], []
    for v in itertools.product(range(n + 1), repeat=dim):
        ids[v] = len(pts)
        pts.append(np.array(v, dtype=float) / n)
    for base in itertools.product(range(n), repeat=dim):
        for axes in itertools.permutations(range(dim)):
            v = list(base)
            cell = [ids[tuple(v)]]
            for ax in axes:
                v[ax] += 1
                cell.append(ids[tuple(v)])
            cells.append(cell)
    cells = np.array(cells, dtype=np.int64)
    cells = cells[rng.permutation(len(cells))]
    cells = np.array([c[rng.permutation(dim + 1)] for c in cells])
    coords = list(pts)
    etype = "triangle" if dim == 2 else "tetra"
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
    A = np.eye(dim)
    A[0, 1] = 0.6
    A[-1, 0] = -0.3
    return Mesh(meshio.Mesh(points=np.array(coords) @ A.T, cells=[(etype, cells)]))


def _dense(K):
    return torch.sparse_coo_tensor(torch.stack([K.row_indices, K.col_indices]), K.values, K.shape).to_dense()


def _cached(tr):
    return [name for name in GEO if tr._buffers.get(name) is not None]


class Mass(SpaceFacetAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, u, v):
        return (u * v).sum()


class Volume(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, u, v, gradu, gradv):
        return gradu @ gradv + u * v


# ----------------------------------------------------------------------------
# the fold helper
# ----------------------------------------------------------------------------
def test_coo_positions_lower_bound_clamp_and_missing():
    onto_r = torch.tensor([2, 0, 1, 0, 2, 1, 0])
    onto_c = torch.tensor([1, 0, 1, 0, 2, 1, 2])               # (0, 0) at 1 and 3, (1, 1) at 2 and 5
    rows, cols = torch.tensor([1, 0, 2, 0, 2]), torch.tensor([1, 0, 2, 2, 1])
    got = coo_positions(rows, cols, onto_r, onto_c, 3)
    assert got.dtype == torch.long and got.tolist() == [2, 1, 4, 6, 0]
    # a key beyond every key of the target: the clamped position is compared, not read out of range
    with pytest.raises(ValueError, match=r"\(row 2, column 3\)"):
        coo_positions(torch.tensor([0, 2]), torch.tensor([0, 3]), onto_r, onto_c, 4)
    # several missing: the count and the first in the order of the query
    with pytest.raises(ValueError, match=r"2 entries .* \(row 1, column 0\)"):
        coo_positions(torch.tensor([0, 1, 1]), torch.tensor([0, 0, 2]), onto_r, onto_c, 3)
    # a target without entries
    empty = torch.zeros(0, dtype=torch.long)
    with pytest.raises(ValueError, match="no entries"):
        coo_positions(torch.tensor([0]), torch.tensor([0]), empty, empty, 3)
    # no entries to place: nothing to look up, also on an empty target
    assert coo_positions(empty, empty, empty, empty, 3).shape == (0,)
    assert coo_positions(empty, empty, onto_r, onto_c, 3).shape == (0,)
    # the result is ordinary also when built from ordinary tensors inside inference mode
    with torch.inference_mode(False):
        assert not coo_positions(rows, cols, onto_r, onto_c, 3).is_inference()


def test_coo_positions_first_occurrence_and_overflow():
    # many repeats in a random storage order: always the first occurrence
    gen = torch.Generator().manual_seed(0)
    onto_r, onto_c = torch.randint(0, 6, (300,), generator=gen), torch.randint(0, 6, (300,), generator=gen)
    first = {}
    for k, entry in enumerate(zip(onto_r.tolist(), onto_c.tolist())):
        first.setdefault(entry, k)
    entries = list(first)
    order = torch.randperm(len(entries), generator=gen).tolist()
    rows = torch.tensor([entries[i][0] for i in order])
    cols = torch.tensor([entries[i][1] for i in order])
    assert coo_positions(rows, cols, onto_r, onto_c, 6).tolist() == [first[entries[i]] for i in order]
    # keys r * n_cols + c in int64: the largest number of columns of a square matrix, and one more
    from tensormesh.space._fold import MAX_COLS
    assert MAX_COLS == 3_037_000_499 and MAX_COLS ** 2 <= 2 ** 63 - 1 < (MAX_COLS + 1) ** 2
    small_r, small_c = torch.tensor([0, 1]), torch.tensor([5, 2])
    assert coo_positions(torch.tensor([1]), torch.tensor([2]), small_r, small_c, MAX_COLS).tolist() == [1]
    with pytest.raises(ValueError, match="overflow"):
        coo_positions(torch.tensor([1]), torch.tensor([2]), small_r, small_c, MAX_COLS + 1)


# ----------------------------------------------------------------------------
# facet selection
# ----------------------------------------------------------------------------
def test_select_facets_kinds_and_copies():
    mesh = _mesh(2, seed=1)
    ent = mesh.entities
    select = facet_module._select_facets
    inner = select(mesh, ent.interior_facets.flip(0), kind="interior")
    assert torch.equal(inner, ent.interior_facets.flip(0))
    with pytest.raises(ValueError, match="boundary facets"):
        select(mesh, ent.boundary_facets[:1], kind="interior")
    mixed = torch.cat([ent.interior_facets[:2], ent.boundary_facets[:2]])
    assert torch.equal(select(mesh, mixed, kind="any"), mixed)
    with pytest.raises(ValueError, match="more than once"):
        select(mesh, torch.cat([mixed, mixed[:1]]), kind="any")
    with pytest.raises(ValueError, match="kind"):
        select(mesh, None, kind="boundaries")
    ids = select(mesh, None)
    assert torch.equal(ids, ent.boundary_facets) and ids.data_ptr() != ent.boundary_facets.data_ptr()
    assert select(mesh, []).shape == (0,) and select(mesh, []).dtype == torch.long
    # None selects every facet of the kind, ascending
    inner = select(mesh, None, kind="interior")
    assert torch.equal(inner, ent.interior_facets) and inner.data_ptr() != ent.interior_facets.data_ptr()
    every = select(mesh, None, kind="any")
    assert torch.equal(every, torch.arange(ent.n_facet)) and every.dtype == torch.long


# ----------------------------------------------------------------------------
# trace helpers for selected positions
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", ["N1curl", "RT", "DG", "Lagrange"])
@pytest.mark.parametrize("order", [1, 2])
def test_trace_helpers_for_positions(dim, family, order):
    mesh = _mesh(dim, order=order, seed=2, curved=order == 2)
    ent = mesh.entities
    V = FunctionSpace(mesh, family, 1)
    facets = torch.cat([ent.boundary_facets[:5], ent.interior_facets[:4]])
    tr = V.trace(facets, 3)
    pos = torch.tensor([7, 0, 3, 3, 8])
    # cold cache: computed for the positions only, nothing written
    x, (fxw, normal, orientation) = tr._x_at(pos), tr._frame_at(pos)
    rows, N, grad = tr._point_tables(pos, gradient=True)
    geo = tr._mesh_geometry("minus", pos)
    assert not _cached(tr)
    _close(x, tr.x[pos], 1e-14)
    full = tr._frame()
    for a, b in zip((fxw, normal, orientation), full):
        _close(a, b[pos], 1e-13)
    # warm cache: the rows of the cached tensors themselves
    for a, b in zip(tr._frame_at(pos), full):
        assert torch.equal(a, b[pos])
    assert torch.equal(tr._x_at(pos), tr.x[pos])
    for a, b in zip(tr._frame_of(tr._map_geometry("minus")), full):
        _close(a, b, 1e-15)
    # the point tables: nodes of the cell behind each facet, its shape functions at the facet points, and
    # the gradients with the mesh-frame Jacobian (a reference built with a Lagrange trace of the mesh order)
    elements = mesh.elements()
    assert torch.equal(rows, elements[ent.facet_cells[facets[pos], 0]])
    _close(torch.einsum("nqb,nbd->nqd", N, mesh.points[rows]), tr.x[pos], 1e-14)
    lagrange = FunctionSpace(mesh, "Lagrange", order).trace(facets, 3)
    mesh_geo = lagrange._map_geometry("minus")
    for a, b in zip(geo, mesh_geo):
        _close(a, b[pos], 1e-13)
    a = torch.tensor([0.7, -1.1, 0.4][:dim], dtype=DT)
    g = torch.einsum("nqbd,nb->nqd", grad, mesh.points[rows] @ a)
    _close(g, a.expand_as(g), 1e-13)
    if V.frame == "sorted":                       # J̃ = J_K Dσ is not the mesh-frame geometry
        assert not torch.allclose(tr._map_geometry("minus").K, mesh_geo.K)
    all_rows, all_N, _ = tr._point_tables()
    assert all_rows.shape[0] == facets.shape[0] and torch.equal(all_rows[pos], rows)


def test_chunked_assembly_builds_no_whole_selection_jacobian(monkeypatch):
    mesh = _mesh(3, order=2, seed=3, curved=True)
    V = FunctionSpace(mesh, "N1curl", 1)

    class Abs(SpaceFacetAssembler):
        fields = [SpaceField(trial="E", test="F")]

        def forward(self, E, F, n, x, rho, gradrho):
            return (rho + gradrho.sum() + x.sum()) * torch.linalg.cross(n, E) @ torch.linalg.cross(n, F)

    bnd = Abs.from_spaces({"E": V})
    F = bnd.facets.shape[0]
    sizes = []
    original = trace_module.TraceEvaluator._jacobians

    def record(self, side, positions=None):
        out = original(self, side, positions)
        sizes.append(out.shape[0])
        return out

    monkeypatch.setattr(trace_module.TraceEvaluator, "_jacobians", record)
    rho = torch.ones(mesh.n_points, dtype=DT)
    p = mesh.points.clone().requires_grad_()
    B = bnd(points=p, point_data={"rho": rho}, batch_size=4)
    B.values.sum().backward()
    assert sizes and max(sizes) <= 4, sizes
    sizes.clear()
    bnd(points=p, point_data={"rho": rho})                   # unchunked: whole selection
    assert max(sizes) == F
    monkeypatch.undo()
    bnd.update_points(mesh.points)


class _GradRho(SpaceFacetAssembler):
    fields = [SpaceField(trial="E", test="F")]

    def forward(self, E, F, gradrho):
        return (gradrho @ E) * F.sum()


class _GradRhoMixed(SpaceFacetAssembler):
    fields = [SpaceField(trial="E", test="F"), SpaceField(trial="u", test="v")]

    def forward(self, E, F, gradrho):
        return (gradrho @ E) * F.sum()


def test_point_data_geometry_is_cached_and_derived(monkeypatch):
    mesh = _mesh(3, order=2, seed=9, curved=True)
    V, L = FunctionSpace(mesh, "N1curl", 1), FunctionSpace(mesh, "Lagrange", 2)
    rho = (mesh.points ** 2).sum(-1)
    calls, geos = [], []
    jacobians, geometry_of = trace_module.TraceEvaluator._jacobians, trace_module.geometry

    def count_jacobians(self, side, positions=None):
        calls.append((self.space.family.name, positions is None))
        return jacobians(self, side, positions)

    def count_geometry(Jt):
        geos.append(Jt.shape[0])
        return geometry_of(Jt)

    monkeypatch.setattr(trace_module.TraceEvaluator, "_jacobians", count_jacobians)
    monkeypatch.setattr(trace_module, "geometry", count_geometry)
    # a mesh-frame trace declared next to the sorted-frame one serves the gradient: the Jacobians of all its
    # facets are computed once and cached; the only other evaluation is the probe's, on three facets
    mixed = _GradRhoMixed.from_spaces({"E": V, "u": L}, quadrature_order=4)
    first = mixed(point_data={"rho": rho})
    lagrange = [whole for name, whole in calls if name == "Lagrange"]
    assert lagrange.count(True) == 1 and lagrange.count(False) == 1, calls
    calls.clear()
    geos.clear()
    second = mixed(point_data={"rho": rho})
    assert not calls and not geos
    assert torch.equal(first.values, second.values)
    # a sorted-frame trace alone: J_K is derived from its cached map geometry J̃ = J_K Dσ, so neither a
    # Jacobian nor geometry() (whose singularity check synchronises) runs on later calls, chunked or not
    only = _GradRho.from_spaces({"E": V}, quadrature_order=4)              # the same rule as mixed
    only(point_data={"rho": rho})
    calls.clear()
    geos.clear()
    A = only(point_data={"rho": rho})
    Ab = only(point_data={"rho": rho}, batch_size=4)
    assert not calls and not geos
    n_E = V.n_dofs
    _close(_dense(A), _dense(first)[:n_E, :n_E], 1e-13)
    _close(_dense(Ab), _dense(A), 1e-13)
    monkeypatch.undo()


# ----------------------------------------------------------------------------
# load_state_dict writes into points of the assembler's own
# ----------------------------------------------------------------------------
class _Bnd(SpaceFacetAssembler):
    fields = [SpaceField(trial="u", test="w")]

    def forward(self, u, w):
        return u * w


def test_load_writes_into_points_of_its_own():
    mesh = _mesh(2, order=2, seed=10, curved=True)
    V = FunctionSpace(mesh, "Lagrange", 2)
    p_mesh = mesh.points.clone()
    target = mesh.points * 1.25 + 0.1
    loaded = {"_evaluators.0.points": target}
    # a SpaceAssembler aliasing mesh.points: the load does not write mesh.points
    vol = Volume.from_spaces({"u": V})
    assert vol._evaluators[0].points is mesh.points
    vol.load_state_dict(loaded)
    assert torch.equal(mesh.points, p_mesh) and vol._evaluators[0].points is not mesh.points
    assert torch.equal(vol._evaluators[0].points, target)
    at_loaded = Volume.from_spaces({"u": V})
    at_loaded.update_points(target)
    _close(_dense(vol()), _dense(at_loaded()), 1e-13)
    # a tensor given through update_points is not written
    given = mesh.points * 0.5
    kept = given.clone()
    vol.update_points(given)
    vol.load_state_dict(loaded)
    assert torch.equal(given, kept) and vol._evaluators[0].points is not given
    # after from_assembler, a load into either one reaches neither the other nor the mesh
    vol = Volume.from_spaces({"u": V})
    bnd = _Bnd.from_assembler(vol)
    assert bnd._evaluators[0].points is vol._evaluators[0].points is mesh.points
    x_vol, K_vol, x_bnd, B = vol.x.clone(), _dense(vol()), bnd.x.clone(), _dense(bnd())
    bnd.load_state_dict(loaded)
    assert torch.equal(vol.x, x_vol) and torch.equal(_dense(vol()), K_vol) and torch.equal(mesh.points, p_mesh)
    assert not torch.allclose(bnd.x, x_bnd)
    bnd2 = _Bnd.from_assembler(vol)
    vol.load_state_dict(loaded)
    assert torch.equal(bnd2.x, x_bnd) and torch.equal(_dense(bnd2()), B) and torch.equal(mesh.points, p_mesh)
    # one geometry after the load, lazy evaluators included
    W = FunctionSpace(mesh, "DG", 1)
    bnd2(func=lambda u, w, z: z * u * w, field_data={"z": (W, torch.ones(W.n_dofs, dtype=DT))})
    bnd2.load_state_dict(loaded)
    assert all(ev.points is bnd2._evaluators[0].points for ev in bnd2._evaluators)
    assert torch.equal(bnd2._evaluators[0].points, target) and torch.equal(mesh.points, p_mesh)
    # points that require grad do not make the load raise; assign=True adopts the loaded tensor
    p = mesh.points.clone().requires_grad_()
    vol.update_points(p * 1.0)
    vol.load_state_dict(loaded)
    assert not vol._evaluators[0].points.requires_grad and torch.equal(vol._evaluators[0].points, target)
    adopted = target.clone()
    vol.load_state_dict({"_evaluators.0.points": adopted}, assign=True)
    assert vol._evaluators[0].points is adopted


# ----------------------------------------------------------------------------
# the like cache
# ----------------------------------------------------------------------------
def test_like_cache_guards_against_reused_addresses():
    mesh = _mesh(2, seed=4)
    V = FunctionSpace(mesh, "Lagrange", 1)
    vol = Volume.from_spaces({"u": V})
    K = vol()
    bnd = Mass.from_assembler(vol)
    own = _dense(bnd())
    passes = ((0, 0),)
    key = (passes, K.layout_signature)
    # a stale entry under the signature of K, as left by a freed pattern at the same address
    stale_rows, stale_cols = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
    wrong = torch.zeros(bnd().values.shape[0], dtype=torch.long)          # a map that would put all at 0
    bnd._like_maps[key] = (weakref.ref(stale_rows), weakref.ref(stale_cols), wrong)
    B = bnd(like=K)
    _close(_dense(B), own, 1e-14)
    row_ref, col_ref, positions = bnd._like_maps[key]
    assert row_ref() is K.row_indices and col_ref() is K.col_indices and positions is not wrong
    # a dead reference is no better
    del stale_rows
    bnd._like_maps[key] = (weakref.ref(torch.zeros(1)), col_ref, wrong)
    _close(_dense(bnd(like=K)), own, 1e-14)
    # the most recently used entry survives eviction
    Ks = []
    for seed in range(facet_module.LIKE_CACHE_SIZE + 1):
        perm = torch.randperm(K.values.shape[0], generator=torch.Generator().manual_seed(seed))
        Ks.append(SparseMatrix(K.values[perm], K.row_indices[perm], K.col_indices[perm], K.shape))
    bnd(like=Ks[0])
    for other in Ks[1:facet_module.LIKE_CACHE_SIZE]:
        bnd(like=other)
    bnd(like=Ks[0])                                           # used again: now the most recent
    bnd(like=Ks[-1])                                          # evicts the least recently used
    kept = [entry[0]() for entry in bnd._like_maps.values()]
    assert len(kept) == facet_module.LIKE_CACHE_SIZE
    assert any(r is Ks[0].row_indices for r in kept) and not any(r is Ks[1].row_indices for r in kept)
    # a cast keeps the cache, a move to another device empties it
    bnd.float()
    bnd.double()
    assert len(bnd._like_maps) == facet_module.LIKE_CACHE_SIZE
    bnd.to("cpu")
    assert len(bnd._like_maps) == facet_module.LIKE_CACHE_SIZE
    bnd._apply(lambda t: t)                                   # no device change
    assert len(bnd._like_maps) == facet_module.LIKE_CACHE_SIZE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_like_cache_emptied_by_a_move():
    mesh = _mesh(2, seed=5)
    V = FunctionSpace(mesh, "Lagrange", 1)
    vol = Volume.from_spaces({"u": V})
    bnd = Mass.from_assembler(vol)
    bnd(like=vol())
    assert len(bnd._like_maps) == 1
    bnd.to("cuda")
    assert len(bnd._like_maps) == 0


# ----------------------------------------------------------------------------
# index tensors, tables, the probe
# ----------------------------------------------------------------------------
def test_pairs_from_the_cells_behind_the_facets_and_sides_keys():
    mesh = _mesh(3, seed=6)
    ent = mesh.entities
    V, D = FunctionSpace(mesh, "N1curl", 1), FunctionSpace(mesh, "DG", 1)

    class Two(SpaceFacetAssembler):
        fields = [SpaceField(trial="E", test="F"), SpaceField(trial="u", test="v")]

    facets = ent.boundary_facets.flip(0)[:6]
    bnd = Two.from_spaces({"E": V, "u": D}, facets=facets)
    K = bnd(func=lambda E, v: E.sum() * v)                       # the (v, E) block only
    assert set(bnd._pairs) == {(1, 0)}
    connectivity = bnd._pair_connectivity(1, 0)
    cells = ent.facet_cells[facets, 0]
    assert torch.equal(connectivity["minus"][0], D.cell_dofs[cells])
    assert torch.equal(connectivity["minus"][1], V.cell_dofs[cells])
    # all DOFs of the cell: every (DG, N1curl) pair of the cell behind each facet is stored
    n_E = V.n_dofs
    entries = set(zip(K.row_indices.tolist(), K.col_indices.tolist()))
    for c in cells.tolist():
        for i in D.cell_dofs[c].tolist():
            for j in V.cell_dofs[c].tolist():
                assert (n_E + i, j) in entries
    for name in bnd._non_persistent_buffers_set:
        assert name.startswith(("_pair_", "_pattern_"))
    # a pair with sides (the interior-facet extension) gets keys and buffers of its own
    original = bnd._pair_connectivity
    bnd._pair_connectivity = lambda beta, alpha, sides=None: original(beta, alpha)
    info = bnd._pair(0, 0, ("minus", "minus"))
    assert (0, 0, ("minus", "minus")) in bnd._pairs and info[1] == "_pair_0_0_minus_minus_eids"
    assert (0, 0) not in bnd._pairs
    del bnd._pair_connectivity


def test_tables_carry_the_facet_axis_and_the_probe_positions(monkeypatch):
    mesh = _mesh(2, seed=7)
    V = FunctionSpace(mesh, "Lagrange", 1)
    bnd = Mass.from_spaces({"u": V})
    tables = bnd._tables(None, {0: [True, True]})[0]
    F = bnd.facets.shape[0]
    assert tables["value"][1] is True and tables["value"][0].shape == (F, bnd.n_quadrature, V.nb)
    assert tables["deriv"][1] is True
    # the value tables of two facets embedded differently in their cells differ
    codes = bnd._evaluators[0]._minus_embed
    a, b = 0, int(torch.nonzero(codes != codes[0])[0, 0])
    assert not torch.equal(tables["value"][0][a], tables["value"][0][b])
    seen = []
    original = SpaceFacetAssembler._inputs

    def record(self, cells, plan, data, hoisted, with_fields=True):
        if isinstance(cells, torch.Tensor):
            seen.append(cells.tolist())
        return original(self, cells, plan, data, hoisted, with_fields)

    monkeypatch.setattr(SpaceFacetAssembler, "_inputs", record)
    bnd(func=lambda u, v, n: (u * v).sum() * n[0])
    assert seen == [[0, F // 2, F - 1]]


def test_point_data_uses_a_mesh_frame_trace_when_declared():
    mesh = _mesh(3, order=2, seed=8, curved=True)
    V, L = FunctionSpace(mesh, "N1curl", 1), FunctionSpace(mesh, "Lagrange", 2)

    class Two(SpaceFacetAssembler):
        fields = [SpaceField(trial="E", test="F"), SpaceField(trial="u", test="v")]

    bnd = Two.from_spaces({"E": V, "u": L})
    assert bnd._point_evaluator() is bnd._evaluators[1]
    only = Mass.from_spaces({"u": V})
    assert only._point_evaluator() is only._evaluators[0]
    rho = mesh.points @ torch.tensor([0.2, -0.4, 1.1], dtype=DT)
    for asm in (bnd, only):
        data = asm._normalize(None, None, None, {"rho": rho}, None)
        form = (lambda gradrho, E, F: gradrho.sum() * (E @ F)) if asm is bnd else \
            (lambda gradrho, u, v: gradrho.sum() * (u @ v))
        plan = asm._plan(form, data, False)
        for cells in (None, slice(1, 5), torch.tensor([3, 0])):
            _, args, _ = asm._inputs(cells, plan, data, {}, with_fields=False)
            grad = args["gradrho"][0]
            _close(grad, torch.tensor([0.2, -0.4, 1.1], dtype=DT).expand_as(grad), 1e-13)
