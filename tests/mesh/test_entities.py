"""Tests of ``MeshEntities`` / ``mesh.entities``.

Specification: section 3.1 of the foundation design (draft 5), and tests 1-5 of its
section 6 (the "Topology" group), restricted to what ``MeshEntities`` alone provides.
The tests were written from the specification only. Every expected value is computed
here by brute force -- plain Python loops over the cells and the local entity tables
``Triangle.edge``, ``Tetrahedron.edge`` and ``Tetrahedron.face``, with sets, dicts and
``itertools`` -- or written out by hand for two tiny meshes. No expected value comes
from the feature under test, and nothing depends on coordinates except building the
meshes.

Structure
---------
* ``Reference`` is the brute force. It has the attribute and method names of
  ``MeshEntities``, so one set of comparison helpers serves both.
* ``TINY_EXPECTED``: every array of a 4-triangle and a 3-tetrahedron mesh, by hand.
* Fixture meshes (``BUILDERS``): the two tiny meshes; structured meshes built from
  connectivity (orders 1 to 4 for triangles, 1 to 3 for tetrahedra, point ids
  relabelled at random so that the corner ids are scattered among the other nodes, one
  orphan point, a lower-dimensional block); generator meshes (gmsh: disk, ball, annulus,
  hollow cube, orders 1 to 3; the 2-D ones carry gmsh's ``line`` blocks); the P2 Exodus
  fixtures of ``data/exodus`` with their MOOSE side sets (when netCDF4 is installed);
  and ``~shuffled`` copies whose cells are permuted and whose cells' local vertex orders
  are permuted at random (P2 nodes follow their edges).
* Special meshes: ``SINGLE`` (one cell, no interior facet), ``EMPTY`` (zero cells),
  ``INVALID`` (connectivity that must raise ``ValueError``), ``UNSUPPORTED`` (must raise
  ``NotImplementedError``), and ``big_sparse_mesh`` (five vertices near the top of a
  range of 2**21 + 64 points).
* ``test_reference_*`` and ``test_fixture_*`` check the brute force, the fixtures and
  the controls of the module tests (copies, pickling, spawned processes, unsupported
  meshes); they never touch ``mesh.entities`` and run before the feature exists.
* Every other test needs ``mesh.entities`` and is skipped while neither
  ``tensormesh.mesh.MeshEntities`` nor ``Mesh.entities`` exists. As soon as either
  exists they all run, so a missing export or property fails instead of skipping.
"""
import copy
import gc
import io
import itertools
import os
import pickle
import queue
import time
import types
import weakref
import zlib
from collections import defaultdict

import meshio
import numpy as np
import pytest
import torch
import torch.multiprocessing as torch_mp
import torch.nn as nn

import tensormesh
from tensormesh import Mesh
from tensormesh.assemble.topology import boundary_facet_mask
from tensormesh.element import Tetrahedron, Triangle, element_type2element, element_type2order
from tensormesh.mesh.mesh import local_facets

try:
    from tensormesh.mesh import MeshEntities
except ImportError:  # the feature is not implemented yet
    MeshEntities = None

HAVE_ENTITIES = MeshEntities is not None or hasattr(Mesh, "entities")
needs_entities = pytest.mark.skipif(
    not HAVE_ENTITIES,
    reason="MeshEntities not implemented yet (no tensormesh.mesh.MeshEntities, no Mesh.entities)",
)


def perms(D):
    """``PERMS`` of the design: permutations of the D + 1 cell vertices, lexicographic."""
    return list(itertools.permutations(range(D + 1)))


def embeds(D):
    """``EMBEDS`` of the design: ordered choices of D of the D + 1 vertices, lexicographic."""
    return list(itertools.permutations(range(D + 1), D))


INT_NAMES = ["dim", "n_vertex", "n_edge", "n_face", "n_facet", "n_cell"]
ARRAY_NAMES = ["vertices", "vertex_g2l", "edges", "faces", "cell_edges", "cell_faces",
               "face_edges", "cell_perm", "edge_cell", "edge_local", "facets", "cell_facets",
               "facet_cells", "facet_local", "facet_embed", "facet_sorted_local",
               "interior_facets", "boundary_facets"]
ONLY_3D = ["faces", "cell_faces", "face_edges"]


# ======================================================================================
# brute-force reference
# ======================================================================================
class Reference:
    """Every array of section 3.1, by brute force from the corner vertex ids alone.

    ``corners``: per cell, the mesh point ids of its corner vertices in the cell's own
    (mesh) local order. ``side_sets``: ``{name: {element_type: [[cell, local facet]]}}``.
    """

    def __init__(self, corners, n_points, element, element_type, side_sets=None):
        assert element in (Triangle, Tetrahedron)
        D, nv = element.dim, element.n_vertex
        assert nv == D + 1
        self.element, self.element_type = element, element_type
        self.side_sets = {} if side_sets is None else side_sets
        self.corners = [tuple(int(v) for v in c[:nv]) for c in corners]
        assert all(len(set(c)) == nv for c in self.corners), "a cell repeats a vertex"
        self.local_edges = [tuple(int(v) for v in e) for e in element.edge.tolist()]
        self.local_faces = [tuple(int(v) for v in f) for f in element.face] if D == 3 else []
        self.facet_table = self.local_edges if D == 2 else self.local_faces
        PERM, EMB = perms(D), embeds(D)

        def key(c, local):  # global vertex ids of a local entity, ascending
            return tuple(sorted(c[i] for i in local))

        # vertices: the corners of the cells, ascending; -1 for every other point
        vertices = sorted({v for c in self.corners for v in c})
        vertex_g2l = [-1] * n_points
        for i, v in enumerate(vertices):
            vertex_g2l[v] = i

        # unique edges / faces: ascending within a row, rows in lexicographic order
        edges = sorted({key(c, e) for c in self.corners for e in self.local_edges})
        edge_id = {e: i for i, e in enumerate(edges)}
        cell_edges = [[edge_id[key(c, e)] for e in self.local_edges] for c in self.corners]
        faces = cell_faces = face_edges = face_id = None
        if D == 3:
            faces = sorted({key(c, f) for c in self.corners for f in self.local_faces})
            face_id = {f: i for i, f in enumerate(faces)}
            cell_faces = [[face_id[key(c, f)] for f in self.local_faces] for c in self.corners]
            # face (a, b, c), a < b < c: the edges (b, c), (a, c), (a, b), in that order
            face_edges = [[edge_id[(b, c)], edge_id[(a, c)], edge_id[(a, b)]]
                          for a, b, c in faces]

        # cell_perm: index in PERMS of p, p[a] = local index of the a-th smallest vertex id
        cell_perm = [PERM.index(tuple(sorted(range(nv), key=lambda i: c[i])))
                     for c in self.corners]

        # edge_cell / edge_local: the incident cell of lowest index, and the edge's column
        incident = defaultdict(list)
        for K, row in enumerate(cell_edges):
            for m, e in enumerate(row):
                incident[e].append((K, m))
        edge_cell = [min(incident[e])[0] for e in range(len(edges))]
        edge_local = [min(incident[e])[1] for e in range(len(edges))]

        # facets: edges in 2-D, faces in 3-D
        facets = edges if D == 2 else faces
        cell_facets = cell_edges if D == 2 else cell_faces
        self._facet_id = edge_id if D == 2 else face_id
        cells_of = defaultdict(list)
        for K, c in enumerate(self.corners):
            for local in self.facet_table:
                cells_of[self._facet_id[key(c, local)]].append(K)
        facet_cells, facet_local, facet_embed, facet_sorted_local = [], [], [], []
        self.facet_pairs = []  # per facet: [(cell, local facet)], minus side first
        for f, verts in enumerate(facets):
            cells = sorted(cells_of[f])  # the minus side is the cell of lower index
            assert len(cells) in (1, 2), "facet %s lies in %d cells" % (verts, len(cells))
            rows = [[-1, -1], [-1, -1], [-1, -1], [-1, -1]]
            pairs = []
            for s, K in enumerate(cells):
                c = self.corners[K]
                (o,) = [i for i in range(nv) if c[i] not in verts]  # vertex opposite the facet
                assert cell_facets[K][o] == f, "local facet m must be opposite local vertex m"
                rows[0][s] = K
                rows[1][s] = o
                rows[2][s] = EMB.index(tuple(c.index(v) for v in verts))  # verts ascending
                rows[3][s] = sorted(c).index(c[o])
                pairs.append((K, o))
            for out, row in zip((facet_cells, facet_local, facet_embed, facet_sorted_local), rows):
                out.append(row)
            self.facet_pairs.append(pairs)
        interior = [f for f in range(len(facets)) if facet_cells[f][1] != -1]
        boundary = [f for f in range(len(facets)) if facet_cells[f][1] == -1]

        def t(x, *shape):
            return torch.tensor(x, dtype=torch.long).reshape(*shape)

        E, n_edge, n_facet = len(self.corners), len(edges), len(facets)
        self.dim, self.n_cell = D, E
        self.n_vertex, self.n_edge = len(vertices), n_edge
        self.n_face = 0 if D == 2 else len(faces)
        self.n_facet = n_facet
        self.vertices = t(vertices, -1)
        self.vertex_g2l = t(vertex_g2l, n_points)
        self.edges = t(edges, n_edge, 2)
        self.faces = None if D == 2 else t(faces, len(faces), 3)
        self.cell_edges = t(cell_edges, E, len(self.local_edges))
        self.cell_faces = None if D == 2 else t(cell_faces, E, 4)
        self.face_edges = None if D == 2 else t(face_edges, len(faces), 3)
        self.cell_perm = t(cell_perm, E)
        self.edge_cell = t(edge_cell, n_edge)
        self.edge_local = t(edge_local, n_edge)
        self.facets = self.edges if D == 2 else self.faces
        self.cell_facets = self.cell_edges if D == 2 else self.cell_faces
        self.facet_cells = t(facet_cells, n_facet, 2)
        self.facet_local = t(facet_local, n_facet, 2)
        self.facet_embed = t(facet_embed, n_facet, 2)
        self.facet_sorted_local = t(facet_sorted_local, n_facet, 2)
        self.interior_facets = t(interior, -1)
        self.boundary_facets = t(boundary, -1)

    def facet_id_of(self, cell, local):
        """Global facet id of local facet ``local`` of cell ``cell``."""
        verts = tuple(sorted(self.corners[cell][i] for i in self.facet_table[local]))
        return self._facet_id[verts]

    def facet_ids(self, cells, local):
        cells, local = torch.as_tensor(cells).tolist(), torch.as_tensor(local).tolist()
        assert len(cells) == len(local)
        ids = [self.facet_id_of(K, m) for K, m in zip(cells, local)]
        return torch.tensor(ids, dtype=torch.long).reshape(-1)

    def side_set_facets(self, name):
        pairs = self.side_sets[name].get(self.element_type, [])  # unknown name: KeyError
        ids = sorted({self.facet_id_of(K, m) for K, m in pairs})
        return torch.tensor(ids, dtype=torch.long).reshape(-1)


def reference(mesh):
    """Brute-force reference of a mesh, read from its top-dimensional connectivity."""
    element_type = mesh.default_element_type
    assert isinstance(element_type, str), element_type
    element = element_type2element(element_type)
    corners = mesh.cells[element_type][:, :element.n_vertex].tolist()
    side_sets = {name: {k: v.tolist() for k, v in facets.items()}
                 for name, facets in mesh.side_sets.items()}
    return Reference(corners, mesh.n_points, element, element_type, side_sets)


def euler(x):
    """V - E + T in 2-D, V - E + F - T in 3-D, from the counts of ``x``."""
    if x.dim == 2:
        return x.n_vertex - x.n_edge + x.n_cell
    return x.n_vertex - x.n_edge + x.n_face - x.n_cell


# ======================================================================================
# comparison helpers (work on MeshEntities, Reference and the hand-written namespaces)
# ======================================================================================
def to_list(x):
    return None if x is None else x.detach().cpu().tolist()


def assert_rows(name, actual, expected):
    """Equality of two (nested) lists, reporting the first differing row."""
    if actual == expected:
        return
    if len(actual) != len(expected):
        pytest.fail("%s: %d rows, expected %d" % (name, len(actual), len(expected)))
    bad = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
    i = bad[0]
    pytest.fail("%s: row %d is %s, expected %s (%d of %d rows differ)"
                % (name, i, actual[i], expected[i], len(bad), len(expected)))


def assert_array(got_obj, want_obj, name):
    """``got_obj.name`` is a long tensor equal to ``want_obj.name`` (or both are None)."""
    want = getattr(want_obj, name)
    got = getattr(got_obj, name)
    if want is None:
        assert got is None, "%s must be None in 2-D, got %s" % (name, type(got).__name__)
        return
    assert isinstance(got, torch.Tensor), "%s is a %s, not a tensor" % (name, type(got).__name__)
    assert got.dtype == torch.long, "%s.dtype is %s, expected torch.long" % (name, got.dtype)
    assert tuple(got.shape) == tuple(want.shape), \
        "%s.shape is %s, expected %s" % (name, tuple(got.shape), tuple(want.shape))
    assert_rows(name, to_list(got), to_list(want))


def assert_int(got_obj, want_obj, name):
    got, want = getattr(got_obj, name), getattr(want_obj, name)
    assert isinstance(got, int) and not isinstance(got, bool), \
        "%s is a %s, expected a Python int" % (name, type(got).__name__)
    assert got == want, "%s = %s, expected %s" % (name, got, want)


def assert_all(got_obj, want_obj):
    for name in INT_NAMES:
        assert_int(got_obj, want_obj, name)
    for name in ARRAY_NAMES:
        assert_array(got_obj, want_obj, name)


def assert_methods(ent, ref, side_set_names):
    """``facet_ids`` on every (cell, local facet) pair and ``side_set_facets`` on every
    set; both results are long tensors on the device of the entities' buffers."""
    device = ent.edges.device
    E, D = ref.n_cell, ref.dim
    cells = torch.arange(E).repeat_interleave(D + 1)
    local = torch.arange(D + 1).repeat(E)
    got = ent.facet_ids(cells.to(device), local.to(device))
    assert got.dtype == torch.long and got.device == device, \
        "facet_ids gave %s on %s, entities are on %s" % (got.dtype, got.device, device)
    assert_rows("facet_ids", to_list(got), to_list(ref.facet_ids(cells, local)))
    for name in side_set_names:
        got = ent.side_set_facets(name)
        assert got.dtype == torch.long and got.device == device, \
            "side_set_facets(%r) gave %s on %s, entities are on %s" % (name, got.dtype, got.device, device)
        assert to_list(got) == to_list(ref.side_set_facets(name)), name


def extra_side_set(ref):
    """``(pairs, expected facet ids)`` of a side set that the copy tests register on one
    mesh only: the first three boundary facets, listed from their cell, plus a repeat."""
    facets = ref.boundary_facets.tolist()[:3]
    pairs = [list(ref.facet_pairs[f][0]) for f in facets] + [list(ref.facet_pairs[facets[0]][0])]
    return pairs, sorted(facets)


def _torch_save_load(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


# ways of copying a mesh that section 3.1 requires to work once its entities are built
COPIERS = {
    "pickle": lambda obj: pickle.loads(pickle.dumps(obj)),
    "torch-save": _torch_save_load,
    "deepcopy": copy.deepcopy,
    "clone": lambda mesh: mesh.clone(),
}
COPY_NAMES = ["tiny2d", "tiny3d", "grid-tet10", "rect-tri6"]


class Holder:
    """A plain object (no nn.Module) holding a mesh and its entities in a given order."""

    def __init__(self, first, second):
        self.first = first
        self.second = second


# containers of a mesh and its entities, listing either one first: (pack, unpack)
CONTAINERS = {
    "tuple-mesh-first": (lambda m, e: (m, e), lambda box: (box[0], box[1])),
    "tuple-entities-first": (lambda m, e: (e, m), lambda box: (box[1], box[0])),
    "dict-mesh-first": (lambda m, e: {"mesh": m, "entities": e},
                        lambda box: (box["mesh"], box["entities"])),
    "dict-entities-first": (lambda m, e: {"entities": e, "mesh": m},
                            lambda box: (box["mesh"], box["entities"])),
    "object-mesh-first": (lambda m, e: Holder(m, e), lambda box: (box.first, box.second)),
    "object-entities-first": (lambda m, e: Holder(e, m), lambda box: (box.second, box.first)),
}
CONTAINER_COPIERS = ["pickle", "torch-save", "deepcopy"]


def assert_same_state(got, want, skip_prefix=None):
    """Two state dicts with the same keys in the same order, equal dtypes and values
    (keys of ``got`` starting with ``skip_prefix`` left out)."""
    keys = [k for k in got.keys() if skip_prefix is None or not k.startswith(skip_prefix)]
    assert keys == list(want.keys()), "state_dict keys differ: %s vs %s" % (keys, list(want.keys()))
    for k in keys:
        assert got[k].dtype == want[k].dtype, "%s: %s vs %s" % (k, got[k].dtype, want[k].dtype)
        assert torch.equal(got[k].detach().cpu(), want[k].detach().cpu()), k


def state_summary(state):
    """A state dict as ``[(key, dtype, values)]``, comparable across processes."""
    return [(k, str(v.dtype), to_list(v)) for k, v in state.items()]


def run_spawned(target, *args, timeout=600):
    """Run ``target(*args, channel)`` in a process started by torch.multiprocessing's
    spawn method (the arguments are handed over by its pickler) and return what it puts
    on ``channel``; fail instead of hanging if the process dies first."""
    ctx = torch_mp.get_context("spawn")
    channel = ctx.Queue()
    process = ctx.Process(target=target, args=args + (channel,))
    process.start()
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                status, payload = channel.get(timeout=5)
                break
            except queue.Empty:
                if not process.is_alive():
                    try:
                        status, payload = channel.get(timeout=5)
                        break
                    except queue.Empty:
                        pytest.fail("the spawned process exited with code %s before reporting"
                                    % process.exitcode)
                if time.monotonic() > deadline:
                    pytest.fail("the spawned process did not report within %d s" % timeout)
    finally:
        process.join(timeout=60)
        if process.is_alive():
            process.terminate()
    assert status == "ok", "in the spawned process: %s" % payload
    return payload


def _child_mesh_report(mesh, channel):
    """Spawned process of the control test: describe the mesh it was handed."""
    try:
        element_type = mesh.default_element_type
        channel.put(("ok", {"cells": mesh.cells[element_type].tolist(),
                            "side_sets": sorted(mesh.side_sets.keys())}))
    except BaseException as error:  # report it; never leave the parent waiting
        channel.put(("error", "%s: %s" % (type(error).__name__, error)))


SPAWN_ARRAYS = ["vertices", "edges", "cell_edges", "cell_perm", "facet_cells", "facet_embed",
                "boundary_facets"]


def _child_entities_report(mesh, given, side_set_names, extra_pairs, channel):
    """Spawned process: what the entities of the handed-over mesh give there -- through
    ``mesh.entities``, or through ``given``, the entities handed over with the mesh,
    which is then used before the property is ever accessed in this process -- plus the
    state dicts and a side set registered in this process only."""
    try:
        ent = mesh.entities if given is None else given
        out = {name: to_list(getattr(ent, name)) for name in SPAWN_ARRAYS}
        out["side_sets"] = {name: to_list(ent.side_set_facets(name)) for name in side_set_names}
        out["state_dict"] = state_summary(mesh.state_dict())
        out["entities_state_dict"] = len(ent.state_dict())
        mesh.register_side_set("child_only", {mesh.default_element_type: as_pairs(extra_pairs)})
        out["child_only"] = to_list(ent.side_set_facets("child_only"))
        out["child_only_property"] = to_list(mesh.entities.side_set_facets("child_only"))
        channel.put(("ok", out))
    except BaseException as error:  # report it; never leave the parent waiting
        channel.put(("error", "%s: %s" % (type(error).__name__, error)))


def check_invariance(A, B, perm, sigma, element, side_set_names):
    """``B`` describes the shuffled mesh: its cell ``i`` is cell ``perm[i]`` of ``A``'s
    mesh, with new local vertex ``j`` = old local vertex ``sigma[i][j]``. Everything that
    depends only on global vertex ids is identical; every cell-indexed array is the old
    one under the induced renumbering. Works on References and on MeshEntities."""
    D = element.dim
    PERM, EMB = perms(D), embeds(D)
    E = len(perm)
    inv = [0] * E
    for i, K in enumerate(perm):
        inv[K] = i
    for name in INT_NAMES:
        assert getattr(B, name) == getattr(A, name), name
    for name in ["vertices", "vertex_g2l", "edges", "faces", "face_edges", "facets",
                 "interior_facets", "boundary_facets"]:
        a, b = to_list(getattr(A, name)), to_list(getattr(B, name))
        if a is None:
            assert b is None, name
        else:
            assert_rows(name + " (shuffled vs original)", b, a)

    local_edges = [tuple(e) for e in element.edge.tolist()]
    edge_of = {frozenset(e): m for m, e in enumerate(local_edges)}
    local_faces = [tuple(f) for f in element.face] if D == 3 else []
    face_of = {frozenset(f): m for m, f in enumerate(local_faces)}
    a_ce, b_ce = to_list(A.cell_edges), to_list(B.cell_edges)
    a_cf, b_cf = to_list(A.cell_faces), to_list(B.cell_faces)
    a_cp, b_cp = to_list(A.cell_perm), to_list(B.cell_perm)
    for i in range(E):
        K, s = perm[i], sigma[i]
        for m, e in enumerate(local_edges):
            assert b_ce[i][m] == a_ce[K][edge_of[frozenset(s[x] for x in e)]], \
                "cell_edges[%d, %d]" % (i, m)
        for m, f in enumerate(local_faces):
            assert b_cf[i][m] == a_cf[K][face_of[frozenset(s[x] for x in f)]], \
                "cell_faces[%d, %d]" % (i, m)
        # the vertices in ascending id order are the same vertices, read through sigma
        assert [s[x] for x in PERM[b_cp[i]]] == list(PERM[a_cp[K]]), "cell_perm[%d]" % i

    a_fc, b_fc = to_list(A.facet_cells), to_list(B.facet_cells)
    a_fl, b_fl = to_list(A.facet_local), to_list(B.facet_local)
    a_fe, b_fe = to_list(A.facet_embed), to_list(B.facet_embed)
    a_fs, b_fs = to_list(A.facet_sorted_local), to_list(B.facet_sorted_local)
    for f in range(len(a_fc)):
        b_cells = [i for i in b_fc[f] if i != -1]
        # the same cells, minus side = lower new index
        assert sorted(inv[K] for K in a_fc[f] if K != -1) == b_cells, "facet_cells[%d]" % f
        assert (b_fc[f][1] == -1) == (a_fc[f][1] == -1), "facet_cells[%d]" % f
        for sb, i in enumerate(b_cells):
            sa = a_fc[f].index(perm[i])
            s = sigma[i]
            assert s[b_fl[f][sb]] == a_fl[f][sa], "facet_local[%d, %d]" % (f, sb)
            assert [s[x] for x in EMB[b_fe[f][sb]]] == list(EMB[a_fe[f][sa]]), \
                "facet_embed[%d, %d]" % (f, sb)
            assert b_fs[f][sb] == a_fs[f][sa], "facet_sorted_local[%d, %d]" % (f, sb)
        if len(b_cells) == 1:
            assert b_fl[f][1] == b_fe[f][1] == b_fs[f][1] == -1, "plus side of facet %d" % f

    incident = defaultdict(set)
    for K, row in enumerate(a_ce):
        for e in row:
            incident[e].add(K)
    b_ec, b_el = to_list(B.edge_cell), to_list(B.edge_local)
    for e in range(len(b_ec)):
        i = b_ec[e]
        assert i == min(inv[K] for K in incident[e]), "edge_cell[%d]" % e
        m_old = edge_of[frozenset(sigma[i][x] for x in local_edges[b_el[e]])]
        assert a_ce[perm[i]][m_old] == e, "edge_local[%d]" % e

    for m in range(D + 1):
        got = B.facet_ids(torch.arange(E), torch.full((E,), m, dtype=torch.long))
        want = A.facet_ids(torch.tensor(perm), torch.tensor([s[m] for s in sigma]))
        assert_rows("facet_ids (local facet %d)" % m, to_list(got), to_list(want))
    for name in side_set_names:
        assert to_list(B.side_set_facets(name)) == to_list(A.side_set_facets(name)), name


# ======================================================================================
# the two tiny meshes, with every array written out by hand
# ======================================================================================
TINY_POINTS = {
    # unit square fanned around its centre 5; point 2 is used by no cell
    "tiny2d": [[0.0, 0.0], [1.0, 0.0], [2.0, 2.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]],
    # triangular bipyramid split around its axis: apexes a = 4, b = 0, ring c = 5, d = 1,
    # e = 2; tetrahedra (a, b, c, d), (a, b, d, e), (a, b, e, c); point 3 is used by no cell
    "tiny3d": [[0.0, 0.0, -1.0], [-0.5, 0.75 ** 0.5, 0.0], [-0.5, -(0.75 ** 0.5), 0.0],
               [5.0, 5.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
}
TINY_CELLS = {
    "tiny2d": [("triangle", [[5, 1, 0], [1, 5, 3], [4, 5, 3], [4, 0, 5]]),
               ("line", [[0, 1], [1, 3]])],
    "tiny3d": [("tetra", [[5, 4, 0, 1], [1, 2, 4, 0], [2, 0, 5, 4]]),
               ("triangle", [[1, 4, 5]]), ("line", [[0, 1]])],
}
TINY_SIDE_SETS = {
    "tiny2d": {
        "boundary_part": {"triangle": [[1, 1], [0, 0]]},
        "interface": {"triangle": [[3, 0], [0, 1], [2, 0], [1, 0], [0, 1]]},  # both sides + a repeat
        "empty": {},
        "empty_rows": {"triangle": []},
        "lower_dim_only": {"line": [[0, 0]]},
        "mixed_types": {"triangle": [[3, 2]], "line": [[1, 1]]},
    },
    "tiny3d": {
        "boundary_part": {"tetra": [[0, 2], [1, 2]]},
        "interface": {"tetra": [[2, 2], [1, 0], [0, 0], [1, 1]]},  # both sides
        "empty": {},
        "empty_rows": {"tetra": []},
        "lower_dim_only": {"triangle": [[0, 0]]},
        "mixed_types": {"tetra": [[2, 3]], "triangle": [[0, 1]]},
    },
}
TINY_SIDE_SET_FACETS = {
    "tiny2d": {"boundary_part": [0, 3], "interface": [2, 6], "empty": [], "empty_rows": [],
               "lower_dim_only": [], "mixed_types": [1]},
    "tiny3d": {"boundary_part": [0, 7], "interface": [1, 3], "empty": [], "empty_rows": [],
               "lower_dim_only": [], "mixed_types": [4]},
}
TINY_FACET_IDS = {  # (cells, local facets) -> facet ids, in the given order
    "tiny2d": ([3, 0, 2, 0], [1, 0, 2, 0], [7, 0, 7, 0]),
    "tiny3d": ([2, 0, 1, 2], [0, 3, 3, 0], [5, 5, 6, 5]),
}
TINY_EXPECTED = {
    "tiny2d": dict(
        dim=2, n_vertex=5, n_edge=8, n_face=0, n_facet=8, n_cell=4,
        vertices=[0, 1, 3, 4, 5],
        vertex_g2l=[0, 1, -1, 2, 3, 4],
        edges=[[0, 1], [0, 4], [0, 5], [1, 3], [1, 5], [3, 4], [3, 5], [4, 5]],
        faces=None, cell_faces=None, face_edges=None,
        cell_edges=[[0, 2, 4], [6, 3, 4], [6, 5, 7], [2, 7, 1]],
        cell_perm=[5, 1, 4, 2],   # p = (2,1,0), (0,2,1), (2,0,1), (1,0,2)
        edge_cell=[0, 3, 0, 1, 0, 2, 1, 2],
        edge_local=[0, 2, 1, 1, 2, 1, 0, 2],
        facet_cells=[[0, -1], [3, -1], [0, 3], [1, -1], [0, 1], [2, -1], [1, 2], [2, 3]],
        facet_local=[[0, -1], [2, -1], [1, 0], [1, -1], [2, 2], [1, -1], [0, 0], [2, 1]],
        facet_embed=[[5, -1], [2, -1], [4, 3], [1, -1], [2, 0], [4, -1], [5, 5], [0, 1]],
        facet_sorted_local=[[2, -1], [2, -1], [1, 1], [2, -1], [0, 1], [2, -1], [0, 1], [0, 0]],
        interior_facets=[2, 4, 6, 7],
        boundary_facets=[0, 1, 3, 5],
    ),
    "tiny3d": dict(
        dim=3, n_vertex=5, n_edge=10, n_face=9, n_facet=9, n_cell=3,
        vertices=[0, 1, 2, 4, 5],
        vertex_g2l=[0, 1, 2, -1, 3, 4],
        edges=[[0, 1], [0, 2], [0, 4], [0, 5], [1, 2], [1, 4], [1, 5], [2, 4], [2, 5], [4, 5]],
        faces=[[0, 1, 2], [0, 1, 4], [0, 1, 5], [0, 2, 4], [0, 2, 5], [0, 4, 5], [1, 2, 4],
               [1, 4, 5], [2, 4, 5]],
        cell_edges=[[0, 5, 2, 6, 3, 9], [2, 1, 7, 0, 5, 4], [9, 2, 3, 7, 8, 1]],
        cell_faces=[[1, 2, 7, 5], [3, 1, 0, 6], [5, 8, 3, 4]],
        face_edges=[[4, 1, 0], [5, 2, 0], [6, 3, 0], [7, 2, 1], [8, 3, 1], [9, 3, 2],
                    [7, 5, 4], [9, 6, 5], [9, 8, 7]],
        cell_perm=[17, 18, 7],    # p = (2,3,1,0), (3,0,1,2), (1,0,3,2)
        edge_cell=[0, 1, 0, 0, 1, 0, 0, 1, 2, 0],
        edge_local=[0, 1, 2, 4, 5, 1, 3, 2, 4, 5],
        facet_cells=[[1, -1], [0, 1], [0, -1], [1, 2], [2, -1], [0, 2], [1, -1], [0, -1], [2, -1]],
        facet_local=[[2, -1], [0, 1], [1, -1], [0, 2], [3, -1], [3, 0], [3, -1], [2, -1], [1, -1]],
        facet_embed=[[18, -1], [17, 19], [16, -1], [21, 7], [6, -1], [14, 11], [0, -1],
                     [20, -1], [5, -1]],
        facet_sorted_local=[[3, -1], [3, 2], [2, -1], [1, 3], [2, -1], [1, 1], [0, -1],
                            [0, -1], [0, -1]],
        interior_facets=[1, 3, 5],
        boundary_facets=[0, 2, 4, 6, 7, 8],
    ),
}
TINY_NAMES = list(TINY_EXPECTED)


def hand_written(name):
    """The hand-written arrays of a tiny mesh as tensors, with the facet aliases."""
    d = dict(TINY_EXPECTED[name])
    d["facets"] = d["edges"] if d["dim"] == 2 else d["faces"]
    d["cell_facets"] = d["cell_edges"] if d["dim"] == 2 else d["cell_faces"]
    ns = types.SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, torch.tensor(v, dtype=torch.long) if isinstance(v, list) else v)
    return ns


def as_pairs(x):
    return torch.tensor(x, dtype=torch.long).reshape(-1, 2)


def tiny_mesh(name, coords="exact"):
    points = np.array(TINY_POINTS[name], dtype=float)
    if coords == "random":
        points = np.random.default_rng(5).normal(size=points.shape)
    elif coords == "collapsed":
        points = np.zeros_like(points)
    cells = [(k, np.array(v, dtype=np.int64)) for k, v in TINY_CELLS[name]]
    mesh = Mesh(meshio.Mesh(points=points, cells=cells))
    for set_name, facets in TINY_SIDE_SETS[name].items():
        mesh.register_side_set(set_name, {k: as_pairs(v) for k, v in facets.items()})
    return mesh


# ======================================================================================
# structured meshes built from connectivity
# ======================================================================================
def grid_mesh(dim, order, seed):
    """Triangles of a sheared 4x3 grid, or the 6-tetrahedron (Kuhn) split of a 2x2x2
    grid, of order 1 to 4 (tetrahedra: 1 to 3); one orphan point; a lower-dimensional
    block; every point id relabelled at random, so higher-order corner ids are not
    contiguous."""
    rng = np.random.default_rng(seed)
    element = Triangle if dim == 2 else Tetrahedron
    coords, ids, cells, lower = [], {}, [], []
    if dim == 2:
        nx, ny = 4, 3
        for j in range(ny + 1):
            for i in range(nx + 1):
                ids[i, j] = len(coords)
                coords.append((i + 0.3 * j, float(j)))
        for j in range(ny):
            for i in range(nx):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
                cells += [[a, b, d], [a, d, c]] if (i + j) % 2 == 0 else [[a, b, c], [b, d, c]]
        lower = [[ids[i, 0], ids[i + 1, 0]] for i in range(nx)]
        lower_type = "line"
    else:
        n = 2
        for k in range(n + 1):
            for j in range(n + 1):
                for i in range(n + 1):
                    ids[i, j, k] = len(coords)
                    coords.append((float(i), float(j), float(k)))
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
        for j in range(n):
            for i in range(n):
                lower += [[ids[i, j, 0], ids[i + 1, j, 0], ids[i + 1, j + 1, 0]],
                          [ids[i, j, 0], ids[i, j + 1, 0], ids[i + 1, j + 1, 0]]]
        lower_type = "triangle"
    coords = [np.array(p, dtype=float) for p in coords]
    if order >= 2:
        # nodes in TensorMesh order (Element.classify_nodes), at the linear image of the
        # reference nodes: edge nodes shared along an edge, counted from its lower vertex
        # id; at order 3 the one node of a tetrahedron face shared by the face's cells;
        # every other interior node owned by its cell
        slots, _ = element.classify_nodes(order)
        reference_nodes = element.get_basis(order, torch.float64).tolist()
        local_edges = element.edge.tolist()
        nv = element.n_vertex
        shared, conn = {}, []

        def node(key, position):
            if key not in shared:
                shared[key] = len(coords)
                coords.append(position)
            return shared[key]

        for K, c in enumerate(cells):
            corner_coords = np.array([coords[v] for v in c])
            row = []
            for slot, (kind, a, j) in enumerate(slots):
                xi = np.array(reference_nodes[slot])
                lam = np.concatenate([[1.0 - xi.sum()], xi])     # barycentric coordinates
                position = lam @ corner_coords
                if kind == "vertex":
                    row.append(c[a])
                elif kind == "edge":
                    ga, gb = c[local_edges[a][0]], c[local_edges[a][1]]
                    k = j if ga < gb else order - j
                    row.append(node(("edge", min(ga, gb), max(ga, gb), k), position))
                elif dim == 3 and order == 3:
                    (opposite,) = [i for i in range(nv) if abs(lam[i]) < 1e-12]
                    face = tuple(sorted(c[i] for i in range(nv) if i != opposite))
                    row.append(node(("face",) + face, position))
                else:
                    row.append(node(("cell", K, slot), position))
            conn.append(row)
        element_type = {(2, 2): "triangle6", (2, 3): "triangle10", (2, 4): "triangle15",
                        (3, 2): "tetra10", (3, 3): "tetra20"}[dim, order]
    else:
        conn, element_type = cells, ("triangle" if dim == 2 else "tetra")
    coords.append(np.full(dim, 10.0))               # used by no cell
    relabel = rng.permutation(len(coords))          # old id -> new id
    points = np.empty((len(coords), dim))
    points[relabel] = np.array(coords)
    blocks = [(element_type, relabel[np.array(conn)]), (lower_type, relabel[np.array(lower)])]
    return Mesh(meshio.Mesh(points=points, cells=blocks))


# ======================================================================================
# side sets, shuffling
# ======================================================================================
def add_side_sets(mesh, seed=0):
    """The side sets the tests use, chosen with the brute force: part of the boundary,
    interior facets listed from both cells (plus a repeat), two empty ones and, when the
    mesh has a lower-dimensional block, sets with entries for that block."""
    ref = reference(mesh)
    element_type = ref.element_type
    rng = np.random.default_rng(seed)
    boundary, interior = ref.boundary_facets.tolist(), ref.interior_facets.tolist()
    bnd = [ref.facet_pairs[f][0] for f in boundary[::3]]
    picked = interior[::4]
    itf = [p for f in picked for p in ref.facet_pairs[f]] + [ref.facet_pairs[picked[0]][1]]
    bnd = [bnd[i] for i in rng.permutation(len(bnd))]
    itf = [itf[i] for i in rng.permutation(len(itf))]
    mesh.register_side_set("boundary_part", {element_type: as_pairs(bnd)})
    mesh.register_side_set("interface", {element_type: as_pairs(itf)})
    mesh.register_side_set("empty", {})
    mesh.register_side_set("empty_rows", {element_type: as_pairs([])})
    lower = [k for k in mesh.cells.keys() if k != element_type]
    if lower:
        mesh.register_side_set("lower_dim_only", {lower[0]: as_pairs([[0, 0]])})
        mesh.register_side_set("mixed_types", {element_type: as_pairs(bnd[:2]),
                                               lower[0]: as_pairs([[0, 1]])})


def shuffle(mesh, seed):
    """Permute the cells and, in every cell, the local vertex order at random.

    Cell ``i`` of the result is cell ``perm[i]`` of ``mesh`` with new local vertex ``j`` =
    old local vertex ``sigma[i][j]``; edge nodes move with their edges (reversed where the
    new local order traverses the edge backwards). Points, the other blocks and the side
    sets (mapped to the new ``(cell, local facet)`` frame) are kept."""
    rng = np.random.default_rng(seed)
    element_type = mesh.default_element_type
    element = element_type2element(element_type)
    order = element_type2order[element_type]
    old = mesh.cells[element_type].tolist()
    E = len(old)
    perm = [int(i) for i in rng.permutation(E)]
    if perm == sorted(perm):            # an identity shuffle would renumber nothing
        perm = perm[::-1]
    sigma = [[int(v) for v in rng.permutation(element.n_vertex)] for _ in range(E)]
    if all(s == sorted(s) for s in sigma):
        sigma[0] = sigma[0][::-1]
    slots, n_interior = element.classify_nodes(order)
    assert n_interior == 0, "only vertex and edge nodes are permuted"
    local_edges = [tuple(e) for e in element.edge.tolist()]
    slot_of = {s: k for k, s in enumerate(slots)}
    new = []
    for i in range(E):
        o, s = old[perm[i]], sigma[i]
        row = []
        for kind, a, j in slots:
            if kind == "vertex":
                row.append(o[slot_of[("vertex", s[a], 0)]])
                continue
            x, y = s[local_edges[a][0]], s[local_edges[a][1]]  # new edge a, in old locals
            if (x, y) in local_edges:
                row.append(o[slot_of[("edge", local_edges.index((x, y)), j)]])
            else:
                row.append(o[slot_of[("edge", local_edges.index((y, x)), order - j)]])
        new.append(row)
    inv = [0] * E
    for i, K in enumerate(perm):
        inv[K] = i
    blocks = [(element_type, np.array(new, dtype=np.int64))]
    blocks += [(k, v.numpy()) for k, v in mesh.cells.items() if k != element_type]
    out = Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=blocks))
    for name, facets in mesh.side_sets.items():
        mapped = {}
        for k, pairs in facets.items():
            if k == element_type:
                mapped[k] = as_pairs([[inv[K], sigma[inv[K]].index(m)] for K, m in pairs.tolist()])
            else:
                mapped[k] = pairs.clone()
        out.register_side_set(name, mapped)
    return out, perm, sigma


# ======================================================================================
# the fixture registry
# ======================================================================================
BUILDERS = {
    "tiny2d": lambda: tiny_mesh("tiny2d"),
    "tiny3d": lambda: tiny_mesh("tiny3d"),
    "grid-tri": lambda: grid_mesh(2, order=1, seed=1),
    "grid-tri6": lambda: grid_mesh(2, order=2, seed=2),
    "grid-tet": lambda: grid_mesh(3, order=1, seed=3),
    "grid-tet10": lambda: grid_mesh(3, order=2, seed=4),
    "grid-tri10": lambda: grid_mesh(2, order=3, seed=5),
    "grid-tri15": lambda: grid_mesh(2, order=4, seed=6),
    "grid-tet20": lambda: grid_mesh(3, order=3, seed=7),
    "rect-tri": lambda: Mesh.gen_rectangle(chara_length=0.25, element_type="tri"),
    "rect-tri6": lambda: Mesh.gen_rectangle(chara_length=0.25, element_type="tri", order=2),
    "rect-tri10": lambda: Mesh.gen_rectangle(chara_length=0.3, element_type="tri", order=3),
    "circle-tri": lambda: Mesh.gen_circle(chara_length=0.3),
    "hollow-rect-tri": lambda: Mesh.gen_hollow_rectangle(chara_length=0.15, element_type="tri"),
    "hollow-circle-tri6": lambda: Mesh.gen_hollow_circle(chara_length=0.3, element_type="tri", order=2),
    "cube-tet": lambda: Mesh.gen_cube(chara_length=0.4),
    "cube-tet10": lambda: Mesh.gen_cube(chara_length=0.5, order=2),
    "sphere-tet": lambda: Mesh.gen_sphere(chara_length=0.4),
    "hollow-cube-tet": lambda: Mesh.gen_hollow_cube(chara_length=0.25),
}
# MOOSE-written Exodus meshes of [0,2]x[0,1](x[0,1]) with real boundary side sets
EXODUS_DIR = os.path.join(os.path.dirname(__file__), "data", "exodus")
try:
    import netCDF4  # noqa: F401  (needed by the Exodus reader only)
    BUILDERS["exodus-tri6"] = lambda: Mesh.read(os.path.join(EXODUS_DIR, "tri6.e"))
    BUILDERS["exodus-tet10"] = lambda: Mesh.read(os.path.join(EXODUS_DIR, "tet10.e"))
except ImportError:
    pass
# name: (dimension, mesh order, Euler characteristic of the domain)
FIXTURE_FACTS = {
    "tiny2d": (2, 1, 1), "tiny3d": (3, 1, 1),
    "grid-tri": (2, 1, 1), "grid-tri6": (2, 2, 1), "grid-tet": (3, 1, 1), "grid-tet10": (3, 2, 1),
    "grid-tri10": (2, 3, 1), "grid-tri15": (2, 4, 1), "grid-tet20": (3, 3, 1),
    "rect-tri": (2, 1, 1), "rect-tri6": (2, 2, 1), "rect-tri10": (2, 3, 1), "circle-tri": (2, 1, 1),
    "hollow-rect-tri": (2, 1, 0), "hollow-circle-tri6": (2, 2, 0),         # annuli
    "cube-tet": (3, 1, 1), "cube-tet10": (3, 2, 1), "sphere-tet": (3, 1, 1),
    "hollow-cube-tet": (3, 1, 2),                                          # cube with a cavity
    "exodus-tri6": (2, 2, 1), "exodus-tet10": (3, 2, 1),
}
# meshes of one cell plus an orphan point: no interior facet at all
SINGLE = {
    "single-tri": lambda: Mesh(meshio.Mesh(np.array([[0, 0], [1, 0], [0, 1], [3, 3]], dtype=float),
                                           [("triangle", np.array([[2, 0, 1]]))])),
    "single-tet": lambda: Mesh(meshio.Mesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [4, 4, 4]], dtype=float),
        [("tetra", np.array([[3, 1, 0, 2]]))])),
}
# meshes with zero cells (and a few unused points)
EMPTY = {
    "empty-tri": lambda: Mesh(meshio.Mesh(np.array([[0, 0], [1, 0], [0, 1]], dtype=float),
                                          [("triangle", np.zeros((0, 3), dtype=np.int64))])),
    "empty-tet": lambda: Mesh(meshio.Mesh(np.zeros((2, 3)),
                                          [("tetra", np.zeros((0, 4), dtype=np.int64))])),
}


def empty_mesh(name):
    mesh = EMPTY[name]()
    mesh.register_side_set("empty", {})
    mesh.register_side_set("empty_rows", {mesh.default_element_type: as_pairs([])})
    return mesh


# connectivity the specification declares invalid (ValueError on first access)
_P2 = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1]], dtype=float)
_P3 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [-1, -1, -1]], dtype=float)
INVALID = {
    "repeated-corner-2d": (_P2, "triangle", [[0, 1, 2], [1, 1, 3]]),
    "repeated-corner-3d": (_P3, "tetra", [[0, 1, 2, 3], [0, 1, 2, 2]]),
    "corner-past-the-points-2d": (_P2, "triangle", [[0, 1, 2], [1, 3, 6]]),
    "negative-corner-2d": (_P2, "triangle", [[0, 1, 2], [1, 3, -1]]),
    "corner-past-the-points-3d": (_P3, "tetra", [[0, 1, 2, 3], [1, 2, 3, 6]]),
    "facet-in-three-cells-2d": (_P2, "triangle", [[0, 1, 2], [0, 1, 3], [1, 0, 4]]),
    "facet-in-three-cells-3d": (_P3, "tetra", [[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 1, 5]]),
    "too-few-columns-2d": (_P2, "triangle", [[0, 1], [1, 2]]),
    "too-few-columns-3d": (_P3, "tetra", [[0, 1, 2], [1, 2, 3]]),
}


def invalid_mesh(kind):
    points, element_type, cells = INVALID[kind]
    return Mesh(meshio.Mesh(points=points, cells=[(element_type, np.array(cells, dtype=np.int64))]))


# a point range so large that packing a sorted vertex triple (a, b, c) into the int64
# a*N*N + b*N + c with N = the number of mesh points overflows (N**3 > 2**63; with
# exactly 2**21 points the largest such key, 2**63 - 1, would still fit), while the mesh
# has five vertices: two tetrahedra on the ids 0, 1, N-3, N-2, N-1, every other point unused
BIG_N = 2 ** 21 + 64


def big_sparse_mesh():
    N = BIG_N
    points = np.zeros((N, 3))
    points[[0, 1, N - 3, N - 2, N - 1]] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    cells = np.array([[N - 1, 0, N - 2, 1], [N - 3, N - 2, 1, N - 1]], dtype=np.int64)
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", cells)]))
    add_side_sets(mesh)
    return mesh


GENERATED_2D = ["rect-tri", "rect-tri6", "rect-tri10", "circle-tri", "hollow-rect-tri",
                "hollow-circle-tri6"]
SUFFIX = "~shuffled"
SHUFFLED_NAMES = [n + SUFFIX for n in [
    "tiny2d", "tiny3d", "grid-tri", "grid-tri6", "grid-tet10", "rect-tri", "rect-tri6",
    "hollow-rect-tri", "cube-tet", "cube-tet10", "hollow-cube-tet"]]
ALL = list(BUILDERS) + SHUFFLED_NAMES


def base_name(name):
    return name[:-len(SUFFIX)] if name.endswith(SUFFIX) else name


ALL_3D = [n for n in ALL if FIXTURE_FACTS[base_name(n)][0] == 3]


def make(name):
    """A fresh mesh for ``name`` with its side sets; ``(perm, sigma)`` if shuffled."""
    if name.endswith(SUFFIX):
        base, _ = make(base_name(name))
        mesh, perm, sigma = shuffle(base, seed=zlib.crc32(name.encode()))
        return mesh, (perm, sigma)
    mesh = BUILDERS[name]()
    if name not in TINY_SIDE_SETS:
        add_side_sets(mesh)
    return mesh, None


class Case:
    def __init__(self, name):
        self.name = name
        self.mesh, extra = make(name)
        self.ref = reference(self.mesh)
        self.perm, self.sigma = extra if extra is not None else (None, None)


_CASES = {}


def get(name):
    """Cached read-only fixture: tests that change the mesh call ``make`` instead."""
    if name not in _CASES:
        _CASES[name] = Case(name)
    return _CASES[name]


def _cube_points():
    return np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float)


UNSUPPORTED = {
    "line": lambda: Mesh(meshio.Mesh(np.array([[0.0], [1.0], [2.5]]),
                                     [("line", np.array([[0, 1], [1, 2]]))])),
    "quad": lambda: Mesh(meshio.Mesh(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float),
                                     [("quad", np.array([[0, 1, 2, 3]]))])),
    "quad-generated": lambda: Mesh.gen_rectangle(chara_length=0.5, element_type="quad"),
    "hexahedron": lambda: Mesh(meshio.Mesh(_cube_points(), [("hexahedron", np.arange(8)[None])])),
    "wedge": lambda: Mesh(meshio.Mesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float),
        [("wedge", np.arange(6)[None])])),
    "mixed-tri-quad": lambda: Mesh(meshio.Mesh(
        np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0]], dtype=float),
        [("quad", np.array([[0, 1, 2, 3]])), ("triangle", np.array([[1, 4, 3]]))])),
    "mixed-tet-hex": lambda: Mesh(meshio.Mesh(
        np.vstack([_cube_points(), [[2.0, 0.0, 0.0]]]),
        [("hexahedron", np.arange(8)[None]), ("tetra", np.array([[1, 8, 3, 5]]))])),
    # one Triangle cell of each order: more than one cell type. The triangle6 nodes 4, 5,
    # 6 are the midpoints of its local edges (1,2), (0,2), (0,1), as TensorMesh orders them
    "mixed-tri-tri6": lambda: Mesh(meshio.Mesh(
        np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 1], [0.5, 0.5], [1, 0.5]], dtype=float),
        [("triangle", np.array([[0, 1, 2]])), ("triangle6", np.array([[1, 3, 2, 4, 5, 6]]))])),
}


# ======================================================================================
# the brute force and the fixtures on their own (no mesh.entities)
# ======================================================================================
# catches: a mistake in the brute force itself, by agreement with arrays derived by hand
@pytest.mark.parametrize("name", TINY_NAMES)
def test_reference_tiny_matches_hand_written(name):
    ref = get(name).ref
    assert_all(ref, hand_written(name))
    cells, local, want = TINY_FACET_IDS[name]
    assert ref.facet_ids(cells, local).tolist() == want
    for set_name, want in TINY_SIDE_SET_FACETS[name].items():
        assert ref.side_set_facets(set_name).tolist() == want, set_name
    with pytest.raises(KeyError):
        ref.side_set_facets("no_such_side_set")


# catches: a misreading of PERMS / EMBEDS, or element tables that no longer follow the
# opposite-vertex convention that the specification and the brute force rely on, or a
# side-set facet numbering that is not the one of Element.edge / Element.face
def test_reference_conventions():
    for D in (2, 3):
        P, M = perms(D), embeds(D)
        assert len(P) == len(M) == (6 if D == 2 else 24)
        assert P == sorted(P) and M == sorted(M) and len(set(M)) == len(M)
        assert P[0] == tuple(range(D + 1)) and P[-1] == tuple(reversed(range(D + 1)))
    # entries the hand-written arrays use
    assert perms(2)[4] == (2, 0, 1) and perms(3)[17] == (2, 3, 1, 0) and perms(3)[18] == (3, 0, 1, 2)
    assert embeds(2)[5] == (2, 1) and embeds(3)[17] == (2, 3, 1) and embeds(3)[21] == (3, 1, 2)
    assert Triangle.n_vertex == 3 and Tetrahedron.n_vertex == 4
    assert Triangle.edge.tolist() == [[1, 2], [0, 2], [0, 1]]
    assert Tetrahedron.edge.tolist() == [[2, 3], [1, 3], [1, 2], [0, 3], [0, 2], [0, 1]]
    assert [tuple(f) for f in Tetrahedron.face] == [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
    for m, e in enumerate(Triangle.edge.tolist()):
        assert sorted(e) == [v for v in range(3) if v != m]
    for m, f in enumerate(Tetrahedron.face):
        assert sorted(f) == [v for v in range(4) if v != m]
    tables = {"triangle": Triangle.edge.tolist(), "triangle6": Triangle.edge.tolist(),
              "tetra": [list(f) for f in Tetrahedron.face],
              "tetra10": [list(f) for f in Tetrahedron.face]}
    for element_type, table in tables.items():
        n = element_type2element(element_type).dim
        assert [f[:n].tolist() for f in local_facets(element_type)] == table, element_type


# catches: a brute-force boundary that disagrees with the library's incidence test, or a
# fixture mesh that is not conforming (duplicated nodes, hanging facets)
@pytest.mark.parametrize("name", ALL)
def test_reference_boundary_matches_boundary_facet_mask(name):
    case = get(name)
    element_type = case.mesh.default_element_type
    (mask,) = boundary_facet_mask({element_type: case.mesh.cells[element_type]})[element_type]
    assert torch.equal(torch.isin(case.ref.cell_facets, case.ref.boundary_facets), mask)


# catches: a fixture whose topology is not the intended one (the expected values of the
# Euler test below would be meaningless), and brute-force counting mistakes
@pytest.mark.parametrize("name", ALL)
def test_reference_euler_characteristic(name):
    assert euler(get(name).ref) == FIXTURE_FACTS[base_name(name)][2]


# catches: fixtures that would make other tests vacuous -- no lower-dimensional block,
# contiguous P2 corner ids, no orphan point, an identity shuffle, empty side sets
@pytest.mark.parametrize("name", ALL)
def test_fixture_meshes(name):
    case = get(name)
    mesh, ref, base = case.mesh, case.ref, base_name(name)
    dim, order, _ = FIXTURE_FACTS[base]
    element_type = mesh.default_element_type
    assert isinstance(element_type, str) and mesh.dim == ref.dim == dim
    assert element_type2order[element_type] == order
    part, interface = ref.side_set_facets("boundary_part"), ref.side_set_facets("interface")
    assert part.numel() > 0 and set(part.tolist()) <= set(ref.boundary_facets.tolist())
    assert interface.numel() > 0 and set(interface.tolist()) <= set(ref.interior_facets.tolist())
    cells_per_facet = defaultdict(set)
    for K, m in mesh.side_sets["interface"][element_type].tolist():
        cells_per_facet[ref.facet_id_of(K, m)].add(K)
    assert all(len(c) == 2 for c in cells_per_facet.values())   # listed from both sides
    for empty in ("empty", "empty_rows", "lower_dim_only"):
        if empty in mesh.side_sets:
            assert ref.side_set_facets(empty).numel() == 0
    if base in GENERATED_2D or base.startswith(("tiny", "grid")):
        assert len(list(mesh.cells.keys())) >= 2                 # a lower-dimensional block
        assert "lower_dim_only" in mesh.side_sets and "mixed_types" in mesh.side_sets
    if base.startswith("grid") and order >= 2:
        corners = ref.vertices.tolist()
        assert corners != list(range(len(corners)))              # corner ids not contiguous
    if base.startswith(("tiny", "grid")):
        used = {int(v) for block in mesh.cells.values() for v in block.reshape(-1).tolist()}
        assert set(range(mesh.n_points)) - used                  # an orphan point
    if case.perm is not None:
        assert case.perm != sorted(case.perm)
        assert any(s != sorted(s) for s in case.sigma)


# catches: shuffled fixtures too small to exercise every value of cell_perm / facet_embed
@pytest.mark.parametrize("name", ["rect-tri" + SUFFIX, "cube-tet" + SUFFIX, "hollow-cube-tet" + SUFFIX])
def test_fixture_shuffles_cover_every_permutation(name):
    ref = get(name).ref
    assert set(ref.cell_perm.tolist()) == set(range(len(perms(ref.dim))))
    assert set(ref.facet_embed[ref.facet_embed >= 0].tolist()) == set(range(len(embeds(ref.dim))))


# catches: a wrong shuffle helper or a wrong invariance relation (checked on the brute
# force, so that the same check on MeshEntities below is trustworthy)
@pytest.mark.parametrize("name", SHUFFLED_NAMES)
def test_reference_invariance_under_shuffling(name):
    case, base = get(name), get(base_name(name))
    check_invariance(base.ref, case.ref, case.perm, case.sigma, base.ref.element,
                     list(base.mesh.side_sets.keys()))


STATE_DICT_NAMES = ["tiny2d", "tiny3d", "rect-tri", "grid-tet10"]


# control for test_state_dict_unchanged_by_entities: a fixture mesh reloads its own
# state dict strictly, so a failure there is about MeshEntities
@pytest.mark.parametrize("name", STATE_DICT_NAMES)
def test_fixture_state_dict_round_trip(name):
    mesh, _ = make(name)
    mesh.load_state_dict({k: v.clone() for k, v in mesh.state_dict().items()})


# control for test_copies_have_their_own_entities: before any entities exist, every way
# of copying keeps the connectivity and the side sets and gives an independent mesh
@pytest.mark.parametrize("name", COPY_NAMES)
@pytest.mark.parametrize("how", list(COPIERS))
def test_fixture_copies_control(name, how):
    mesh, _ = make(name)
    ref = reference(mesh)
    twin = COPIERS[how](mesh)
    assert isinstance(twin, Mesh) and twin is not mesh
    element_type = mesh.default_element_type
    assert twin.default_element_type == element_type
    assert torch.equal(twin.cells[element_type], mesh.cells[element_type])
    assert list(twin.side_sets.keys()) == list(mesh.side_sets.keys())
    assert_same_state(twin.state_dict(), mesh.state_dict())
    twin_ref = reference(twin)
    for set_name in mesh.side_sets.keys():
        assert twin_ref.side_set_facets(set_name).tolist() == ref.side_set_facets(set_name).tolist()
    pairs, _ = extra_side_set(ref)
    twin.register_side_set("copy_only", {element_type: as_pairs(pairs)})
    assert "copy_only" not in mesh.side_sets


# control for test_containers_of_mesh_and_entities: a container holding a mesh (and a
# plain marker in the entities' place) copies to an independent mesh, in either order
@pytest.mark.parametrize("how", CONTAINER_COPIERS)
@pytest.mark.parametrize("container", list(CONTAINERS))
def test_fixture_containers_control(how, container):
    mesh, _ = make("tiny2d")
    pack, unpack = CONTAINERS[container]
    mesh2, marker = unpack(COPIERS[how](pack(mesh, "marker")))
    assert isinstance(mesh2, Mesh) and mesh2 is not mesh and marker == "marker"
    assert_same_state(mesh2.state_dict(), mesh.state_dict())
    mesh2.register_side_set("copy_only", {"triangle": as_pairs([[0, 0]])})
    assert "copy_only" not in mesh.side_sets


# control for test_entities_survive_hand_over_to_a_spawned_process: a mesh without
# entities reaches a spawned process intact (also checks that spawning works in the job)
def test_fixture_spawn_control():
    mesh, _ = make("tiny3d")
    out = run_spawned(_child_mesh_report, mesh)
    assert out["cells"] == mesh.cells["tetra"].tolist()
    assert out["side_sets"] == sorted(mesh.side_sets.keys())


# control for test_entities_do_not_keep_the_mesh_alive: a fixture mesh is collectable
def test_fixture_mesh_is_collectable():
    mesh, _ = make("tiny2d")
    alive = weakref.ref(mesh)
    del mesh
    gc.collect()
    assert alive() is None


# control for test_unsupported_meshes_raise: the meshes themselves build without error,
# and the mixed ones are seen by Mesh as more than one top-dimensional cell type
@pytest.mark.parametrize("kind", list(UNSUPPORTED))
def test_fixture_unsupported_meshes_build(kind):
    mesh = UNSUPPORTED[kind]()
    assert isinstance(mesh, Mesh)
    assert isinstance(mesh.default_element_type, list) == kind.startswith("mixed")


# catches: single-cell fixtures that do not have the intended topology (every facet on
# the boundary, one orphan point)
@pytest.mark.parametrize("name", list(SINGLE))
def test_reference_single_cell_meshes(name):
    mesh = SINGLE[name]()
    ref = reference(mesh)
    element_type = mesh.default_element_type
    (mask,) = boundary_facet_mask({element_type: mesh.cells[element_type]})[element_type]
    assert bool(mask.all()) and torch.equal(torch.isin(ref.cell_facets, ref.boundary_facets), mask)
    assert ref.interior_facets.tolist() == [] and tuple(ref.interior_facets.shape) == (0,)
    assert ref.facet_cells[:, 1].eq(-1).all() and euler(ref) == 1
    assert ref.vertex_g2l.tolist()[-1] == -1


# the documented shapes for a mesh with zero cells, per dimension
EMPTY_SHAPES = {
    2: dict(vertices=(0,), edges=(0, 2), faces=None, cell_edges=(0, 3), cell_faces=None,
            face_edges=None, cell_perm=(0,), edge_cell=(0,), edge_local=(0,), facets=(0, 2),
            cell_facets=(0, 3), facet_cells=(0, 2), facet_local=(0, 2), facet_embed=(0, 2),
            facet_sorted_local=(0, 2), interior_facets=(0,), boundary_facets=(0,)),
    3: dict(vertices=(0,), edges=(0, 2), faces=(0, 3), cell_edges=(0, 6), cell_faces=(0, 4),
            face_edges=(0, 3), cell_perm=(0,), edge_cell=(0,), edge_local=(0,), facets=(0, 3),
            cell_facets=(0, 4), facet_cells=(0, 2), facet_local=(0, 2), facet_embed=(0, 2),
            facet_sorted_local=(0, 2), interior_facets=(0,), boundary_facets=(0,)),
}


# catches: zero-cell fixtures that do not build, or a brute force without the documented
# column counts for them (the expectations of test_zero_cell_meshes)
@pytest.mark.parametrize("name", list(EMPTY))
def test_reference_zero_cell_meshes(name):
    mesh = empty_mesh(name)
    ref = reference(mesh)
    D = mesh.dim
    for array, shape in EMPTY_SHAPES[D].items():
        got = getattr(ref, array)
        assert (got is None) if shape is None else (tuple(got.shape) == shape), array
    assert ref.vertex_g2l.tolist() == [-1] * mesh.n_points
    assert [getattr(ref, n) for n in INT_NAMES] == [D, 0, 0, 0, 0, 0]


# control for test_invalid_connectivity_raises: every invalid mesh builds, so that the
# ValueError can only come from mesh.entities
@pytest.mark.parametrize("kind", list(INVALID))
def test_fixture_invalid_meshes_build(kind):
    assert isinstance(invalid_mesh(kind), Mesh)


# catches: a large-range fixture that would not exercise the packing overflow; checks the
# brute force on it against the faces in lexicographic order, written out by hand
def test_reference_vertex_ids_near_the_top_of_a_large_point_range():
    N = BIG_N
    assert N ** 3 > 2 ** 63
    mesh = big_sparse_mesh()
    ref = reference(mesh)
    assert mesh.n_points == N
    assert ref.vertices.tolist() == [0, 1, N - 3, N - 2, N - 1]
    assert ref.faces.tolist() == [[0, 1, N - 2], [0, 1, N - 1], [0, N - 2, N - 1],
                                  [1, N - 3, N - 2], [1, N - 3, N - 1], [1, N - 2, N - 1],
                                  [N - 3, N - 2, N - 1]]
    assert ref.interior_facets.tolist() == [5] and euler(ref) == 1


# ======================================================================================
# MeshEntities: the module (section 3.1, first paragraph; test 5)
# ======================================================================================
# catches: a missing export or module path, a top-level export, a property that rebuilds
# on every access, entities kept outside the mesh's module tree (the sharing rule: it is a
# submodule of its mesh), and a back-reference to the mesh or its side sets as a submodule
@needs_entities
def test_mesh_entities_is_exported_cached_module():
    import tensormesh.mesh as tm_mesh
    assert hasattr(tm_mesh, "MeshEntities"), "tensormesh.mesh does not export MeshEntities"
    from tensormesh.mesh.entities import MeshEntities as from_module
    assert from_module is tm_mesh.MeshEntities
    assert "MeshEntities" not in vars(tensormesh), "nothing is added to the top-level namespace"
    mesh, _ = make("tiny2d")
    ent = mesh.entities
    assert isinstance(ent, tm_mesh.MeshEntities) and isinstance(ent, nn.Module)
    assert mesh.entities is ent
    assert any(module is ent for module in mesh.modules()), "entities is not a submodule of its mesh"
    forbidden = [mesh] + list(mesh.side_sets.modules())
    for module in ent.modules():
        assert all(module is not x for x in forbidden), "entities holds the mesh / side sets"


# catches: persistent buffers (they add keys to mesh.state_dict() and break strict
# loading of checkpoints written before the property was touched), side sets or the
# mesh copied into the module
@needs_entities
@pytest.mark.parametrize("name", STATE_DICT_NAMES)
def test_state_dict_unchanged_by_entities(name):
    mesh, _ = make(name)
    before = {k: v.clone() for k, v in mesh.state_dict().items()}
    ent = mesh.entities
    after = mesh.state_dict()
    assert list(after.keys()) == list(before.keys())
    for k, v in before.items():
        assert after[k].dtype == v.dtype and torch.equal(after[k], v), k
    assert len(ent.state_dict()) == 0, "MeshEntities buffers must be non-persistent"
    mesh.load_state_dict(before)


# catches: entity arrays that are cast with the floating-point buffers, lost or rebuilt
# wrongly after a dtype round trip, and any rebuild at all ("built once"): a dtype cast
# or a .to() of the device the mesh is already on leaves mesh.entities the same object
@needs_entities
@pytest.mark.parametrize("name", ["tiny2d", "tiny3d", "grid-tet10"])
@pytest.mark.parametrize("step", ["double", "float", "float-double", "to-float32", "to-cpu"])
def test_entities_survive_dtype_casts(name, step):
    mesh, _ = make(name)
    ref = reference(mesh)
    first = mesh.entities
    if step == "double":
        mesh.double()
    elif step == "float":
        mesh.float()
    elif step == "float-double":
        mesh.float()
        mesh.double()
    elif step == "to-float32":
        mesh.to(torch.float32)
    else:
        mesh.to("cpu")
    assert mesh.entities is first, "mesh.entities was rebuilt by %s" % step
    assert_all(mesh.entities, ref)
    assert_methods(mesh.entities, ref, list(mesh.side_sets.keys()))


# catches: arrays left behind when the mesh moves to the GPU (entities built before the
# move) or built on the wrong device (built after it), in 2-D and 3-D; method results
# not on the device of the entities' buffers, whether the index tensors are on the GPU
# or on the CPU
@needs_entities
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("built_first", [True, False], ids=["built-then-moved", "moved-then-built"])
def test_entities_follow_mesh_to_cuda(name, built_first):
    mesh, _ = make(name)
    ref = reference(mesh)
    if built_first:
        mesh.entities
    mesh.cuda()
    ent = mesh.entities
    for array in ARRAY_NAMES:
        got = getattr(ent, array)
        assert got is None or got.device == mesh.device, "%s is on %s" % (array, got.device)
    assert_all(ent, ref)
    assert_methods(ent, ref, list(mesh.side_sets.keys()))   # GPU indices, results on the GPU
    cells, local, want = TINY_FACET_IDS[name]
    got = ent.facet_ids(torch.tensor(cells), torch.tensor(local))   # CPU indices
    assert got.device == ent.edges.device and got.dtype == torch.long
    assert got.tolist() == want
    got = ent.facet_ids(cells, local)                                # array-likes
    assert got.device == ent.edges.device and got.tolist() == want


# catches: entities that cannot be pickled, saved or deep-copied once built (a bare weak
# reference), copies whose entities still refer to the original mesh -- the copy's
# side_set_facets must read the copy's side sets: a set registered on the copy only is
# found there and not on the original, one registered on the original only is not found
# on the copy -- or stop working once the original is gone, and copies whose state dict
# differs from the original's or whose entities carry persistent state
@needs_entities
@pytest.mark.parametrize("name", COPY_NAMES)
@pytest.mark.parametrize("how", list(COPIERS))
def test_copies_have_their_own_entities(name, how):
    mesh, _ = make(name)
    ref = reference(mesh)
    names = list(mesh.side_sets.keys())
    element_type = mesh.default_element_type
    pairs, expected = extra_side_set(ref)
    original = mesh.entities                       # built before copying
    state = {k: v.clone() for k, v in mesh.state_dict().items()}
    twin = COPIERS[how](mesh)
    assert_same_state(twin.state_dict(), state)
    ent = twin.entities
    assert ent is not original
    assert len(ent.state_dict()) == 0
    assert_same_state(twin.state_dict(), state)
    assert_all(ent, ref)
    assert_methods(ent, ref, names)
    twin.register_side_set("copy_only", {element_type: as_pairs(pairs)})
    assert twin.entities.side_set_facets("copy_only").tolist() == expected
    with pytest.raises(KeyError):
        mesh.entities.side_set_facets("copy_only")
    mesh.register_side_set("original_only", {element_type: as_pairs(pairs)})
    assert mesh.entities.side_set_facets("original_only").tolist() == expected
    with pytest.raises(KeyError):
        twin.entities.side_set_facets("original_only")
    del mesh, original
    gc.collect()
    assert_methods(twin.entities, ref, names)
    assert twin.entities.side_set_facets("copy_only").tolist() == expected


# catches: entities that, copied or unpickled in one container with their mesh, still
# refer to the original mesh (or to none) until mesh.entities is accessed on the copy --
# whichever of the two the container lists first, for tuples, dicts and plain objects --
# and copies whose state dicts differ from the original's
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("how", CONTAINER_COPIERS)
@pytest.mark.parametrize("container", list(CONTAINERS))
def test_containers_of_mesh_and_entities(name, how, container):
    mesh, _ = make(name)
    ref = reference(mesh)
    names = list(mesh.side_sets.keys())
    element_type = mesh.default_element_type
    pairs, expected = extra_side_set(ref)
    ent = mesh.entities
    state = {k: v.clone() for k, v in mesh.state_dict().items()}
    pack, unpack = CONTAINERS[container]
    mesh2, ent2 = unpack(COPIERS[how](pack(mesh, ent)))
    assert isinstance(mesh2, Mesh) and mesh2 is not mesh and ent2 is not ent
    # ent2 is used before mesh2.entities is ever accessed
    mesh2.register_side_set("copy_only", {element_type: as_pairs(pairs)})
    assert ent2.side_set_facets("copy_only").tolist() == expected
    mesh.register_side_set("original_only", {element_type: as_pairs(pairs)})
    with pytest.raises(KeyError):
        ent2.side_set_facets("original_only")
    with pytest.raises(KeyError):
        ent.side_set_facets("copy_only")
    assert ent.side_set_facets("original_only").tolist() == expected
    assert_all(ent2, ref)
    assert_methods(ent2, ref, names)
    assert len(ent2.state_dict()) == 0
    assert_same_state(mesh2.state_dict(), state, skip_prefix="side_sets.copy_only.")
    del mesh, ent
    gc.collect()
    assert ent2.side_set_facets("copy_only").tolist() == expected
    assert mesh2.entities.side_set_facets("copy_only").tolist() == expected
    assert len(mesh2.entities.state_dict()) == 0


# catches: a mesh with built entities that cannot be handed to a process started with
# torch.multiprocessing's spawn method, entities there that are wrong or still read the
# parent's side sets (a set registered in the child must be found in the child) -- also
# when the entities are handed over next to the mesh and used before the property is
# accessed there -- and a state dict that changed on the way
@needs_entities
@pytest.mark.parametrize("name", ["tiny2d", "grid-tet10"])
@pytest.mark.parametrize("via", ["property", "handed-over-with-mesh"])
def test_entities_survive_hand_over_to_a_spawned_process(name, via):
    mesh, _ = make(name)
    ref = reference(mesh)
    names = list(mesh.side_sets.keys())
    pairs, expected = extra_side_set(ref)
    ent = mesh.entities                            # built before the hand-over
    state = state_summary(mesh.state_dict())
    given = ent if via == "handed-over-with-mesh" else None
    out = run_spawned(_child_entities_report, mesh, given, names, pairs)
    for array in SPAWN_ARRAYS:
        assert_rows(array + " (spawned process)", out[array], to_list(getattr(ref, array)))
    for set_name in names:
        assert out["side_sets"][set_name] == ref.side_set_facets(set_name).tolist(), set_name
    assert out["state_dict"] == state, "the mesh's state dict changed in the spawned process"
    assert out["entities_state_dict"] == 0
    assert out["child_only"] == expected and out["child_only_property"] == expected
    assert "child_only" not in mesh.side_sets
    assert_methods(mesh.entities, ref, names)      # the parent's entities are unaffected


# catches: a strong back-reference (the specification asks for a weak one), which keeps
# every mesh alive as long as its entities are referenced
@needs_entities
def test_entities_do_not_keep_the_mesh_alive():
    mesh, _ = make("tiny2d")
    ent = mesh.entities
    alive = weakref.ref(mesh)
    del mesh
    gc.collect()
    assert alive() is None
    assert ent.edges.tolist() == TINY_EXPECTED["tiny2d"]["edges"]


# catches: a side-set lookup frozen when the entities were built instead of reading
# mesh.side_sets through the weak reference at call time
@needs_entities
def test_side_set_registered_after_entities_were_built():
    mesh, _ = make("tiny2d")
    ent = mesh.entities
    mesh.register_side_set("late", {"triangle": as_pairs([[2, 2], [3, 1], [1, 1]])})
    assert ent.side_set_facets("late").tolist() == [3, 7]
    assert mesh.entities.side_set_facets("late").tolist() == [3, 7]


# catches: any use of coordinates (orientation by geometry, merging coincident points):
# the same connectivity with random or all-coincident points gives the same arrays
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("coords", ["random", "collapsed"])
def test_entities_ignore_coordinates(name, coords):
    mesh = tiny_mesh(name, coords=coords)
    assert_all(mesh.entities, hand_written(name))


# catches: wrong shapes or sentinels when there is no interior facet at all (empty
# interior_facets of shape [0], a plus column of -1 only)
@needs_entities
@pytest.mark.parametrize("name", list(SINGLE))
def test_single_cell_meshes(name):
    mesh = SINGLE[name]()
    ref = reference(mesh)
    ent = mesh.entities
    assert_all(ent, ref)
    assert_methods(ent, ref, [])
    assert euler(ent) == 1


# catches: a mesh with zero cells rejected, arrays without the documented number of
# columns, counts that are not zero, methods failing on empty input, and an index into
# a mesh without cells that is not reported as out of range
@needs_entities
@pytest.mark.parametrize("name", list(EMPTY))
def test_zero_cell_meshes(name):
    mesh = empty_mesh(name)
    ref = reference(mesh)
    ent = mesh.entities
    for array, shape in EMPTY_SHAPES[mesh.dim].items():
        got = getattr(ent, array)
        if shape is None:
            assert got is None, "%s must be None in 2-D" % array
        else:
            assert isinstance(got, torch.Tensor) and got.dtype == torch.long, array
            assert tuple(got.shape) == shape, "%s.shape is %s, expected %s" % (array, tuple(got.shape), shape)
    assert [getattr(ent, n) for n in INT_NAMES] == [mesh.dim, 0, 0, 0, 0, 0]
    assert_all(ent, ref)
    assert_methods(ent, ref, list(mesh.side_sets.keys()))
    got = ent.facet_ids([], [])
    assert got.dtype == torch.long and tuple(got.shape) == (0,)
    with pytest.raises(IndexError):
        ent.facet_ids(torch.tensor([0]), torch.tensor([0]))      # there is no cell 0
    with pytest.raises(KeyError):
        ent.side_set_facets("no_such_side_set")


# catches: vertex tuples packed into int64 keys sized by the number of mesh points, which
# overflows for these ids (rows out of lexicographic order, wrong ids), instead of by
# the number of vertices -- or a wrong fallback for such a packing
@needs_entities
def test_vertex_ids_near_the_top_of_a_large_point_range():
    mesh = big_sparse_mesh()
    ref = reference(mesh)
    ent = mesh.entities
    assert_all(ent, ref)
    assert_methods(ent, ref, list(mesh.side_sets.keys()))


# catches: silently accepted lines, quadrilaterals, hexahedra, prisms or mixed meshes
@needs_entities
@pytest.mark.parametrize("kind", list(UNSUPPORTED))
def test_unsupported_meshes_raise(kind):
    mesh = UNSUPPORTED[kind]()
    with pytest.raises(NotImplementedError):
        mesh.entities


# catches: invalid connectivity accepted silently -- a repeated corner, ids past the
# points or negative, a facet in three cells, fewer columns than the cell has corners
@needs_entities
@pytest.mark.parametrize("kind", list(INVALID))
def test_invalid_connectivity_raises(kind):
    mesh = invalid_mesh(kind)
    with pytest.raises(ValueError):
        mesh.entities


# ======================================================================================
# MeshEntities: the arrays (tests 2 and 3)
# ======================================================================================
# catches: any deviation from the hand-derived arrays of the two tiny meshes, including
# facet_ids (order kept, repeats kept) and side_set_facets (unique, ascending, empty
# sets, entries of another cell type ignored, unknown name)
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
def test_tiny_meshes_match_hand_written_arrays(name):
    ent = get(name).mesh.entities
    assert_all(ent, hand_written(name))
    cells, local, want = TINY_FACET_IDS[name]
    got = ent.facet_ids(torch.tensor(cells), torch.tensor(local))
    assert got.dtype == torch.long and got.tolist() == want
    for set_name, want in TINY_SIDE_SET_FACETS[name].items():
        got = ent.side_set_facets(set_name)
        assert got.dtype == torch.long and tuple(got.shape) == (len(want),), set_name
        assert got.tolist() == want, set_name
    with pytest.raises(KeyError):
        ent.side_set_facets("no_such_side_set")


# catches: counts that are tensors or wrong (n_face must be 0 in 2-D, n_facet the number
# of edges in 2-D and of faces in 3-D)
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_counts(name):
    case = get(name)
    for count in INT_NAMES:
        assert_int(case.mesh.entities, case.ref, count)


# catches: arrays that are not long tensors, have the wrong shape, or are not None for
# the 3-D-only arrays in 2-D
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_array_types_and_shapes(name):
    case = get(name)
    ent = case.mesh.entities
    for array in ARRAY_NAMES:
        want, got = getattr(case.ref, array), getattr(ent, array)
        if want is None:
            assert got is None, "%s must be None in 2-D" % array
        else:
            assert isinstance(got, torch.Tensor) and got.dtype == torch.long, array
            assert tuple(got.shape) == tuple(want.shape), \
                "%s.shape is %s, expected %s" % (array, tuple(got.shape), tuple(want.shape))
    if case.ref.dim == 2:
        assert all(getattr(ent, a) is None for a in ONLY_3D)


# catches: vertices taken from all points (higher-order nodes, orphans) or unsorted, and
# a vertex_g2l that is not -1 on points that are not corners
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_vertices(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "vertices")
    assert_array(case.mesh.entities, case.ref, "vertex_g2l")


# catches: rows not ascending within, rows not in lexicographic order, duplicated or
# missing edges / faces, entities taken from higher-order nodes or lower-dimensional blocks
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_edges_and_faces(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "edges")
    assert_array(case.mesh.entities, case.ref, "faces")


# catches: columns of cell_edges / cell_faces not in the order of Element.edge /
# Element.face (e.g. lexicographic local edges, or sorted-frame columns)
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_cell_edges_and_cell_faces(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "cell_edges")
    assert_array(case.mesh.entities, case.ref, "cell_faces")


# catches: face_edges columns in another order than (b, c), (a, c), (a, b)
@needs_entities
@pytest.mark.parametrize("name", ALL_3D)
def test_face_edges(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "face_edges")


# catches: the inverse permutation (ranks) stored instead of argsort, or another
# enumeration of the permutations than itertools' lexicographic one
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_cell_perm(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "cell_perm")


# catches: an incident cell other than the lowest-index one, or edge_local given in a
# sorted frame instead of as a column of cell_edges
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_edge_cell_and_edge_local(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "edge_cell")
    assert_array(case.mesh.entities, case.ref, "edge_local")


# catches: facets / cell_facets that are not edges / cell_edges in 2-D and faces /
# cell_faces in 3-D
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_aliases(name):
    case = get(name)
    ent = case.mesh.entities
    assert_array(ent, case.ref, "facets")
    assert_array(ent, case.ref, "cell_facets")
    lower = ("edges", "cell_edges") if ent.dim == 2 else ("faces", "cell_faces")
    assert torch.equal(ent.facets, getattr(ent, lower[0]))
    assert torch.equal(ent.cell_facets, getattr(ent, lower[1]))


# catches: a minus side that is not the lower cell index, boundary cells in the plus
# column, sentinels other than -1
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_cells(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "facet_cells")


# catches: local facet indices in another numbering than "opposite local vertex m"
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_local(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "facet_local")


# catches: loc_K for the facet's vertices in mesh order instead of ascending id order,
# the inverse map, or another enumeration than itertools' EMBEDS
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_embed(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "facet_embed")


# catches: the mesh-frame local index of the opposite vertex stored instead of its rank
# among the cell's sorted vertices
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_sorted_local(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "facet_sorted_local")


# catches: interior / boundary facet lists that are unsorted, overlap or miss facets
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_interior_and_boundary_facets(name):
    case = get(name)
    assert_array(case.mesh.entities, case.ref, "interior_facets")
    assert_array(case.mesh.entities, case.ref, "boundary_facets")


# catches: violations of the rules of section 3.1 stated without the brute force: two
# cells on every interior facet with minus < plus, one cell and -1 in every plus column
# on the boundary, each side's local facet being that facet, in-range encodings, and in
# 2-D the identities edge_cell = facet_cells[:, 0], edge_local = facet_local[:, 0]
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_side_rules(name):
    ent = get(name).mesh.entities
    D = ent.dim
    fc, fl = ent.facet_cells.tolist(), ent.facet_local.tolist()
    fe, fs = ent.facet_embed.tolist(), ent.facet_sorted_local.tolist()
    cf = ent.cell_facets.tolist()
    interior, boundary = ent.interior_facets.tolist(), ent.boundary_facets.tolist()
    assert interior == sorted(set(interior)) and boundary == sorted(set(boundary))
    assert set(interior).isdisjoint(boundary)
    assert set(interior) | set(boundary) == set(range(ent.n_facet))
    interior_set = set(interior)
    for f in range(ent.n_facet):
        minus, plus = fc[f]
        assert 0 <= minus < ent.n_cell, f
        if f in interior_set:
            assert minus < plus < ent.n_cell, "facet %d: cells %s" % (f, fc[f])
            sides = (0, 1)
        else:
            assert plus == -1 and fl[f][1] == -1 and fe[f][1] == -1 and fs[f][1] == -1, f
            sides = (0,)
        for s in sides:
            assert 0 <= fl[f][s] <= D and 0 <= fs[f][s] <= D, f
            assert 0 <= fe[f][s] < len(embeds(D)), f
            assert cf[fc[f][s]][fl[f][s]] == f, "facet %d is not local facet %d of cell %d" \
                % (f, fl[f][s], fc[f][s])
    if D == 2:
        assert torch.equal(ent.edge_cell, ent.facet_cells[:, 0])
        assert torch.equal(ent.edge_local, ent.facet_local[:, 0])


# catches: a boundary facet set that disagrees with tensormesh.assemble.topology's
# incidence test (test 2)
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_boundary_facets_match_boundary_facet_mask(name):
    case = get(name)
    mesh, ent = case.mesh, case.mesh.entities
    element_type = mesh.default_element_type
    (mask,) = boundary_facet_mask({element_type: mesh.cells[element_type]})[element_type]
    assert torch.equal(torch.isin(ent.cell_facets, ent.boundary_facets), mask)
    expected = sorted({case.ref.facet_id_of(K, m) for K, m in mask.nonzero().tolist()})
    assert ent.boundary_facets.tolist() == expected


# catches: missing or duplicated vertices / edges / faces (test 1), including a domain
# with a hole (annulus: 0) and a cube with a cavity (2)
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_euler_characteristic(name):
    assert euler(get(name).mesh.entities) == FIXTURE_FACTS[base_name(name)][2]


# catches: facet_ids that reorders, deduplicates or mis-indexes (cell, local facet) pairs
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_facet_ids(name):
    case = get(name)
    ent, ref = case.mesh.entities, case.ref
    E, D = ref.n_cell, ref.dim
    rng = np.random.default_rng(11)
    cells = np.repeat(np.arange(E), D + 1)
    local = np.tile(np.arange(D + 1), E)
    order = np.concatenate([rng.permutation(len(cells)), rng.integers(0, len(cells), size=7)])
    cells = torch.as_tensor(cells[order], dtype=torch.long)
    local = torch.as_tensor(local[order], dtype=torch.long)
    got = ent.facet_ids(cells, local)
    assert isinstance(got, torch.Tensor) and got.dtype == torch.long
    assert got.device == ent.edges.device
    assert tuple(got.shape) == (len(cells),)
    assert_rows("facet_ids", got.tolist(), ref.facet_ids(cells, local).tolist())


# catches: facet_ids failing on an empty selection
@needs_entities
def test_facet_ids_empty_input():
    ent = get("tiny3d").mesh.entities
    got = ent.facet_ids(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    assert got.dtype == torch.long and tuple(got.shape) == (0,)
    assert got.device == ent.edges.device


# catches: arguments of different shapes broadcast, truncated or zipped instead of
# rejected with ValueError
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("shapes", ["2-vs-1", "1x2-vs-2", "2-vs-0d"])
def test_facet_ids_rejects_different_shapes(name, shapes):
    ent = get(name).mesh.entities
    cells, local = {"2-vs-1": ([0, 1], [0]), "1x2-vs-2": ([[0, 1]], [0, 1]),
                    "2-vs-0d": ([0, 1], 0)}[shapes]
    with pytest.raises(ValueError):
        ent.facet_ids(torch.tensor(cells), torch.tensor(local))


# catches: negative indices wrapped around (Python / PyTorch indexing) and indices past
# the end read or clipped, instead of IndexError, for cells and for local facets
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("case", ["cell-past-the-end", "cell-negative", "local-past-the-end",
                                  "local-negative", "far-away"])
def test_facet_ids_rejects_out_of_range_indices(name, case):
    ent = get(name).mesh.entities
    E, D = TINY_EXPECTED[name]["n_cell"], TINY_EXPECTED[name]["dim"]
    cells, local = {"cell-past-the-end": ([0, E], [0, 0]), "cell-negative": ([0, -1], [0, 0]),
                    "local-past-the-end": ([0, 1], [0, D + 1]), "local-negative": ([0, 1], [-1, 0]),
                    "far-away": ([10 ** 6], [0])}[case]
    with pytest.raises(IndexError):
        ent.facet_ids(torch.tensor(cells), torch.tensor(local))


# catches: floating-point or complex indices truncated instead of rejected with TypeError,
# also when the tensor is empty, in either argument
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("size", [2, 0], ids=["values", "empty"])
@pytest.mark.parametrize("which", ["cells", "local_facets"])
def test_facet_ids_rejects_non_integer_dtypes(name, dtype, size, which):
    ent = get(name).mesh.entities
    good, bad = torch.zeros(size, dtype=torch.long), torch.zeros(size, dtype=dtype)
    with pytest.raises(TypeError):
        if which == "cells":
            ent.facet_ids(bad, good)
        else:
            ent.facet_ids(good, bad)


# catches: integer dtypes other than int64 rejected or misread (PyTorch takes uint8 index
# tensors for boolean masks), array-likes rejected, two different integer dtypes
# refused, an empty list refused (it is not a float tensor)
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
def test_facet_ids_accepts_integer_dtypes_and_array_likes(name):
    ent = get(name).mesh.entities
    cells, local, want = TINY_FACET_IDS[name]
    inputs = {str(dtype): (torch.tensor(cells, dtype=dtype), torch.tensor(local, dtype=dtype))
              for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)}
    inputs["list"] = (list(cells), list(local))
    inputs["tuple"] = (tuple(cells), tuple(local))
    inputs["numpy-int32"] = (np.array(cells, dtype=np.int32), np.array(local, dtype=np.int32))
    inputs["numpy-int64"] = (np.array(cells, dtype=np.int64), np.array(local, dtype=np.int64))
    inputs["int32-and-int64"] = (torch.tensor(cells, dtype=torch.int32), torch.tensor(local))
    for kind, (c, m) in inputs.items():
        got = ent.facet_ids(c, m)
        assert isinstance(got, torch.Tensor) and got.dtype == torch.long, kind
        assert got.device == ent.edges.device, kind
        assert got.tolist() == want, kind
    got = ent.facet_ids([], [])
    assert got.dtype == torch.long and tuple(got.shape) == (0,) and got.device == ent.edges.device


# catches: multi-dimensional (and 0-d) selections flattened or reshaped wrongly
@needs_entities
@pytest.mark.parametrize("name", TINY_NAMES)
def test_facet_ids_keeps_the_input_shape(name):
    case = get(name)
    ent, ref = case.mesh.entities, case.ref
    E, D = ref.n_cell, ref.dim
    cells = torch.arange(E).repeat_interleave(D + 1)
    local = torch.arange(D + 1).repeat(E)
    flat = ref.facet_ids(cells, local)
    for shape in [(E, D + 1), (D + 1, E), (1, E * (D + 1)), (E, 1, D + 1)]:
        got = ent.facet_ids(cells.reshape(shape), local.reshape(shape))
        assert tuple(got.shape) == shape and got.dtype == torch.long, shape
        assert got.tolist() == flat.reshape(shape).tolist(), shape
    got = ent.facet_ids(torch.tensor(1), torch.tensor(0))
    assert tuple(got.shape) == () and int(got) == ref.facet_id_of(1, 0)
    got = ent.facet_ids(torch.zeros(0, 3, dtype=torch.long), torch.zeros(0, 3, dtype=torch.long))
    assert tuple(got.shape) == (0, 3) and got.dtype == torch.long


# catches: side sets not deduplicated or not sorted (an interior set listed from both
# cells), empty sets that are not empty long tensors, entries of a lower-dimensional
# block taken as cells of the mesh, an unknown name not raising KeyError
@needs_entities
@pytest.mark.parametrize("name", ALL)
def test_side_set_facets(name):
    case = get(name)
    ent, ref = case.mesh.entities, case.ref
    for set_name in case.mesh.side_sets.keys():
        got, want = ent.side_set_facets(set_name), ref.side_set_facets(set_name)
        assert isinstance(got, torch.Tensor) and got.dtype == torch.long, set_name
        assert got.device == ent.edges.device, set_name
        assert tuple(got.shape) == tuple(want.shape), \
            "%s: shape %s, expected %s" % (set_name, tuple(got.shape), tuple(want.shape))
        assert got.tolist() == want.tolist(), set_name
    with pytest.raises(KeyError):
        ent.side_set_facets("no_such_side_set")


# ======================================================================================
# MeshEntities: invariance (test 4)
# ======================================================================================
# catches: entity ids that depend on the cell order or on the local vertex order (edges
# and faces must be identical; cell-indexed arrays must follow the renumbering), a minus
# side chosen by local order instead of cell index, sorted-frame data that is not
# invariant
@needs_entities
@pytest.mark.parametrize("name", SHUFFLED_NAMES)
def test_invariance_under_shuffling(name):
    case, base = get(name), get(base_name(name))
    check_invariance(base.mesh.entities, case.mesh.entities, case.perm, case.sigma,
                     base.ref.element, list(base.mesh.side_sets.keys()))
