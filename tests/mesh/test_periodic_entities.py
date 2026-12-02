"""Tests of the point identification and of the quotient entities of periodic meshes (unit 7a).

Specification: ``periodic-topology-design.md`` (draft 4), sections 2.1 (``identify_points``, storage of
the map), 2.2 (``MeshEntities`` of the quotient, the validity checks C0 to T4b), 3.1 (counts) and 4
items 1 and 3, with the changes of sections 7 and 8. Written from the specification only: every expected
array comes from the brute force of ``_periodic_reference.py`` over the cells of the raw connectivity with
a representative map the test derives itself (grid indices or the given image); nothing expected comes
from the feature. Meshes are built from connectivity (no gmsh), cells shuffled, local vertex orders
permuted, point ids relabelled, orders 1 to 3.

While ``tensormesh.Mesh`` has no ``make_periodic`` every feature test skips with a reason that starts
with "feature not implemented yet:"; the ``test_reference_*`` self-tests always run.
"""
import copy
import importlib.util
import io
import os
import pickle
import sys
import warnings

import meshio
import numpy as np
import pytest
import torch


def _load_reference():
    name = "_periodic_reference"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_periodic_reference.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


P = _load_reference()
from tensormesh import Mesh  # noqa: E402

needs_periodic = P.needs_periodic
needs_cuda = P.needs_cuda
INVALID_KEYS = sorted(P.INVALID_BUILDERS, key=str)


def key_id(key):
    """Test id of an invalid construction: the check it trips and the dimension, e.g. "T4b-3d"."""
    return "%s-%dd" % key


# ======================================================================================
# fixtures: structured boxes with their reference identification
# ======================================================================================
#: name -> (D, n, order, periodic directions, seed, warped)
BOXES = {
    "tri-xy": (2, (3, 3), 1, (0, 1), 1, False),
    "tri-xy-34": (2, (3, 4), 1, (0, 1), 2, False),
    "tri-x": (2, (4, 3), 1, (0,), 3, False),
    "tri-y": (2, (3, 5), 1, (1,), 4, False),
    "tri6-xy-curved": (2, (3, 4), 2, (0, 1), 5, True),
    "tri10-x-curved": (2, (3, 3), 3, (0,), 6, True),
    "tet-xyz": (3, (3, 3, 3), 1, (0, 1, 2), 7, False),
    "tet-xy": (3, (3, 3, 3), 1, (0, 1), 8, False),
    "tet-xz-43": (3, (4, 3, 3), 1, (0, 2), 9, False),
    "tet-z": (3, (3, 3, 4), 1, (2,), 10, False),
    "tet10-xyz-curved": (3, (3, 3, 3), 2, (0, 1, 2), 11, True),
    "tet20-xy": (3, (3, 3, 3), 3, (0, 1), 12, False),
}
_CACHE = {}


def boxcase(name):
    """(Built, reference representatives) of a fixture, cached; never modify the returned mesh."""
    if name not in _CACHE:
        _CACHE[name] = fresh_box(name)
    return _CACHE[name]


def fresh_box(name):
    D, n, order, periodic, seed, warped = BOXES[name]
    warp = P.channel_warp(n, 0.06, periodic) if warped else None
    b = P.box(D, n, order=order, seed=seed, warp=warp)
    return b, P.grid_rep(b, n, periodic)


def counts_formula(D, n, periodic):
    """The counts of 3.1 (and, for two of three directions, my derivation): (V, E, F, C, boundary facets)."""
    N = int(np.prod(n))
    if D == 2:
        if set(periodic) == {0, 1}:
            return N, 3 * N, 0, 2 * N, 0
        (d,) = periodic
        o = 1 - d
        return n[d] * (n[o] + 1), 3 * N + n[d], 0, 2 * N, 2 * n[d]
    if set(periodic) == {0, 1, 2}:
        return N, 7 * N, 12 * N, 6 * N, 0
    if len(periodic) == 2:
        (w,) = [d for d in range(3) if d not in periodic]
        A = N // n[w]                                   # the boxes of one layer across the walls
        return N + A, 7 * N + 3 * A, 12 * N + 2 * A, 6 * N, 4 * A
    raise ValueError("no formula")


def identified(name):
    """A fresh mesh of the fixture with its reference map applied by identify_points (one call)."""
    b, rep = fresh_box(name)
    b.mesh.identify_points(P.image_tensor(rep))
    return b, rep


# ======================================================================================
# reference self-tests (no feature needed)
# ======================================================================================
@pytest.mark.parametrize("name", ["tri-xy", "tri-xy-34", "tri-x", "tri-y", "tet-xyz", "tet-xy", "tet-xz-43"])
def test_reference_counts_of_section_3_1(name):
    D, n, order, periodic, _, _ = BOXES[name]
    b, rep = boxcase(name)
    Q = P.quotient_of(b, rep)
    V, E, F, C, B = counts_formula(D, n, periodic)
    assert (Q.n_vertex, Q.n_edge, Q.n_face, Q.n_cell, len(Q.boundary_facets)) == (V, E, F, C, B)
    assert Q.euler() == 0


def test_reference_counts_of_two_periodic_directions_by_hand():
    """My derivation for the Kuhn box periodic in x and y (walls at the ends of z), checked on 3 x 3 x 3
    by direct enumeration of the edge and face classes of the Kuhn complex."""
    n = (3, 3, 3)
    b, rep = boxcase("tet-xy")
    Q = P.quotient_of(b, rep)
    N, A = 27, 9
    # edges: 7 directions; the 3 in the wall plane have n3 + 1 layers, the 4 others n3
    assert Q.n_edge == 3 * A * (n[2] + 1) + 4 * A * n[2] == 7 * N + 3 * A
    # faces: 12 chain types; the 2 lying in the wall plane have n3 + 1 layers
    assert Q.n_face == 2 * A * (n[2] + 1) + 10 * N == 12 * N + 2 * A
    assert Q.n_vertex == A * (n[2] + 1) and len(Q.boundary_facets) == 4 * A


@pytest.mark.parametrize("key", INVALID_KEYS, ids=key_id)
def test_reference_invalid_constructions_fail_the_intended_check(key):
    check = key[0].split("-")[0]
    b, image = P.INVALID_BUILDERS[key]()
    rep = P.rep_from_image(image)
    flags = P.check_flags(b.corners, rep, b.n_points, b.D)
    assert P.first_failure(flags) == check, flags
    for name in P.CHECKS[:P.CHECKS.index(check)]:
        assert flags[name] is True, (name, flags)


def special_meshes():
    """(name, Built, reference representatives) of the hand-made valid meshes, by my quadratic matcher."""
    out = []
    for name, (b, T) in (("vnose", P.vnose_mesh()), ("corner-cut", P.corner_cut_mesh()),
                         ("two-boxes-2d", P.two_boxes_mesh(2)), ("two-boxes-3d", P.two_boxes_mesh(3)),
                         ("multilobe", P.multilobe_channel()), ("wavy-channel", P.wavy_channel()),
                         ("flipped-diagonal", P.g2_box(*P.FLIPPED_DIAGONAL)), ("mismatched-patch", P.g2_box(*P.MISMATCHED_PATCH))):
        kind, rep, _ = P.expected_make_periodic(b.points, b.corners, b.D, T, P.default_tol(b.points, torch.float64))
        assert kind == "ok", (name, kind)
        out.append((name, b, rep))
    return out


def test_reference_valid_constructions_pass_every_check():
    for b, rep in P.valid_cases():
        flags = P.check_flags(b.corners, rep, b.n_points, b.D)
        assert all(flags[c] for c in P.CHECKS), flags
    for name, b, rep in special_meshes():
        flags = P.check_flags(b.corners, rep, b.n_points, b.D)
        assert all(flags[c] for c in P.CHECKS), (name, flags)


def test_reference_quotient_without_identification_has_no_periodic_facet():
    for name in ("tri-x", "tet20-xy", "tri10-x-curved"):
        b, _ = boxcase(name)
        Q = P.quotient_of(b)
        assert len(Q.periodic_facets) == 0
        assert Q.euler() == 1
        assert Q.vertices.tolist() == sorted(set(b.corners.reshape(-1).tolist()))


def test_reference_periodic_facets_are_the_glued_sides():
    """On boxes periodic in x: the periodic facets of my brute force are those with one cell at x = 0
    and the other at x = L (geometry of the cells), and there are as many as side facets."""
    for name in ("tri-x", "tet-xy"):
        D, n, order, periodic, _, _ = BOXES[name]
        b, rep = boxcase(name)
        Q = P.quotient_of(b, rep)
        centroids = b.points[b.corners].mean(1)
        for f in Q.periodic_facets.tolist():
            K0, K1 = Q.facet_cells[f].tolist()
            ax = [d for d in periodic if abs(centroids[K0, d] - centroids[K1, d]) > n[d] / 2]
            assert len(ax) == 1, (f, centroids[K0], centroids[K1])
        # facets of one side x_d = 0: n_other segments (2-D), 2 * (product of the others) triangles (3-D)
        expected = sum(int(np.prod([n[e] for e in range(D) if e != d])) * (1 if D == 2 else 2) for d in periodic)
        assert len(Q.periodic_facets) == expected, (len(Q.periodic_facets), expected)


# ======================================================================================
# identify_points: classes, representatives, accumulation, identity, errors (4, item 1)
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("direction", ["to-left", "to-right", "chain"])
def test_identify_points_classes_and_representatives(direction):
    """image[i] names any member; the stored map holds the smallest id of every class, and
    periodic_image[periodic_image] == periodic_image, periodic_image[i] <= i."""
    D, n, periodic = 2, (3, 4), (0,)
    b = P.box(D, n, seed=41)
    image = np.arange(b.n_points)
    pid = {idx: int(b.pid[v]) for v, idx in enumerate(b.index)}
    for j in range(n[1] + 1):
        left, right = pid[0, j], pid[n[0], j]
        if direction == "to-left":
            image[right] = left
        elif direction == "to-right":
            image[left] = right
        else:                      # left -> right via a chain of statements on both
            image[right] = left
            image[left] = left
    out = b.mesh.identify_points(torch.as_tensor(image))
    assert out is b.mesh, "identify_points returns the mesh"
    P.assert_image(b.mesh, P.grid_rep(b, n, periodic))


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_identify_points_accumulates(D):
    """Calls accumulate: one periodic direction per call gives the map of all of them at once; the
    corner classes of a fully periodic box have 4 (2-D) or 8 (3-D) members."""
    n = (3,) * D
    b = P.box(D, n, seed=42 + D)
    full = P.grid_rep(b, n, tuple(range(D)))
    for d in range(D):
        b.mesh.identify_points(P.image_tensor(P.grid_rep(b, n, (d,))))
    P.assert_image(b.mesh, full)
    corners = [int(b.pid[v]) for v, idx in enumerate(b.index) if all(i in (0, 3) for i in idx)]
    sizes = P.class_sizes(b.mesh.periodic_image.cpu().numpy(), corners)
    assert sorted(sizes.values()) == [2 ** D], sizes
    one = P.box(D, n, seed=42 + D)
    one.mesh.identify_points(P.image_tensor(full))
    assert torch.equal(one.mesh.periodic_image.cpu(), b.mesh.periodic_image.cpu())


@needs_periodic
def test_identify_points_identity_map():
    b, _ = fresh_box("tri-x")
    assert b.mesh.periodic_image is None
    assert b.mesh.identify_points(torch.arange(b.n_points)) is b.mesh
    assert b.mesh.periodic_image is None, "an identity map on a mesh without identification changes nothing"
    assert b.mesh.identify_points(list(range(b.n_points))) is b.mesh and b.mesh.periodic_image is None
    b2, rep = identified("tri-x")
    before = b2.mesh.periodic_image.clone()
    b2.mesh.identify_points(np.arange(b2.n_points))
    assert torch.equal(b2.mesh.periodic_image.cpu(), before.cpu())


@needs_periodic
@pytest.mark.parametrize("bad, error", [
    ("float-tensor", TypeError), ("double-list", TypeError), ("bool-tensor", TypeError),
    ("complex-tensor", TypeError), ("float-array", TypeError), ("bool-array", TypeError),
    ("short", ValueError), ("long", ValueError), ("row", ValueError), ("column", ValueError),
    ("empty-list", ValueError), ("too-large", IndexError), ("negative", IndexError),
])
def test_identify_points_input_errors(bad, error):
    b, _ = fresh_box("tri-x")
    n = b.n_points
    ident = np.arange(n)
    values = {
        "float-tensor": torch.arange(n, dtype=torch.float64), "double-list": [float(i) for i in range(n)],
        "bool-tensor": torch.ones(n, dtype=torch.bool), "complex-tensor": torch.arange(n) * (1 + 0j),
        "float-array": ident.astype(np.float64), "bool-array": np.ones(n, dtype=bool),
        "short": ident[:-1], "long": np.arange(n + 1) % n, "row": ident[None, :], "column": ident[:, None],
        "empty-list": [], "too-large": np.where(ident == 3, n, ident), "negative": np.where(ident == 3, -1, ident),
    }
    with pytest.raises(error):
        b.mesh.identify_points(values[bad])
    assert b.mesh.periodic_image is None
    b.mesh.identify_points(P.image_tensor(P.grid_rep(b, BOXES["tri-x"][1], (0,))))     # still usable


@needs_periodic
def test_identify_points_accepts_integer_kinds_and_an_empty_mesh():
    b, rep = fresh_box("tri-x")
    for value in (torch.as_tensor(rep, dtype=torch.int32), np.asarray(rep, dtype=np.int32), rep.tolist()):
        m = P.remesh(b)
        m.mesh.identify_points(value)
        P.assert_image(m.mesh, rep)
    empty = Mesh(meshio.Mesh(points=np.zeros((0, 2)), cells=[("triangle", np.zeros((0, 3), dtype=np.int64))]))
    assert empty.identify_points([]) is empty and empty.periodic_image is None


@needs_periodic
def test_identify_points_after_entities_raises_runtime_error():
    b, rep = fresh_box("tri-x")
    b.mesh.entities
    with pytest.raises(RuntimeError):
        b.mesh.identify_points(P.image_tensor(rep))
    with pytest.raises(RuntimeError):                   # before any validation of the input (8.5)
        b.mesh.identify_points(torch.zeros(3))
    assert b.mesh.periodic_image is None
    b2, rep2 = identified("tet-xy")
    tensormesh_space = pytest.importorskip("tensormesh.space")
    tensormesh_space.FunctionSpace(b2.mesh, "DG", 0)       # builds the entities
    with pytest.raises(RuntimeError):
        b2.mesh.identify_points(P.image_tensor(rep2))


@needs_periodic
@pytest.mark.parametrize("key", INVALID_KEYS, ids=key_id)
def test_validity_checks_raise(key):
    """C0, P1, P2, P3, P3b, T4a, T4b: each raised (ValueError) by a construction that passes the checks
    before it (test_reference_invalid_constructions_fail_the_intended_check); nothing is stored and the
    entities are not built, so a valid identification still goes through afterwards."""
    check = key[0].split("-")[0]
    b, image = P.INVALID_BUILDERS[key]()
    with pytest.raises(ValueError) as info:
        b.mesh.identify_points(torch.as_tensor(image))
    if check == "P2":
        msg = str(info.value)
        assert "three" in msg or " 3 " in msg or "3 cells" in msg, \
            "the P2 message must say that a periodic direction needs at least three cells: %r" % msg
    assert b.mesh.periodic_image is None, "a failed call must not change the mesh"
    b.mesh.identify_points(torch.arange(b.n_points))
    assert b.mesh.periodic_image is None
    ent = b.mesh.entities                              # the entities were never built: built now, plain
    assert len(ent.periodic_facets) == 0


def _first_valid_part(key, b):
    """A valid first identification of the mesh of an invalid construction (periodic in y, or the seam of
    the two slabs of T4b)."""
    if key[0] == "T4b":
        image = np.arange(b.n_points)
        X = b.points
        on_seam = np.nonzero(np.abs(X[:, 0] - 1.0) < 1e-12)[0]
        by_pos = {}
        for p in on_seam:
            by_pos.setdefault(tuple(X[p]), []).append(int(p))
        for members in by_pos.values():
            assert len(members) == 2
            image[members[1]] = members[0]
        return P.rep_from_image(image)
    D = b.D
    n = {("P2", 2): (2, 3), ("P2", 3): (2, 3, 3), ("T4a", 2): (3, 3), ("T4a", 3): (3, 3, 3)}[key]
    return P.grid_rep(b, n, (1,))


@needs_periodic
@pytest.mark.parametrize("key", [("P2", 2), ("P2", 3), ("T4a", 2), ("T4a", 3), ("T4b", 3)], ids=key_id)
def test_failed_call_keeps_the_previous_identification(key):
    """After a valid first call (periodic in y; the seam of the two slabs), a failing second call (the bad
    map of the construction) leaves the first call's map; the entities are still not built."""
    b, image = P.INVALID_BUILDERS[key]()
    first = _first_valid_part(key, b)
    flags = P.check_flags(b.corners, first, b.n_points, b.D)
    assert P.first_failure(flags) is None, flags
    flags = P.check_flags(b.corners, P.merge_reps(first, P.rep_from_image(image)), b.n_points, b.D)
    assert P.first_failure(flags) == key[0], flags
    b.mesh.identify_points(P.image_tensor(first))
    P.assert_image(b.mesh, first)
    with pytest.raises(ValueError):
        b.mesh.identify_points(torch.as_tensor(image))
    P.assert_image(b.mesh, first, what="periodic_image after a failed call")
    b.mesh.identify_points(torch.arange(b.n_points))          # no RuntimeError: entities not built
    P.assert_entities(b.mesh.entities, P.quotient_of(b, first))


@needs_periodic
@pytest.mark.parametrize("kind", ["quad", "hexahedron", "mixed"])
def test_identify_points_on_unsupported_meshes(kind):
    """A non-identity map on quadrilateral, hexahedral and mixed meshes raises NotImplementedError; the
    identity map is a no-op; input validation comes first (8.5)."""
    if kind == "quad":
        pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0], [2, 1]], dtype=float)
        mesh = Mesh(meshio.Mesh(points=pts, cells=[("quad", np.array([[0, 1, 2, 3], [1, 4, 5, 2]]))]))
    elif kind == "hexahedron":
        pts = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float)
        mesh = Mesh(meshio.Mesh(points=pts, cells=[("hexahedron", np.array([[0, 1, 3, 2, 4, 5, 7, 6]]))]))
    else:
        pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0]], dtype=float)
        mesh = Mesh(meshio.Mesh(points=pts, cells=[("quad", np.array([[0, 1, 2, 3]])),
                                                   ("triangle", np.array([[1, 4, 2]]))]))
    n = mesh.n_points
    assert mesh.identify_points(torch.arange(n)) is mesh and mesh.periodic_image is None
    image = torch.arange(n)
    image[1] = 0
    with pytest.raises(NotImplementedError):
        mesh.identify_points(image)
    with pytest.raises(TypeError):
        mesh.identify_points(image.double())
    assert mesh.periodic_image is None


@needs_periodic
def test_lagrange_raises_without_building_the_entities():
    """FunctionSpace(mesh, 'Lagrange', k) on a mesh identified with identify_points raises
    NotImplementedError before mesh.entities is touched: a later identify_points does not raise
    RuntimeError, and the entities are built from the final map."""
    space = pytest.importorskip("tensormesh.space")
    D, n = 2, (3, 4)
    b = P.box(D, n, seed=51)
    b.mesh.identify_points(P.image_tensor(P.grid_rep(b, n, (0,))))
    for degree in (1, 2):
        with pytest.raises(NotImplementedError):
            space.FunctionSpace(b.mesh, "Lagrange", degree)
    b.mesh.identify_points(P.image_tensor(P.grid_rep(b, n, (1,))))
    full = P.grid_rep(b, n, (0, 1))
    P.assert_image(b.mesh, full)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, full))


# ======================================================================================
# storage: state_dict, copies, moves, old pickles (2.1, 7.7, 7.8)
# ======================================================================================
def _torch_save_load(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


COPIERS = {"pickle": lambda m: pickle.loads(pickle.dumps(m)), "deepcopy": copy.deepcopy,
           "torch-save": _torch_save_load, "clone": lambda m: m.clone()}


@needs_periodic
@pytest.mark.parametrize("name", ["tri6-xy-curved", "tet-xy"])
def test_state_dict_keys_unchanged_by_an_identification(name):
    b, rep = fresh_box(name)
    keys = list(b.mesh.state_dict().keys())
    b.mesh.identify_points(P.image_tensor(rep))
    assert list(b.mesh.state_dict().keys()) == keys
    b.mesh.entities
    assert list(b.mesh.state_dict().keys()) == keys
    assert not any("periodic" in k for k in b.mesh.state_dict()), "the map is never in the state_dict"


@needs_periodic
def test_load_state_dict_between_periodic_and_plain_meshes():
    """strict=True works both ways (equal keys) and leaves each mesh's map untouched."""
    b_per, rep = identified("tri-x")
    b_plain, _ = fresh_box("tri-x")
    b_per.mesh.load_state_dict(b_plain.mesh.state_dict(), strict=True)
    P.assert_image(b_per.mesh, rep)
    b_plain.mesh.load_state_dict(b_per.mesh.state_dict(), strict=True)
    assert b_plain.mesh.periodic_image is None
    b_other, rep2 = identified("tri-x")
    b_other.mesh.identify_points(P.image_tensor(P.merge_reps(rep2, P.grid_rep(b_other, (4, 3), (1,)))))
    b_per.mesh.load_state_dict(b_other.mesh.state_dict(), strict=True)
    P.assert_image(b_per.mesh, rep)


@needs_periodic
@pytest.mark.parametrize("how", sorted(COPIERS))
@pytest.mark.parametrize("built_first", [False, True])
def test_copies_carry_the_identification(how, built_first):
    b, rep = identified("tet10-xyz-curved")
    if built_first:
        b.mesh.entities
    other = COPIERS[how](b.mesh)
    P.assert_image(other, rep, what="periodic_image of the %s copy" % how)
    assert other.periodic_image.device == other.points.device
    Q = P.quotient_of(b, rep)
    P.assert_entities(other.entities, Q)


@needs_periodic
def test_periodic_image_is_read_only_and_casts_keep_it():
    b, rep = identified("tri-xy")
    with pytest.raises(AttributeError):
        b.mesh.periodic_image = torch.arange(b.n_points)
    b.mesh.float()
    P.assert_image(b.mesh, rep)
    b.mesh.double()
    P.assert_image(b.mesh, rep)
    assert b.mesh.periodic_image.dtype == torch.long


@needs_periodic
def test_mesh_pickled_before_this_unit_reads_back_without_identification():
    """A mesh whose _buffers has no _periodic_image (built by removing it before pickling) reads back
    with periodic_image None, builds plain entities and can be identified afterwards."""
    b, rep = fresh_box("tri-x")
    b.mesh._buffers.pop("_periodic_image", None)
    b.mesh._non_persistent_buffers_set.discard("_periodic_image")
    other = pickle.loads(pickle.dumps(b.mesh))
    assert other.periodic_image is None
    other2 = pickle.loads(pickle.dumps(b.mesh))
    P.assert_entities(other2.entities, P.quotient_of(b))
    other.identify_points(P.image_tensor(rep))
    P.assert_image(other, rep)


@needs_periodic
def test_identification_under_inference_mode_is_a_normal_tensor():
    b, rep = fresh_box("tri-x")
    with torch.inference_mode():
        b.mesh.identify_points(P.image_tensor(rep))
    assert not b.mesh.periodic_image.is_inference(), "the map must be created outside inference mode (8.4)"
    P.assert_image(b.mesh, rep)


# ======================================================================================
# the quotient entities (2.2, 3.1, 4 item 3)
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("name", ["tri-xy", "tri-xy-34", "tri-x", "tri-y", "tet-xyz", "tet-xy", "tet-xz-43"])
def test_counts_on_structured_boxes(name):
    D, n, order, periodic, _, _ = BOXES[name]
    b, rep = identified(name)
    ent = b.mesh.entities
    V, E, F, C, B = counts_formula(D, n, periodic)
    assert (ent.n_vertex, ent.n_edge, ent.n_face, ent.n_cell) == (V, E, F, C)
    assert ent.boundary_facets.numel() == B
    chi = ent.n_vertex - ent.n_edge + ent.n_cell if D == 2 else ent.n_vertex - ent.n_edge + ent.n_face - ent.n_cell
    assert chi == 0


@needs_periodic
@pytest.mark.parametrize("name", sorted(BOXES))
def test_entities_match_brute_force(name):
    """Every array of 2.2 (representatives, vertex_g2l of every corner, canonical frames, minus side =
    lower cell, periodic_facets) against the brute force, on shuffled meshes of orders 1 to 3, straight
    and curved, periodic in one, two and three directions."""
    b, rep = identified(name)
    P.assert_image(b.mesh, rep)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, rep))


@needs_periodic
def test_entities_of_the_special_valid_meshes_match_brute_force():
    for name, b, rep in special_meshes():
        m = P.remesh(b)
        m.mesh.identify_points(P.image_tensor(rep))
        P.assert_entities(m.mesh.entities, P.quotient_of(b, rep))


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_entities_independent_of_cell_order_and_local_vertex_order(D):
    """The same points and the same identification, cells and local vertex orders shuffled twice: every
    array that does not refer to cells is identical, the others agree with the brute force of each."""
    n = (3,) * D
    coords, cells, index = P.grid(D, n)
    base = P.build(D, 2, coords, cells, seed=61, index=index)          # order 2: nodes follow the corners
    rep = P.grid_rep(base, n, tuple(range(D)))
    rng = np.random.default_rng(62)
    variants = []
    for _ in range(2):
        perm = rng.permutation(base.cells.shape[0])
        rows = base.cells[perm]
        el = P.cell_class(D)
        slots, _ = el.classify_nodes(2)
        new_rows = []
        for row in rows:
            sigma = rng.permutation(D + 1)                # new local corner j = old local corner sigma[j]
            corners = [int(row[sigma[j]]) for j in range(D + 1)]
            edge_node = {}
            for s, (kind, a, j) in enumerate(slots):
                if kind == "edge":
                    u, v = P.local_edges(D)[a]
                    edge_node[frozenset((int(row[u]), int(row[v])))] = int(row[s])
            new = []
            for s, (kind, a, j) in enumerate(slots):
                if kind == "vertex":
                    new.append(corners[a])
                else:
                    u, v = P.local_edges(D)[a]
                    new.append(edge_node[frozenset((corners[u], corners[v]))])
            new_rows.append(new)
        m = P.remesh(base, cells=np.array(new_rows))
        m.mesh.identify_points(P.image_tensor(rep))
        variants.append(m)
    ents = [v.mesh.entities for v in variants]
    for name in ["vertices", "vertex_g2l", "edges", "faces", "face_edges", "facets", "interior_facets",
                 "boundary_facets", "periodic_facets"]:
        a, c = P.to_list(getattr(ents[0], name)), P.to_list(getattr(ents[1], name))
        assert a == c, name
    for v, ent in zip(variants, ents):
        P.assert_entities(ent, P.quotient_of(v, rep))


@needs_periodic
@pytest.mark.parametrize("name", ["tri-x", "tri10-x-curved", "tet-xyz", "tet20-xy"])
def test_entities_without_identification_are_those_of_dev(name):
    """Constraint 1: without identification the arrays are the plain ones (brute force with the identity),
    periodic_facets is empty, and an identity map changes nothing."""
    b, _ = fresh_box(name)
    b.mesh.identify_points(torch.arange(b.n_points))
    ent = b.mesh.entities
    P.assert_entities(ent, P.quotient_of(b))
    assert ent.periodic_facets.dtype == torch.long and ent.periodic_facets.numel() == 0


@needs_periodic
@pytest.mark.parametrize("name", ["tri-x", "tet-xy"])
def test_periodic_facets_are_the_glued_side_facets(name):
    """Independently of the brute force: every periodic facet has one cell at each end of a periodic
    direction, every facet with one cell at each end is periodic, and every other interior facet is not."""
    D, n, order, periodic, _, _ = BOXES[name]
    b, rep = identified(name)
    ent = b.mesh.entities
    centroids = b.points[b.corners].mean(1)
    fc = ent.facet_cells.cpu()
    periodic_set = set(ent.periodic_facets.cpu().tolist())
    for f in ent.interior_facets.cpu().tolist():
        K0, K1 = fc[f].tolist()
        across = any(abs(centroids[K0, d] - centroids[K1, d]) > n[d] / 2 for d in periodic)
        assert across == (f in periodic_set), (f, centroids[K0], centroids[K1])
    assert ent.periodic_facets.tolist() == sorted(periodic_set)


@needs_periodic
def test_side_set_on_a_glued_side_selects_interior_facets():
    """side_set_facets is unchanged: the side x = 0 of a box periodic in x selects periodic facets."""
    b, rep = fresh_box("tri-x")
    Q0 = P.quotient_of(b)
    left = [f for f in Q0.boundary_facets.tolist()
            if all(abs(b.points[p, 0]) < 1e-12 for p in Q0.facets[f].tolist())]
    pairs = [[int(Q0.facet_cells[f, 0]), int(Q0.facet_local[f, 0])] for f in left]
    b.mesh.register_side_set("left", {b.element_type: torch.tensor(pairs)})
    b.mesh.identify_points(P.image_tensor(rep))
    Q = P.quotient_of(b, rep)
    ent = b.mesh.entities
    got = ent.side_set_facets("left").cpu().tolist()
    expected = sorted({Q.facet_id[tuple(sorted(int(rep[p]) for p in Q0.facets[f].tolist()))] for f in left})
    assert got == expected
    assert set(got) <= set(ent.periodic_facets.cpu().tolist())


# ======================================================================================
# CUDA
# ======================================================================================
@needs_cuda
@needs_periodic
@pytest.mark.parametrize("name", ["tri6-xy-curved", "tet-xyz", "tet-xy"])
def test_identification_and_entities_on_cuda(name):
    """On a CUDA mesh the map and the entities live on the GPU and equal the CPU brute force; moves carry
    the map both ways."""
    b, rep = fresh_box(name)
    b.mesh.cuda()
    b.mesh.identify_points(P.image_tensor(rep).cuda())
    assert b.mesh.periodic_image.is_cuda
    ent = b.mesh.entities
    assert ent.vertices.is_cuda and ent.periodic_facets.is_cuda
    P.assert_entities(ent, P.quotient_of(b, rep))
    b.mesh.cpu()
    P.assert_image(b.mesh, rep)
    assert b.mesh.periodic_image.device.type == "cpu"


@needs_cuda
@needs_periodic
def test_clone_of_a_cuda_mesh():
    b, rep = fresh_box("tet-xy")
    b.mesh.identify_points(P.image_tensor(rep))
    b.mesh.cuda()
    assert b.mesh.periodic_image.is_cuda
    other = b.mesh.clone()
    P.assert_image(other, rep)
    assert other.periodic_image.device == other.points.device
    P.assert_entities(other.entities, P.quotient_of(b, rep))
