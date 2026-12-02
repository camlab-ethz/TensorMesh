"""Tests of ``Mesh.make_periodic`` (unit 7a): matching, tolerances, the geometric checks G1 and G2.

Specification: ``periodic-topology-design.md`` (draft 4), section 2.1 (``make_periodic``), 4 item 2, with
the changes of 7.2 to 7.8 and 8.1 to 8.6. Written from the specification only. The expected
identification comes from grid indices (structured boxes) or from my own quadratic matcher with the exact
float64 predicate of 8.2 (``_periodic_reference.expected_make_periodic``); G1 and G2 have brute-force
references too (``g1_reference``, ``g2_reference``), self-tested below on every construction used, so that a
test that fails points at the feature, not at a construction.

The large-mesh test (``test_large_mesh_matcher_time_and_memory``, select or deselect with ``-k large_mesh``)
runs make_periodic on about 10^5 boundary nodes in a subprocess and bounds its time and peak memory.
"""
import importlib.util
import json
import os
import subprocess
import sys
import re
import textwrap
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
F64 = torch.float64
#: the warning of 8.1 ("boundary facets lie entirely on a periodic side and were not glued: ..."); matched
#: loosely, so that its wording may vary, and so that unrelated UserWarnings (torch) are not taken for it
G2_MESSAGE = r"(?i)periodic|glue"
#: 9.3: errors of make_periodic start with "make_periodic:" and name "translation without any pair" where that is
#: the cause; errors of C0 to T4b start with "invalid point identification:"
NO_PAIR = r"(?s)^make_periodic:.*translation without any pair"
CHECK_ERROR = r"^(invalid point identification|make_periodic):"


def translations(n, periodic, lengths=None):
    lengths = lengths or n
    D = len(n)
    out = []
    for d in periodic:
        a = [0.0] * D
        a[d] = float(lengths[d])
        out.append(a)
    return out


def assert_untouched(mesh):
    """No identification stored and the entities not built (a later identify_points does not raise)."""
    assert mesh.periodic_image is None, "a failed call must not store an identification"
    mesh.identify_points(torch.arange(mesh.n_points))             # RuntimeError if the entities were built
    assert mesh.periodic_image is None


def assert_periodic(built, rep, T):
    """make_periodic(*T) stores the map (equal to rep) and the entities (equal to the brute force)."""
    out = built.mesh.make_periodic(*T)
    assert out is built.mesh, "make_periodic returns the mesh"
    P.assert_image(built.mesh, rep)
    with pytest.raises(RuntimeError):                     # the entities are built and cached
        built.mesh.identify_points(torch.arange(built.n_points))
    P.assert_entities(built.mesh.entities, P.quotient_of(built, rep))


# ======================================================================================
# fixtures
# ======================================================================================
#: name -> (D, n, order, periodic, seed, warped)
BOXES = {
    "tri-xy": (2, (3, 3), 1, (0, 1), 101, False),
    "tri-x-45": (2, (4, 5), 1, (0,), 102, False),
    "tri-y": (2, (3, 4), 1, (1,), 103, False),
    "tri6-xy": (2, (3, 4), 2, (0, 1), 104, False),
    "tri6-xy-curved": (2, (4, 3), 2, (0, 1), 105, True),
    "tri10-x-curved": (2, (3, 3), 3, (0,), 106, True),
    "tri10-xy": (2, (3, 3), 3, (0, 1), 107, False),
    "tet-xyz": (3, (3, 3, 3), 1, (0, 1, 2), 108, False),
    "tet-xy": (3, (3, 4, 3), 1, (0, 1), 109, False),
    "tet-z": (3, (3, 3, 3), 1, (2,), 110, False),
    "tet10-xyz-curved": (3, (3, 3, 3), 2, (0, 1, 2), 111, True),
    "tet10-yz-curved": (3, (3, 3, 3), 2, (1, 2), 112, True),
    "tet20-x": (3, (3, 3, 3), 3, (0,), 113, False),
}


def fresh_box(name, **kw):
    D, n, order, periodic, seed, warped = BOXES[name]
    warp = P.channel_warp(n, 0.06, periodic) if warped else None
    b = P.box(D, n, order=order, seed=seed, warp=warp, **kw)
    return b, P.grid_rep(b, n, periodic), translations(n, periodic)


# ======================================================================================
# reference self-tests (no feature needed)
# ======================================================================================
@pytest.mark.parametrize("name", sorted(BOXES))
def test_reference_matcher_finds_the_grid_identification(name):
    b, rep, T = fresh_box(name)
    kind, got, _ = P.expected_make_periodic(b.points, b.corners, b.D, T, P.default_tol(b.points, F64))
    assert kind == "ok" and got.tolist() == rep.tolist()


def test_reference_default_tolerance():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert P.default_tol(X, torch.float64) == pytest.approx(torch.finfo(F64).eps ** 0.75 * 5.0)
    assert torch.finfo(F64).eps ** 0.75 == pytest.approx(1.8e-12, rel=0.02)
    assert torch.finfo(torch.float32).eps ** 0.75 == pytest.approx(6.4e-6, rel=0.02)
    X = np.array([[1e6, 2.0], [1e6 + 1.0, 3.0]])
    assert P.default_tol(X, torch.float64) == pytest.approx(torch.finfo(F64).eps ** 0.75 * (1e6 + 1.0))


def test_reference_g1_on_the_constructions():
    """The straight corner cut fails G1 by position only; the two boxes by the normal only; the valid
    meshes pass both; swapped order-3 edge nodes and a moved curved node fail by position."""
    b, T = P.corner_cut_mesh()
    kind, rep, _ = P.expected_make_periodic(b.points, b.corners, 2, T, P.default_tol(b.points, F64))
    assert kind == "ok"
    Q = P.quotient_of(b, rep)
    res = P.g1_reference(b.points, b.cells, 2, 1, Q, P.default_tol(b.points, F64))
    assert len(res) == 1 and [v[:2] for v in res.values()] == [(False, True)]
    for D in (2, 3):
        b, T = P.two_boxes_mesh(D)
        kind, rep, _ = P.expected_make_periodic(b.points, b.corners, D, T, P.default_tol(b.points, F64))
        Q = P.quotient_of(b, rep)
        res = P.g1_reference(b.points, b.cells, D, 1, Q, P.default_tol(b.points, F64))
        assert res and all(v[:2] == (True, False) for v in res.values())
    for name in ("tri10-x-curved", "tet10-xyz-curved", "tet20-x"):
        b, rep, T = fresh_box(name)
        res = P.g1_reference(b.points, b.cells, b.D, b.order, P.quotient_of(b, rep), P.default_tol(b.points, F64))
        assert res and all(v[:2] == (True, True) for v in res.values())
    for D in (2, 3):
        b, rep, swapped = swapped_edge_nodes(D)
        res = P.g1_reference(b.points, b.cells, D, 3, P.quotient_of(b, rep), P.default_tol(b.points, F64))
        assert any(not v[0] for v in res.values())
    b, rep, T = moved_curved_node()
    res = P.g1_reference(b.points, b.cells, 2, 2, P.quotient_of(b, rep), P.default_tol(b.points, F64))
    assert sum(not v[0] for v in res.values()) == 1


def test_reference_g2_on_the_constructions():
    """Two-sided (7.5) and one-sided (draft 2) rules on the meshes of the G2 tests."""
    cases = {"flipped-diagonal": P.g2_box(*P.FLIPPED_DIAGONAL), "mismatched-patch": P.g2_box(*P.MISMATCHED_PATCH),
             "vnose": P.vnose_mesh(), "multilobe": P.multilobe_channel(), "wavy": P.wavy_channel(),
             "two-of-three": (P.box(3, (3, 3, 3), seed=7), ([3.0, 0, 0], [0, 3.0, 0]))}
    # a flipped square: its two triangles on each side flag each other (+a- and -a-matched); the patch of
    # two squares: 8; the multi-lobe channel: the lobe triangle F on each wall (z = 0 and z = 3)
    expect_two = {"flipped-diagonal": 4, "mismatched-patch": 8, "vnose": 0, "multilobe": 2, "wavy": 0,
                  "two-of-three": 0}
    for name, (b, T) in cases.items():
        kind, rep, pairs = P.expected_make_periodic(b.points, b.corners, b.D, T, P.default_tol(b.points, F64))
        assert kind == "ok", name
        flags = P.check_flags(b.corners, rep, b.n_points, b.D)
        assert P.first_failure(flags) is None, (name, flags)
        Q = P.quotient_of(b, rep)
        g1 = P.g1_reference(b.points, b.cells, b.D, b.order, Q, P.default_tol(b.points, F64))
        assert all(v[:2] == (True, True) for v in g1.values()), name
        two, one = P.g2_reference(Q, pairs)
        assert len(two) == expect_two[name], (name, two)
        if name == "vnose":
            assert len(one) == 1, one          # the one-sided rule of draft 2 flags the wall (0,1)-(0,3)


# ======================================================================================
# matching: equality with grid indices, displaced and straddling points (4 item 2, 7.2, 8.2)
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("name", sorted(BOXES))
def test_make_periodic_equals_the_grid_identification(name):
    """Shuffled points, orders 1 to 3 (higher-order nodes stay singletons), straight and curved (wavy
    periodic sides that are translates of each other), periodic in one, two and three directions."""
    b, rep, T = fresh_box(name)
    assert_periodic(b, rep, T)


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_corner_classes_of_fully_periodic_boxes(D):
    b, rep, T = fresh_box("tri-xy" if D == 2 else "tet-xyz")
    b.mesh.make_periodic(*T)
    n = BOXES["tri-xy" if D == 2 else "tet-xyz"][1]
    corners = [int(b.pid[v]) for v, idx in enumerate(b.index) if all(i in (0, n[d]) for d, i in enumerate(idx))]
    image = b.mesh.periodic_image.cpu()
    assert len({int(image[p]) for p in corners}) == 1
    assert sorted(P.class_sizes(image.numpy(), corners).values()) == [2 ** D]


def _class_displacements(b, n, periodic, scale_s, delta, rng):
    """Moved points: every class (grid key mod n) gets a random shift s (|s|_inf <= scale_s) and a
    per-direction offset delta_d (entries +-delta); a point on the far side of direction d also gets
    delta_d. Pairs across d then differ from the translation by exactly delta_d."""
    pts = b.points.copy()
    D = b.D
    keys = {}
    for v, idx in enumerate(b.index):
        on_side = any(idx[d] in (0, n[d]) for d in periodic)
        if not on_side:
            continue
        key = tuple(idx[d] % n[d] if d in periodic else idx[d] for d in range(D))
        if key not in keys:
            keys[key] = (rng.uniform(-scale_s, scale_s, D),
                         {d: delta * rng.choice([-1.0, 1.0], D) for d in periodic})
        s, dd = keys[key]
        move = s.copy()
        for d in periodic:
            if idx[d] == n[d]:
                move = move + dd[d]
        pts[int(b.pid[v])] = pts[int(b.pid[v])] + move
    return pts


@needs_periodic
@pytest.mark.parametrize("name", ["tri-xy", "tri-x-45", "tet-xyz", "tet-xy"])
def test_points_displaced_by_less_than_the_tolerance(name):
    D, n, order, periodic, seed, _ = BOXES[name]
    b, rep, T = fresh_box(name)
    rng = np.random.default_rng(seed)
    tol = 1e-3
    pts = _class_displacements(b, n, periodic, 0.0, 0.45 * tol, rng)
    m = P.remesh(b, points=pts)
    m.mesh.make_periodic(*T, tol=tol)
    P.assert_image(m.mesh, rep)
    # the default tolerance: displacements of 0.4 eps^{3/4} scale
    b2, rep2, _ = fresh_box(name)
    tol0 = P.default_tol(b2.points, F64)
    pts = _class_displacements(b2, n, periodic, 0.0, 0.4 * tol0, rng)
    m = P.remesh(b2, points=pts)
    m.mesh.make_periodic(*T)
    P.assert_image(m.mesh, rep2)


@needs_periodic
@pytest.mark.parametrize("name", ["tri-xy", "tri-x-45", "tet-xyz", "tet-xy"])
@pytest.mark.parametrize("tol", [1e-3, 2.5e-4])
def test_points_straddling_any_grid_of_width_tol_or_2tol(name, tol):
    """Pairs whose mismatch is 0.9 tol in every coordinate, at random positions over 0.02 (far more than
    tol or 2 tol): whatever the origin of a grid of width tol or 2 tol, many pairs straddle a bin boundary.
    A matcher without neighbour lookup misses them; the design's matcher finds every one."""
    D, n, order, periodic, seed, _ = BOXES[name]
    b, rep, T = fresh_box(name)
    rng = np.random.default_rng(seed + 1)
    pts = _class_displacements(b, n, periodic, 0.01, 0.9 * tol, rng)
    for X in (pts, pts + 0.3 * tol):                  # and the whole mesh shifted by a fraction of tol
        kind, got, _ = P.expected_make_periodic(X, b.corners, D, T, tol)
        assert kind == "ok" and got.tolist() == rep.tolist()
        m = P.remesh(b, points=X)
        m.mesh.make_periodic(*T, tol=tol)
        P.assert_image(m.mesh, rep)


@needs_periodic
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fine_boundary_spacing_with_the_default_tolerance(dtype):
    """[0, 1]^2 with 3 x 4000 cells (boundary spacing 2.5e-4), periodic in x and y, in float32 and
    float64: the default tolerance (eps^{3/4} scale, 6.4e-6 scale in float32) separates the nodes; a
    sqrt(eps) default (4.9e-4 in float32) would see two partners."""
    n = (3, 4000)
    coords, cells, index = P.grid(2, n, lengths=(1.0, 1.0), diagonal="uniform")
    b = P.build(2, 1, coords, cells, seed=None, index=index, dtype=dtype)
    assert b.mesh.points.dtype == (torch.float32 if dtype == np.float32 else torch.float64)
    rep = P.grid_rep(b, n, (0, 1))
    b.mesh.make_periodic([1.0, 0.0], [0.0, 1.0])
    P.assert_image(b.mesh, rep)


@needs_periodic
def test_box_far_from_the_origin():
    """A box [1e8 + 0.3, 1e8 + 1.4] x [-2e8 + 0.7, -2e8 + 1.8] (period 1.1, not exact in binary): rounding
    errors of ~1.5e-8 in the coordinates; the default scale is the largest coordinate (tol 3.6e-4), not
    the diagonal (which would give 2.8e-12 and miss the pairs)."""
    n = (3, 4)
    origin, L = (1e8 + 0.3, -2e8 + 0.7), (1.1, 1.1)
    coords, cells, index = P.grid(2, n, lengths=L, origin=origin)
    b = P.build(2, 1, coords, cells, seed=3, index=index)
    rep = P.grid_rep(b, n, (0, 1))
    T = [[1.1, 0.0], [0.0, 1.1]]
    tol = P.default_tol(b.points, F64)
    kind, got, _ = P.expected_make_periodic(b.points, b.corners, 2, T, tol)
    assert kind == "ok" and got.tolist() == rep.tolist()
    small = P.expected_make_periodic(b.points, b.corners, 2, T, torch.finfo(F64).eps ** 0.75 * 1.6)
    assert small[0] == "error" or small[1].tolist() != rep.tolist(), \
        "the construction must defeat a diagonal-scaled tolerance"
    b.mesh.make_periodic(*T)
    P.assert_image(b.mesh, rep)


def _strip_with_sides(x_left, x_right, ny=3):
    """A 2-D strip with 3 x ny cells whose left side is at x_left and right side at x_right (exact floats)."""
    xs = [x_left, 1.0 / 3.0, 2.0 / 3.0, x_right]
    pts, ids = [], {}
    for i, x in enumerate(xs):
        for j in range(ny + 1):
            ids[i, j] = len(pts)
            pts.append((x, float(j)))
    cells = []
    for i in range(3):
        for j in range(ny):
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
    return P.mesh_from(2, pts, cells), ids


@needs_periodic
def test_a_mismatch_of_exactly_tol_is_matched():
    """|x_j - x_i - a|_inf <= tol includes equality (8.2: no distance_upper_bound, which is a strict bound in
    SciPy): every pair of a side moved by exactly tol = 2^-10 in y (exact in binary) is matched."""
    tol = 2.0 ** -10
    b, ids = _strip_with_sides(0.0, 1.0)
    pts = b.points.copy()
    for j in range(4):
        pts[ids[3, j], 1] += tol
    m = P.remesh(b, points=pts)
    kind, rep, _ = P.expected_make_periodic(pts, b.corners, 2, [[1.0, 0.0]], tol)
    assert kind == "ok" and len(set(rep.tolist())) == b.n_points - 4
    m.mesh.make_periodic([1.0, 0.0], tol=tol)
    P.assert_image(m.mesh, rep)


@needs_periodic
def test_the_decision_uses_the_symmetric_float64_predicate():
    """The third review's case: x_i = 2^-53, x_j = 1 - 2^-40, a = 1, tol = 2^-40. The predicate of 8.2,
    max_d |(x_j - x_i)_d - a_d| <= tol in float64, gives 2^-40 + 2^-53 > tol in both directions, so no
    pair (and make_periodic raises 'translation without any pair'); a forward query distance
    |x_j - fl(x_i + a)| = 2^-40 would match it."""
    xl, xr, tol = 2.0 ** -53, 1.0 - 2.0 ** -40, 2.0 ** -40
    assert abs((xr - xl) - 1.0) > tol and abs(xr - (xl + 1.0)) <= tol      # the IEEE asymmetry itself
    b, ids = _strip_with_sides(xl, xr)
    assert P.expected_make_periodic(b.points, b.corners, 2, [[1.0, 0.0]], tol)[:2] == ("error", "no-pair")
    with pytest.raises(ValueError, match=NO_PAIR):
        b.mesh.make_periodic([1.0, 0.0], tol=tol)
    assert_untouched(b.mesh)


@needs_periodic
def test_default_tolerance_is_eps_three_quarters_times_scale():
    """A whole side displaced by 0.4 default tol is matched, by 2.5 default tol is not (the scale is the
    largest coordinate of a box at x ~ 1000)."""
    n = (3, 3)
    for factor, ok in ((0.4, True), (2.5, False)):
        coords, cells, index = P.grid(2, n, lengths=(1.0, 1.0), origin=(1000.0, 0.0))
        b = P.build(2, 1, coords, cells, seed=5, index=index)
        tol0 = P.default_tol(b.points, F64)
        pts = b.points.copy()
        right = [int(b.pid[v]) for v, idx in enumerate(b.index) if idx[0] == n[0]]
        pts[right, 1] += factor * tol0
        m = P.remesh(b, points=pts)
        if ok:
            m.mesh.make_periodic([1.0, 0.0])
            P.assert_image(m.mesh, P.grid_rep(b, n, (0,)))
        else:
            with pytest.raises(ValueError, match=NO_PAIR):
                m.mesh.make_periodic([1.0, 0.0])
            assert_untouched(m.mesh)


# ======================================================================================
# matching errors (2.1, 7.3, 8.5, 8.6)
# ======================================================================================
@needs_periodic
def test_tolerance_too_small_for_a_whole_side():
    D, n, order, periodic, seed, _ = BOXES["tri-xy"]
    b, rep, T = fresh_box("tri-xy")
    tol = 1e-4
    pts = b.points.copy()
    right = [int(b.pid[v]) for v, idx in enumerate(b.index) if idx[0] == n[0]]
    pts[right, 0] += 3 * tol
    m = P.remesh(b, points=pts)
    assert P.expected_make_periodic(pts, b.corners, 2, T, tol)[:2] == ("error", "no-pair")
    with pytest.raises(ValueError, match=NO_PAIR):
        m.mesh.make_periodic(*T, tol=tol)
    assert_untouched(m.mesh)


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_tolerance_too_small_isolates_matched_corners(D):
    """Every point of the side x = L except the box corners moved by 3 tol: only the corners match, no
    facet is glued, and T4a rejects the classes."""
    name = "tri-x-45" if D == 2 else "tet-xy"
    _, n, _, periodic, _, _ = BOXES[name]
    b, rep, T = fresh_box(name)
    tol = 1e-4
    pts = b.points.copy()
    for v, idx in enumerate(b.index):
        if idx[0] == n[0] and not all(idx[d] in (0, n[d]) for d in range(1, D)):
            pts[int(b.pid[v]), 0] += 3 * tol
    m = P.remesh(b, points=pts)
    kind, got, _ = P.expected_make_periodic(pts, b.corners, D, T, tol)
    assert kind == "ok"
    assert P.first_failure(P.check_flags(b.corners, got, b.n_points, D)) == "T4a"
    with pytest.raises(ValueError, match=CHECK_ERROR):
        m.mesh.make_periodic(*T, tol=tol)
    assert_untouched(m.mesh)


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_tolerance_too_large(D):
    name = "tri-x-45" if D == 2 else "tet-xy"
    b, rep, T = fresh_box(name)
    tol = 1.2                                          # > the boundary spacing 1, < half the period
    assert P.expected_make_periodic(b.points, b.corners, D, T, tol)[0] == "error"
    with pytest.raises(ValueError):
        b.mesh.make_periodic(*T, tol=tol)
    assert_untouched(b.mesh)


@needs_periodic
def test_tolerance_too_large_where_the_nearest_partner_is_right():
    """Sides with spacing 0.5 and walls with spacing 3: with tol = 0.6 every side point has two +a partners
    (the right one and a neighbour at 0.5), while no wall point has any partner within tol, so nothing but
    the rule 'a point with two +a partners' rejects it (taking the nearest partner would give the right
    identification)."""
    xs, ys = [0.0, 3.0, 6.0, 9.0], [0.5 * j for j in range(5)]
    pts, ids = [], {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            ids[i, j] = len(pts)
            pts.append((x, y))
    cells = []
    for i in range(3):
        for j in range(4):
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i, j + 1], ids[i + 1, j + 1]
            cells += [[a, b, d], [a, d, c]]
    b = P.mesh_from(2, pts, cells)
    assert P.expected_make_periodic(b.points, b.corners, 2, [[9.0, 0.0]], 0.6)[:2] == ("error", "two-plus")
    nearest = P.rep_from_pairs(b.n_points, [(ids[0, j], ids[3, j]) for j in range(5)])
    assert P.first_failure(P.check_flags(b.corners, nearest, b.n_points, 2)) is None
    with pytest.raises(ValueError):
        b.mesh.make_periodic([9.0, 0.0], tol=0.6)
    assert_untouched(b.mesh)


@needs_periodic
def test_half_period_translation():
    b, rep, T = fresh_box("tri-x-45")                  # [0, 4] x [0, 5]
    a = [2.0, 0.0]
    assert P.expected_make_periodic(b.points, b.corners, 2, [a], P.default_tol(b.points, F64))[:2] == ("error", "both")
    with pytest.raises(ValueError):
        b.mesh.make_periodic(a)
    assert_untouched(b.mesh)


@needs_periodic
@pytest.mark.parametrize("a", [[1.37, 0.41], [0.0, 3.3], [4.0, 5.0]])
def test_translation_without_any_pair(a):
    b, rep, T = fresh_box("tri-x-45")
    with pytest.raises(ValueError, match=NO_PAIR if a != [4.0, 5.0] else CHECK_ERROR):
        b.mesh.make_periodic(a)
    assert_untouched(b.mesh)
    with pytest.raises(ValueError, match=NO_PAIR if a != [4.0, 5.0] else CHECK_ERROR):                    # one good translation and one without pairs
        b.mesh.make_periodic(T[0], a)
    assert_untouched(b.mesh)


@needs_periodic
def test_translation_pairing_only_higher_order_nodes():
    """[2.5, 0.5] on a triangle6 grid of [0, 3]^2 pairs two mid-edge nodes and no corner: 'translation
    without any pair' (corners only are candidates, 7.2)."""
    coords, cells, index = P.grid(2, (3, 3))
    b = P.build(2, 2, coords, cells, seed=9, index=index)
    with pytest.raises(ValueError, match=NO_PAIR):
        b.mesh.make_periodic([2.5, 0.5])
    assert_untouched(b.mesh)
    with pytest.raises(ValueError, match=NO_PAIR):
        b.mesh.make_periodic([3.0, 0.0], [2.5, 0.5])
    assert_untouched(b.mesh)


@needs_periodic
def test_translation_not_larger_than_twice_the_tolerance():
    b, rep, T = fresh_box("tri-x-45")
    with pytest.raises(ValueError):
        b.mesh.make_periodic(*T, tol=0.5 * 4.0)        # |a|_inf = 2 tol
    assert_untouched(b.mesh)


# ======================================================================================
# G1 (7.4, 7.8, 8.6)
# ======================================================================================
@needs_periodic
def test_g1_wall_facets_paired_by_different_translations():
    """The corner-cut square: its two cut facets get the same classes through two different translations
    and are glued, although they are not translates (G1 position; the normals are opposite). The same
    classes are a valid topology (identify_points accepts them); make_periodic rejects them."""
    b, T = P.corner_cut_mesh()
    kind, rep, _ = P.expected_make_periodic(b.points, b.corners, 2, T, P.default_tol(b.points, F64))
    plain = P.remesh(b)
    plain.mesh.identify_points(P.image_tensor(rep))
    assert len(plain.mesh.entities.periodic_facets) == 1
    with pytest.raises(ValueError):
        b.mesh.make_periodic(*T)
    assert_untouched(b.mesh)


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_g1_normal_two_disjoint_boxes(D):
    """Two boxes that are translates of each other, each split around an interior centre: every glued facet
    is an exact translate, but both copies face the same way (n_minus . n_plus > 0)."""
    b, T = P.two_boxes_mesh(D)
    kind, rep, _ = P.expected_make_periodic(b.points, b.corners, D, T, P.default_tol(b.points, F64))
    plain = P.remesh(b)
    plain.mesh.identify_points(P.image_tensor(rep))
    assert len(plain.mesh.entities.boundary_facets) == 0
    with pytest.raises(ValueError):
        b.mesh.make_periodic(*T)
    assert_untouched(b.mesh)


def swapped_edge_nodes(D):
    """An order-3 box periodic in x in which one cell with an edge on the side x = L lists the two nodes of
    that edge in swapped order; returns (Built of the swapped mesh, reference map, (cell, slots))."""
    n = (3, 3) if D == 2 else (3, 3, 3)
    coords, cells, index = P.grid(D, n)
    b = P.build(D, 3, coords, cells, seed=13, index=index)
    rep = P.grid_rep(b, n, (0,))
    el = P.cell_class(D)
    slots, _ = el.classify_nodes(3)
    on_right = {int(b.pid[v]) for v, idx in enumerate(b.index) if idx[0] == n[0]}
    for K, row in enumerate(b.cells):
        if sum(int(p) in on_right for p in row[:D + 1]) != D:
            continue                                       # the cell must own a facet on the side
        for a, (u, v) in enumerate(P.local_edges(D)):
            if int(row[u]) in on_right and int(row[v]) in on_right:
                s1 = [s for s, (kind, e, j) in enumerate(slots) if kind == "edge" and e == a and j == 1][0]
                s2 = [s for s, (kind, e, j) in enumerate(slots) if kind == "edge" and e == a and j == 2][0]
                cells2 = b.cells.copy()
                cells2[K, [s1, s2]] = cells2[K, [s2, s1]]
                with pytest.warns(RuntimeWarning):
                    m = P.remesh(b, cells=cells2)
                return m, rep, (K, (s1, s2))
    raise AssertionError("no edge on the side")


@needs_periodic
@pytest.mark.parametrize("D", [2, 3])
def test_g1_swapped_edge_nodes_on_order_3_facets(D):
    """One cell lists the two nodes of an edge on a glued side in swapped order (the mesh constructor warns,
    7.8): the copies of that facet are not translates at the order-3 lattice (G1, position)."""
    m, rep, _ = swapped_edge_nodes(D)
    T = [[3.0, 0.0]] if D == 2 else [[3.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        m.mesh.make_periodic(*T)
    assert_untouched(m.mesh)
    n = (3,) * D
    coords, cells, index = P.grid(D, n)
    ok = P.build(D, 3, coords, cells, seed=13, index=index)       # the same mesh unswapped is accepted
    ok.mesh.make_periodic(*T)
    P.assert_image(ok.mesh, rep)


def moved_curved_node():
    """An order-2 curved mesh periodic in x and y (wavy sides that are translates) in which one mid-edge
    node of the side x = L is moved by 5 % of the spacing along the side's normal."""
    n = (3, 3)
    b = P.box(2, n, order=2, seed=17, warp=P.periodic_warp(n, 0.08))
    rep = P.grid_rep(b, n, (0, 1))
    on_right = {int(b.pid[v]) for v, idx in enumerate(b.index) if idx[0] == n[0]}
    el = P.cell_class(2)
    slots, _ = el.classify_nodes(2)
    pts = b.points.copy()
    for row in b.cells:
        for a, (u, v) in enumerate(P.local_edges(2)):
            if int(row[u]) in on_right and int(row[v]) in on_right:
                s = [s for s, (kind, e, j) in enumerate(slots) if kind == "edge" and e == a][0]
                node = int(row[s])
                pts[node, 0] += 0.05
                return P.remesh(b, points=pts), rep, ([3.0, 0.0], [0.0, 3.0])
    raise AssertionError("no edge on the side")


@needs_periodic
def test_g1_curved_facet_whose_copy_is_not_a_translate():
    m, rep, T = moved_curved_node()
    with pytest.raises(ValueError):
        m.mesh.make_periodic(*T)
    assert_untouched(m.mesh)
    n = (3, 3)
    ok = P.box(2, n, order=2, seed=17, warp=P.periodic_warp(n, 0.08))
    ok.mesh.make_periodic(*T)
    P.assert_image(ok.mesh, rep)


# ======================================================================================
# G2 (7.5, 8.1, 8.6) and the valid meshes of 7.8
# ======================================================================================
def _expected(b, T, tol=None):
    tol = P.default_tol(b.points, F64) if tol is None else tol
    kind, rep, pairs = P.expected_make_periodic(b.points, b.corners, b.D, T, tol)
    assert kind == "ok"
    return rep


@needs_periodic
@pytest.mark.parametrize("flipped", ["flipped-diagonal", "mismatched-patch"])
def test_g2_warns_for_differently_triangulated_sides(flipped):
    """A flipped diagonal, and a patch triangulated differently, on a periodic side whose corners match: the
    unglued facets lie entirely on a periodic side, so make_periodic warns (UserWarning, not an error),
    and stores the identification and the entities."""
    which = P.FLIPPED_DIAGONAL if flipped == "flipped-diagonal" else P.MISMATCHED_PATCH
    b, T = P.g2_box(*which, seed=19)
    rep = _expected(b, T)
    with pytest.warns(UserWarning, match=G2_MESSAGE):
        b.mesh.make_periodic(*T)
    P.assert_image(b.mesh, rep)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, rep))


@needs_periodic
def test_g2_two_sided_obstacle_on_the_periodic_boundary_does_not_warn():
    """The 2-D obstacle whose back edge lies on the periodic boundary: the wall facet (0,1)-(0,3) has both
    corners matched, but the partners lie on no -a-matched facet; the two-sided rule of 7.5 flags nothing,
    so there is no warning (the one-sided rule of draft 2 would warn)."""
    b, T = P.vnose_mesh()
    rep = _expected(b, T)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b.mesh.make_periodic(*T)
    user = [w for w in caught if issubclass(w.category, UserWarning) and re.search(G2_MESSAGE, str(w.message))]
    assert not user, "no facet is flagged by the two-sided rule, got: %s" % [str(w.message) for w in user]
    P.assert_image(b.mesh, rep)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, rep))


@needs_periodic
@pytest.mark.parametrize("name", ["two-of-three", "wavy-channel", "wavy-channel-p2", "multilobe", "vnose"])
def test_valid_meshes_of_7_8_pass(name):
    """A box periodic in two of three directions, a 3-D channel with wavy periodic sides and flat walls
    (order 1 and curved order 2), the multi-lobe channel and the 2-D obstacle array: no error (warnings
    allowed, 8.6), and the map and the entities equal the references."""
    if name == "two-of-three":
        b, T = P.box(3, (3, 4, 3), seed=23), [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]
    elif name == "wavy-channel":
        b, T = P.wavy_channel()
    elif name == "wavy-channel-p2":
        b, T = P.wavy_channel(order=2, amplitude=0.15)
    elif name == "multilobe":
        b, T = P.multilobe_channel()
    else:
        b, T = P.vnose_mesh()
    rep = _expected(b, T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b.mesh.make_periodic(*T)
    P.assert_image(b.mesh, rep)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, rep))


# ======================================================================================
# input validation and the order of the checks (7.7, 7.8, 8.5, 8.6)
# ======================================================================================
@needs_periodic
@pytest.mark.parametrize("args, error", [
    (([True, False],), TypeError), (([1.0 + 1j, 0.0],), TypeError), ((torch.tensor([1, 0], dtype=torch.bool),), TypeError),
    (([4.0],), ValueError), (([4.0, 0.0, 0.0],), ValueError), (([0.0, 0.0],), ValueError),
    (([float("nan"), 0.0],), ValueError), (([float("inf"), 0.0],), ValueError), ((), ValueError),
    (([[4.0, 0.0], [0.0, 5.0]],), ValueError), ((np.array([[4.0, 0.0], [0.0, 5.0]]),), ValueError),
])
def test_translation_input_errors(args, error):
    b, rep, T = fresh_box("tri-x-45")
    with pytest.raises(error):
        b.mesh.make_periodic(*args)
    assert_untouched(b.mesh)


@needs_periodic
@pytest.mark.parametrize("tol, error", [
    (True, TypeError), (1e-6 + 0j, TypeError), ("1e-6", TypeError), (torch.tensor([1e-6, 1e-6]), TypeError),
    (torch.tensor([1e-6]), TypeError), (torch.tensor(1e-6 + 0j), TypeError), (torch.tensor(True), TypeError),
    (0.0, ValueError), (-1e-6, ValueError), (float("nan"), ValueError), (float("inf"), ValueError),
    (torch.tensor(-1.0), ValueError),
])
def test_tol_input_errors(tol, error):
    b, rep, T = fresh_box("tri-x-45")
    with pytest.raises(error):
        b.mesh.make_periodic(*T, tol=tol)
    assert_untouched(b.mesh)


@needs_periodic
@pytest.mark.parametrize("tol", [1e-6, 1, torch.tensor(1e-6), torch.tensor(1e-6, dtype=torch.float32), np.float64(1e-6)])
def test_tol_accepts_real_numbers_and_0d_tensors(tol):
    n = (4, 5)
    b = P.box(2, n, lengths=(40.0, 50.0), seed=29)          # spacing 10: tol = 1 (an int) is fine
    b.mesh.make_periodic([40.0, 0.0], tol=tol)
    P.assert_image(b.mesh, P.grid_rep(b, n, (0,)))


@needs_periodic
def test_translations_as_arrays_and_tensors():
    b, rep, T = fresh_box("tri-xy")
    b.mesh.make_periodic(np.array(T[0]), torch.tensor(T[1]))
    P.assert_image(b.mesh, rep)
    b2, rep2, T2 = fresh_box("tri-xy")
    b2.mesh.make_periodic(tuple(T2[0]), torch.tensor(T2[1], dtype=torch.float32))
    P.assert_image(b2.mesh, rep2)


@needs_periodic
def test_make_periodic_after_an_identification_or_the_entities():
    b, rep, T = fresh_box("tri-xy")
    b.mesh.identify_points(P.image_tensor(P.grid_rep(b, (3, 3), (0,))))
    with pytest.raises(RuntimeError):
        b.mesh.make_periodic(T[1])
    with pytest.raises(RuntimeError):                    # before any validation
        b.mesh.make_periodic([True, False])
    b2, rep2, T2 = fresh_box("tri-xy")
    b2.mesh.entities
    with pytest.raises(RuntimeError):
        b2.mesh.make_periodic(*T2)
    assert b2.mesh.periodic_image is None
    b3, rep3, T3 = fresh_box("tri-xy")
    b3.mesh.make_periodic(T3[0])
    with pytest.raises(RuntimeError):                    # pass every translation in one call
        b3.mesh.make_periodic(T3[1])


def _unsupported(kind):
    if kind == "quad":
        pts = np.array([[x, y] for y in range(4) for x in range(4)], dtype=float)
        cells = [[j * 4 + i, j * 4 + i + 1, (j + 1) * 4 + i + 1, (j + 1) * 4 + i] for j in range(3) for i in range(3)]
        return Mesh(meshio.Mesh(points=pts, cells=[("quad", np.array(cells))])), [3.0, 0.0]
    if kind == "hexahedron":
        pts = np.array([[x, y, z] for z in range(2) for y in range(2) for x in range(4)], dtype=float)
        idx = lambda x, y, z: z * 8 + y * 4 + x
        cells = [[idx(i, 0, 0), idx(i + 1, 0, 0), idx(i + 1, 1, 0), idx(i, 1, 0),
                  idx(i, 0, 1), idx(i + 1, 0, 1), idx(i + 1, 1, 1), idx(i, 1, 1)] for i in range(3)]
        return Mesh(meshio.Mesh(points=pts, cells=[("hexahedron", np.array(cells))])), [3.0, 0.0, 0.0]
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [2, 0], [3, 0], [3, 1], [2, 1]], dtype=float)
    return Mesh(meshio.Mesh(points=pts, cells=[("quad", np.array([[0, 1, 2, 3], [4, 5, 6, 7]])),
                                               ("triangle", np.array([[1, 4, 2], [4, 7, 2]]))])), [3.0, 0.0]


@needs_periodic
@pytest.mark.parametrize("kind", ["quad", "hexahedron", "mixed"])
def test_make_periodic_on_unsupported_meshes(kind):
    mesh, a = _unsupported(kind)
    with pytest.raises(NotImplementedError):
        mesh.make_periodic(a)
    with pytest.raises(NotImplementedError):              # the cell types are checked before the input
        mesh.make_periodic([True] * len(a))
    assert mesh.periodic_image is None


@needs_periodic
def test_tetrahedra_of_order_5_make_periodic_raises_identify_points_works(monkeypatch):
    """9.4: make_periodic raises NotImplementedError on tetrahedra of order >= 5 (no slot table for G1, 8.7);
    identify_points, which reads the corners only, is not affected. A tetra56 Kuhn box 3 x 3 x 3 whose 52
    higher-order nodes per cell are placeholders. The mesh constructor's node-ordering check is bypassed while
    the mesh is built: it calls Tetrahedron.get_basis(5), which raises IndexError on dev (the known defect of
    8.7), so no tetra56 mesh can be built otherwise."""
    monkeypatch.setattr(Mesh, "check_node_ordering", lambda self, raise_on_error=True: {})
    n = (3, 3, 3)
    coords, cells, index = P.grid(3, n)
    n_corner = len(coords)
    rows, extra = [], []
    for c in cells:
        start = n_corner + len(extra)
        extra += [coords[c].mean(0)] * 52
        rows.append(list(c) + list(range(start, start + 52)))
    pts = np.concatenate([coords, np.array(extra)])
    rows = np.array(rows, dtype=np.int64)
    mesh = Mesh(meshio.Mesh(points=pts, cells=[("tetra56", rows)]))
    monkeypatch.undo()                                     # make_periodic runs with the library as it is
    with pytest.raises(NotImplementedError):
        mesh.make_periodic([3.0, 0.0, 0.0])
    assert mesh.periodic_image is None
    classes = {}
    for v, idx in enumerate(index):
        classes.setdefault((idx[0] % 3,) + tuple(idx[1:]), []).append(v)
    rep = P.rep_from_pairs(len(pts), [(m[0], q) for m in classes.values() for q in m[1:]])
    mesh.identify_points(P.image_tensor(rep))
    P.assert_image(mesh, rep)
    P.assert_entities(mesh.entities, P.Quotient(rows[:, :4], rep, len(pts), 3))


@needs_periodic
def test_make_periodic_on_empty_and_boundaryless_meshes():
    empty = Mesh(meshio.Mesh(points=np.zeros((0, 2)), cells=[("triangle", np.zeros((0, 3), dtype=np.int64))]))
    with pytest.raises(ValueError, match=NO_PAIR):
        empty.make_periodic([1.0, 0.0])
    assert empty.periodic_image is None
    # a closed surface of triangles (the faces of a tetrahedron, 2-D cells): every edge has two cells
    pts = np.array([[0, 0], [1, 0], [0, 1], [0.3, 0.3]], dtype=float)
    closed = Mesh(meshio.Mesh(points=pts, cells=[("triangle", np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]))]))
    with pytest.raises(ValueError, match=NO_PAIR):
        closed.make_periodic([1.0, 0.0])
    with pytest.raises(TypeError):                        # an explicit tol is validated before the candidates
        closed.make_periodic([1.0, 0.0], tol="x")
    assert closed.periodic_image is None


@needs_periodic
def test_make_periodic_when_every_point_is_at_the_origin():
    pts = np.zeros((6, 2))
    mesh = Mesh(meshio.Mesh(points=pts, cells=[("triangle", np.array([[0, 1, 2], [3, 4, 5]]))]))
    with pytest.raises(ValueError):
        mesh.make_periodic([1.0, 0.0])
    assert mesh.periodic_image is None


@needs_periodic
def test_make_periodic_under_inference_mode_creates_normal_tensors():
    b, rep, T = fresh_box("tet-xy")
    with torch.inference_mode():
        b.mesh.make_periodic(*T)
    assert not b.mesh.periodic_image.is_inference()
    ent = b.mesh.entities
    for name in ("vertices", "vertex_g2l", "edges", "facet_cells", "facet_embed", "periodic_facets"):
        assert not getattr(ent, name).is_inference(), name
    P.assert_entities(ent, P.quotient_of(b, rep))


# ======================================================================================
# CUDA
# ======================================================================================
@needs_cuda
@needs_periodic
@pytest.mark.parametrize("name", ["tri6-xy-curved", "tet-xyz", "tet10-yz-curved"])
def test_make_periodic_on_cuda(name):
    b, rep, T = fresh_box(name)
    b.mesh.cuda()
    b.mesh.make_periodic(*T)
    assert b.mesh.periodic_image.is_cuda and b.mesh.entities.vertices.is_cuda
    P.assert_image(b.mesh, rep)
    P.assert_entities(b.mesh.entities, P.quotient_of(b, rep))


@needs_cuda
@needs_periodic
def test_g1_and_g2_on_cuda():
    b, T = P.two_boxes_mesh(3)
    b.mesh.cuda()
    with pytest.raises(ValueError):
        b.mesh.make_periodic(*T)
    assert b.mesh.periodic_image is None
    b, T = P.g2_box(*P.FLIPPED_DIAGONAL, seed=19)
    rep = _expected(b, T)
    b.mesh.cuda()
    with pytest.warns(UserWarning, match=G2_MESSAGE):
        b.mesh.make_periodic(*T)
    P.assert_image(b.mesh, rep)


# ======================================================================================
# the large mesh: time and memory (4 item 2, 8.6)
# ======================================================================================
_CHILD = textwrap.dedent(r"""
    import json, resource, sys, time
    import numpy as np, torch, meshio
    from tensormesh import Mesh
    torch.set_num_threads(int(sys.argv[2]))

    def strip(ny, width):
        # [0, width] x [0, ny], 3 x ny cells, two triangles each; ids j * 4 + i. width 3: unit squares; width
        # ny: a square of anisotropic cells, in which the +a queries of the side x = width (and the -a queries
        # of x = 0) leave the box at l_inf distance width from every point of that side (9.1)
        i, j = np.meshgrid(np.arange(4), np.arange(ny + 1), indexing="xy")
        pts = np.stack([i.ravel() * (width / 3.0), j.ravel()], 1).astype(np.float64)
        pts[:, 0] = np.where(i.ravel() == 3, float(width), pts[:, 0])
        ii, jj = np.meshgrid(np.arange(3), np.arange(ny), indexing="xy")
        a = (jj * 4 + ii).ravel()
        b, c, d = a + 1, a + 4, a + 5
        cells = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        return Mesh(meshio.Mesh(points=pts, cells=[("triangle", cells)])), pts

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0      # MB

    out = {}
    for ny in json.loads(sys.argv[1]):
        for shape, case, tol in (("strip", "default", None), ("strip", "tiny", 1e-30), ("strip", "huge", 1.2),
                                 ("strip", "pre-check", 1.5), ("square", "default", None), ("square", "tiny", 1e-30)):
            width = 3 if shape == "strip" else ny
            mesh, pts = strip(ny, width)
            before = rss()
            t0 = time.perf_counter()
            try:
                mesh.make_periodic([float(width), 0.0], tol=tol)
                status = "ok"
            except ValueError as error:
                status = "ValueError"
            except Exception as error:
                status = "%s: %s" % (type(error).__name__, error)
            seconds = time.perf_counter() - t0
            ok_map = None
            if status == "ok":
                image = mesh.periodic_image.cpu().numpy()
                ids = np.arange(len(pts))
                expected = np.where(pts[:, 0] == float(width), ids - 3, ids)
                ok_map = bool((image == expected).all())
            out["%d-%s-%s" % (ny, shape, case)] = dict(status=status, seconds=seconds, peak_mb_increase=rss() - before,
                                             n_boundary=2 * (ny + 1) + 4, map_ok=ok_map)
    print("RESULT " + json.dumps(out))
""")

#: bounds of the large-mesh test (see the report): time per call and extra peak memory
LARGE_NY = 50000
LARGE_SECONDS = 60.0
LARGE_PEAK_MB = 3000.0


@needs_periodic
def test_large_mesh_matcher_time_and_memory():
    """About 10^5 boundary nodes (a strip [0, 3] x [0, 50000] periodic in x): the default tolerance and a
    tiny one (1e-30) give the identification; tol = 0.4 L (1.2) reaches the matcher and fails fast through
    the ambiguity check; tol = 0.5 L (1.5) fails at the |a|_inf <= 2 tol pre-check. The same connectivity
    stretched to the square [0, 50000]^2 (anisotropic cells), periodic in x: the queries of each side leave
    the box at the same l_inf distance from every point of that side (9.1), default and tiny tolerance. Each
    call within LARGE_SECONDS and LARGE_PEAK_MB of extra peak memory (a dense distance matrix would take
    80 GB); the time grows no faster than about linearly from a quarter of the size."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sizes = [LARGE_NY // 4, LARGE_NY]
    threads = str(max(1, min(8, torch.get_num_threads())))
    proc = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(sizes), threads], cwd=root,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    res = json.loads(line[len("RESULT "):])
    print("large-mesh results:", json.dumps(res, indent=1))
    cases = (("strip", "default", "ok"), ("strip", "tiny", "ok"), ("strip", "huge", "ValueError"),
             ("strip", "pre-check", "ValueError"), ("square", "default", "ok"), ("square", "tiny", "ok"))
    for ny in sizes:
        for shape, case, want in cases:
            r = res["%d-%s-%s" % (ny, shape, case)]
            assert r["status"] == want, (ny, shape, case, r)
            if want == "ok":
                assert r["map_ok"], (ny, shape, case, "wrong identification")
            P.measure("large mesh %d %s %s: seconds" % (ny, shape, case), r["seconds"], LARGE_SECONDS)
            P.measure("large mesh %d %s %s: extra peak MB" % (ny, shape, case), max(r["peak_mb_increase"], 1.0),
                      LARGE_PEAK_MB)
            assert r["seconds"] < LARGE_SECONDS, (ny, shape, case, r)
            assert r["peak_mb_increase"] < LARGE_PEAK_MB, (ny, shape, case, r)
    for shape in ("strip", "square"):
        small = res["%d-%s-default" % (sizes[0], shape)]["seconds"]
        large = res["%d-%s-default" % (sizes[1], shape)]["seconds"]
        assert large < 10.0 * small + 2.0, "%s: time grows faster than n log n: %.2f s at n/4, %.2f s at n" % (
            shape, small, large)
