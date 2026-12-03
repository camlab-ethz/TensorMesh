"""Tests of unit 8a's structured meshes: ``structured_box``, ``box_cells`` and ``plane_facets`` of
``tensormesh/mesh/structured.py`` (em-ports-pml design 2.4 and 9.1.6, normative over 2.4), and the example's
``box_mesh`` unchanged (constraint 1).

My references: the grid of 9.1.6 written out by hand (every interval between consecutive planes, cutout faces
included, divided into max(1, round(length / h_axis)) cells, h_axis = (upper - lower) / cells when cells is given),
the Kuhn split checked through its defining property (every simplex holds the diagonal of its grid cell from the
lowest to the highest corner), boundary facets and side sets checked by coordinates, cutouts by cell centres, and a
copy of the example's box_mesh algorithm as of dev 6a95e7b (the "unchanged" reference). Meshes are compared as sets
of coordinates (point and cell numbering is free).

API point the design leaves open: ``planes`` is read as one sequence of extra coordinates per axis, and the
``bounds`` of ``plane_facets`` as a pair (lower [D], upper [D]) of box corners (reported to the coordinator).

Skipped with "feature not implemented yet: ..." while the module tensormesh.mesh.structured does not exist.
"""
import importlib
import itertools
import math
import os
import sys

import numpy as np
import pytest
import torch

DT = torch.float64


def _structured():
    try:
        return importlib.import_module("tensormesh.mesh.structured")
    except ModuleNotFoundError as error:
        if error.name in ("tensormesh.mesh.structured",):
            return None
        raise


MODULE = _structured()
needs_structured = pytest.mark.skipif(
    MODULE is None, reason="feature not implemented yet: there is no module tensormesh.mesh.structured (unit 8a)")


def fn(name):
    if not hasattr(MODULE, name):
        pytest.fail("tensormesh.mesh.structured does not define %r (unit 8a)" % name)
    return getattr(MODULE, name)


# ======================================================================================
# my references
# ======================================================================================
def my_axis(lo, hi, extra, h):
    """9.1.6: grid coordinates from lo to hi through the extra planes, every interval max(1, round(l / h)) cells."""
    stops = sorted(set([lo, hi] + [float(p) for p in extra if lo < p < hi]))
    out = [stops[0]]
    for s0, s1 in zip(stops[:-1], stops[1:]):
        k = max(1, round((s1 - s0) / h))
        out += [s0 + (s1 - s0) * j / k for j in range(1, k)] + [s1]
    return np.array(out)


def corners_of(mesh):
    et = mesh.default_element_type
    D = mesh.points.shape[1]
    return mesh.points.detach().cpu().to(DT)[mesh.cells[et].cpu().long()[:, :D + 1]]       # [E, D + 1, D]


def facet_corners(mesh, facets):
    return mesh.points.detach().cpu().to(DT)[mesh.entities.facets.cpu().long()[torch.as_tensor(facets).long()]]


def key(x, scale):
    return tuple(int(round(v / scale * 1e9)) for v in x)


def point_set(points, scale):
    return {key(p, scale) for p in points.tolist()}


def simplex_set(X, scale):
    return {tuple(sorted(key(p, scale) for p in cell)) for cell in X.tolist()}


def check_kuhn(mesh, axes, tol):
    """Every simplex lies in one grid cell and holds that cell's diagonal from its lowest to its highest corner."""
    X = corners_of(mesh)
    lo, hi = X.min(1).values, X.max(1).values
    for d, ax in enumerate(axes):
        ax = torch.tensor(ax, dtype=DT)
        i = torch.searchsorted(ax, lo[:, d] + tol) - 1
        assert bool(((ax[i] - lo[:, d]).abs() < tol).all()), "a simplex corner off the grid (axis %d)" % d
        assert bool(((ax[i + 1] - hi[:, d]).abs() < tol).all()), "a simplex wider than one grid cell (axis %d)" % d
    has_lo = ((X - lo[:, None]).abs().max(-1).values < tol).any(1)
    has_hi = ((X - hi[:, None]).abs().max(-1).values < tol).any(1)
    assert bool((has_lo & has_hi).all()), "a simplex without the diagonal of its grid cell"
    D = X.shape[-1]
    vol = torch.linalg.det(X[:, 1:] - X[:, :1]).abs() / math.factorial(D)
    assert bool((vol > 0).all()), "a degenerate simplex"
    return X, vol


def boundary_by_coordinates(mesh):
    """Boundary facets as {facet id: corner coordinates [D, D]}."""
    ent = mesh.entities
    ids = ent.boundary_facets.cpu().long()
    return ids, facet_corners(mesh, ids)


def side(mesh, name):
    return set(mesh.entities.side_set_facets(name).cpu().tolist())


NAMES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


# ======================================================================================
# structured_box: grid, Kuhn split, side sets
# ======================================================================================
BOX3 = [
    dict(lower=(0.0, 0.0, 0.0), upper=(0.02, 0.01, 0.03), kw=dict(cells=(4, 2, 6))),
    dict(lower=(-0.1, 0.2, 0.3), upper=(0.5, 0.6, 0.45), kw=dict(cells=3)),
    dict(lower=(0.0, 0.0, 0.0), upper=(0.02, 0.01, 0.03), kw=dict(h=0.005, planes=([], [0.004], [0.005, 0.0135]))),
    dict(lower=(0.0, 0.0, 0.0), upper=(1.0, 0.3, 2.0), kw=dict(cells=(2, 1, 4), planes=([0.3], [], [0.1, 1.3]))),
    dict(lower=(0.0, 0.0, 0.0), upper=(1.0, 2.5, 0.7), kw=dict(h=(0.5, 0.5, 0.35))),
]


def expected_axes(lower, upper, kw):
    D = len(lower)
    if "cells" in kw:
        c = kw["cells"]
        c = [c] * D if isinstance(c, int) else list(c)
        hs = [(hi - lo) / n for lo, hi, n in zip(lower, upper, c)]
    else:
        h = kw["h"]
        hs = [h] * D if isinstance(h, (int, float)) else list(h)
    planes = kw.get("planes") or [[] for _ in range(D)]
    extra = [list(p) for p in planes]
    for lo, hi in (kw.get("cutouts") or {}).values() if isinstance(kw.get("cutouts"), dict) else \
            (kw.get("cutouts") or []):
        for d in range(D):
            extra[d] += [lo[d], hi[d]]
    return [my_axis(lower[d], upper[d], extra[d], hs[d]) for d in range(D)]


# catches (2.4, 9.1.6): a grid other than 9.1.6's (cells per axis, a cell size h per axis, extra planes with
# max(1, round(l / h_axis)) cells per interval), a split that is not the conforming Kuhn split, a measure other
# than the box's, points not float64 on the CPU, side sets xmin ... zmax that overlap, miss a boundary facet, hold a
# facet off their face or an interior facet
@needs_structured
@pytest.mark.parametrize("case", BOX3, ids=["cells-per-axis", "cells-int", "h-planes", "cells-planes", "h-per-axis"])
def test_structured_box_3d(case):
    lower, upper, kw = case["lower"], case["upper"], case["kw"]
    mesh = fn("structured_box")(lower, upper, **kw)
    axes = expected_axes(lower, upper, kw)
    scale = max(hi - lo for lo, hi in zip(lower, upper))
    tol = 1e-9 * scale
    assert mesh.points.dtype == DT and mesh.points.device.type == "cpu"
    assert mesh.default_element_type == "tetra"
    n = [len(a) - 1 for a in axes]
    assert mesh.cells["tetra"].shape[0] == 6 * n[0] * n[1] * n[2], (mesh.cells["tetra"].shape, n)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    assert point_set(mesh.points.detach().cpu().to(DT), scale) == point_set(torch.tensor(grid), scale), \
        "the points are not the grid of 9.1.6"
    X, vol = check_kuhn(mesh, axes, tol)
    np.testing.assert_allclose(float(vol.sum()), float(np.prod(np.subtract(upper, lower))), rtol=1e-12)
    ids, F = boundary_by_coordinates(mesh)
    assert len(ids) == 4 * (n[0] * n[1] + n[0] * n[2] + n[1] * n[2]), "boundary facets: the split is not conforming"
    sets = {name: side(mesh, name) for name in NAMES}
    for a_, b_ in itertools.combinations(NAMES, 2):
        assert not (sets[a_] & sets[b_]), "side sets %s and %s overlap" % (a_, b_)
    assert set().union(*sets.values()) == set(ids.tolist()), "the side sets do not cover the boundary"
    for d in range(3):
        for s, value in ((0, lower[d]), (1, upper[d])):
            name = NAMES[2 * d + s]
            corners = facet_corners(mesh, sorted(sets[name]))
            assert bool(((corners[..., d] - value).abs() < tol).all()), "a facet of %s off its face" % name
            others = [i for i in range(3) if i != d]
            assert len(sets[name]) == 2 * n[others[0]] * n[others[1]], name


# catches (9.1.6): the 2-D box -- Kuhn triangles (two per grid square, along the diagonal (0, 0) -> (1, 1)), side
# sets xmin, xmax, ymin, ymax only, float64
@needs_structured
def test_structured_box_2d():
    lower, upper = (0.0, -1.0), (2.0, 0.5)
    mesh = fn("structured_box")(lower, upper, cells=(4, 3), planes=([0.8], []))
    axes = [my_axis(0.0, 2.0, [0.8], 0.5), my_axis(-1.0, 0.5, [], 0.5)]
    assert mesh.default_element_type == "triangle" and mesh.points.dtype == DT
    n = [len(a) - 1 for a in axes]
    assert mesh.cells["triangle"].shape[0] == 2 * n[0] * n[1]
    X, area = check_kuhn(mesh, axes, 1e-9)
    np.testing.assert_allclose(float(area.sum()), 3.0, rtol=1e-12)
    ids, _ = boundary_by_coordinates(mesh)
    sets = {name: side(mesh, name) for name in NAMES[:4]}
    assert set().union(*sets.values()) == set(ids.tolist())
    assert sum(len(s) for s in sets.values()) == len(ids)
    assert len(sets["xmin"]) == n[1] and len(sets["ymax"]) == n[0]
    assert "zmin" not in mesh.side_sets


# catches (9.1.6): exactly one of cells and h; a bool for cells; non-positive or ill-shaped cells / h; lower >= upper
@needs_structured
def test_structured_box_errors():
    box = fn("structured_box")
    lo, hi = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    for kw in (dict(), dict(cells=2, h=0.5), dict(cells=0), dict(cells=(2, 2)), dict(h=-0.1), dict(h=0.0),
               dict(cells=(2, 0, 2))):
        with pytest.raises((ValueError, TypeError)):
            box(lo, hi, **kw)
    for kw in (dict(cells=True), dict(cells=(2, True, 2))):
        with pytest.raises((TypeError, ValueError)):
            box(lo, hi, **kw)
    with pytest.raises(ValueError):
        box((0.0, 0.0, 0.0), (1.0, 0.0, 1.0), cells=2)


# ======================================================================================
# cutouts (9.1.6)
# ======================================================================================
def _cells_outside(mesh, boxes, tol):
    X = corners_of(mesh)
    centre = X.mean(1)
    for lo, hi in boxes:
        inside = ((centre > torch.tensor(lo, dtype=DT) + tol) & (centre < torch.tensor(hi, dtype=DT) - tol)).all(-1)
        assert not bool(inside.any()), "a cell inside a cutout"
    return X


def _check_cutout_sides(mesh, names, boxes, lower, upper, tol):
    ids, F = boundary_by_coordinates(mesh)
    sets = {name: side(mesh, name) for name in NAMES + tuple(names)}
    for a_, b_ in itertools.combinations(sets, 2):
        assert not (sets[a_] & sets[b_]), "side sets %s and %s overlap" % (a_, b_)
    assert set().union(*sets.values()) == set(ids.tolist()), "the side sets do not cover the boundary"
    for d in range(3):
        for s, value in ((0, lower[d]), (1, upper[d])):
            name = NAMES[2 * d + s]
            if sets[name]:
                corners = facet_corners(mesh, sorted(sets[name]))
                assert bool(((corners[..., d] - value).abs() < tol).all()), name
    for name, (lo, hi) in zip(names, boxes):
        corners = facet_corners(mesh, sorted(sets[name]))
        on = torch.zeros(corners.shape[0], dtype=torch.bool)
        for d in range(3):
            for value in (lo[d], hi[d]):
                on |= ((corners[..., d] - value).abs() < tol).all(-1)
        inside = ((corners >= torch.tensor(lo, dtype=DT) - tol) & (corners <= torch.tensor(hi, dtype=DT) + tol)).all(-1)
        assert bool(on.all() and inside.all()), "a facet of %s off the cutout's faces" % name
    return sets


# catches (9.1.6): the H-plane step as the box minus a cutout -- cells inside the cutout kept, cutout faces not grid
# planes, an exposed-facet side set missing or wrong, outer side sets that keep facets of the removed part (zmin
# must be the narrow port only), counts
@needs_structured
def test_structured_box_with_a_cutout_step():
    a2, a1, b, z0, L = 0.02286, 0.0142875, 0.00508, 0.01143, 0.02286
    lower, upper = (0.0, 0.0, 0.0), (a2, b, L)
    box = ((a1, -1.0, -1.0), (a2 + 1.0, b + 1.0, z0))
    mesh = fn("structured_box")(lower, upper, h=a2 / 8, cutouts={"step": box})
    tol = 1e-9 * L
    axes = [my_axis(0.0, a2, [a1], a2 / 8), my_axis(0.0, b, [], a2 / 8), my_axis(0.0, L, [z0], a2 / 8)]
    nx, ny, nz = (len(a) - 1 for a in axes)
    nx1 = int(np.sum(axes[0][1:] <= a1 + tol))
    nz1 = int(np.sum(axes[2][1:] <= z0 + tol))
    removed = (nx - nx1) * ny * nz1
    assert mesh.cells["tetra"].shape[0] == 6 * (nx * ny * nz - removed)
    _cells_outside(mesh, [((a1, 0, 0), (a2, b, z0))], tol)
    check_kuhn(mesh, axes, tol)
    sets = _check_cutout_sides(mesh, ["step"], [((a1, 0.0, 0.0), (a2, b, z0))], lower, upper, tol)
    assert len(sets["zmin"]) == 2 * nx1 * ny, "zmin is the narrow port only"
    assert len(sets["zmax"]) == 2 * nx * ny
    assert len(sets["step"]) == 2 * ny * nz1 + 2 * (nx - nx1) * ny, "the step's exposed faces x = a1 and z = z0"
    assert len(sets["xmax"]) == 2 * ny * (nz - nz1)


# catches (9.1.6): a sequence of cutouts named cutout0, cutout1 (the thick iris: two jaws), interior cutout faces
# as side sets, and the mesh equal (as sets of coordinates) to my own Kuhn mesh of the grid minus the jaws
@needs_structured
def test_structured_box_with_two_cutouts_iris():
    a, b, w, t, d = 0.02286, 0.01016, 0.02286 / 4, 0.02286 / 8, 0.02286 / 4
    L = 2 * d + t
    lower, upper = (0.0, 0.0, 0.0), (a, b, L)
    jaws = [((0.0, 0.0, d), (w, b, d + t)), ((a - w, 0.0, d), (a, b, d + t))]
    mesh = fn("structured_box")(lower, upper, cells=(8, 4, 5), cutouts=jaws)
    tol = 1e-9 * a
    axes = expected_axes(lower, upper, dict(cells=(8, 4, 5), cutouts=jaws))
    check_kuhn(mesh, axes, tol)
    _cells_outside(mesh, jaws, tol)
    sets = _check_cutout_sides(mesh, ["cutout0", "cutout1"], jaws, lower, upper, tol)
    assert sets["cutout0"] and sets["cutout1"]
    # my own: every grid cell whose centre is outside both jaws, split into its six Kuhn tetrahedra
    shape = [len(x) for x in axes]
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    lo = np.stack([axes[i][base[:, i]] for i in range(3)], 1)
    hi = np.stack([axes[i][base[:, i] + 1] for i in range(3)], 1)
    centre = (lo + hi) / 2
    keep = np.ones(len(base), dtype=bool)
    for jl, jh in jaws:
        keep &= ~np.all((centre > np.array(jl)) & (centre < np.array(jh)), 1)
    mine = set()
    for c in base[keep]:
        for perm in itertools.permutations(range(3)):
            corner = c.copy()
            verts = [tuple(axes[i][corner[i]] for i in range(3))]
            for ax in perm:
                corner[ax] += 1
                verts.append(tuple(axes[i][corner[i]] for i in range(3)))
            mine.add(tuple(sorted(key(v, a) for v in verts)))
    assert simplex_set(corners_of(mesh), a) == mine, "not my Kuhn mesh of the grid minus the jaws"


# ======================================================================================
# box_cells, plane_facets (9.1.6)
# ======================================================================================
# catches (9.1.6): box_cells that is not the cells inside a box ([E] bool), that accepts a box straddling cells,
# that misses cells touching the box faces from inside
@needs_structured
def test_box_cells():
    lower, upper = (0.0, 0.0, 0.0), (0.02, 0.01, 0.03)
    mesh = fn("structured_box")(lower, upper, h=0.005, planes=([], [], [0.01, 0.02]))
    inside = fn("box_cells")(mesh, (0.0, 0.0, 0.01), (0.02, 0.01, 0.02))
    X = corners_of(mesh)
    z = X[..., 2]
    mine = ((z >= 0.01 - 1e-12) & (z <= 0.02 + 1e-12)).all(1)
    assert inside.dtype == torch.bool and tuple(inside.shape) == (X.shape[0],)
    assert torch.equal(inside.cpu(), mine)
    assert int(mine.sum()) == 6 * 4 * 2 * 2
    assert bool(fn("box_cells")(mesh, lower, upper).all())
    with pytest.raises(ValueError):
        fn("box_cells")(mesh, (0.0, 0.0, 0.0125), (0.02, 0.01, 0.02))       # z = 0.0125 cuts through cells


# catches (9.1.6): plane_facets that misses interior or boundary facets of a coordinate plane, returns facets off
# it, or ignores its bounds
@needs_structured
def test_plane_facets():
    lower, upper = (0.0, 0.0, 0.0), (0.02, 0.01, 0.03)
    mesh = fn("structured_box")(lower, upper, cells=(4, 2, 6))
    pf = fn("plane_facets")
    tol = 1e-12
    for axis, coord, count in ((2, 0.0, 16), (2, 0.015, 16), (0, 0.005, 24), (1, 0.01, 48)):
        ids = torch.as_tensor(pf(mesh, axis, coord)).long()
        assert len(ids) == count and len(set(ids.tolist())) == count, (axis, coord, len(ids))
        corners = facet_corners(mesh, ids)
        assert bool(((corners[..., axis] - coord).abs() < tol).all())
    assert set(torch.as_tensor(pf(mesh, 2, 0.0)).tolist()) == side(mesh, "zmin")
    half = torch.as_tensor(pf(mesh, 2, 0.015, bounds=((0.0, 0.0, 0.0), (0.01, 0.01, 0.03)))).long()
    corners = facet_corners(mesh, half)
    assert len(half) == 8 and bool((corners[..., 0] <= 0.01 + tol).all())


# ======================================================================================
# the example's box_mesh: unchanged (constraint 1, 2.4)
# ======================================================================================
def _dev_box_mesh(a, b, L, n, planes=()):
    """The example's box_mesh algorithm as of dev 6a95e7b: points [P, 3], tetrahedra [E, 4] (point ids), side sets
    as (cell, local facet) pairs."""
    cuts = sorted(float(z) for z in planes)
    stops = [0.0] + cuts + [L]
    nx, ny = n, max(1, round(b * n / a))
    x = np.linspace(0.0, a, nx + 1)
    y = np.linspace(0.0, b, ny + 1)
    z = [np.zeros(1)]
    for lo, hi in zip(stops[:-1], stops[1:]):
        z.append(np.linspace(lo, hi, max(1, round((hi - lo) * n / a)) + 1)[1:])
    z = np.concatenate(z)
    shape = (nx + 1, ny + 1, z.shape[0])
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    points = np.stack([x[grid[:, 0]], y[grid[:, 1]], z[grid[:, 2]]], 1)
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for axes in itertools.permutations(range(3)):
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for ax in axes:
            corner[:, ax] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        tets.append(np.stack(ids, 1))
    return points, np.stack(tets, 1).reshape(-1, 4), (x, y, z)


def _example():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, "examples", "maxwell")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("waveguide_sparams")


# catches (constraint 1, 2.4): box_mesh changed -- its signature, its points and tetrahedra (as sets of coordinates,
# against the dev algorithm), its side sets port1, port2, pec, or their relation to structured_box's zmin, zmax and
# the four walls on the same grid
@needs_structured
@pytest.mark.parametrize("args", [(0.02, 0.01, 0.03, 4, ()), (0.02286, 0.01016, 0.04, 3, (0.01, 0.03))])
def test_box_mesh_unchanged(args):
    a, b, L, n, planes = args
    ex = _example()
    mesh = ex.box_mesh(a, b, L, n, planes=planes)
    points, tets, (x, y, z) = _dev_box_mesh(a, b, L, n, planes)
    scale = max(a, b, L)
    assert point_set(mesh.points.detach().cpu().to(DT), scale) == point_set(torch.tensor(points), scale)
    assert simplex_set(corners_of(mesh), scale) == simplex_set(torch.tensor(points)[torch.tensor(tets)], scale)
    assert set(mesh.side_sets.keys()) >= {"port1", "port2", "pec"}
    ref = fn("structured_box")((0.0, 0.0, 0.0), (a, b, L), h=(a / n, b / (len(y) - 1), a / n),
                               planes=([], [], list(planes)))
    assert simplex_set(corners_of(ref), scale) == simplex_set(corners_of(mesh), scale), \
        "structured_box with the same grid is not box_mesh's mesh"

    def coords(m, ids):
        return {tuple(sorted(key(p, scale) for p in f)) for f in facet_corners(m, sorted(ids)).tolist()}
    walls = side(ref, "xmin") | side(ref, "xmax") | side(ref, "ymin") | side(ref, "ymax")
    for mine, theirs in (("port1", side(ref, "zmin")), ("port2", side(ref, "zmax")), ("pec", walls)):
        assert coords(mesh, side(mesh, mine)) == coords(ref, theirs), mine


# catches (2.4): structured_box not exported from tensormesh.mesh
@needs_structured
def test_exported():
    import tensormesh.mesh as mesh_pkg
    assert mesh_pkg.structured_box is fn("structured_box")
