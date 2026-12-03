"""Tests of ``tensormesh.mesh.structured``: ``structured_box``, ``box_cells`` and ``plane_facets``."""
import itertools
import os
import sys

import meshio
import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.mesh import box_cells, plane_facets, structured_box

SIDES_3D = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]
EXAMPLE_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "examples", "maxwell"))


def side_sets(mesh, names):
    ent = mesh.entities
    return {name: set(ent.side_set_facets(name).tolist()) for name in names}


def assert_partition(mesh, names):
    """The side sets are disjoint and hold every boundary facet."""
    sets = side_sets(mesh, names)
    for a, b in itertools.combinations(names, 2):
        assert not (sets[a] & sets[b]), (a, b)
    assert set().union(*sets.values()) == set(mesh.entities.boundary_facets.tolist())
    return sets


def measure(mesh):
    X = mesh.points[mesh.elements()]
    if X.shape[1] == 3:
        return float(torch.linalg.det(X[:, 1:] - X[:, :1]).abs().sum() / 2)
    return float(torch.linalg.det(X[:, 1:] - X[:, :1]).abs().sum() / 6)


def test_box_counts_side_sets_and_measure():
    mesh = structured_box((0, 0, 0), (2.0, 1.0, 3.0), cells=(3, 2, 4))
    assert mesh.default_element_type == "tetra"
    assert mesh.points.dtype == torch.float64 and mesh.points.device.type == "cpu"
    assert tuple(mesh.points.shape) == (4 * 3 * 5, 3)
    assert tuple(mesh.cells["tetra"].shape) == (6 * 3 * 2 * 4, 4)
    assert measure(mesh) == pytest.approx(6.0, rel=1e-13)
    sets = assert_partition(mesh, SIDES_3D)
    assert [len(sets[k]) for k in SIDES_3D] == [2 * 2 * 4] * 2 + [2 * 3 * 4] * 2 + [2 * 3 * 2] * 2
    corners = mesh.points[mesh.entities.facets]
    for name, axis, value in (("xmin", 0, 0.0), ("xmax", 0, 2.0), ("zmax", 2, 3.0)):
        assert bool((corners[sorted(sets[name])][..., axis] == value).all())


def test_two_dimensional_box():
    mesh = structured_box((0.0, -1.0), (2.0, 1.0), cells=(4, 3))
    assert mesh.default_element_type == "triangle"
    assert tuple(mesh.points.shape) == (5 * 4, 2)
    assert tuple(mesh.cells["triangle"].shape) == (2 * 12, 3)
    assert measure(mesh) == pytest.approx(4.0, rel=1e-13)
    sets = assert_partition(mesh, ["xmin", "xmax", "ymin", "ymax"])
    assert [len(sets[k]) for k in ("xmin", "xmax", "ymin", "ymax")] == [3, 3, 4, 4]


def test_cell_size_and_planes():
    mesh = structured_box((0, 0, 0), (1.0, 0.5, 2.0), h=0.25, planes={"z": (0.3, 1.1)})
    z = torch.unique(mesh.points[:, 2]).tolist()
    # intervals 0.3, 0.8, 0.9 at h = 0.25: 1, 3 and 4 cells, the planes exactly
    assert z == pytest.approx([0.0, 0.3, 0.3 + 0.8 / 3, 0.3 + 1.6 / 3, 1.1, 1.325, 1.55, 1.775, 2.0], abs=1e-15)
    assert 0.3 in z and 1.1 in z
    assert torch.unique(mesh.points[:, 0]).numel() == 5 and torch.unique(mesh.points[:, 1]).numel() == 3
    # with cells, h_axis = extent / cells on an axis with planes; exactly cells on an axis without
    same = structured_box((0, 0, 0), (1.0, 0.5, 2.0), cells=(4, 2, 8), planes=((), None, [1.1, 0.3]))
    assert torch.equal(same.points, mesh.points) and torch.equal(same.cells["tetra"], mesh.cells["tetra"])
    # planes at the ends and repeated planes add nothing
    again = structured_box((0, 0, 0), (1.0, 0.5, 2.0), h=0.25, planes={2: (0.0, 0.3, 0.3, 1.1, 2.0)})
    assert torch.equal(again.points, mesh.points)


def test_h_plane_step_cutout():
    a1, a2, b, L, z0 = 1.0, 2.0, 0.5, 3.0, 1.25
    mesh = structured_box((0, 0, 0), (a2, b, L), h=0.25, cutouts={"step": ((a1, 0, 0), (a2, b, z0))})
    assert measure(mesh) == pytest.approx(a2 * b * L - (a2 - a1) * b * z0, rel=1e-13)
    assert torch.unique(mesh.cells["tetra"]).numel() == mesh.points.shape[0]          # no orphan point
    sets = assert_partition(mesh, SIDES_3D + ["step"])
    corners = mesh.points[mesh.entities.facets]
    zmin = corners[sorted(sets["zmin"])]
    assert bool((zmin[..., 2] == 0).all()) and bool((zmin[..., 0] <= a1).all())
    assert len(sets["zmin"]) == 2 * 4 * 2 and len(sets["zmax"]) == 2 * 8 * 2
    step = corners[sorted(sets["step"])]
    on = ((step[..., 0] == a1).all(-1) & (step[..., 2] <= z0).all(-1)) | \
        ((step[..., 2] == z0).all(-1) & (step[..., 0] >= a1).all(-1))
    assert bool(on.all())
    assert len(sets["step"]) == 2 * 2 * 5 + 2 * 4 * 2


def test_cutouts_as_a_sequence_and_overlapping():
    mesh = structured_box((0, 0), (4.0, 2.0), cells=(4, 2), cutouts=[((1, 0), (3, 1)), ((2, 0), (4, 1))])
    sets = assert_partition(mesh, ["xmin", "xmax", "ymin", "ymax", "cutout0", "cutout1"])
    assert measure(mesh) == pytest.approx(8.0 - 3.0, rel=1e-13)
    # the facet x = 1 (below y = 1) belongs to cutout0, the face of cutout1 at x = 2 is inside cutout0's hole
    corners = mesh.points[mesh.entities.facets]
    first = corners[sorted(sets["cutout0"])]
    assert bool(((first[..., 0] == 1).all(-1) | (first[..., 1] == 1).all(-1)).all())
    assert len(sets["cutout1"]) == 1                     # the top facet of the grid cell [3, 4] x [0, 1]
    assert len(sets["xmax"]) == 1 and len(sets["ymin"]) == 1


def test_errors():
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, h=0.5)
    for cells in (True, 2.0, (2, 2, 2.0)):
        with pytest.raises(TypeError):
            structured_box((0, 0, 0), (1, 1, 1), cells=cells)
    for cells in (0, (2, 0, 2), (2, 2)):
        with pytest.raises(ValueError):
            structured_box((0, 0, 0), (1, 1, 1), cells=cells)
    for h in (0.0, -1.0, (0.5, 0.5)):
        with pytest.raises(ValueError):
            structured_box((0, 0, 0), (1, 1, 1), h=h)
    with pytest.raises(TypeError):
        structured_box((0, 0, 0), (1, 1, 1), h=True)
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 0, 1), cells=2)
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1), cells=2)
    with pytest.raises(ValueError):
        structured_box((0,), (1,), cells=2)
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, planes=((), (), (1.5,)))
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, planes=((), (0.5,)))
    with pytest.raises(ValueError):                      # outside the box
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={"c": ((1.5, 0, 0), (2.5, 1, 1))})
    with pytest.raises(ValueError):                      # only a face inside the box
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={"c": ((1.0, 0, 0), (2.0, 1, 1))})
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={"c": ((0.5, 0, 0), (0.5, 1, 1))})
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={"zmin": ((0, 0, 0), (0.5, 1, 1))})
    with pytest.raises(ValueError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={"all": ((0, 0, 0), (1, 1, 1))})
    with pytest.raises(TypeError):
        structured_box((0, 0, 0), (1, 1, 1), cells=2, cutouts={1: ((0, 0, 0), (0.5, 1, 1))})
    with pytest.raises(TypeError):
        structured_box((0, 0, True), (1, 1, 1), cells=2)


def test_cutouts_are_clipped_to_the_box():
    inside = structured_box((0, 0, 0), (2.0, 1.0, 3.0), h=0.25, cutouts={"step": ((1.0, 0, 0), (2.0, 1.0, 1.25))})
    beyond = structured_box((0, 0, 0), (2.0, 1.0, 3.0), h=0.25,
                            cutouts={"step": ((1.0, -1.0, -1.0), (3.0, 2.0, 1.25))})
    assert torch.equal(inside.points, beyond.points) and torch.equal(inside.cells["tetra"], beyond.cells["tetra"])
    for name in SIDES_3D + ["step"]:
        assert torch.equal(inside.side_sets[name]["tetra"], beyond.side_sets[name]["tetra"]), name


def test_box_cells():
    mesh = structured_box((0, 0, 0), (2.0, 1.0, 3.0), cells=(4, 2, 6), planes={"z": (1.0, 2.0)})
    inside = box_cells(mesh, (0, 0, 1.0), (2.0, 1.0, 2.0))
    assert inside.dtype == torch.bool and inside.shape == (mesh.cells["tetra"].shape[0],)
    assert int(inside.sum()) == 6 * 4 * 2 * 2
    z = mesh.points[mesh.cells["tetra"]][..., 2]
    assert bool(((z >= 1.0) & (z <= 2.0)).all(1)[inside].all())
    unbounded = box_cells(mesh, (-float("inf"), -float("inf"), 1.0), (float("inf"), float("inf"), 2.0))
    assert torch.equal(unbounded, inside)
    with pytest.raises(ValueError, match="straddle"):
        box_cells(mesh, (0, 0, 1.2), (2.0, 1.0, 2.0))
    with pytest.raises(ValueError):
        box_cells(mesh, (0, 0, 2.0), (2.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        box_cells(mesh, (0, 0), (2.0, 1.0))


def test_plane_facets():
    mesh = structured_box((0, 0, 0), (2.0, 1.0, 3.0), cells=(4, 2, 6))
    ent = mesh.entities
    facets = plane_facets(mesh, 2, 1.0)
    assert facets.dtype == torch.long and facets.numel() == 2 * 4 * 2
    assert bool((ent.facet_cells[facets, 1] >= 0).all())                 # interior facets
    assert bool((facets[1:] > facets[:-1]).all())
    half = plane_facets(mesh, "z", 1.0, bounds=((0, 0, 1.0), (1.0, 1.0, 1.0)))
    assert half.numel() == 2 * 2 * 2 and set(half.tolist()) <= set(facets.tolist())
    assert torch.equal(plane_facets(mesh, 0, 0.0), ent.side_set_facets("xmin"))
    assert plane_facets(mesh, 1, 0.3).numel() == 0
    with pytest.raises(ValueError):
        plane_facets(mesh, 3, 0.0)
    with pytest.raises(TypeError):
        plane_facets(mesh, 1.0, 0.0)


def old_box_mesh(a, b, L, n, planes=()):
    """The construction of the waveguide example's box_mesh before it wrapped structured_box (dev 6a95e7b)."""
    stops = [0.0] + sorted(float(z) for z in planes) + [L]
    nx, ny = n, max(1, round(b * n / a))
    x, y = np.linspace(0.0, a, nx + 1), np.linspace(0.0, b, ny + 1)
    z = [np.zeros(1)]
    for lo, hi in zip(stops[:-1], stops[1:]):
        z.append(np.linspace(lo, hi, max(1, round((hi - lo) * n / a)) + 1)[1:])
    z = np.concatenate(z)
    shape = (nx + 1, ny + 1, z.shape[0])
    grid = np.stack(np.meshgrid(*(np.arange(s) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    points = np.stack([x[grid[:, 0]], y[grid[:, 1]], z[grid[:, 2]]], 1)
    base = np.stack(np.meshgrid(*(np.arange(s - 1) for s in shape), indexing="ij"), -1).reshape(-1, 3)
    tetrahedra = []
    for axes in itertools.permutations(range(3)):
        corner = base.copy()
        ids = [np.ravel_multi_index(corner.T, shape)]
        for axis in axes:
            corner[:, axis] += 1
            ids.append(np.ravel_multi_index(corner.T, shape))
        tetrahedra.append(np.stack(ids, 1))
    cells = np.stack(tetrahedra, 1).reshape(-1, 4)
    top = np.array(shape) - 1
    sides = {"port1": [], "port2": [], "pec": []}
    for m in range(4):
        vertices = grid[cells[:, [q for q in range(4) if q != m]]]
        low, high = (vertices == 0).all(1), (vertices == top).all(1)
        on = {"port1": low[:, 2], "port2": high[:, 2], "pec": low[:, 0] | high[:, 0] | low[:, 1] | high[:, 1]}
        for name, selected in on.items():
            ids = np.nonzero(selected)[0]
            sides[name].append(np.stack([ids, np.full_like(ids, m)], 1))
    mesh = Mesh(meshio.Mesh(points=points, cells=[("tetra", cells)]))
    for name, pairs in sides.items():
        mesh.register_side_set(name, {"tetra": torch.from_numpy(np.concatenate(pairs))})
    return mesh


@pytest.mark.parametrize("args", [(0.02, 0.01, 0.03, 4, ()), (22.86e-3, 10.16e-3, 50e-3, 3, (10e-3, 30e-3)),
                                  (1.0, 2.5, 0.7, 2, (0.1, 0.4)), (0.02, 0.01, 0.03, 3, (0.015,))])
def test_waveguide_example_box_mesh_is_unchanged(args):
    if EXAMPLE_DIR not in sys.path:                      # imported as tests/space/_reference.py imports it
        sys.path.insert(0, EXAMPLE_DIR)
    import waveguide_sparams
    assert os.path.samefile(waveguide_sparams.__file__, os.path.join(EXAMPLE_DIR, "waveguide_sparams.py"))
    new, old = waveguide_sparams.box_mesh(*args), old_box_mesh(*args)
    assert torch.equal(new.points, old.points) and torch.equal(new.cells["tetra"], old.cells["tetra"])
    assert sorted(new.side_sets.keys()) == ["pec", "port1", "port2"]
    for name in ("port1", "port2", "pec"):
        assert torch.equal(new.side_sets[name]["tetra"], old.side_sets[name]["tetra"])
