"""Node-ordering validation — :meth:`tensormesh.Mesh.check_node_ordering`.

A Gmsh/VTK mesh of order >= 2 loaded without ``reorder=True`` keeps a
valid-looking connectivity whose edge nodes are attached to the wrong
edges: every cell is distorted, every downstream result is wrong, and
nothing raises. The constructor now detects this (each edge node must be
nearest to the chord position of *its own* edge) and raises ``ValueError``.
The nodes on faces and inside cells are checked in the same way (each must
be nearest to its own expected position), which catches a permutation that
keeps the vertices and edge nodes in place, such as the one that read Gmsh
triangles of order 5 to 10 before. The hand-built meshes keep most of this
file gmsh-free; the curved and 3D cases use the generators, and the Gmsh
reference cells the gmsh API.
"""
import os
import tempfile

import meshio
import numpy as np
import pytest
import torch

from tensormesh import (LaplaceElementAssembler, Mesh, NodeAssembler, Hexahedron, Line, Prism,
                        Pyramid, Quadrilateral, Tetrahedron, Triangle)
from tensormesh.element import element_type2element, element_type2order


def _square_triangle6(offset=(0.0, 0.0)):
    """Unit square split along the diagonal, P2 nodes, TensorMesh ordering.

    Triangle slots 3, 4, 5 are the midpoints of edges (1,2), (0,2), (0,1).
    """
    ox, oy = offset
    pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1],
                    [.5, .5], [0, .5], [.5, 0], [1, .5], [.5, 1]], dtype=float)
    pts += np.array([ox, oy])
    cells = np.array([[0, 1, 2, 4, 5, 6],      # v=(0,1,2): mid(1,2)=4 mid(0,2)=5 mid(0,1)=6
                      [1, 3, 2, 8, 4, 7]])     # v=(1,3,2): mid(3,2)=8 mid(1,2)=4 mid(1,3)=7
    return pts, cells


def test_correct_ordering_passes():
    pts, cells = _square_triangle6()
    mesh = Mesh(meshio.Mesh(points=pts, cells=[("triangle6", cells)]))
    assert mesh.check_node_ordering() == {"triangle6": 0}


def test_gmsh_ordering_raises_and_reorder_fixes_it():
    pts, cells = _square_triangle6()
    gmsh_cells = Triangle.reorder(torch.from_numpy(cells), to_gmsh=True).numpy()
    assert not np.array_equal(gmsh_cells, cells)      # the permutation is not the identity
    raw = meshio.Mesh(points=pts, cells=[("triangle6", gmsh_cells)])

    with pytest.raises(ValueError, match="reorder=True"):
        Mesh(raw, reorder=False)

    mesh = Mesh(raw, reorder=True)
    assert torch.equal(mesh.cells["triangle6"], torch.from_numpy(cells))
    assert mesh.check_node_ordering() == {"triangle6": 0}


def test_linear_cells_are_not_checked():
    mesh = Mesh.gen_rectangle(chara_length=0.5, element_type="tri")
    assert mesh.check_node_ordering() == {}


def test_partial_violation_warns_instead_of_raising():
    # four cells, one corrupted: a distorted-cell diagnosis, not a permutation
    pts_a, cells_a = _square_triangle6()
    pts_b, cells_b = _square_triangle6(offset=(2.0, 0.0))
    pts = np.concatenate([pts_a, pts_b])
    cells = np.concatenate([cells_a, cells_b + len(pts_a)])
    cells[0, [3, 4]] = cells[0, [4, 3]]                 # swap two edge nodes of one cell
    raw = meshio.Mesh(points=pts, cells=[("triangle6", cells)])
    with pytest.warns(RuntimeWarning, match="1/4"):
        mesh = Mesh(raw)
    assert mesh.check_node_ordering(raise_on_error=False) == {"triangle6": 1}


@pytest.mark.parametrize("make", [
    pytest.param(lambda: Mesh.gen_rectangle(chara_length=0.25, element_type="quad", order=2), id="quad9"),
    pytest.param(lambda: Mesh.gen_circle(chara_length=0.3, cx=.5, cy=.5, r=.5, order=2), id="triangle6-curved"),
    pytest.param(lambda: Mesh.gen_cube(chara_length=0.5, order=2), id="tetra10"),
])
def test_generator_meshes_roundtrip_through_gmsh_ordering(make):
    mesh = make()
    exported = mesh.to_meshio(reorder=True)             # Gmsh/VTK ordering on disk
    with pytest.raises(ValueError, match="does not follow TensorMesh"):
        Mesh(exported, reorder=False)
    back = Mesh(exported, reorder=True)
    assert back.check_node_ordering() == {mesh.default_element_type: 0}
    assert torch.equal(back.cells[mesh.default_element_type], mesh.cells[mesh.default_element_type])


def test_gen_sphere_order2_is_reordered():
    # regression: gen_sphere loaded its .msh without reorder=True, so every
    # order-2 tetrahedron had its edge nodes on the wrong edges
    mesh = Mesh.gen_sphere(chara_length=0.5, order=2)
    assert mesh.default_element_type == "tetra10"
    assert mesh.check_node_ordering() == {"tetra10": 0}


def test_read_vtu_without_reorder_raises():
    # the exact scenario reported from an external Stokes pipeline: an
    # order-2 .vtu read back with reorder=False solved fine and was wrong
    mesh = Mesh.gen_circle(chara_length=0.3, cx=.5, cy=.5, r=.5, order=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "circle2.vtu")
        mesh.save(path)
        with pytest.raises(ValueError, match="reorder=True"):
            Mesh.read(path, reorder=False)
        again = Mesh.read(path, reorder=True)
    assert again.check_node_ordering() == {"triangle6": 0}


TETRA = {2: "tetra10", 3: "tetra20", 4: "tetra35"}


def _gmsh_cube(tmp_path, order):
    path = str(tmp_path / f"cube_{order}.msh")
    return Mesh.gen_cube(chara_length=0.5, order=order, cache_path=path), path


@pytest.mark.parametrize("order", [2, 3, 4])
def test_gen_cube_nodes_sit_at_reference_positions(tmp_path, order):
    # regression: the tetra35 table took 25 of the 35 Gmsh nodes for the wrong
    # slots, so gen_cube(order=4) raised in check_node_ordering for every cell
    mesh, _ = _gmsh_cube(tmp_path, order)
    cell_type = TETRA[order]
    assert mesh.check_node_ordering() == {cell_type: 0}
    # straight cells: slot k sits at the affine image of get_basis(order)[k]
    x = mesh.points[mesh.cells[cell_type]]                        # [E, nb, 3]
    ref = Tetrahedron.get_basis(order, torch.float64)             # [nb, 3]
    expected = x[:, :1] + ref @ (x[:, 1:4] - x[:, :1])
    err = (x - expected).norm(dim=-1).amax(dim=0)                 # [nb]
    off = ~(err <= 1e-11)                                         # a NaN counts as off
    assert not off.any(), f"slots off their reference positions: {off.nonzero().flatten().tolist()}"


@pytest.mark.parametrize("order", [2, 3, 4])
def test_gen_cube_export_restores_the_gmsh_connectivity(tmp_path, order):
    mesh, path = _gmsh_cube(tmp_path, order)
    cell_type = TETRA[order]
    exported = mesh.to_meshio(reorder=True)
    assert np.array_equal(exported.cells_dict[cell_type], meshio.read(path).cells_dict[cell_type])
    with pytest.raises(ValueError, match="does not follow TensorMesh"):
        Mesh(exported, reorder=False)                             # Gmsh ordering is rejected
    back = Mesh(exported, reorder=True)
    assert torch.equal(back.cells[cell_type], mesh.cells[cell_type])


def test_misordered_tetra35_is_rejected(tmp_path):
    mesh, _ = _gmsh_cube(tmp_path, 4)
    cells = mesh.cells["tetra35"].numpy().copy()
    cells[:, 4:10] = cells[:, [7, 8, 9, 4, 5, 6]]                 # swap the nodes of edges 23 and 13
    with pytest.raises(ValueError, match="does not follow TensorMesh"):
        Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=[("tetra35", cells)]))


# ---------------------------------------------------------------------------
# Gmsh reference cells: every node in the slot that get_basis gives it
# ---------------------------------------------------------------------------

GMSH_FAMILY = {Line: "Line", Triangle: "Triangle", Quadrilateral: "Quadrangle",
               Tetrahedron: "Tetrahedron", Hexahedron: "Hexahedron", Prism: "Prism",
               Pyramid: "Pyramid"}
# up to this order Element.reorder puts every node of a Gmsh cell in its slot
GMSH_SUPPORTED = {Line: 10, Triangle: 10, Quadrilateral: 3, Tetrahedron: 4,
                  Hexahedron: 1, Prism: 1, Pyramid: 1}
# above it, these have their vertices and edge nodes in place but not the other
# nodes, and the constructor says that their Gmsh ordering is not supported yet
GMSH_INTERIOR_UNSUPPORTED = {Quadrilateral: range(4, 11), Prism: range(5, 10)}
SERENDIPITY = {"quad8", "hexahedron20"}
A_MAP = np.array([[1.3, 0.2, -0.1], [0.1, 0.9, 0.3], [-0.2, 0.15, 1.1]])   # det > 0
B_MAP = np.array([0.4, -0.7, 0.25])


def _gmsh_types():
    for t, order in element_type2order.items():
        try:
            cls = element_type2element(t)
        except KeyError:                                          # vertex, polygon, VTK_LAGRANGE_*
            continue
        yield pytest.param(t, cls, order, id=t)


def _write_gmsh_reference_cell(path, cls, order):
    """One straight Gmsh cell, the reference nodes of gmsh under an affine map, as MSH 4.1."""
    from tensormesh.dataset.mesh._cache import gmsh_session
    with gmsh_session() as gmsh:
        gmsh.option.setNumber("General.Terminal", 0)
        code = gmsh.model.mesh.getElementType(GMSH_FAMILY[cls], order)
        try:
            _, dim, _, n, coords, _ = gmsh.model.mesh.getElementProperties(code)
        except Exception as exc:                                  # noqa: BLE001  (gmsh raises plain Exception)
            pytest.skip(f"gmsh {gmsh.__version__} gives no reference nodes for this cell: {exc}")
        ref = np.asarray(coords, dtype=float).reshape(n, -1)[:, :dim]
        xyz = np.zeros((n, 3))
        xyz[:, :dim] = ref @ A_MAP[:dim, :dim].T + B_MAP[:dim]
        gmsh.model.add("reference_cell")
        tag = gmsh.model.addDiscreteEntity(dim)
        gmsh.model.mesh.addNodes(dim, tag, list(range(1, n + 1)), xyz.ravel().tolist())
        gmsh.model.mesh.addElements(dim, tag, [code], [[1]], [list(range(1, n + 1))])
        gmsh.write(path)


@pytest.mark.parametrize("element_type, cls, order", list(_gmsh_types()))
def test_gmsh_reference_cell_loads_in_place_or_raises(tmp_path, element_type, cls, order):
    if cls is Tetrahedron and order >= 5:
        pytest.skip("tetra56 and above: the constructor fails in Element.classify_nodes "
                    "(IndexError), a separate issue")
    if element_type in SERENDIPITY:
        pytest.skip(f"'{element_type}' is a serendipity cell: no Lagrange basis of its own to compare with")
    path = str(tmp_path / f"{element_type}.msh")
    _write_gmsh_reference_cell(path, cls, order)

    if order <= GMSH_SUPPORTED[cls]:
        mesh = Mesh.read(path, reorder=True)
        x = mesh.points[mesh.cells[element_type][0]].to(torch.float64)            # [n, dim]
        ref = cls.get_basis(order, torch.float64)
        expected = cls.get_basis_fns(1, torch.float64).map(ref) @ x[:cls.n_vertex]
        off = ~((x - expected).norm(dim=-1) <= 1e-9)                               # a NaN counts as off
        assert not off.any(), f"slots off their reference positions: {off.nonzero().flatten().tolist()}"
        return
    # every other Gmsh cell must fail loudly instead of loading with misplaced nodes
    with pytest.raises(ValueError, match=f"'{element_type}'") as info:
        Mesh.read(path, reorder=True)
    if order in GMSH_INTERIOR_UNSUPPORTED.get(cls, ()):
        message = str(info.value)
        assert (f"does not support the Gmsh node ordering of '{element_type}' cells (order {order}) yet"
                in message)
        assert "reorder=" not in message and "to_gmsh" not in message   # no workaround offered


def test_triangle_permutation_orders_1_to_4_unchanged():
    # the permutations of the orders that were right before the fix, bit for bit
    before = {1: [0], 3: [0, 1, 2], 6: [0, 1, 2, 4, 5, 3],
              10: [0, 1, 2, 5, 6, 8, 7, 3, 4, 9],
              15: [0, 1, 2, 6, 7, 8, 11, 10, 9, 3, 4, 5, 12, 13, 14]}
    for n_nodes, perm in before.items():
        assert Triangle.get_gmsh_permutation(n_nodes).tolist() == perm


TRIANGLE = {1: "triangle", 2: "triangle6", 3: "triangle10", 4: "triangle15", 5: "triangle21",
            6: "triangle28", 7: "triangle36", 8: "triangle45", 9: "triangle55", 10: "triangle66"}


def _gmsh_square(tmp_path, order, chara_length=0.5):
    path = str(tmp_path / f"square_{order}.msh")
    return Mesh.gen_rectangle(chara_length=chara_length, order=order, cache_path=path), path


@pytest.mark.parametrize("order", range(1, 11))
def test_gen_rectangle_triangles_sit_at_reference_positions(tmp_path, order):
    # regression: orders 5 to 10 took most interior nodes for the wrong slots, and
    # the folded cells (det J < 0) gave an area of 2.005 for the unit square at order 5
    mesh, _ = _gmsh_square(tmp_path, order)
    cell_type = TRIANGLE[order]
    assert mesh.check_node_ordering() == ({} if order == 1 else {cell_type: 0})
    x = mesh.points[mesh.cells[cell_type]].to(torch.float64)                    # [E, nb, 2]
    ref = Triangle.get_basis(order, torch.float64)                              # [nb, 2]
    expected = x[:, :1] + ref @ (x[:, 1:3] - x[:, :1])
    err = (x - expected).norm(dim=-1).amax(dim=0)                               # [nb]
    off = ~(err <= 1e-11)                                                       # a NaN counts as off
    assert not off.any(), f"slots off their reference positions: {off.nonzero().flatten().tolist()}"


class _Area(NodeAssembler):
    def forward(self, v):
        return v


class _X2Y3(NodeAssembler):
    def forward(self, v, x):
        return x[0] ** 2 * x[1] ** 3 * v


def test_order5_integrals_on_the_unit_square(tmp_path):
    # exact on straight P5 cells with a rule of degree 10; before the fix the
    # values were 2.0048, 0.18699 and 1.4408
    mesh, _ = _gmsh_square(tmp_path, 5)
    assert mesh.points.dtype == torch.float64
    area = _Area.from_mesh(mesh, quadrature_order=10)(mesh.points).sum().item()
    x2y3 = _X2Y3.from_mesh(mesh, quadrature_order=10)(mesh.points).sum().item()
    K = LaplaceElementAssembler.from_mesh(mesh, quadrature_order=10)(mesh.points)
    u = mesh.points[:, 0] ** 2 * mesh.points[:, 1] ** 3                         # in the P5 space
    energy = (u @ (K @ u)).item()                                               # integral of |grad u|^2
    assert area == pytest.approx(1.0, rel=1e-12)
    assert x2y3 == pytest.approx(1 / 12, rel=1e-12)
    assert energy == pytest.approx(4 / 21 + 9 / 25, rel=1e-12)


# ---------------------------------------------------------------------------
# misplaced interior nodes
# ---------------------------------------------------------------------------

# Triangle.get_gmsh_permutation(21) before the fix
TRIANGLE21_BEFORE = [0, 1, 2, 7, 8, 9, 10, 14, 13, 12, 11, 3, 4, 5, 6, 15, 16, 17, 19, 20, 18]


def test_swapped_interior_nodes_raise(tmp_path):
    mesh, _ = _gmsh_square(tmp_path, 5)
    cells = mesh.cells["triangle21"].numpy().copy()
    cells[:, [15, 16]] = cells[:, [16, 15]]                       # two interior nodes of every cell
    raw = meshio.Mesh(points=mesh.points.numpy(), cells=[("triangle21", cells)])
    with pytest.raises(ValueError, match=r"'triangle21' connectivity does not follow TensorMesh's "
                                         r"node ordering: in 14/14 cells the interior nodes"):
        Mesh(raw)


def test_one_cell_with_swapped_interior_nodes_warns(tmp_path):
    mesh, _ = _gmsh_square(tmp_path, 5)
    cells = mesh.cells["triangle21"].numpy().copy()
    cells[0, [15, 16]] = cells[0, [16, 15]]
    raw = meshio.Mesh(points=mesh.points.numpy(), cells=[("triangle21", cells)])
    with pytest.warns(RuntimeWarning, match="1/14"):
        bad = Mesh(raw)
    assert bad.check_node_ordering(raise_on_error=False) == {"triangle21": 1}


def test_swapped_tetra35_face_nodes_raise(tmp_path):
    # the edge nodes stay in place, so only the interior check can see it
    mesh, _ = _gmsh_cube(tmp_path, 4)
    cells = mesh.cells["tetra35"].numpy().copy()
    cells[:, 22:28] = cells[:, [25, 26, 27, 22, 23, 24]]         # swap the nodes of two faces
    with pytest.raises(ValueError, match="'tetra35' connectivity does not follow TensorMesh's node "
                                         "ordering: in [0-9]+/[0-9]+ cells the interior nodes"):
        Mesh(meshio.Mesh(points=mesh.points.numpy(), cells=[("tetra35", cells)]))


@pytest.mark.parametrize("written_as", ["Mesh.save", "to_meshio(reorder=True)"])
def test_files_written_with_the_old_triangle21_permutation_raise(tmp_path, written_as):
    # what 0.3.1 and earlier wrote: Mesh.save of a mesh read from Gmsh kept the cells as
    # they were read (the Gmsh cells under the old permutation), read back with
    # reorder=False; to_meshio(reorder=True) of a mesh in TensorMesh order applied the
    # inverse of the old permutation, read back with reorder=True
    mesh, path = _gmsh_square(tmp_path, 5)
    gmsh_cells = meshio.read(path).cells_dict["triangle21"]
    tm_cells = mesh.cells["triangle21"].numpy()
    assert np.array_equal(tm_cells, gmsh_cells[:, Triangle.get_gmsh_permutation(21).numpy()])
    if written_as == "Mesh.save":
        cells, reorder = gmsh_cells[:, TRIANGLE21_BEFORE], False
    else:
        cells, reorder = tm_cells[:, np.argsort(TRIANGLE21_BEFORE)], True
    raw = meshio.Mesh(points=mesh.points.numpy(), cells=[("triangle21", cells)])
    with pytest.raises(ValueError, match="0.3.1 and earlier") as info:
        Mesh(raw, reorder=reorder)
    assert "in 14/14 cells the interior nodes" in str(info.value)


@pytest.mark.parametrize("make, cell_type", [
    pytest.param(lambda p: Mesh.gen_circle(chara_length=0.5, r=1.0, order=5, cache_path=p),
                 "triangle21", id="circle-order5"),
    pytest.param(lambda p: Mesh.gen_circle(chara_length=1.0, r=1.0, order=10, cache_path=p),
                 "triangle66", id="circle-order10-coarse"),
    pytest.param(lambda p: Mesh.gen_hollow_circle(chara_length=0.5, order=3, cache_path=p),
                 "quad16", id="annulus-quad16"),
    pytest.param(lambda p: Mesh.gen_sphere(chara_length=1.0, order=4, cache_path=p),
                 "tetra35", id="sphere-order4-coarse"),
])
def test_curved_meshes_pass_the_interior_check(tmp_path, make, cell_type):
    mesh = make(str(tmp_path / "curved.msh"))
    assert mesh.check_node_ordering() == {cell_type: 0}
