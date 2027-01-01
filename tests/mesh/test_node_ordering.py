"""Node-ordering validation — :meth:`tensormesh.Mesh.check_node_ordering`.

A Gmsh/VTK mesh of order >= 2 loaded without ``reorder=True`` keeps a
valid-looking connectivity whose edge nodes are attached to the wrong
edges: every cell is distorted, every downstream result is wrong, and
nothing raises. The constructor now detects this (each edge node must be
nearest to the chord position of *its own* edge) and raises ``ValueError``.
The hand-built meshes keep most of this file gmsh-free; the curved and 3D
cases use the generators.

The check leaves the other nodes (on faces and inside cells) alone: in a
curved cell they can sit anywhere, so their positions cannot tell a wrong
permutation from a valid cell. That ``Element.reorder`` puts them in their
slots is tested here instead, on a Gmsh cell of every type and order that
TensorMesh reads from Gmsh, written by the gmsh API with Gmsh's own reference
nodes; the Gmsh cells that TensorMesh does not read must raise.
"""
import contextlib
import os
import re
import tempfile

import gmsh
import meshio
import numpy as np
import pytest
import torch

from tensormesh import (LaplaceElementAssembler, Mesh, MeshGen, NodeAssembler, Hexahedron, Line,
                        Prism, Pyramid, Quadrilateral, Tetrahedron, Triangle)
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
# gmsh sessions: open and close only our own
# ---------------------------------------------------------------------------

def _no_open_gmsh_session():
    """Refuse to run while a gmsh session opened elsewhere is open in this process.

    gmsh has one session per process: closing our own would close that one,
    and a mesh made in it would take over its options (mesh sizes, ...).
    """
    if gmsh.isInitialized():
        pytest.fail("a gmsh session is already open in this process; this test opens and "
                    "closes its own session and does not touch another one")


@contextlib.contextmanager
def _own_gmsh_session():
    _no_open_gmsh_session()
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        yield gmsh
    finally:
        gmsh.finalize()


# ---------------------------------------------------------------------------
# Gmsh reference cells: every node, interior nodes included, in its slot
# ---------------------------------------------------------------------------

GMSH_FAMILY = {Line: "Line", Triangle: "Triangle", Quadrilateral: "Quadrangle",
               Tetrahedron: "Tetrahedron", Hexahedron: "Hexahedron", Prism: "Prism",
               Pyramid: "Pyramid"}
# The reference cells of Gmsh (Gmsh reference manual, "Node ordering") and of TensorMesh
# (Element.points): the Gmsh reference point x is the TensorMesh reference point x @ A + b.
# The map is written out here, not taken from the vertices of a cell that was read, so a
# permutation that renumbers a whole cell consistently (one that rotates the vertices, say)
# does not pass.
GMSH_TO_TENSORMESH = {
    Line: (np.array([[0.5]]), np.array([0.5])),                              # [-1, 1]
    Triangle: (np.eye(2), np.zeros(2)),
    Quadrilateral: (0.5 * np.eye(2), np.full(2, 0.5)),                       # [-1, 1]^2
    Tetrahedron: (np.eye(3), np.zeros(3)),
    Hexahedron: (0.5 * np.eye(3), np.full(3, 0.5)),                          # [-1, 1]^3
    Prism: (np.diag([1.0, 1.0, 0.5]), np.array([0.0, 0.0, 0.5])),           # height [-1, 1]
    # Gmsh's apex is above the centre of the base [-1, 1]^2, TensorMesh's above vertex 0
    Pyramid: (np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [-0.5, -0.5, 1.0]]),
              np.array([0.5, 0.5, 0.0])),
}
# the Gmsh cells that TensorMesh reads with reorder=True: up to these orders
GMSH_READ = {Line: 10, Triangle: 10, Quadrilateral: 10, Tetrahedron: 4, Hexahedron: 1, Prism: 1,
             Pyramid: 1}
# TensorMesh does not support the Gmsh node ordering of these yet, so Element.reorder raises
GMSH_ORDERING_UNSUPPORTED = {Prism: range(5, 10)}
SERENDIPITY = {"quad8", "hexahedron20"}
A_MAP = np.array([[1.3, 0.2, -0.1], [0.1, 0.9, 0.3], [-0.2, 0.15, 1.1]])   # det > 0
B_MAP = np.array([0.4, -0.7, 0.25])


def _element_types():
    """(type string, class, order) of every type string that has an element class."""
    for element_type, order in element_type2order.items():
        try:
            cls = element_type2element(element_type)
        except KeyError:                                          # vertex, polygon, VTK_LAGRANGE_*
            continue
        yield element_type, cls, order


def _gmsh_cells(read):
    # hexahedron20 is left out: a serendipity cell, loaded but not checked
    for element_type, cls, order in _element_types():
        if element_type != "hexahedron20" and \
                (element_type not in SERENDIPITY and order <= GMSH_READ[cls]) == read:
            yield pytest.param(element_type, cls, order, id=element_type)


def _affine(ref):
    """The physical cell: a fixed affine image (det > 0) of the TensorMesh reference cell."""
    dim = ref.shape[1]
    return ref @ A_MAP[:dim, :dim].T + B_MAP[:dim]


def _write_gmsh_reference_cell(path, cls, order, serendipity=False):
    """One Gmsh cell as MSH 4.1: Gmsh's reference nodes, in Gmsh's order, at the affine
    image of the point they map to in the TensorMesh reference cell."""
    with _own_gmsh_session():
        code = gmsh.model.mesh.getElementType(GMSH_FAMILY[cls], order, serendipity)
        try:
            _, dim, _, n, coords, _ = gmsh.model.mesh.getElementProperties(code)
        except Exception as exc:                                  # gmsh raises a plain Exception
            if "not implemented" not in str(exc):
                raise
            pytest.skip(f"gmsh {gmsh.__version__} cannot give the reference nodes of this "
                        f"cell: {exc}")
        A, b = GMSH_TO_TENSORMESH[cls]
        ref = np.asarray(coords, dtype=float).reshape(n, -1)[:, :dim] @ A + b
        xyz = np.zeros((n, 3))
        xyz[:, :dim] = _affine(ref)
        gmsh.model.add("reference_cell")
        tag = gmsh.model.addDiscreteEntity(dim)
        gmsh.model.mesh.addNodes(dim, tag, list(range(1, n + 1)), xyz.ravel().tolist())
        gmsh.model.mesh.addElements(dim, tag, [code], [[1]], [list(range(1, n + 1))])
        gmsh.write(path)


@pytest.mark.parametrize("element_type, cls, order", list(_gmsh_cells(read=True)))
def test_gmsh_reference_cell_loads_in_place(tmp_path, element_type, cls, order):
    # every slot, interior slots included, holds the Gmsh node that sits where get_basis puts
    # the slot; the vertex slots are not trusted to define the expected positions
    path = str(tmp_path / f"{element_type}.msh")
    _write_gmsh_reference_cell(path, cls, order)
    mesh = Mesh.read(path, reorder=True)
    x = mesh.points[mesh.cells[element_type][0]].to(torch.float64).numpy()[:, :cls.dim]
    expected = _affine(cls.get_basis(order, torch.float64).numpy())
    off = ~(np.linalg.norm(x - expected, axis=-1) <= 1e-9)        # a NaN counts as off
    assert not off.any(), f"slots off their reference positions: {np.flatnonzero(off).tolist()}"
    # and back: the export gives the connectivity of the Gmsh file
    exported = mesh.to_meshio(reorder=True).cells_dict[element_type]
    assert np.array_equal(exported, meshio.read(path).cells_dict[element_type])


def _gmsh_failure(element_type, cls, order):
    """The error that reading a Gmsh cell of this type with reorder=True raises."""
    if element_type not in SERENDIPITY and order in GMSH_ORDERING_UNSUPPORTED.get(cls, ()):
        return ValueError, re.escape(f"TensorMesh does not support the Gmsh node ordering of "
                                     f"'{element_type}' cells (order {order}) yet")
    if element_type == "quad8":
        return ValueError, "invalid n_nodes=8"
    if cls is Tetrahedron:
        return IndexError, None                   # Tetrahedron.get_basis fails above order 4
    return ValueError, "does not follow TensorMesh's node ordering"   # the edge-node check


@pytest.mark.parametrize("element_type, cls, order", list(_gmsh_cells(read=False)))
def test_gmsh_reference_cell_that_is_not_read_raises(tmp_path, element_type, cls, order):
    # no Gmsh cell loads with misplaced nodes: the ones above raise instead
    path = str(tmp_path / f"{element_type}.msh")
    _write_gmsh_reference_cell(path, cls, order, element_type in SERENDIPITY)
    error, match = _gmsh_failure(element_type, cls, order)
    with pytest.raises(error, match=match) as info:
        Mesh.read(path, reorder=True)
    if order in GMSH_ORDERING_UNSUPPORTED.get(cls, ()):
        assert "reorder=" not in str(info.value) and "to_gmsh" not in str(info.value)


@pytest.mark.parametrize("curved", [False, True], ids=["straight", "curved"])
@pytest.mark.parametrize("element_type, cls, order", [
    pytest.param(t, c, p, id=t) for t, c, p in _element_types()
    if t not in SERENDIPITY and p in GMSH_ORDERING_UNSUPPORTED.get(c, ())])
def test_unsupported_gmsh_ordering_raises_for_any_geometry(element_type, cls, order, curved):
    # the answer depends on the cell type alone, and both directions raise; in TensorMesh
    # node order the same cell is a valid mesh, which the conversion is not needed for
    x = _bubble(cls, order) if curved else cls.get_basis(order, torch.float64).numpy()
    cells = np.arange(len(x))[None]
    raw = meshio.Mesh(x, [(element_type, cells)])
    message = re.escape(f"TensorMesh does not support the Gmsh node ordering of "
                        f"'{element_type}' cells (order {order}) yet")
    with pytest.raises(ValueError, match=message) as info:
        Mesh(raw, reorder=True)
    assert "reorder=" not in str(info.value) and "to_gmsh" not in str(info.value)
    for to_gmsh in (False, True):
        with pytest.raises(ValueError, match=message):
            cls.reorder(torch.from_numpy(cells), to_gmsh=to_gmsh)
    mesh = Mesh(raw)
    assert mesh.check_node_ordering() == {element_type: 0}
    with pytest.raises(ValueError, match=message):
        mesh.to_meshio(reorder=True)
    assert np.array_equal(mesh.to_meshio().cells_dict[element_type], cells)


@pytest.mark.parametrize("element_type, n_nodes", [("wedge126", 126), ("wedge550", 550)])
def test_empty_unsupported_block_is_converted(element_type, n_nodes):
    # regression: a block without cells was rejected for its width alone; it has nothing
    # to convert, and both directions pass it on as before
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    empty = np.empty((0, n_nodes), dtype=np.int64)
    mesh = Mesh.from_meshio(meshio.Mesh(points, [("tetra", np.arange(4)[None]),
                                                 (element_type, empty)]), reorder=True)
    assert mesh.cells[element_type].shape == (0, n_nodes)
    if element_type == "wedge550":
        # from_mesh assembles every block of the highest dimension, an empty one too, and the
        # shape functions of order-9 prisms are not accurate in float64 (prisms accept up to 7)
        with pytest.raises(ValueError, match="Prism basis functions of order 9 are not accurate"):
            _Area.from_mesh(mesh, quadrature_order=2)(mesh.points)
    else:
        volume = _Area.from_mesh(mesh, quadrature_order=2)(mesh.points).sum().item()
        assert volume == pytest.approx(1 / 6, rel=1e-12)
    exported = mesh.to_meshio(reorder=True).cells_dict
    assert np.array_equal(exported["tetra"], np.arange(4)[None])
    assert exported[element_type].shape == (0, n_nodes)
    for to_gmsh in (False, True):
        converted = element_type2element(element_type).reorder(torch.from_numpy(empty), to_gmsh)
        assert converted.shape == (0, n_nodes)


REFERENCE_MEASURE = {Triangle: 1 / 2, Quadrilateral: 1.0, Tetrahedron: 1 / 6}


@pytest.mark.parametrize("kept, rejected", [("quad", "wedge126"), ("triangle6", "wedge550"),
                                            ("tetra10", "wedge126")])
def test_rejected_conversion_changes_nothing(kept, rejected):
    # regression: Mesh(..., reorder=True) converted the blocks before the rejected one in
    # place, so that a retry without the rejected block folded these cells or failed
    kept_cls, rejected_cls = element_type2element(kept), element_type2element(rejected)
    x = kept_cls.get_basis(element_type2order[kept], torch.float64).numpy()   # reference cell
    y = rejected_cls.get_basis(element_type2order[rejected], torch.float64).numpy() + 2.0
    x = np.pad(x, ((0, 0), (0, y.shape[1] - x.shape[1])))                       # z = 0 for 2D
    points = np.concatenate([x, y])
    kept_cells = np.arange(len(x))[None]                                        # TensorMesh order
    kept_gmsh = kept_cls.reorder(torch.from_numpy(kept_cells), to_gmsh=True).numpy()
    rejected_cells = len(x) + np.arange(len(y))[None]
    message = re.escape(f"Gmsh node ordering of '{rejected}' cells")

    raw = meshio.Mesh(points, [(kept, kept_gmsh.copy()), (rejected, rejected_cells.copy())])
    with pytest.raises(ValueError, match=message):
        Mesh(raw, reorder=True)
    assert np.array_equal(raw.cells[0].data, kept_gmsh)                         # unchanged
    assert np.array_equal(raw.cells[1].data, rejected_cells)
    raw.cells.pop()                                                             # retry without it
    mesh = Mesh(raw, reorder=True)
    assert np.array_equal(mesh.cells[kept].numpy(), kept_cells)
    measure = _Area.from_mesh(mesh, quadrature_order=2)(mesh.points).sum().item()
    assert measure == pytest.approx(REFERENCE_MEASURE[kept_cls], rel=1e-12)

    # the other direction: a mesh in TensorMesh order is not touched either
    mesh = Mesh(meshio.Mesh(points, [(kept, kept_cells), (rejected, rejected_cells)]))
    cells = {k: v.clone() for k, v in mesh.cells.items()}
    with pytest.raises(ValueError, match=message):
        mesh.to_meshio(reorder=True)
    assert all(torch.equal(mesh.cells[k], v) for k, v in cells.items())


def test_gmsh_helpers_leave_an_open_session_alone(tmp_path):
    _no_open_gmsh_session()                       # this test, too, opens and closes its own
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
        with pytest.raises(pytest.fail.Exception, match="already open"):
            _write_gmsh_reference_cell(str(tmp_path / "cell.msh"), Triangle, 5)
        with pytest.raises(pytest.fail.Exception, match="already open"):
            _gmsh_square(tmp_path, 5)
        for generator in QUAD_GENERATORS:
            with pytest.raises(pytest.fail.Exception, match="already open"):
                _gmsh_quads(tmp_path, generator, 4)
        assert gmsh.isInitialized()
        assert gmsh.option.getNumber("Mesh.MeshSizeMax") == 0.25
    finally:
        gmsh.finalize()


# ---------------------------------------------------------------------------
# triangles of order 1 to 10 from Gmsh
# ---------------------------------------------------------------------------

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
    _no_open_gmsh_session()               # the generator opens and closes a session of its own
    path = str(tmp_path / f"square_{order}.msh")
    return Mesh.gen_rectangle(chara_length=chara_length, order=order, cache_path=path), path


@pytest.mark.parametrize("order", range(1, 11))
def test_gen_rectangle_triangles_sit_at_reference_positions(tmp_path, order):
    # regression: orders 5 to 10 took most interior nodes for the wrong slots, and
    # the folded cells (det J < 0) gave an area of 2.005 for the unit square at order 5
    mesh, path = _gmsh_square(tmp_path, order)
    cell_type = TRIANGLE[order]
    gmsh_cells = meshio.read(path).cells_dict[cell_type]
    assert mesh.check_node_ordering() == ({} if order == 1 else {cell_type: 0})
    # the vertices are those of the Gmsh cells, in Gmsh's order ...
    assert np.array_equal(mesh.cells[cell_type][:, :3].numpy(), gmsh_cells[:, :3])
    # ... and every other node sits at the affine image of its reference position
    x = mesh.points[mesh.cells[cell_type]].to(torch.float64)                    # [E, nb, 2]
    ref = Triangle.get_basis(order, torch.float64)                              # [nb, 2]
    expected = x[:, :1] + ref @ (x[:, 1:3] - x[:, :1])
    err = (x - expected).norm(dim=-1).amax(dim=0)                               # [nb]
    off = ~(err <= 1e-11)                                                       # a NaN counts as off
    assert not off.any(), f"slots off their reference positions: {off.nonzero().flatten().tolist()}"
    assert np.array_equal(mesh.to_meshio(reorder=True).cells_dict[cell_type], gmsh_cells)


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
# quadrilaterals of order 1 to 10 from Gmsh
# ---------------------------------------------------------------------------

def test_quadrilateral_permutation_orders_1_to_3_unchanged():
    # the permutations of the orders that were right before the fix, bit for bit
    before = {4: [0, 1, 3, 2], 9: [0, 1, 3, 2, 4, 7, 5, 6, 8],
              16: [0, 1, 3, 2, 4, 5, 11, 10, 6, 7, 9, 8, 12, 13, 15, 14]}
    for n_nodes, perm in before.items():
        assert Quadrilateral.get_gmsh_permutation(n_nodes).tolist() == perm


def test_quadrilateral_reference_nodes_follow_the_documented_layout():
    # the permutation and the expected positions of the other quad tests both come from
    # get_basis; these literals (order * position) pin its layout: the vertices, the edges
    # 01, 02, 13 and 23 of these vertices (bottom, left, right, top), each from its first
    # vertex, then the interior row by row, x fastest
    layout = {
        4: [(0, 0), (4, 0), (0, 4), (4, 4),
            (1, 0), (2, 0), (3, 0),
            (0, 1), (0, 2), (0, 3),
            (4, 1), (4, 2), (4, 3),
            (1, 4), (2, 4), (3, 4),
            (1, 1), (2, 1), (3, 1),
            (1, 2), (2, 2), (3, 2),
            (1, 3), (2, 3), (3, 3)],
        5: [(0, 0), (5, 0), (0, 5), (5, 5),
            (1, 0), (2, 0), (3, 0), (4, 0),
            (0, 1), (0, 2), (0, 3), (0, 4),
            (5, 1), (5, 2), (5, 3), (5, 4),
            (1, 5), (2, 5), (3, 5), (4, 5),
            (1, 1), (2, 1), (3, 1), (4, 1),
            (1, 2), (2, 2), (3, 2), (4, 2),
            (1, 3), (2, 3), (3, 3), (4, 3),
            (1, 4), (2, 4), (3, 4), (4, 4)],
    }
    for order, points in layout.items():
        expected = torch.tensor(points, dtype=torch.float64) / order
        x = Quadrilateral.get_basis(order, torch.float64)
        assert x.shape == expected.shape
        off = ~((x - expected).abs() <= 1e-14).all(dim=-1)           # a NaN counts as off
        assert not off.any(), f"order {order}: slots {off.nonzero().flatten().tolist()} off"


QUAD = {p: "quad" if p == 1 else f"quad{(p + 1) ** 2}" for p in range(1, 11)}
# the generators that make quads, and the area of their domain; the cells of all but
# gen_hollow_circle are straight
QUAD_GENERATORS = {
    "gen_rectangle": (lambda order, path: Mesh.gen_rectangle(
        chara_length=0.5, order=order, element_type="quad", cache_path=path), 1.0),
    "gen_hollow_rectangle": (lambda order, path: Mesh.gen_hollow_rectangle(
        chara_length=0.5, order=order, element_type="quad", cache_path=path), 0.75),
    "gen_L": (lambda order, path: Mesh.gen_L(
        chara_length=0.5, order=order, element_type="quad", cache_path=path), 0.75),
    "MeshGen": (lambda order, path: MeshGen(order=order, chara_length=0.5, cache_path=path)
                .add_rectangle(0.0, 0.0, 2.0, 1.0, element="quad").gen(), 2.0),
    "gen_hollow_circle": (lambda order, path: Mesh.gen_hollow_circle(
        chara_length=0.5, order=order, element_type="quad", cache_path=path), 3 * np.pi),
}
# TensorMesh's quad basis (get_basis_fns) loses accuracy with the order, whatever the node
# order: the relative error of the area of these meshes is up to 3e-12 at order 4 and 3e-11
# at order 5
QUAD_AREA_RTOL = {4: 1e-10, 5: 1e-9}


def _gmsh_quads(tmp_path, generator, order):
    _no_open_gmsh_session()               # the generators open and close a session of their own
    path = str(tmp_path / f"{generator}_{order}.msh")
    return QUAD_GENERATORS[generator][0](order, path), path


def _quad_det_j(mesh, order, n=21):
    """det J of every quad of this order at n x n points of the reference square: [E, n * n]."""
    x = mesh.points[mesh.cells[QUAD[order]]].to(torch.float64)                  # [E, nb, 2]
    g = torch.cartesian_prod(*[torch.linspace(0, 1, n, dtype=torch.float64)] * 2)
    grad = Quadrilateral.get_basis_fns(order, torch.float64).grad().map(g)      # [n * n, 2, nb]
    return torch.linalg.det(torch.einsum("gdn,enk->egkd", grad, x))


@pytest.mark.parametrize("order", [4, 5])
@pytest.mark.parametrize("generator", ["gen_rectangle", "gen_hollow_rectangle", "gen_L",
                                       "MeshGen"])
def test_generator_quads_sit_at_reference_positions(tmp_path, generator, order):
    # regression: orders 4 to 10 took most interior nodes for the wrong slots, and the folded
    # cells (det J < 0) gave an area of 3.04 for the unit square at order 4
    mesh, path = _gmsh_quads(tmp_path, generator, order)
    cell_type = QUAD[order]
    assert mesh.check_node_ordering()[cell_type] == 0
    # straight cells: every node sits at the bilinear image of its reference position
    x = mesh.points[mesh.cells[cell_type]].to(torch.float64)                    # [E, nb, 2]
    s, t = Quadrilateral.get_basis(order, torch.float64).T
    bilinear = torch.stack([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t], -1)
    err = (x - bilinear @ x[:, :4]).norm(dim=-1).amax(dim=0)                    # [nb]
    off = ~(err <= 1e-11)                                                      # a NaN counts as off
    assert not off.any(), f"slots off their reference positions: {off.nonzero().flatten().tolist()}"
    assert _quad_det_j(mesh, order).min() > 0
    area = _Area.from_mesh(mesh, quadrature_order=2 * order + 2)(mesh.points).sum().item()
    assert area == pytest.approx(QUAD_GENERATORS[generator][1], rel=QUAD_AREA_RTOL[order])
    if generator == "MeshGen":                    # it deletes its file: convert there and back
        back = Mesh(mesh.to_meshio(reorder=True), reorder=True)
        assert torch.equal(back.cells[cell_type], mesh.cells[cell_type])
        return
    # the vertices are the Gmsh corners 0, 1, 3, 2, and the export gives the Gmsh connectivity
    gmsh_cells = meshio.read(path).cells_dict[cell_type]
    assert np.array_equal(mesh.cells[cell_type][:, :4].numpy(), gmsh_cells[:, [0, 1, 3, 2]])
    assert np.array_equal(mesh.to_meshio(reorder=True).cells_dict[cell_type], gmsh_cells)


def test_gen_hollow_circle_order4_quads(tmp_path):
    # curved cells: det J > 0, and the area of the annulus 1 < r < 2 is 3 pi up to the error
    # of the degree-4 boundary, a relative error of 1.3e-8 here (3.2e-10 at chara_length 0.25,
    # and 2.7e-6 here with cells of order 3)
    mesh, path = _gmsh_quads(tmp_path, "gen_hollow_circle", 4)
    assert mesh.check_node_ordering() == {"quad25": 0}
    assert _quad_det_j(mesh, 4).min() > 0
    area = _Area.from_mesh(mesh, quadrature_order=10)(mesh.points).sum().item()
    assert area == pytest.approx(3 * np.pi, rel=1e-7)
    gmsh_cells = meshio.read(path).cells_dict["quad25"]
    assert np.array_equal(mesh.cells["quad25"][:, :4].numpy(), gmsh_cells[:, [0, 1, 3, 2]])
    assert np.array_equal(mesh.to_meshio(reorder=True).cells_dict["quad25"], gmsh_cells)


# ---------------------------------------------------------------------------
# valid curved cells load: the constructor does not judge the other nodes
# ---------------------------------------------------------------------------

def _bubble(cls, order):
    """The reference cell with its face and interior nodes moved, edge nodes fixed, det J > 0."""
    x = cls.get_basis(order, torch.float64).numpy().copy()
    u, v = x[:, 0].copy(), x[:, 1].copy()
    w = x[:, 2].copy() if x.shape[1] == 3 else None
    if cls is Triangle:
        x[:, 0] += 10 * u * v * (1 - u - v) ** 2                 # det J >= 1 - 40/81
    elif cls is Quadrilateral:
        x[:, 1] += 3.6 * u * (1 - u) * v * (1 - v)               # det J >= 0.1
    elif cls is Tetrahedron:
        x[:, 0] += 5 * v * w * (1 - v - w)                       # shears: det J = 1
    elif cls is Hexahedron:
        x[:, 2] += 5 * u * (1 - u) * v * (1 - v)
    elif cls is Prism:
        x[:, 0] += 5 * v * (1 - v) * w * (1 - w)
    return x


@pytest.mark.parametrize("element_type", ["triangle15", "triangle21", "quad16", "quad25",
                                          "quad121", "tetra20", "tetra35", "hexahedron27",
                                          "wedge18"])
def test_valid_curved_cells_load(tmp_path, element_type):
    # regression: a check of the face and interior nodes against positions predicted from
    # the vertices and edge nodes rejected valid cells like these
    cls, order = element_type2element(element_type), element_type2order[element_type]
    x = _bubble(cls, order)
    cells = np.arange(len(x))[None]
    mesh = Mesh(meshio.Mesh(x, [(element_type, cells)]))
    assert mesh.check_node_ordering(raise_on_error=False) == {element_type: 0}
    if order <= GMSH_READ[cls]:                                   # the same cell in Gmsh order
        gmsh_cells = cls.reorder(torch.from_numpy(cells), to_gmsh=True).numpy()
        back = Mesh(meshio.Mesh(x, [(element_type, gmsh_cells)]), reorder=True)
        assert np.array_equal(back.cells[element_type].numpy(), cells)
    else:                                                         # hexahedron27, wedge18: VTKHDF
        pytest.importorskip("h5py")
        path = str(tmp_path / "curved.vtkhdf")
        mesh.save(path)
        again = Mesh.read(path)
        assert again.check_node_ordering(raise_on_error=False) == {element_type: 0}
        assert torch.equal(again.points[again.cells[element_type]],
                           mesh.points[mesh.cells[element_type]])


def test_thin_float32_cell_loads():
    # regression: a straight P4 triangle 1e-10 high, in float32, was rejected
    x = (Triangle.get_basis(4, torch.float64).numpy() * [1.0, 1e-10]).astype(np.float32)
    mesh = Mesh(meshio.Mesh(x, [("triangle15", np.arange(15)[None])]))
    assert mesh.check_node_ordering(raise_on_error=False) == {"triangle15": 0}
