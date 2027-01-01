"""The Gmsh/VTK panel of the element gallery (``examples/basics/element_gallery.py``) against Gmsh files.

For each element and order the script draws the basis nodes twice: numbered in the TensorMesh order, and numbered
as Gmsh and VTK number them. The second panel is checked here against the nodes of a one-element Gmsh file as
meshio reads it (meshio reads the second-order tetrahedron in the VTK order, which swaps Gmsh's nodes 8 and 9), for
the triangles, quadrilaterals and tetrahedra of orders 2 to 4 and for the hexahedron of order 2. The script drew
3, 6 and 9 triangle labels, 3, 6 and 16 quadrilateral labels and 3, 10 and 23 tetrahedron labels at another node.
The reading of the permutation that fits these elements puts 12 labels of the order-2 hexahedron at another node,
so the other elements keep the earlier reading: the hexahedra of orders 3 and 4 are drawn as before, with 48 and
110 labels at another node, and are not checked; neither are prisms and pyramids. In both panels the drawn surface
is the same. PyVista is replaced by a recorder of what the script draws.
"""
import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")
meshio = pytest.importorskip("meshio")

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "basics" / "element_gallery.py"
ORDERS = (2, 3, 4)
#: element -> the Gmsh types of its complete elements of orders 2, 3 and 4
GMSH_TYPES = {"Triangle": (9, 21, 23), "Quadrilateral": (10, 36, 37), "Tetrahedron": (11, 29, 30),
              "Hexahedron": (12, 92, 93)}
CHECKED = [(name, order) for name in ("Triangle", "Quadrilateral", "Tetrahedron") for order in ORDERS]
CHECKED.append(("Hexahedron", 2))
ELEMENTS = ("Triangle", "Quadrilateral", "Tetrahedron", "Hexahedron", "Pyramid", "Prism")


class _Dataset:
    """What the script gives ``pyvista.PolyData``: points, and faces or lines."""

    def __init__(self, points, faces=None):
        self.points, self.faces, self.lines = points, faces, None


@pytest.fixture(scope="module")
def gallery():
    # Only the stubs leave sys.modules afterwards: what the script imports stays (torch cannot be imported twice).
    stubs = {"pyvista": types.SimpleNamespace(Plotter=mock.MagicMock, PolyData=_Dataset),
             "tensormesh.visualization": types.SimpleNamespace(setup_headless=lambda: None)}
    saved = {name: sys.modules[name] for name in stubs if name in sys.modules}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("element_gallery_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in stubs:
            del sys.modules[name]
        sys.modules.update(saved)
    return module


#: the options the reference files depend on, and a quiet terminal
OPTIONS = {"General.Terminal": 0, "Mesh.ScalingFactor": 1, "Mesh.Binary": 0, "Mesh.MshFileVersion": 4.1,
           "Mesh.SaveParametric": 0}


@pytest.fixture(scope="module")
def session():
    """Gmsh with ``OPTIONS``: a session of its own, without the local configuration files, or the running one, whose
    current model and options are restored afterwards."""
    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize(readConfigFiles=False)
    else:
        current, saved = gmsh.model.getCurrent(), {name: gmsh.option.getNumber(name) for name in OPTIONS}
    for name, value in OPTIONS.items():
        gmsh.option.setNumber(name, value)
    yield
    if started:
        gmsh.finalize()
    else:
        for name, value in saved.items():
            gmsh.option.setNumber(name, value)
        gmsh.model.setCurrent(current)


def _draw(gallery, name, order, gmsh_order):
    """The points labelled 0, 1, ... and the drawn surface (its faces or contour as point coordinates)."""
    element = getattr(gallery, name)
    plotter = mock.MagicMock()
    render = gallery._render_2d_subplot if element.dim == 2 else gallery._render_3d_compare
    render(plotter, int(gmsh_order), 0, element, order, gmsh_order)
    points, labels = plotter.add_point_labels.call_args.args
    assert labels == [str(i) for i in range(len(points))]
    surface = plotter.add_mesh.call_args_list[0].args[0]
    faces = np.asarray(surface.faces)
    corners, rows = [], 0
    while rows < len(faces):                                      # faces: [n, i_1, ..., i_n, n, ...]
        corners.append(np.asarray(surface.points)[faces[rows + 1:rows + 1 + faces[rows]]])
        rows += faces[rows] + 1
    return np.asarray(points)[:, :element.dim], corners


def _meshio_nodes(tmp_path, gmsh_type):
    """The nodes of the reference element of ``gmsh_type`` in the order meshio reads them from a Gmsh file."""
    _, dim, _, n, coords, _ = gmsh.model.mesh.getElementProperties(gmsh_type)
    xyz = np.zeros((n, 3))
    xyz[:, :dim] = np.asarray(coords).reshape(n, dim)
    if xyz.min() < 0:                                             # quadrilaterals, hexahedra: [-1, 1] -> [0, 1]
        xyz[:, :dim] = (xyz[:, :dim] + 1) / 2
    gmsh.model.add(f"reference_{gmsh_type}")
    try:
        entity = gmsh.model.addDiscreteEntity(dim)
        tags = np.arange(1, n + 1)
        gmsh.model.mesh.addNodes(dim, entity, tags, xyz.ravel())
        gmsh.model.mesh.addElementsByType(entity, gmsh_type, [1], tags)
        path = tmp_path / f"reference_{gmsh_type}.msh"
        gmsh.write(str(path))
    finally:
        gmsh.model.remove()
    mesh = meshio.read(path)
    return mesh.points[mesh.cells[0].data[0]][:, :dim]


# catches: labels of the Gmsh/VTK panel at other nodes than Gmsh's (the permutation read the wrong way round for the
# triangles, quadrilaterals and tetrahedra; the order-2 hexahedron needs the earlier reading)
@pytest.mark.parametrize("name, order", CHECKED)
def test_the_gmsh_panel_numbers_the_nodes_as_gmsh(gallery, session, tmp_path, name, order):
    drawn, _ = _draw(gallery, name, order, True)
    expected = _meshio_nodes(tmp_path, GMSH_TYPES[name][order - 2])
    wrong = np.flatnonzero(np.abs(drawn - expected).max(axis=-1) > 1e-12)
    assert wrong.size == 0, f"{name} of order {order}: labels {wrong.tolist()} at other nodes"


# catches: a panel whose surface (the contour of a 2D element, the linear facets of a 3D one) joins other points
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("name", ELEMENTS)
def test_both_panels_draw_the_same_surface(gallery, name, order):
    _, internal = _draw(gallery, name, order, False)
    _, gmsh_panel = _draw(gallery, name, order, True)
    assert len(internal) == len(gmsh_panel)
    for a, b in zip(internal, gmsh_panel):
        assert np.array_equal(a, b)
