"""The orders at which the shape functions of each element are accurate.

``Element.get_basis_fns`` inverts the Vandermonde matrix of the monomials at the nodes, and the
rounding errors of the result grow with the order. Each element accepts, in each dtype, the
orders up to the limits listed in docs/source/example_gallery/basics.rst ("Accurate orders"), and
``get_basis_fns`` and ``get_basis_grad_fns`` raise ``ValueError`` above them. These tests pin the
table, the errors below the limits, the message, and that a high-order mesh is refused only where
its shape functions are evaluated: generating, writing, reading and converting it still work.
"""
import meshio
import pytest
import torch

from tensormesh import LaplaceElementAssembler, Mesh, NodeAssembler
from tensormesh.element import (Hexahedron, Line, Prism, Pyramid, Quadrilateral, Tetrahedron,
                                Triangle)

CPU = torch.device("cpu")

# the highest accurate order, in float64 and in float32, of the docs table (None: no limit)
LIMITS = {
    Line: {torch.float64: None, torch.float32: 6},
    Triangle: {torch.float64: None, torch.float32: 5},
    Quadrilateral: {torch.float64: 7, torch.float32: 3},
    Tetrahedron: {torch.float64: None, torch.float32: None},
    Hexahedron: {torch.float64: 5, torch.float32: 2},
    Prism: {torch.float64: 7, torch.float32: 3},
    Pyramid: {torch.float64: None, torch.float32: None},
}
# the orders of the mesh types of each element (element_type2order); Tetrahedron.get_basis has
# orders 1 to 4 only, so the grid below stops there and test_tetrahedron_has_no_limit covers the
# others
ORDERS = {Line: range(1, 11), Triangle: range(1, 11), Quadrilateral: range(1, 11),
          Tetrahedron: range(1, 5), Hexahedron: range(1, 10), Prism: range(1, 10),
          Pyramid: range(1, 3)}
# the bound the docs give for the errors at the accepted orders: the limits keep them within 1e-6
# in float64 and 1e-3 in float32 on the machine they were measured on, and recomputing with
# other rounding gave up to 4.6e-6 and 1.8e-3
BOUND = {torch.float64: 1e-5, torch.float32: 3e-3}
DTYPES = [torch.float64, torch.float32]


def _accepted(cls, dtype, order):
    highest = LIMITS[cls][dtype]
    return highest is None or order <= highest


def _cases(accepted):
    return [pytest.param(cls, dtype, order, id=f"{cls.__name__}-{str(dtype)[6:]}-{order}")
            for cls in ORDERS for dtype in DTYPES for order in ORDERS[cls]
            if _accepted(cls, dtype, order) == accepted]


def _errors(cls, order, dtype):
    """Kronecker delta error at the nodes and partition-of-unity error at the points of a
    quadrature rule (of degree 2p+2, p+3 for hexahedra and prisms), summed in float64."""
    nodes = cls.get_basis(order, dtype, CPU)
    quadrature_order = order + 3 if cls in (Hexahedron, Prism) else 2 * order + 2
    _, points = cls.get_quadrature(quadrature_order, dtype, CPU)
    fns = cls.get_basis_fns(order, dtype, CPU)
    at_nodes = fns.map(nodes).double()                                        # [nb, nb]
    kronecker = (at_nodes - torch.eye(len(nodes), dtype=torch.float64)).abs().max().item()
    unity = (fns.map(points).double().sum(-1) - 1).abs().max().item()
    return kronecker, unity


@pytest.mark.parametrize("cls, dtype, order", _cases(accepted=True))
def test_accepted_orders_are_accurate(cls, dtype, order):
    kronecker, unity = _errors(cls, order, dtype)
    assert kronecker <= BOUND[dtype], f"Kronecker delta error {kronecker:.2e}"
    assert unity <= BOUND[dtype], f"partition of unity error {unity:.2e}"
    grad_fns = cls.get_basis_grad_fns(order, dtype, CPU)
    assert grad_fns.map(cls.get_basis(order, dtype, CPU)).isfinite().all()


def _expected_message_parts(cls, dtype, order):
    highest = LIMITS[cls][dtype]
    return [f"{cls.__name__} basis functions", f"order {order}", str(dtype),
            f"the highest accurate order in {dtype} is {highest}", f"Use order {highest} or lower"]


@pytest.mark.parametrize("cls, dtype, order", _cases(accepted=False))
def test_higher_orders_raise(cls, dtype, order):
    for method in (cls.get_basis_fns, cls.get_basis_grad_fns):
        with pytest.raises(ValueError) as error:
            method(order, dtype, CPU)
        message = str(error.value)
        for part in _expected_message_parts(cls, dtype, order):
            assert part in message, f"{method.__name__}: {part!r} not in {message!r}"
        if dtype == torch.float64:
            assert "mesh.double()" not in message
        elif _accepted(cls, torch.float64, order):
            # float64 accepts the order: the message says so and how to get there
            assert f"compute in torch.float64, where order {order} is accurate" in message
            assert "mesh.double()" in message and "dtype=torch.float64" in message
        else:
            highest64 = LIMITS[cls][torch.float64]
            assert f"order {highest64} or lower in torch.float64" in message
            assert "mesh.double()" in message


def test_message():
    with pytest.raises(ValueError) as error:
        Quadrilateral.get_basis_fns(4, torch.float32)
    assert str(error.value) == (
        "Quadrilateral basis functions of order 4 are not accurate in torch.float32: the highest "
        "accurate order in torch.float32 is 3. Use order 3 or lower, or compute in torch.float64, "
        "where order 4 is accurate: call mesh.double() before assembling, or pass "
        "dtype=torch.float64.")
    with pytest.raises(ValueError) as error:
        Quadrilateral.get_basis_grad_fns(8, torch.float64)
    assert str(error.value) == (
        "Quadrilateral basis functions of order 8 are not accurate in torch.float64: the highest "
        "accurate order in torch.float64 is 7. Use order 7 or lower.")


def test_tetrahedron_has_no_limit():
    # the tetrahedral mesh types go up to order 10; get_basis has orders 1 to 4, and the order
    # check lets every order through
    for order in range(1, 11):
        for dtype in DTYPES:
            Tetrahedron._check_basis_order(order, dtype)


@pytest.mark.parametrize("first", [torch.float64, torch.float32])
def test_error_does_not_depend_on_earlier_calls(first):
    # Quadrilateral 4 is accurate in float64 and refused in float32, whichever dtype comes first,
    # however often, and whether the arguments are positional or keywords
    for _ in range(2):
        for dtype in (first, torch.float32 if first == torch.float64 else torch.float64):
            if dtype == torch.float64:
                Quadrilateral.get_basis_fns(4, dtype)
                Quadrilateral.get_basis_grad_fns(order=4, dtype=dtype)
            else:
                with pytest.raises(ValueError, match="order 4 are not accurate in torch.float32"):
                    Quadrilateral.get_basis_fns(4, dtype)
                with pytest.raises(ValueError, match="order 4 are not accurate in torch.float32"):
                    Quadrilateral.get_basis_fns(order=4, dtype=dtype, device=CPU)
                with pytest.raises(ValueError, match="order 4 are not accurate in torch.float32"):
                    Quadrilateral.get_basis_grad_fns(4, dtype)


def test_default_dtype_is_float32():
    with pytest.raises(ValueError, match="in torch.float32"):
        Hexahedron.get_basis_fns(3)
    Hexahedron.get_basis_fns(3, torch.float64)


@pytest.mark.parametrize("dtype, reference", [(torch.complex128, torch.float64),
                                              (torch.complex64, torch.float32),
                                              (torch.float16, torch.float32),
                                              (torch.bfloat16, torch.float32)])
def test_other_dtypes_follow_their_precision(dtype, reference):
    highest = LIMITS[Quadrilateral][reference]
    with pytest.raises(ValueError) as error:
        Quadrilateral.get_basis_fns(highest + 1, dtype)
    message = str(error.value)
    assert f"not accurate in {dtype}, which follows the limit of {reference}" in message
    assert f"the highest accurate order in {reference} is {highest}" in message
    if reference == torch.float32:                             # the shape functions are real
        assert "compute in torch.float64" in message and "mesh.double()" in message
    Quadrilateral._check_basis_order(highest, dtype)           # the order below passes the check


def test_integer_dtypes_are_not_checked():
    Quadrilateral._check_basis_order(10, torch.int64)


# ---------------------------------------------------------------------------
# meshes: only the evaluation of the shape functions is refused

class _Area(NodeAssembler):
    def forward(self, v):
        return v


def _unit_square(tmp_path, order):
    path = str(tmp_path / f"square_quad_{order}.msh")
    return Mesh.gen_rectangle(chara_length=0.5, order=order, element_type="quad",
                              cache_path=path), path


def test_order8_float64_quad_mesh_is_refused_at_assembly(tmp_path):
    mesh, path = _unit_square(tmp_path, 8)
    assert mesh.points.dtype == torch.float64
    assert mesh.check_node_ordering() == {"quad81": 0}
    # read the Gmsh file of the generator, write and read the mesh, convert it there and back
    copies = [Mesh.read(path, reorder=True)]
    written = str(tmp_path / "written.msh")
    mesh.save(written, file_format="gmsh")
    copies.append(Mesh.read(written))
    copies.append(Mesh(mesh.to_meshio(reorder=True), reorder=True))
    for copy in copies:
        assert torch.equal(copy.cells["quad81"], mesh.cells["quad81"])
        assert torch.equal(copy.points, mesh.points)
    with pytest.raises(ValueError) as expected:
        Quadrilateral.get_basis_fns(8, torch.float64)
    for each in [mesh] + copies:
        with pytest.raises(ValueError) as error:
            LaplaceElementAssembler.from_mesh(each)(each.points)
        assert str(error.value) == str(expected.value)
        with pytest.raises(ValueError) as error:
            _Area.from_mesh(each)(each.points)
        assert str(error.value) == str(expected.value)


def test_order7_float64_quad_mesh_assembles(tmp_path):
    mesh, _ = _unit_square(tmp_path, 7)
    area = _Area.from_mesh(mesh, quadrature_order=16)(mesh.points).sum().item()
    K = LaplaceElementAssembler.from_mesh(mesh, quadrature_order=16)(mesh.points)
    u = mesh.points[:, 0] ** 2 * mesh.points[:, 1] ** 3                       # in the Q7 space
    energy = (u @ (K @ u)).item()                                             # integral of |grad u|^2
    # errors of 4e-8 on the machine the limits were measured on
    assert area == pytest.approx(1.0, rel=1e-6)
    assert energy == pytest.approx(4 / 21 + 9 / 25, rel=1e-6)


def test_order4_float32_quad_mesh_assembles_after_double(tmp_path):
    mesh, _ = _unit_square(tmp_path, 4)
    mesh.float()
    assert mesh.points.dtype == torch.float32
    assert mesh.check_node_ordering() == {"quad25": 0}
    assembler = LaplaceElementAssembler.from_mesh(mesh)
    with pytest.raises(ValueError, match=r"order 4 are not accurate in torch\.float32.*mesh\.double\(\)"):
        assembler(mesh.points)
    with pytest.raises(ValueError, match=r"order 4 are not accurate in torch\.float32"):
        _Area.from_mesh(mesh)(mesh.points)
    mesh.double()
    area = _Area.from_mesh(mesh, quadrature_order=10)(mesh.points).sum().item()
    assert area == pytest.approx(1.0, rel=1e-10)
    LaplaceElementAssembler.from_mesh(mesh)(mesh.points)


def test_high_order_mesh_converts_without_the_shape_functions():
    # a single quad121 cell built from its nodes: building, checking and converting it to
    # meshio, in float32 too, do not touch the shape functions
    nodes = Quadrilateral.get_basis(10, torch.float64)
    for dtype in DTYPES:
        mesh = Mesh(meshio.Mesh(nodes.to(dtype).numpy(), [("quad121", [list(range(121))])]))
        assert mesh.check_node_ordering(raise_on_error=False) == {"quad121": 0}
        back = Mesh(mesh.to_meshio(reorder=True), reorder=True)
        assert torch.equal(back.cells["quad121"], mesh.cells["quad121"])
