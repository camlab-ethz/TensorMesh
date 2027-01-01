"""The orders at which the shape functions of each element are accurate.

``Element.get_basis_fns`` inverts the Vandermonde matrix of the monomials at the nodes, and the
rounding errors of the result grow with the order. No shape functions are built above the limit
of the dtype they are computed in, listed in docs/source/example_gallery/basics.rst ("Accurate
orders"): ``get_basis_fns`` and ``get_basis_grad_fns`` raise ``ValueError`` instead. These tests
pin the table, the errors below the limits at the orders of the mesh types, the message, that the
limit is that of the dtype of the matrix whatever the dtype argument, the default dtype, the
device context and the caches, and that a high-order mesh is refused only where its shape
functions are evaluated: generating, writing, reading and converting it still work.
"""
import meshio
import pytest
import torch

from tensormesh import (FacetAssembler, Field, LaplaceElementAssembler, Mesh,
                        MixedElementAssembler, NodeAssembler)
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
        "where order 4 is accurate: build the assembler after mesh.double() and call it with "
        "float64 points or none, or pass dtype=torch.float64 to get_basis_fns or "
        "get_basis_grad_fns.")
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
def test_torch_dtypes_are_refused_whichever_dtype_comes_first(first):
    # with torch.dtype arguments, Quadrilateral 4 is built in float64 and refused in float32,
    # whichever dtype comes first, however often, and whether the arguments are positional or
    # keywords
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


# the names and the classes of tensor types, which Tensor.type and so get_basis_fns take, and the
# dtype each one gives (None: torch.Tensor gives the default dtype)
SPELLINGS = [("torch.FloatTensor", torch.float32), (torch.FloatTensor, torch.float32),
             ("torch.DoubleTensor", torch.float64), (torch.DoubleTensor, torch.float64),
             ("torch.HalfTensor", torch.float16), (torch.HalfTensor, torch.float16),
             ("torch.BFloat16Tensor", torch.bfloat16), (torch.BFloat16Tensor, torch.bfloat16),
             ("torch.ComplexFloatTensor", torch.complex64),
             ("torch.ComplexDoubleTensor", torch.complex128),
             ("torch.Tensor", None), (torch.Tensor, None)]
REAL_SPELLINGS = [(s, d) for s, d in SPELLINGS if d in (torch.float32, torch.float64, None)]


def _spelling_params(spellings):
    return [pytest.param(s, d, id=s if isinstance(s, str) else f"class-{s.__name__}")
            for s, d in spellings]


def _named(spelling):
    """How the message names a dtype argument that is not a torch.dtype."""
    return repr(spelling) if isinstance(spelling, str) else f"torch.{spelling.__name__}"


@pytest.mark.parametrize("spelling, dtype", _spelling_params(SPELLINGS))
def test_tensor_type_spellings_are_checked_as_their_dtype(spelling, dtype):
    dtype = dtype or torch.get_default_dtype()
    reference = torch.float64 if dtype in (torch.float64, torch.complex128) else torch.float32
    for cls in ORDERS:
        highest = LIMITS[cls][reference]
        if highest is None:
            continue
        for method in (cls.get_basis_fns, cls.get_basis_grad_fns):       # values and gradients
            with pytest.raises(ValueError) as error:
                method(highest + 1, spelling)
            message = str(error.value)
            assert (f"order {highest + 1} are not accurate in {dtype} (dtype={_named(spelling)})"
                    in message)
            assert f"the highest accurate order in {reference} is {highest}" in message


def _same_bits(a, b):
    """The same dtype, shape and bytes (torch.equal compares values, so it takes 0.0 for -0.0 and
    tensors of different dtypes for equal)."""
    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)))


def _assert_close(mine, theirs, rtol, cap=float("inf")):
    """The same dtype, shape and device, and no entry further from theirs than rtol times the
    largest magnitude of theirs, nor than cap."""
    atol = min(rtol * theirs.abs().max().item(), cap)
    torch.testing.assert_close(mine, theirs, rtol=0, atol=atol)


@pytest.mark.parametrize("spelling, dtype", _spelling_params(REAL_SPELLINGS))
def test_tensor_type_spellings_give_the_same_basis_at_accepted_orders(spelling, dtype):
    # at the highest accepted (or, without a limit, measured) order a spelling computes what its
    # dtype does, values and gradients. Each spelling, and the device argument that
    # get_basis_grad_fns passes on, is an entry of its own in the caches, so each inverts the
    # Vandermonde matrix again, and from order 3, where that is pinv, its SVD need not round the
    # same way twice: on CI a gradient that should be 0 came out -4.65e-13 for torch.DoubleTensor
    # and -5.58e-13 for torch.float64 (Tetrahedron, order 4). So the nodes and the exponents,
    # elementwise arithmetic on the same input, are compared bit for bit, and the rest within
    # rtol, 100 times the errors of the dtype's own table (_errors, at least 100 eps), which grow
    # with the order: the values at every node, the gradients at the first four nodes and the
    # coefficients of both. The values are also held within 2 * BOUND: two tables within BOUND of
    # the Kronecker delta, as test_accepted_orders_are_accurate asks, differ by at most that at
    # any node, so a table off by more than 3 * BOUND at a node cannot pass. Gradients and
    # coefficients have no such bound (those of recomputed tables differ by more than 2 * BOUND
    # in most cases here), so rtol alone holds them. With the last bits of the Vandermonde matrix
    # changed at random, in 300 draws per element and dtype, the tables moved by at most 0.37 of
    # what is allowed. A float64 table rounded through or built in float32, or with the basis
    # function of its last node scaled by 1.02, was off by at least 1000 times it; a float32
    # table rounded through float16 by 5 times it at Tetrahedron order 4, and one with all its
    # basis functions, or only that of its last node (at Tetrahedron 4 the interior one), scaled
    # by 1.02 by at least 3 times it.
    dtype = dtype or torch.get_default_dtype()
    for cls in (Line, Triangle, Quadrilateral, Tetrahedron, Hexahedron, Prism):
        order = LIMITS[cls][dtype] or max(ORDERS[cls])
        basis = cls.get_basis(order, dtype, CPU)
        assert _same_bits(cls.get_basis(order, spelling, CPU), basis)
        rtol = 100 * max(*_errors(cls, order, dtype), 100 * torch.finfo(dtype).eps)
        for method, nodes, cap in (
                (cls.get_basis_fns, basis, 2 * BOUND[dtype]),          # values at every node
                (cls.get_basis_grad_fns, basis[:4], float("inf"))):    # gradients at four
            mine, theirs = method(order, spelling), method(order, dtype)
            _assert_close(mine.map(nodes), theirs.map(nodes), rtol, cap)
            # the same polynomials: the exponents bit for bit, the coefficients within rtol
            a, b = mine.state_dict(), theirs.state_dict()
            assert a.keys() == b.keys() == {"_coef", "_exp"}
            assert _same_bits(a["_exp"], b["_exp"])
            _assert_close(a["_coef"], b["_coef"], rtol)


def test_complex_type_names_still_build_orders_1_and_2():
    for order in (1, 2):
        Quadrilateral.get_basis_fns(order, "torch.ComplexFloatTensor")
        Quadrilateral.get_basis_grad_fns(order, "torch.ComplexDoubleTensor")


def test_arguments_that_give_no_float_dtype_fail_as_before():
    # None (Tensor.type then returns a name), strings Tensor.type does not take and integer types
    # are not refused by the limits: the computation fails on them as it did before
    for method in (Quadrilateral.get_basis_fns, Quadrilateral.get_basis_grad_fns):
        with pytest.raises(AttributeError):
            method(10, None)
        for name in ("float32", "torch.float32"):
            with pytest.raises(ValueError, match=f"invalid type: '{name}'"):
                method(10, name)
        for integer in ("torch.LongTensor", torch.LongTensor):  # torch.linalg does not take them
            with pytest.raises(RuntimeError):
                method(10, integer)


def test_float64_advice_only_for_measured_orders():
    # lines and triangles have no float64 limit, but the survey of their errors stops at order 10:
    # the float32 error says order 10 is accurate in float64, and promises nothing above
    with pytest.raises(ValueError, match="compute in torch.float64, where order 10 is accurate"):
        Line.get_basis_fns(10, torch.float32)
    for cls, order in ((Line, 11), (Line, 14), (Triangle, 14)):
        with pytest.raises(ValueError) as error:
            cls.get_basis_fns(order, torch.float32)
        message = str(error.value)
        assert "is accurate:" not in message
        assert (f"compute in torch.float64 (build the assembler after mesh.double() and call it "
                f"with float64 points or none, or pass dtype=torch.float64 to get_basis_fns or "
                f"get_basis_grad_fns), where {cls.__name__} basis functions have no limit but "
                f"their errors were surveyed only up to order 10.") in message


# ---------------------------------------------------------------------------
# the limit is that of the dtype of the matrix that is inverted

ELEMENTS = (Line, Triangle, Quadrilateral, Tetrahedron, Hexahedron, Prism, Pyramid)


@pytest.fixture
def fresh_caches():
    """Empty the caches of the shape functions and of their inputs before and after the test, and
    restore the default dtype: the tests below fill these caches under other default dtypes."""
    default = torch.get_default_dtype()

    def clear():
        for cls in ELEMENTS:
            for method in (cls.get_basis, cls.get_polynomial, cls.get_basis_fns,
                           cls.get_basis_grad_fns):
                method.cache_clear()

    clear()
    yield
    torch.set_default_dtype(default)
    clear()


def _assert_built_where_accepted(cls, order, fns, gradients):
    """``fns`` was computed in a dtype that accepts ``order`` and is accurate in it: the Kronecker
    delta property for the values, gradients that sum to 0 over the basis functions."""
    dtypes = {buffer.dtype for buffer in fns.state_dict().values()}
    assert len(dtypes) == 1
    dtype = dtypes.pop()
    assert _accepted(cls, dtype, order), f"order {order} built in {dtype}"
    at_nodes = fns.map(cls.get_basis(order, torch.float64, CPU).to(dtype)).double()
    if gradients:                                          # [n_nodes, dim, n_basis]
        error = (at_nodes.sum(-1).abs().max() / at_nodes.abs().max()).item()
    else:
        error = (at_nodes - torch.eye(at_nodes.shape[-1], dtype=torch.float64)).abs().max().item()
    assert error <= BOUND[dtype], f"error {error:.2e} in {dtype}"


@pytest.mark.parametrize("warm", ["none", "nodes", "monomials", "both", "values", "gradients"])
@pytest.mark.parametrize("spelling", [torch.Tensor, "torch.Tensor"], ids=["class", "name"])
def test_no_inaccurate_build_whatever_the_default_dtype_and_the_caches(spelling, warm,
                                                                       fresh_caches):
    # torch.Tensor gives the default dtype, and the caches of get_basis and get_polynomial can
    # hold nodes or monomials computed under another default: fill them under float32 and call
    # under float64, or build the shape functions under float64 and call under float32. With
    # float32 nodes and monomials under a float64 default the call raises the limit's error, and
    # with only one of them cached it may fail on the mix of dtypes; every other call returns
    # shape functions computed in a dtype that accepts the order.
    cls, order = Quadrilateral, 4                         # accepted in float64, not in float32
    torch.set_default_dtype(torch.float32)
    if warm in ("nodes", "both"):
        cls.get_basis(order, spelling, CPU)
    if warm in ("monomials", "both"):
        cls.get_polynomial(order, spelling, CPU)
    if warm in ("values", "gradients"):
        torch.set_default_dtype(torch.float64)
        cls.get_basis_fns(order, spelling)
        if warm == "gradients":
            cls.get_basis_grad_fns(order, spelling)
        torch.set_default_dtype(torch.float32)
    else:
        torch.set_default_dtype(torch.float64)
    for method, gradients in ((cls.get_basis_fns, False), (cls.get_basis_grad_fns, True)):
        if warm == "both":
            with pytest.raises(ValueError) as error:
                method(order, spelling)
            assert (f"order 4 are not accurate in torch.float32 (dtype={_named(spelling)})"
                    in str(error.value))
            continue
        if warm in ("nodes", "monomials"):
            try:
                fns = method(order, spelling)
            except (ValueError, AssertionError):    # refused, or nodes and monomials of two dtypes
                continue
        else:                                       # cold under float64, or built in float64
            fns = method(order, spelling)
        _assert_built_where_accepted(cls, order, fns, gradients)


@pytest.mark.parametrize("spelling", ["torch.FloatTensor", torch.FloatTensor, "torch.Tensor",
                                      torch.Tensor], ids=["FloatTensor-name", "FloatTensor-class",
                                                          "Tensor-name", "Tensor-class"])
@pytest.mark.parametrize("cls, order", [(Quadrilateral, 4), (Line, 7)])
def test_no_inaccurate_build_inside_a_device_context(cls, order, spelling, fresh_caches):
    # inside torch.device("meta") the shape functions are refused as on the CPU: with the nodes
    # and monomials of the CPU cached they would be built on the CPU in float32. The default dtype
    # is set here (the fixture restores it), as torch.Tensor follows it
    torch.set_default_dtype(torch.float32)
    cls.get_basis(order, spelling, CPU)
    cls.get_polynomial(order, spelling, CPU)
    with torch.device("meta"):
        for method in (cls.get_basis_fns, cls.get_basis_grad_fns):       # values and gradients
            with pytest.raises(ValueError) as error:
                method(order, spelling, CPU)
            assert (f"order {order} are not accurate in torch.float32 (dtype={_named(spelling)})"
                    in str(error.value))


# ---------------------------------------------------------------------------
# meshes: only the evaluation of the shape functions is refused

class _Area(NodeAssembler):
    def forward(self, v):
        return v


class _Perimeter(FacetAssembler):
    def forward(self, v):
        return v


class _Mass(MixedElementAssembler):
    fields = [Field(trial="u", test="v", order=4)]

    def forward(self, u, v):
        return u * v


FLOAT32_ORDER4 = r"Quadrilateral basis functions of order 4 are not accurate in torch\.float32"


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
    u = mesh.points[:, 0] ** 2 * mesh.points[:, 1] ** 3                    # in the Q7 space
    energy = (u @ (K @ u)).item()                                          # integral of |grad u|^2
    # errors of 4e-8 on the machine the limits were measured on
    assert area == pytest.approx(1.0, rel=1e-6)
    assert energy == pytest.approx(4 / 21 + 9 / 25, rel=1e-6)


def test_order4_float32_quad_mesh_assembles_after_double(tmp_path):
    mesh, _ = _unit_square(tmp_path, 4)
    mesh.float()
    assert mesh.points.dtype == torch.float32
    assert mesh.check_node_ordering() == {"quad25": 0}
    # the element, node and facet assemblers build the shape functions at their first call, the
    # mixed assembler at construction
    for cls in (LaplaceElementAssembler, _Area, _Perimeter):
        assembler = cls.from_mesh(mesh)
        with pytest.raises(ValueError, match=FLOAT32_ORDER4 + r".*mesh\.double\(\)"):
            assembler(mesh.points)
    with pytest.raises(ValueError, match=FLOAT32_ORDER4):
        _Mass.from_mesh(mesh)
    mesh.double()
    area = _Area.from_mesh(mesh, quadrature_order=10)(mesh.points).sum().item()
    assert area == pytest.approx(1.0, rel=1e-10)
    LaplaceElementAssembler.from_mesh(mesh)(mesh.points)
    _Perimeter.from_mesh(mesh)(mesh.points)
    _Mass.from_mesh(mesh)()


def test_high_order_mesh_converts_without_the_shape_functions():
    # a single quad121 cell built from its nodes: building, checking and converting it to
    # meshio, in float32 too, do not touch the shape functions
    nodes = Quadrilateral.get_basis(10, torch.float64)
    for dtype in DTYPES:
        mesh = Mesh(meshio.Mesh(nodes.to(dtype).numpy(), [("quad121", [list(range(121))])]))
        assert mesh.check_node_ordering(raise_on_error=False) == {"quad121": 0}
        back = Mesh(mesh.to_meshio(reorder=True), reorder=True)
        assert torch.equal(back.cells["quad121"], mesh.cells["quad121"])


# ---------------------------------------------------------------------------
# assemblers: the limit applies to the dtype the shape functions are built in

def _dense(result):
    return result.to_dense() if hasattr(result, "to_dense") else result


def _relative(result, reference):
    result, reference = result.double(), reference.double()
    return ((result - reference).norm() / reference.norm()).item()


def test_a_cast_keeps_the_tables_built_in_float64(tmp_path):
    # an assembler that has built its tables in float64 keeps them when it is cast to float32,
    # and with its points unchanged, near the origin, its results stay accurate (relative
    # differences from float64 of 6e-8 to 4e-7 on the machine the limits were measured on, where
    # the float32 construction the limits refuse is off by 0.08 to 0.75)
    mesh, _ = _unit_square(tmp_path, 4)
    laplace = LaplaceElementAssembler.from_mesh(mesh, quadrature_order=10)
    area = _Area.from_mesh(mesh, quadrature_order=10)
    perimeter = _Perimeter.from_mesh(mesh, quadrature_order=6)
    mass = _Mass.from_mesh(mesh)                              # builds its tables here, in float64
    runs = [(laplace, {}), (area, {"batch_size": -1}), (perimeter, {}), (mass, {})]
    before = [_dense(assembler(**kwargs)) for assembler, kwargs in runs]
    for assembler, _ in runs:
        assembler.float()
    after = [_dense(assembler()) for assembler, _ in runs] + [_dense(mass(mesh.points.float()))]
    for result, reference in zip(after, before + before[-1:]):    # the mass twice: new points
        assert result.dtype == torch.float32
        assert _relative(result, reference) < 1e-5
    K, A, P, M, M_new = (result.double() for result in after)
    u = mesh.points[:, 0] ** 2 * mesh.points[:, 1] ** 3                    # in the Q4 space
    energy = (u @ (K @ u)).item()                                          # integral of |grad u|^2
    assert energy == pytest.approx(4 / 21 + 9 / 25, rel=1e-5)
    assert A.sum().item() == pytest.approx(1.0, rel=1e-5)
    assert P.sum().item() == pytest.approx(4.0, rel=1e-5)
    for each in (M, M_new):
        assert (u @ (each @ u)).item() == pytest.approx(1 / 35, rel=1e-5)   # integral of u^2


def test_a_cast_before_the_tables_are_built_raises(tmp_path):
    # the same assemblers cast before their first call build the tables in float32
    mesh, _ = _unit_square(tmp_path, 4)
    for cls in (LaplaceElementAssembler, _Area, _Perimeter):
        assembler = cls.from_mesh(mesh)
        assembler.float()
        with pytest.raises(ValueError, match=FLOAT32_ORDER4):
            assembler()
    # with new points the element assembler builds its tables again, now in float32
    laplace = LaplaceElementAssembler.from_mesh(mesh)
    laplace()
    laplace.float()
    with pytest.raises(ValueError, match=FLOAT32_ORDER4):
        laplace(mesh.points.float())


@pytest.mark.parametrize("case", ["grad", "new points"])
def test_a_cast_raises_where_the_geometry_is_computed_again(tmp_path, case):
    # the element, node and facet assemblers compute the geometry again at every call while the
    # points require grad, and when they are called with another points tensor, even one with
    # equal values: after the cast they build these tables in float32, which raises. The mixed
    # assembler built its shape functions in from_mesh and keeps them.
    mesh, _ = _unit_square(tmp_path, 4)
    if case == "grad":
        mesh.points.requires_grad_(True)
    laplace = LaplaceElementAssembler.from_mesh(mesh, quadrature_order=10)
    area = _Area.from_mesh(mesh, quadrature_order=10)
    perimeter = _Perimeter.from_mesh(mesh, quadrature_order=6)
    mass = _Mass.from_mesh(mesh)
    runs = [(laplace, {}), (area, {"batch_size": -1}), (perimeter, {}), (mass, {})]
    before = [_dense(assembler(**kwargs)).detach() for assembler, kwargs in runs]
    for assembler, _ in runs:
        assembler.float()
    # no points: those the assemblers hold, now float32; or the same values in a new tensor
    points = [] if case == "grad" else [mesh.points.float()]
    for assembler, kwargs in runs[:3]:
        with pytest.raises(ValueError, match=FLOAT32_ORDER4):
            assembler(*points, **kwargs)
    result = _dense(mass(*points)).detach()
    assert result.dtype == torch.float32
    assert _relative(result, before[-1]) < 1e-5


def test_float32_points_are_refused_after_mesh_double(tmp_path):
    # the element, node and facet assemblers build in the dtype of the points they are called
    # with: the mesh only gives the points used without arguments
    mesh, _ = _unit_square(tmp_path, 4)
    mesh.float()
    points = mesh.points
    mesh.double()
    assert points.dtype == torch.float32 and mesh.points.dtype == torch.float64
    for cls in (LaplaceElementAssembler, _Area, _Perimeter):
        with pytest.raises(ValueError, match=FLOAT32_ORDER4):
            cls.from_mesh(mesh)(points)
        assert _dense(cls.from_mesh(mesh)(mesh.points)).dtype == torch.float64
    # the mixed assembler has built its shape functions in from_mesh, in float64
    assert _dense(_Mass.from_mesh(mesh)(points)).dtype == torch.float32
