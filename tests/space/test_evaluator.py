"""Tests of ``SpaceEvaluator`` and ``FunctionSpace.tabulate``.

Specification: the first half of section 3.4 (evaluators), the ``tabulate`` contract of 3.3
and the maps of 3.2 of the foundation design (draft 5); from section 6 tests 8, 6b
(evaluation part), 15, 16, 17 and 18 (evaluator parts) and 19, plus the defaults and error
cases of 3.4. Every expected value comes from ``_reference.py`` (my own geometry, mapped
reference bases, quadrature) or, where the specification asks for it (test 15), from
TensorMesh's existing ``Transformation``.

Skipped as a whole while ``tensormesh.space`` does not exist.
"""
import meshio
import pytest
import torch

from tensormesh import Mesh
from tensormesh.element import Transformation, element_type2order

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space
space = R.space

EVAL_CASES = [
    ("tri", "Lagrange", 1), ("tri", "Lagrange", 3), ("tri", "DG", 0), ("tri", "DG", 2),
    ("tri", "N1curl", 1), ("tri", "RT", 1),
    ("tri6c", "Lagrange", 1), ("tri6c", "Lagrange", 2), ("tri6c", "Lagrange", 3), ("tri6c", "DG", 1),
    ("tri6c", "N1curl", 1), ("tri6c", "RT", 1), ("gen-tri6c", "N1curl", 1), ("gen-tri6c", "RT", 1),
    ("tet", "Lagrange", 2), ("tet", "DG", 1), ("tet", "N1curl", 1), ("tet", "RT", 1),
    ("tet10c", "Lagrange", 1), ("tet10c", "Lagrange", 2), ("tet10c", "DG", 2), ("tet10c", "N1curl", 1),
    ("tet10c", "RT", 1), ("gen-tet", "Lagrange", 2), ("gen-tet10c", "N1curl", 1), ("gen-tet10c", "RT", 1),
]


def deriv(ev, V, u):
    return getattr(ev, V.derivative)(u)


def quadrature(D, order):
    return R.cell_class(D).get_quadrature(order, DT)


# ======================================================================================
# geometry, tabulate
# ======================================================================================
# catches: evaluator points / weights that are not F_K(xi_q) and w_q |det J_K| of
# Element.get_quadrature(order) -- straight-chord geometry on curved cells, quadrature taken
# in float32, a sorted-frame family evaluated at sigma(xi_q) instead of xi_q, a default
# quadrature order other than max(2, 2 k), raised past rules with a negative weight (5 for k = 2 on
# tetrahedra)
@pytest.mark.parametrize("name, family, degree", EVAL_CASES)
def test_evaluator_points_and_weights_are_the_mesh_geometry(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    geom = R.Geometry(mesh)
    for order in (1, 2, 4):
        ev = V.evaluator(quadrature_order=order)
        w, q = quadrature(D, order)
        x, J = geom.map(q)
        assert ev.x.dtype == DT and tuple(ev.x.shape) == (geom.n_cell, q.shape[0], D)
        close(ev.x, x, what="ev.x, order %d" % order)
        close(ev.JxW, w * torch.linalg.det(J).abs(), what="ev.JxW, order %d" % order)
    ev = V.evaluator()
    order = R.default_order(D, degree)
    assert ev.quadrature_order == order and order == (5 if (D, degree) == (3, 2) else max(2, 2 * degree))
    w, q = quadrature(D, order)
    assert bool((w > 0).all())
    close(ev.x, geom.map(q)[0], what="default quadrature order")


# catches: tables at the wrong reference point (sigma(xi) or xi instead of
# sigma^{-1}(xi)), a missing D sigma, the transposed Jacobian (the fixtures are sheared and
# rotated), |det| instead of the signed det in the Piola maps, straight Jacobians on curved
# cells, the outward-normal RT convention, a wrong derivative shape; the cells argument
# (None, slices, an index tensor with repeats); ref points of another real dtype
@pytest.mark.parametrize("name, family, degree", EVAL_CASES)
def test_tabulate_is_the_mapped_reference_basis(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    E = mesh.entities.n_cell
    V = space(name, family, degree)
    der = V.derivative
    xi = R.random_ref_points(D, 5, seed=61)
    ref = R.reference_tabulate(mesh, family, degree, xi)
    tab = V.tabulate(xi)
    assert set(tab) == {"value", der}
    nb = V.nb
    assert tuple(tab["value"].shape) == (E, 5, nb) + R.value_shape(family, D)
    assert tuple(tab[der].shape) == (E, 5, nb) + R.derivative_shape(family, D)
    assert tab["value"].dtype == DT and tab[der].dtype == DT
    close(tab["value"], ref["value"], what="tabulate value")
    close(tab[der], ref[der], what="tabulate %s" % der)
    for cells in (slice(1, 6), slice(None, None, 4), torch.tensor([3, 0, 3, E - 1])):
        part = V.tabulate(xi, cells)
        for key in ("value", der):
            close(part[key], ref[key][cells], what="tabulate %s, cells %s" % (key, cells))
    tab32 = V.tabulate(xi.float())
    assert tab32["value"].dtype == DT, "the result has the dtype of mesh.points"
    ref32 = R.reference_tabulate(mesh, family, degree, xi.float().double())
    close(tab32["value"], ref32["value"], what="tabulate of float32 reference points")


# catches: tabulate that caches the geometry of the points the space was built with instead
# of using the current mesh.points (changed in place, or replaced)
@pytest.mark.parametrize("name, family", [("tri6c", "N1curl"), ("tet10c", "RT"), ("tet", "Lagrange")])
def test_tabulate_follows_the_current_mesh_points(name, family):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=1)
    D = mesh.entities.dim
    der = R.derivative_name(family)
    xi = R.random_ref_points(D, 4, seed=62)
    V.tabulate(xi)
    gen = torch.Generator().manual_seed(63)
    with torch.no_grad():
        mesh.points.add_(0.02 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
    ref = R.reference_tabulate(mesh, family, 1, xi)
    tab = V.tabulate(xi)
    close(tab["value"], ref["value"], what="after an in-place change")
    close(tab[der], ref[der], what="after an in-place change")
    mesh.points = mesh.points.detach().clone() + 0.02 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    ref = R.reference_tabulate(mesh, family, 1, xi)
    close(V.tabulate(xi)["value"], ref["value"], what="after replacing mesh.points")


# ======================================================================================
# test 8: the lowest-order spaces reproduce their fields; test 6b: exact interpolants
# ======================================================================================
# catches (test 8): a wrong reference point of the sorted-frame value tables (the derivative
# tables of the lowest order are constant and hide it, hence non-constant fields), the
# transposed Jacobian, the unsigned determinant, the 2-D curl sign
@pytest.mark.parametrize("name", R.STRAIGHT_2D + R.STRAIGHT_3D)
@pytest.mark.parametrize("order", [2, 3])
def test_n1curl_interpolation_reproduces_its_space(name, order):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "N1curl", 1)
    ev = V.evaluator(quadrature_order=order)
    gen = torch.Generator().manual_seed(71)
    a = torch.randn(D, generator=gen, dtype=DT)
    b = torch.randn(3 if D == 3 else 1, generator=gen, dtype=DT)

    def g(x):
        if D == 3:
            return a.to(x.dtype) + torch.linalg.cross(b.to(x.dtype).expand_as(x), x)
        return a.to(x.dtype) + b.to(x.dtype) * torch.stack([-x[:, 1], x[:, 0]], -1)
    u = V.interpolate(g)
    x, _ = R.Geometry(mesh).map(quadrature(D, order)[1])
    close(ev.value(u), g(x.reshape(-1, D)).reshape(x.shape), what="N1curl value of a + b x x")
    curl = ev.curl(u)
    expected = (2 * b).expand(x.shape) if D == 3 else (2 * b).expand(x.shape[:2])
    close(curl, expected, what="N1curl curl = 2b")


# catches (test 8): RT value tables at the wrong reference point, the outward-normal sign,
# |det| instead of det J~, the transposed Jacobian in the contravariant map
@pytest.mark.parametrize("name", R.STRAIGHT_2D + R.STRAIGHT_3D)
@pytest.mark.parametrize("order", [2, 3])
def test_rt_interpolation_reproduces_its_space(name, order):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "RT", 1)
    ev = V.evaluator(quadrature_order=order)
    gen = torch.Generator().manual_seed(72)
    a = torch.randn(D, generator=gen, dtype=DT)
    c = float(torch.randn(1, generator=gen, dtype=DT))

    def g(x):
        return a.to(x.dtype) + c * x
    u = V.interpolate(g)
    x, _ = R.Geometry(mesh).map(quadrature(D, order)[1])
    close(ev.value(u), g(x.reshape(-1, D)).reshape(x.shape), what="RT value of a + c x")
    close(ev.div(u), torch.full(x.shape[:2], D * c, dtype=DT), what="RT div = D c")


# catches (test 6b): Lagrange of a degree other than the mesh order (lagrange_dofmap: P2 on
# tetrahedra, P3 on triangles) and DG of degrees 1 and 2 whose interpolants of polynomials of
# that degree are not exact in ev.value and ev.grad
@pytest.mark.parametrize("name, family, degree", [
    ("tri", "Lagrange", 2), ("tri", "Lagrange", 3), ("gen-tri", "Lagrange", 3), ("tri10", "Lagrange", 3),
    ("tet", "Lagrange", 2), ("gen-tet", "Lagrange", 2), ("tet", "Lagrange", 1),
    ("tri", "DG", 1), ("tri", "DG", 2), ("gen-tri", "DG", 2), ("tet", "DG", 1), ("tet", "DG", 2)])
def test_lagrange_and_dg_interpolants_are_exact(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    ev = V.evaluator(quadrature_order=3)
    p = R.Polynomial(D, degree, seed=73 + degree)
    u = V.interpolate(p)
    x, _ = R.Geometry(mesh).map(quadrature(D, 3)[1])
    close(ev.value(u), p(x.reshape(-1, D)).reshape(x.shape[:2]), what="interpolant value")
    close(ev.grad(u), p.grad(x.reshape(-1, D)).reshape(x.shape), what="interpolant gradient")


# ======================================================================================
# test 15: Lagrange against Transformation, DG0, missing derivatives
# ======================================================================================
# catches: mesh-order Lagrange evaluation that does not reproduce Transformation (shape_val,
# shape_grad, JxW) point by point -- other quadrature rule, float32 tables, untransposed J
@pytest.mark.parametrize("name", ["tri", "tri6c", "tri10", "gen-tri6c", "tri-orphan", "tet", "tet10c", "gen-tet10c"])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_mesh_order_lagrange_reproduces_transformation(name, order):
    mesh = R.fixture(name)
    et = mesh.default_element_type
    V = space(name, "Lagrange", element_type2order[et])
    ev = V.evaluator(quadrature_order=order)
    T = Transformation(mesh.points, mesh.cells[et], et, quadrature_order=order)
    cells = mesh.cells[et]
    close(ev.x, torch.einsum("qn,end->eqd", T.shape_val, mesh.points[cells]), what="x")
    close(ev.JxW, T.JxW, what="JxW")
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(81), dtype=DT)
    close(ev.value(u), torch.einsum("qn,en->eq", T.shape_val, u[cells]), what="value")
    close(ev.grad(u), torch.einsum("eqnd,en->eqd", T.shape_grad, u[cells]), what="grad")
    b = ev.basis()
    close(b["value"], T.shape_val[None].expand(cells.shape[0], -1, -1), what="basis value")
    close(b["grad"], T.shape_grad, what="basis grad")


# catches: DG0 that does not reproduce the cell volumes (straight and curved) or has a
# non-zero gradient
@pytest.mark.parametrize("name", ["tri", "tri6c", "gen-tri6c", "tet", "tet10c", "gen-tet10c"])
def test_dg0_reproduces_cell_volumes_and_has_zero_gradient(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, "DG", 0)
    ev = V.evaluator(quadrature_order=3)
    b = ev.basis()
    close((b["value"][..., 0] * ev.JxW).sum(1), R.cell_volumes(mesh), what="cell volumes")
    close(b["grad"], torch.zeros_like(b["grad"]), what="DG0 basis gradient")
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(82), dtype=DT)
    Q = ev.JxW.shape[1]
    close(ev.value(u), u[:, None].expand(-1, Q), what="DG0 value")
    close(ev.grad(u), torch.zeros(V.n_dofs, Q, D, dtype=DT), what="DG0 gradient")


# catches: a derivative the family does not have that does not raise ValueError, or the
# one it has that is missing
@pytest.mark.parametrize("name", ["tri", "tet"])
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("DG", 0), ("N1curl", 1), ("RT", 1)])
def test_only_the_family_derivative_exists(name, family, degree):
    V = space(name, family, degree)
    ev = V.evaluator()
    u = torch.zeros(V.n_dofs, dtype=DT)
    assert V.derivative == R.derivative_name(family)
    for der in ("grad", "curl", "div"):
        if der == V.derivative:
            getattr(ev, der)(u)
        else:
            with pytest.raises(ValueError):
                getattr(ev, der)(u)


# ======================================================================================
# test 16: basis, slicing, contraction, tabulate at the quadrature points
# ======================================================================================
# catches: ev.basis(index) that ignores or mis-slices index (cell_perm not sliced with the
# cells), wrong keys or shapes, ev.value / derivative that are not the contraction of the
# basis with u[cell_dofs], V.tabulate that disagrees with ev.basis at the quadrature points
@pytest.mark.parametrize("name, family, degree", [
    ("tri6c", "N1curl", 1), ("tri6c", "RT", 1), ("tri6c", "Lagrange", 2), ("tri", "DG", 1),
    ("tet10c", "N1curl", 1), ("tet10c", "RT", 1), ("tet10c", "Lagrange", 1), ("tet", "DG", 2), ("tet", "Lagrange", 2)])
def test_basis_slicing_and_contraction(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    E = mesh.entities.n_cell
    V = space(name, family, degree)
    der = V.derivative
    ev = V.evaluator(quadrature_order=2)
    full = ev.basis()
    assert set(full) == {"value", der}
    Q = ev.JxW.shape[1]
    assert tuple(full["value"].shape) == (E, Q, V.nb) + R.value_shape(family, D)
    assert tuple(full[der].shape) == (E, Q, V.nb) + R.derivative_shape(family, D)
    w, q = quadrature(D, 2)
    tab = V.tabulate(q)
    for index in (None, slice(2, 7), slice(None, None, 3), torch.tensor([5, 0, 3, 3, E - 1])):
        part = ev.basis(index)
        sel = slice(None) if index is None else index
        for key in ("value", der):
            close(part[key], full[key][sel], what="basis(%s)[%s]" % (index, key))
            close(V.tabulate(q, None if index is None else index)[key], full[key][sel],
                  what="tabulate at the quadrature points, cells %s" % (index,))
            close(tab[key][sel], full[key][sel], what="tabulate(q)")
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(91), dtype=DT)
    coeff = u[V.cell_dofs]
    close(ev.value(u), torch.einsum("eqn...,en->eq...", full["value"], coeff), what="value = basis . u")
    close(deriv(ev, V, u), torch.einsum("eqn...,en->eq...", full[der], coeff), what="derivative = basis . u")


# ======================================================================================
# test 17: batches and complex DOF vectors
# ======================================================================================
# catches: leading batch dimensions mishandled (wrong broadcasting against the cells, only
# one batch dimension supported), complex u whose imaginary part is dropped or mixed
@pytest.mark.parametrize("name, family, degree", [
    ("tri6c", "N1curl", 1), ("tri", "RT", 1), ("tri6c", "Lagrange", 2), ("tet10c", "N1curl", 1),
    ("tet10c", "RT", 1), ("tet", "DG", 1)])
def test_batched_and_complex_dofs(name, family, degree):
    V = space(name, family, degree)
    ev = V.evaluator()
    gen = torch.Generator().manual_seed(101)
    u = torch.randn(2, 3, V.n_dofs, generator=gen, dtype=DT)
    val, der = ev.value(u), deriv(ev, V, u)
    one_val, one_der = ev.value(u[1, 2]), deriv(ev, V, u[1, 2])
    assert tuple(val.shape) == (2, 3) + tuple(one_val.shape)
    assert tuple(der.shape) == (2, 3) + tuple(one_der.shape)
    for i in range(2):
        for j in range(3):
            close(val[i, j], ev.value(u[i, j]), what="batched value [%d, %d]" % (i, j))
            close(der[i, j], deriv(ev, V, u[i, j]), what="batched derivative [%d, %d]" % (i, j))
    uc = u[0, 0] + 1j * u[1, 1]
    vc = ev.value(uc)
    assert vc.dtype == torch.complex128
    close(vc, ev.value(u[0, 0]) + 1j * ev.value(u[1, 1]), what="complex value")
    close(deriv(ev, V, uc), deriv(ev, V, u[0, 0]) + 1j * deriv(ev, V, u[1, 1]), what="complex derivative")
    ub = u[0] + 1j * u[1]
    close(ev.value(ub), ev.value(u[0]) + 1j * ev.value(u[1]), what="batched complex value")


# ======================================================================================
# test 18: derivatives with respect to u and to the points
# ======================================================================================
FD_CASES = [(n, f) for n in ("small-tri", "small-tri6c", "small-tet", "small-tet10c") for f in ("N1curl", "RT")]


def _loss_factory(ev, V, u0, gen):
    Wv = torch.randn(ev.value(u0).shape, generator=gen, dtype=DT)
    Wd = torch.randn(deriv(ev, V, u0).shape, generator=gen, dtype=DT)
    Wj = torch.randn(ev.JxW.shape, generator=gen, dtype=DT)

    def loss(u, p):
        ev.update_points(p)
        return (Wv * ev.value(u)).sum() + (Wd * deriv(ev, V, u)).sum() + (Wj * ev.JxW).sum()
    return loss


# catches (test 18): wrong or missing derivatives with respect to the points (geometry
# cached across update_points, detached Jacobians or determinants, Piola factors without
# autograd) and with respect to u, compared with central differences along random directions
@pytest.mark.parametrize("name, family", FD_CASES)
def test_gradients_match_finite_differences(name, family):
    mesh = R.fixture(name)
    V = space(name, family, 1)
    ev = V.evaluator()
    gen = torch.Generator().manual_seed(111)
    p0 = mesh.points.detach().clone().to(DT)
    u0 = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    loss = _loss_factory(ev, V, u0, gen)
    p = p0.clone().requires_grad_(True)
    u = u0.clone().requires_grad_(True)
    L0 = loss(u, p)
    gp, gu = torch.autograd.grad(L0, (p, u))
    h = 1e-6
    for _ in range(3):
        dp = torch.randn(p0.shape, generator=gen, dtype=DT)
        du = torch.randn(u0.shape, generator=gen, dtype=DT)
        with torch.no_grad():
            fd_p = (loss(u0, p0 + h * dp) - loss(u0, p0 - h * dp)) / (2 * h)
            fd_u = (loss(u0 + h * du, p0) - loss(u0 - h * du, p0)) / (2 * h)
        for fd, ad, what in ((fd_p, (gp * dp).sum(), "points"), (fd_u, (gu * du).sum(), "u")):
            tol = 1e-6 * max(abs(float(fd)), abs(float(ad))) + 1e-7 * (abs(float(L0)) + 1)
            assert abs(float(fd) - float(ad)) <= tol, "d/d%s: autograd %.12e, finite differences %.12e" % (what, ad, fd)


# catches (test 18): geometry cached while the points require grad, so that a second
# backward through a new expression fails ("backward through the graph a second time") or
# gives other gradients
@pytest.mark.parametrize("name, family", FD_CASES)
def test_second_backward_with_points_that_require_grad(name, family):
    mesh = R.fixture(name)
    V = space(name, family, 1)
    ev = V.evaluator()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(112), dtype=DT)
    p = mesh.points.detach().clone().requires_grad_(True)
    ev.update_points(p)

    def loss():
        return (ev.value(u) ** 2).sum() + (deriv(ev, V, u) ** 2).sum() + ev.JxW.sum() + ev.x.sum()
    loss().backward()
    first = p.grad.clone()
    p.grad = None
    loss().backward()
    close(p.grad, first, what="second backward")


# catches (test 18): update_points with points that do not require grad leaving the
# geometry or the values of the old points (stale caches); the result must equal an
# evaluator built from scratch on a mesh with those points
@pytest.mark.parametrize("name, family", FD_CASES)
def test_update_points_changes_the_results(name, family):
    mesh = R.fixture(name)
    V = space(name, family, 1)
    ev = V.evaluator()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(113), dtype=DT)
    before = ev.value(u).clone()
    new = mesh.points.detach().clone() + 0.02 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(114), dtype=DT)
    ev.update_points(new)
    moved = Mesh(meshio.Mesh(points=new.numpy(), cells=[(k, v.numpy()) for k, v in mesh.cells.items()]))
    ev2 = api("FunctionSpace")(moved, family=family, degree=1).evaluator()
    close(ev.x, ev2.x, what="x after update_points")
    close(ev.JxW, ev2.JxW, what="JxW after update_points")
    close(ev.value(u), ev2.value(u), what="value after update_points")
    close(deriv(ev, V, u), deriv(ev2, V, u), what="derivative after update_points")
    assert float((ev.value(u) - before).abs().max()) > 1e-6, "update_points did not change the results"


# ======================================================================================
# test 19: precision and dtype
# ======================================================================================
PRECISION_CASES = [("small-tri6c", "N1curl", 1), ("small-tri6c", "RT", 1), ("small-tri6c", "Lagrange", 2),
                   ("small-tet10c", "N1curl", 1), ("small-tet10c", "RT", 1), ("small-tet10c", "DG", 2),
                   ("small-tet10c", "Lagrange", 1)]


# catches (test 19): reference tables kept as module buffers (or rebuilt from the points
# dtype) that a float32 round trip truncates, and float32 geometry or tables cached before the
# round trip and widened instead of recomputed: after ev.float() (geometry, a derivative and
# the basis read, hence cached, in float32); ev.double(); ev.update_points(points64)
# everything agrees with a float64-only evaluator to round-off; .float() gives float32 results
@pytest.mark.parametrize("name, family, degree", PRECISION_CASES)
def test_float_round_trip_keeps_float64_precision(name, family, degree):
    mesh = R.fixture(name)
    V = space(name, family, degree)
    ev64, ev = V.evaluator(), V.evaluator()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(121), dtype=DT)
    ev.float()
    assert ev.x.dtype == torch.float32 and ev.JxW.dtype == torch.float32
    assert deriv(ev, V, u.float()).dtype == torch.float32 and ev.value(u.float()).dtype == torch.float32
    assert all(t.dtype == torch.float32 for t in ev.basis().values())
    ev.double()
    ev.update_points(mesh.points.detach().clone())
    tight = dict(rtol=1e-13, atol=1e-13)
    close(ev.x, ev64.x, what="x", **tight)
    close(ev.JxW, ev64.JxW, what="JxW", **tight)
    close(ev.value(u), ev64.value(u), what="value", **tight)
    close(deriv(ev, V, u), deriv(ev64, V, u), what="derivative", **tight)
    b, b64 = ev.basis(), ev64.basis()
    for key in b64:
        close(b[key], b64[key], what="basis %s" % key, **tight)


# catches (test 19): a complex cast of the evaluator that makes the geometry complex (or
# breaks the evaluation of complex u)
@pytest.mark.parametrize("name, family, degree", PRECISION_CASES)
def test_complex_cast_keeps_the_geometry_real(name, family, degree):
    V = space(name, family, degree)
    ev64, ev = V.evaluator(), V.evaluator()
    ev.to(torch.complex128)
    assert not ev.x.is_complex() and not ev.JxW.is_complex()
    assert ev.x.dtype == DT and ev.JxW.dtype == DT
    close(ev.x, ev64.x, what="x")
    gen = torch.Generator().manual_seed(122)
    uc = torch.randn(V.n_dofs, generator=gen, dtype=DT) + 1j * torch.randn(V.n_dofs, generator=gen, dtype=DT)
    close(ev.value(uc), ev64.value(uc), what="complex value after the cast")
    close(deriv(ev, V, uc), deriv(ev64, V, uc), what="complex derivative after the cast")


# catches (3.4): u of another dtype not promoted with the evaluator's (float32 u on a float64
# evaluator truncating the result, complex64 u giving complex64, float64 u on a float32
# evaluator giving float32)
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet10c", "Lagrange", 2)])
def test_dtype_of_u_is_promoted_with_the_evaluator(name, family, degree):
    V = space(name, family, degree)
    ev = V.evaluator()
    gen = torch.Generator().manual_seed(123)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    u32 = u.float()
    for f in (ev.value, lambda v: deriv(ev, V, v)):
        assert f(u32).dtype == DT
        close(f(u32), f(u32.double()), what="float32 u on a float64 evaluator")
        uc = (u + 1j * u.flip(0)).to(torch.complex64)
        assert f(uc).dtype == torch.complex128
        close(f(uc), f(uc.to(torch.complex128)), what="complex64 u on a float64 evaluator")
    ev32 = V.evaluator()
    ev32.float()
    assert ev32.value(u).dtype == DT and deriv(ev32, V, u).dtype == DT
    assert ev32.value(u32).dtype == torch.float32
    close(ev32.value(u), ev.value(u), rtol=1e-4, atol=1e-4, what="float32 evaluator, float64 u")


# ======================================================================================
# error cases of 3.4, tabulate on float32 meshes
# ======================================================================================
# catches (3.4): out-of-range indices of basis / tabulate accepted or wrapped around
# (negative ones included: IndexError), boolean or floating indices accepted as masks or
# truncated (TypeError)
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "Lagrange", 2),
                                                  ("tri6c", "DG", 1)])
def test_index_errors_of_basis_and_tabulate(name, family, degree):
    mesh = R.fixture(name)
    E, D = mesh.entities.n_cell, mesh.entities.dim
    V = space(name, family, degree)
    ev = V.evaluator()
    xi = R.random_ref_points(D, 2, seed=124)
    for bad in ([E], [0, -1], [-E - 1], [3, E + 10]):
        with pytest.raises(IndexError):
            ev.basis(torch.tensor(bad, dtype=torch.long))
        with pytest.raises(IndexError):
            V.tabulate(xi, torch.tensor(bad, dtype=torch.long))
    for bad in (torch.ones(E, dtype=torch.bool), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0], dtype=DT)):
        with pytest.raises(TypeError):
            ev.basis(bad)
        with pytest.raises(TypeError):
            V.tabulate(xi, bad)


# catches (3.4): update_points accepting integer points (TypeError) or points of the wrong
# shape (ValueError: another number of points or of coordinates, a flattened tensor)
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_update_points_errors(name, family):
    mesh = R.fixture(name)
    ev = space(name, family, 1).evaluator()
    p = mesh.points.detach().clone()
    with pytest.raises(TypeError):
        ev.update_points(p.long())
    with pytest.raises(TypeError):
        ev.update_points(p > 0)
    for bad in (p[:-1], p[:, :-1], torch.cat([p, p[:, :1]], 1), p.reshape(-1), p[None]):
        with pytest.raises(ValueError):
            ev.update_points(bad)


# catches (3.3): tabulate on a float32 mesh that does not return float32 or is not accurate
# to float32 precision (tables or geometry evaluated in another precision and cast badly)
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "Lagrange", 2),
                                                  ("tri", "DG", 1)])
def test_tabulate_on_a_float32_mesh(name, family, degree):
    mesh32 = R.fresh(name)
    mesh32.float()
    V32 = api("FunctionSpace")(mesh32, family=family, degree=degree)
    D = mesh32.entities.dim
    xi = R.random_ref_points(D, 4, seed=125)
    tab = V32.tabulate(xi)
    ref = R.reference_tabulate(mesh32, family, degree, xi)
    for key in ("value", V32.derivative):
        assert tab[key].dtype == torch.float32, key
        close(tab[key], ref[key], rtol=1e-4, atol=1e-5, what="float32 tabulate %s" % key)
    for bad in (torch.tensor([mesh32.entities.n_cell]), torch.tensor([-1])):
        with pytest.raises(IndexError):
            V32.tabulate(xi, bad)


# ======================================================================================
# zero-cell meshes
# ======================================================================================
# catches: evaluators that fail without cells, return results of the wrong shapes, or results
# detached from u (backward through the empty result must work and give a zero gradient)
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("family, degree", [("Lagrange", 1), ("DG", 0), ("DG", 1), ("N1curl", 1), ("RT", 1)])
def test_evaluators_on_a_mesh_without_cells(D, family, degree):
    mesh = R.empty_mesh(D)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    ev = V.evaluator()
    Q = R.cell_class(D).get_quadrature(2, DT)[0].shape[0]
    assert tuple(ev.x.shape) == (0, Q, D) and tuple(ev.JxW.shape) == (0, Q)
    vs, ds = R.value_shape(family, D), R.derivative_shape(family, D)
    b = ev.basis()
    assert tuple(b["value"].shape) == (0, Q, V.nb) + vs and tuple(b[V.derivative].shape) == (0, Q, V.nb) + ds
    u = torch.randn(2, V.n_dofs, dtype=DT).requires_grad_(True)
    val, der = ev.value(u), deriv(ev, V, u)
    assert tuple(val.shape) == (2, 0, Q) + vs and tuple(der.shape) == (2, 0, Q) + ds
    (val.sum() + der.sum()).backward()
    assert u.grad is not None and tuple(u.grad.shape) == tuple(u.shape)
    assert not bool(u.grad.abs().sum() > 0)
