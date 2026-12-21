"""Tests of the interpolation of vector "Lagrange" fields into "N1curl" and "RT" (``nodal_interpolation``), the map
``Π`` of the auxiliary-space preconditioners (Hiptmair and Xu, Nodal auxiliary space preconditioning in H(curl) and
H(div) spaces, SIAM J. Numer. Anal. 45, 2007).
"""
import pytest
import torch

from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace, discrete_curl, discrete_gradient, discrete_rot, nodal_interpolation

from . import _reference as R

DT = torch.float64
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def relative(actual, expected):
    return float((actual - expected).abs().max() / expected.abs().max())


def nodal(V, fn, D):
    """The node-major DOF vector of the vector field ``fn`` (``[N, D]`` values) in ``D`` copies of ``V``."""
    return torch.stack([V.interpolate(lambda x, c=c: fn(x)[:, c]) for c in range(D)], dim=-1).reshape(-1)


def vector_polynomial(D, degree, seed):
    parts = [R.Polynomial(D, degree, seed + c) for c in range(D)]
    return lambda x: torch.stack([p(x) for p in parts], dim=-1)


# catches: a Π that is not the interpolation of the vector field (wrong functionals, cells, pull-backs or column
# layout): applied to the nodal values of a field of the vector "Lagrange" space it must equal W.interpolate of the
# field, for fields the space reproduces: polynomials of degree k on affine cells, of degree floor(k / m) on curved
# cells of order m (their pull-backs have degree <= k)
@pytest.mark.parametrize("family", ["N1curl", "RT"])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["ho-tri", "gen-tri", "tri6c", "ho-tet", "gen-tet", "tet10c"])
def test_interpolation_of_vector_lagrange_fields(name, k, family):
    D, order, curved = R.facts(name)
    if D == 3 and k == 4 and name != "ho-tet":
        pytest.skip("k = 4 in 3-D on one mesh only (cost)")
    mesh = R.fixture(name)
    V, W = FunctionSpace(mesh, "Lagrange", k), FunctionSpace(mesh, family, k)
    Pi = nodal_interpolation(V, W)
    assert Pi.shape == (W.n_dofs, D * V.n_dofs)
    degree = k // order if curved else k
    field = vector_polynomial(D, degree, seed=10 * k + D)
    assert relative(Pi @ nodal(V, field, D), W.interpolate(field)) < 1e-12


# catches: the lowest-order entries of the auxiliary-space methods, (x_b - x_a)_c / 2 at both ends of an edge
# (a, b) (vertices in ascending id) for "N1curl" 1, N_c / D! at the vertices of a facet for "RT" 1, with N the
# canonical normal ((t_2, -t_1) in 2-D, t_1 x t_2 in 3-D); every other entry is zero
@pytest.mark.parametrize("name", ["ho-tri", "ho-tet", "gen-tet"])
def test_lowest_order_entries(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    x = mesh.points.to(DT)
    V = FunctionSpace(mesh, "Lagrange", 1)
    dof = torch.full((mesh.points.shape[0],), -1, dtype=torch.long)
    dof[ent.vertices.cpu()] = V.entity_dofs(0)[:, 0]
    edges = ent.edges.cpu()
    t = x[edges[:, 1]] - x[edges[:, 0]]
    expected = torch.zeros(ent.n_edge, D * V.n_dofs, dtype=DT)
    for end in (0, 1):
        for c in range(D):
            expected[torch.arange(ent.n_edge), D * dof[edges[:, end]] + c] = t[:, c] / 2
    assert torch.allclose(nodal_interpolation(V, FunctionSpace(mesh, "N1curl", 1)).to_dense(), expected,
                          rtol=0, atol=1e-15)
    facets = (ent.edges if D == 2 else ent.faces).cpu()
    t1, t2 = x[facets[:, 1]] - x[facets[:, 0]], (x[facets[:, 2]] - x[facets[:, 0]] if D == 3 else None)
    normal = torch.stack([t1[:, 1], -t1[:, 0]], dim=-1) if D == 2 else torch.linalg.cross(t1, t2)
    expected = torch.zeros(facets.shape[0], D * V.n_dofs, dtype=DT)
    for vertex in range(D):
        for c in range(D):
            scale = 2 if D == 2 else 6
            expected[torch.arange(facets.shape[0]), D * dof[facets[:, vertex]] + c] = normal[:, c] / scale
    assert torch.allclose(nodal_interpolation(V, FunctionSpace(mesh, "RT", 1)).to_dense(), expected,
                          rtol=0, atol=1e-15)


# catches: a Π that is inconsistent with the derivatives, which the auxiliary-space decomposition relies on:
# gradients of the vector "Lagrange" space go to G times the scalar interpolant (Π I grad φ = G I φ for φ of
# degree <= k on affine cells), in 3-D curls go to C times the "N1curl" interpolant (Π I curl w = C I w), and in
# 2-D rotated gradients into "RT" go to R times the scalar interpolant (Π I rot φ = R I φ, rot φ = (∂_y φ, -∂_x φ))
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("name", ["ho-tri", "ho-tet", "gen-tet"])
def test_gradients_and_curls(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V, W, Q = (FunctionSpace(mesh, family, k) for family in ("Lagrange", "N1curl", "RT"))
    phi = R.Polynomial(D, k, seed=k)
    G = discrete_gradient(V, W)
    assert relative(nodal_interpolation(V, W) @ nodal(V, phi.grad, D), G @ V.interpolate(phi)) < 1e-12
    if D == 3:
        parts = [R.Polynomial(D, k, seed=20 + c) for c in range(D)]

        def w(x):
            return torch.stack([p(x) for p in parts], dim=-1)

        def curl_w(x):
            g = [p.grad(x) for p in parts]                                    # g[c][:, j] = d w_c / d x_j
            return torch.stack([g[2][:, 1] - g[1][:, 2], g[0][:, 2] - g[2][:, 0], g[1][:, 0] - g[0][:, 1]], dim=-1)

        C = discrete_curl(W, Q)
        assert relative(nodal_interpolation(V, Q) @ nodal(V, curl_w, D), C @ W.interpolate(w)) < 1e-11
    else:
        def rot_phi(x):
            g = phi.grad(x)
            return torch.stack([g[:, 1], -g[:, 0]], dim=-1)

        R_ = discrete_rot(V, Q)
        assert relative(nodal_interpolation(V, Q) @ nodal(V, rot_phi, D), R_ @ V.interpolate(phi)) < 1e-12


# catches: a restriction that is not the slice of the full matrix (rows of the free target DOFs, the D columns of
# every free source DOF, in order), and free vector fields that reach a removed row (a field that vanishes on the
# selected facets must have vanishing tangential or normal traces there)
@pytest.mark.parametrize("family", ["N1curl", "RT"])
@pytest.mark.parametrize("name", ["ho-tri", "ho-tet", "tet10c"])
def test_restriction_to_free_dofs(name, family):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    for k in (1, 2):
        V, W = FunctionSpace(mesh, "Lagrange", k), FunctionSpace(mesh, family, k)
        full = nodal_interpolation(V, W).to_dense()
        for essential in (True, torch.arange(0, mesh.entities.n_facet, 3)):
            selector = None if essential is True else essential
            rows = ~W.boundary_dofs(selector)
            cols = (~V.boundary_dofs(selector)).repeat_interleave(D)
            restricted = nodal_interpolation(V, W, essential=essential)
            assert torch.equal(restricted.to_dense(), full[rows][:, cols])
            assert not bool(full[~rows][:, cols].any())


# catches: entries in another dtype or on another device than asked, a geometry evaluated below the precision of
# the points, unsorted entries, a pattern that depends on the geometry (an edge parallel to an axis), entries
# detached from the points
def test_dtype_layout_pattern_and_autograd():
    mesh = R.fresh("ho-tet")
    V, W = FunctionSpace(mesh, "Lagrange", 2), FunctionSpace(mesh, "N1curl", 2)
    Pi = nodal_interpolation(V, W)
    assert Pi.values.dtype == DT and Pi.row_indices.dtype == torch.long
    key = Pi.row_indices * Pi.shape[1] + Pi.col_indices
    assert bool((key[1:] > key[:-1]).all())
    complex_pi = nodal_interpolation(V, W, dtype=torch.complex128)
    assert complex_pi.values.dtype == torch.complex128 and torch.equal(complex_pi.values.real, Pi.values)
    # float64 entries of a float32 mesh: the geometry of the float32 points evaluated in float64
    single = R.fresh("ho-tet").to(dtype=torch.float32)
    widened = R.fresh("ho-tet").to(dtype=torch.float32).to(dtype=DT)
    V32, W32 = FunctionSpace(single, "Lagrange", 2), FunctionSpace(single, "N1curl", 2)
    assert nodal_interpolation(V32, W32).values.dtype == torch.float32
    promoted = nodal_interpolation(V32, W32, dtype=DT)
    reference = nodal_interpolation(FunctionSpace(widened, "Lagrange", 2), FunctionSpace(widened, "N1curl", 2))
    assert promoted.values.dtype == DT and relative(promoted.values, reference.values) < 1e-15
    # the pattern of a box (edges along the axes) is that of the reference cell
    box = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    moved = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    g = torch.Generator().manual_seed(0)
    moved.points = moved.points + 0.05 * torch.rand(moved.points.shape, generator=g, dtype=moved.points.dtype)
    a = nodal_interpolation(FunctionSpace(box, "Lagrange", 1), FunctionSpace(box, "N1curl", 1))
    b = nodal_interpolation(FunctionSpace(moved, "Lagrange", 1), FunctionSpace(moved, "N1curl", 1))
    assert torch.equal(a.row_indices, b.row_indices) and torch.equal(a.col_indices, b.col_indices)
    assert int((a.values == 0).sum()) > 0
    # on affine cells (a mesh of order 1) no entry is a zero of the moments alone: at k >= 2 a generic mesh has
    # no zero among the stored entries; on curved cells the pattern is that of every quadrature point
    generic = R.fixture("gen-tet")
    for family in ("N1curl", "RT"):
        for k in (2, 3):
            P = nodal_interpolation(FunctionSpace(generic, "Lagrange", k), FunctionSpace(generic, family, k))
            assert bool((P.values.abs() > 1e-12 * P.values.abs().max()).all()), (family, k)
    # differentiable in the points
    mesh.points.requires_grad_(True)
    Pi = nodal_interpolation(FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "RT", 1))
    (gradient,) = torch.autograd.grad(Pi.values.square().sum(), mesh.points)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


@needs_cuda
def test_cuda():
    mesh = R.fresh("ho-tet")
    V, W = FunctionSpace(mesh, "Lagrange", 2), FunctionSpace(mesh, "RT", 2)
    cpu = nodal_interpolation(V, W, essential=True)
    gpu = nodal_interpolation(V, W, essential=True, device="cuda")
    assert gpu.values.device.type == "cuda"
    assert torch.allclose(gpu.to_dense().cpu(), cpu.to_dense(), rtol=0, atol=1e-14)


def test_interpolation_errors():
    mesh = R.fixture("ho-tet")
    V, W, Q = (FunctionSpace(mesh, family, 1) for family in ("Lagrange", "N1curl", "RT"))
    with pytest.raises(ValueError, match="'N1curl' or 'RT'"):
        nodal_interpolation(W, Q)
    with pytest.raises(ValueError, match="'N1curl' or 'RT'"):
        nodal_interpolation(V, FunctionSpace(mesh, "DG", 0))
    with pytest.raises(ValueError, match="same mesh"):
        nodal_interpolation(FunctionSpace(R.fresh("ho-tet"), "Lagrange", 1), W)
    with pytest.raises(TypeError):
        nodal_interpolation(V, W, dtype=torch.long)
    with pytest.raises(TypeError):
        nodal_interpolation(V, "N1curl")
