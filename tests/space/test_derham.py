"""Discrete derivatives of the de Rham complex (tensormesh.space.derham).

* exactness: the matrix of every derivative reproduces the derivative of every discrete function at every point
  (k = 1 to 4, straight, curved and randomly relabelled meshes, 2-D and 3-D, also into targets of higher degree);
* the lowest-order gradient and curl are the signed incidence matrices, the lowest-order divergence the face-cell
  incidences over the cell volumes;
* the complex property C G = 0, D C = 0 (2-D: C G = 0, D R = 0) to round-off relative to the operator norms, with
  and without essential conditions, and the restriction to the free DOFs is a subcomplex (nothing reaches a removed
  row from a free column);
* the dimensions of the cohomology are the Betti numbers of a square, a square with a hole, a cube, a cube with a
  through-hole and a cube with a cavity, without and with essential conditions on the whole boundary (Betti
  numbers of the domain relative to its boundary), and of the 3-torus (periodic cube);
* commuting diagrams: interpolate-then-differentiate equals differentiate-then-interpolate exactly for polynomial
  fields of the degrees where the canonical interpolants commute, and up to the interpolation error otherwise;
* weak operators assembled from forms equal the mass matrices times the maps (B = M G, ...), and the stiffness
  matrices are G^T M G, C^T M C, D^T M D;
* dtype, device, differentiability of the divergence in the points, and the errors.
"""
import itertools

import numpy as np
import pytest
import scipy.sparse
import torch

from tensormesh.mesh import structured_box
from tensormesh.space import (FunctionSpace, SpaceAssembler, SpaceField, discrete_curl, discrete_derivative,
                              discrete_divergence, discrete_gradient, discrete_rot)

from . import _reference as R

DT = torch.float64
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def spaces(mesh, k):
    """Lagrange k, N1curl k, RT k, DG k - 1."""
    return (FunctionSpace(mesh, "Lagrange", k), FunctionSpace(mesh, "N1curl", k), FunctionSpace(mesh, "RT", k),
            FunctionSpace(mesh, "DG", k - 1))


def csr(A):
    return A.to_scipy_coo().tocsr()


def product_ratio(A, B):
    """||A B||_F / (||A||_F ||B||_F), zero for an exact complex."""
    a, b = csr(A), csr(B)
    scale = scipy.sparse.linalg.norm(a) * scipy.sparse.linalg.norm(b)
    return scipy.sparse.linalg.norm(a @ b) / scale if scale > 0 else 0.0     # no free DOF left: trivially 0


def relative(actual, expected):
    return float((actual - expected).abs().max() / expected.abs().max())


def maxabs(M):
    """The largest absolute entry of a scipy sparse matrix (0 for an empty one)."""
    return float(abs(M).max()) if M.nnz else 0.0


class Polynomial:
    """A random polynomial map R^D -> R^c of total degree ``degree``, with its Jacobian."""

    def __init__(self, D, degree, components, seed):
        self.exps = torch.tensor([a for a in itertools.product(range(degree + 1), repeat=D) if sum(a) <= degree])
        g = torch.Generator().manual_seed(seed)
        self.coef = torch.randn(components, self.exps.shape[0], generator=g, dtype=DT)

    def _monomials(self, x, exps):
        return torch.prod(x[:, None, :] ** exps[None].to(x.dtype), dim=-1)

    def __call__(self, x):
        out = self._monomials(x, self.exps) @ self.coef.T.to(x.dtype)
        return out[:, 0] if out.shape[1] == 1 else out

    def jacobian(self, x):
        """[N, c, D]."""
        cols = []
        for l in range(x.shape[1]):
            e = torch.zeros_like(self.exps)
            e[:, l] = 1
            lowered = (self.exps - e).clamp(min=0)
            mono = self._monomials(x, lowered) * self.exps[:, l].to(x.dtype)
            cols.append(mono @ self.coef.T.to(x.dtype))
        return torch.stack(cols, dim=-1)


def grad(p):
    return lambda x: p.jacobian(x)[:, 0, :]


def rot(p):
    return lambda x: torch.stack([p.jacobian(x)[:, 0, 1], -p.jacobian(x)[:, 0, 0]], dim=-1)


def curl(p):
    def fn(x):
        J = p.jacobian(x)
        if x.shape[1] == 2:
            return J[:, 1, 0] - J[:, 0, 1]
        return torch.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], dim=-1)
    return fn


def div(p):
    return lambda x: torch.diagonal(p.jacobian(x), dim1=-2, dim2=-1).sum(-1)


# ======================================================================================
# exactness at every point
# ======================================================================================
MESHES_3D = ["tet", "gen-tet", "ho-tet", "tet10c", "ho-tet10c"]
MESHES_2D = ["tri", "gen-tri", "ho-tri", "tri6c"]


# catches: a wrong orientation, permutation, frame, pull-back or sign of a target functional or of a source table
# (any of them breaks the identity at some point of some cell of a randomly relabelled mesh), a row computed in a
# cell that does not hold the entity, dropped non-zeros
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", MESHES_3D)
def test_3d_derivatives_of_discrete_functions_are_exact(name, k):
    mesh = R.fixture(name)
    V, W, Q, U = spaces(mesh, k)
    g = torch.Generator().manual_seed(17 * k)
    u, e, q = (torch.randn(S.n_dofs, generator=g, dtype=DT) for S in (V, W, Q))
    order = 2 * k + 1
    G, C = discrete_gradient(V, W), discrete_curl(W, Q)
    assert relative(W.evaluator(order).value(G @ u), V.evaluator(order).grad(u)) < 1e-11
    assert relative(Q.evaluator(order).value(C @ e), W.evaluator(order).curl(e)) < 1e-11
    if R.is_curved(name):
        with pytest.raises(ValueError, match="curved"):
            discrete_divergence(Q, U)
        return
    D = discrete_divergence(Q, U)
    assert relative(U.evaluator(order).value(D @ q), Q.evaluator(order).div(q)) < 1e-11


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", MESHES_2D)
def test_2d_derivatives_of_discrete_functions_are_exact(name, k):
    mesh = R.fixture(name)
    V, W, Q, U = spaces(mesh, k)
    g = torch.Generator().manual_seed(19 * k)
    u, e, q = (torch.randn(S.n_dofs, generator=g, dtype=DT) for S in (V, W, Q))
    order = 2 * k + 1
    gu = V.evaluator(order).grad(u)
    assert relative(W.evaluator(order).value(discrete_gradient(V, W) @ u), gu) < 1e-11
    rot_u = torch.stack([gu[..., 1], -gu[..., 0]], dim=-1)
    assert relative(Q.evaluator(order).value(discrete_rot(V, Q) @ u), rot_u) < 1e-11
    if R.is_curved(name):
        for fn, source in ((discrete_curl, W), (discrete_divergence, Q)):
            with pytest.raises(ValueError, match="curved"):
                fn(source, U)
        return
    assert relative(U.evaluator(order).value(discrete_curl(W, U) @ e), W.evaluator(order).curl(e)) < 1e-11
    assert relative(U.evaluator(order).value(discrete_divergence(Q, U) @ q), Q.evaluator(order).div(q)) < 1e-11


# catches: a target of higher degree treated as one of the source degree (wrong functionals or offsets)
@pytest.mark.parametrize("name", ["ho-tet", "ho-tri"])
def test_targets_of_higher_degree(name):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = FunctionSpace(mesh, "Lagrange", 2)
    W, Q, U = FunctionSpace(mesh, "N1curl", 3), FunctionSpace(mesh, "RT", 3), FunctionSpace(mesh, "DG", 3)
    W2, Q2 = FunctionSpace(mesh, "N1curl", 2), FunctionSpace(mesh, "RT", 2)
    g = torch.Generator().manual_seed(5)
    u, e, q = (torch.randn(S.n_dofs, generator=g, dtype=DT) for S in (V, W2, Q2))
    assert relative(W.evaluator(7).value(discrete_gradient(V, W) @ u), V.evaluator(7).grad(u)) < 1e-11
    assert relative(U.evaluator(7).value(discrete_divergence(Q2, U) @ q), Q2.evaluator(7).div(q)) < 1e-11
    target = Q if D == 3 else U
    assert relative(target.evaluator(7).value(discrete_curl(W2, target) @ e), W2.evaluator(7).curl(e)) < 1e-11


# ======================================================================================
# lowest order: incidence matrices
# ======================================================================================
# catches: lowest-order maps that are not the signed incidences (sign conventions of the canonical directions and
# normals), values that are not exactly +-1 (geometry leaking into a topological map)
@pytest.mark.parametrize("name", ["ho-tet", "gen-tet", "tet10c", "ho-tri", "tri6c"])
def test_lowest_order_maps_are_incidences(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V, W, Q, U = spaces(mesh, 1)
    G_ref, C_ref = R.incidence(ent)                                  # columns: compact vertex ids
    G = discrete_gradient(V, W)
    expected = torch.zeros(ent.n_edge, V.n_dofs, dtype=DT)
    expected[:, V.entity_dofs(0)[:, 0]] = G_ref                       # the Lagrange DOF of every vertex
    assert torch.equal(G.to_dense(), expected)
    assert set(G.values.unique().tolist()) == {-1.0, 1.0} and G.nnz == 2 * ent.n_edge
    if ent.dim == 3:
        C = discrete_curl(W, Q)
        # the face rule of the RT moments integrates the unit flux to 1 up to round-off
        assert torch.allclose(C.to_dense(), C_ref, rtol=0.0, atol=1e-14) and C.nnz == 3 * ent.n_face
    if not R.is_curved(name):
        Dv = discrete_divergence(Q, U).to_dense()                            # [n_cell, n_facet]
        volume = U.evaluator(2).JxW.sum(1)                                    # |K|
        scaled = Dv * volume[:, None]
        assert torch.allclose(scaled.abs(), (scaled.abs() > 0.5).to(DT), atol=1e-12)
        cells = ent.facet_cells.cpu()
        assert int((scaled.abs() > 0.5).sum()) == int((cells >= 0).sum())


# ======================================================================================
# complex property and essential conditions
# ======================================================================================
def _chains(mesh, k, essential=None):
    V, W, Q, U = spaces(mesh, k)
    if mesh.entities.dim == 3:
        return [[discrete_gradient(V, W, essential=essential), discrete_curl(W, Q, essential=essential),
                 discrete_divergence(Q, U, essential=essential)]]
    return [[discrete_gradient(V, W, essential=essential), discrete_curl(W, U, essential=essential)],
            [discrete_rot(V, Q, essential=essential), discrete_divergence(Q, U, essential=essential)]]


# catches: C G != 0 or D C != 0 (a wrong sign or scale of a single block shows up at round-off level times 1e10)
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["ho-tet", "gen-tet", "ho-tet10c", "ho-tri", "gen-tri"])
@pytest.mark.parametrize("essential", [None, True, "some"])
def test_complex_property(name, k, essential):
    mesh = R.fixture(name)
    if essential == "some":
        essential = torch.arange(0, mesh.entities.n_facet, 3)                 # facet ids, interior ones too
    chains = _chains(mesh, k, essential) if not R.is_curved(name) else \
        [[discrete_gradient(*spaces(mesh, k)[:2], essential=essential),
          discrete_curl(*spaces(mesh, k)[1:3], essential=essential)]]
    worst = 0.0
    for chain in chains:
        for A, B in zip(chain[:-1], chain[1:]):
            ratio = product_ratio(B, A)
            worst = max(worst, ratio)
            assert ratio < 1e-13 * 10 ** (k - 1), (k, ratio)
    print("[measure] %s k=%d essential=%s: max ||B A||_F / (||B||_F ||A||_F) = %.1e" % (name, k, essential, worst))


# catches: a restriction that is not a subcomplex (a free column of the source reaching a removed row of the target),
# rows or columns renumbered in another order than the free DOFs
@pytest.mark.parametrize("name", ["ho-tet", "ho-tri", "tet10c"])
@pytest.mark.parametrize("k", [1, 3])
def test_restriction_to_free_dofs(name, k):
    mesh = R.fixture(name)
    V, W, Q, U = spaces(mesh, k)
    pairs = [(V, W), (W, Q if mesh.entities.dim == 3 else U)]
    if not R.is_curved(name):
        pairs.append((Q, U))
    facets = mesh.entities.boundary_facets.cpu()
    for selector, essential in ((None, True), (facets[::2], facets[::2])):
        for source, target in pairs:
            A = csr(discrete_derivative(source, target))
            free_rows = (~target.boundary_dofs(selector)).numpy()
            free_cols = (~source.boundary_dofs(selector)).numpy()
            assert maxabs(A[~free_rows][:, free_cols]) < 1e-12 * maxabs(A)
            A0 = csr(discrete_derivative(source, target, essential=essential))
            assert A0.shape == (free_rows.sum(), free_cols.sum())
            assert maxabs(A0 - A[free_rows][:, free_cols]) == 0.0


# ======================================================================================
# Betti numbers
# ======================================================================================
def _rank(A):
    if min(A.shape) == 0:
        return 0
    s = np.linalg.svd(A.to_dense().numpy(), compute_uv=False)
    return int((s > 1e-9 * s[0]).sum()) if s[0] > 0 else 0


def _cohomology(chain):
    sizes = [chain[0].shape[1]] + [A.shape[0] for A in chain]
    ranks = [_rank(A) for A in chain]
    return [n - (ranks[i] if i < len(ranks) else 0) - (ranks[i - 1] if i > 0 else 0) for i, n in enumerate(sizes)]


DOMAINS = {
    "square": (lambda: structured_box((0, 0), (1, 1), cells=3), (1, 0, 0)),
    "square-with-hole": (lambda: structured_box((0, 0), (1, 1), cells=3, cutouts=[((1 / 3, 1 / 3), (2 / 3, 2 / 3))]),
                         (1, 1, 0)),
    "cube": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=2), (1, 0, 0, 0)),
    "through-hole": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=(3, 3, 1),
                                            cutouts=[((1 / 3, 1 / 3, -1), (2 / 3, 2 / 3, 2))]), (1, 1, 0, 0)),
    "cavity": (lambda: structured_box((0, 0, 0), (1, 1, 1), cells=3,
                                      cutouts=[((1 / 3, 1 / 3, 1 / 3), (2 / 3, 2 / 3, 2 / 3))]), (1, 0, 1, 0)),
}
BETTI_CASES = [(name, k) for name in DOMAINS for k in (1, 2, 3, 4)
               if not (name == "cavity" and k == 4)]             # 7448 x 8400 dense SVDs: run by the study script


# catches: kernels or ranges of the wrong dimension: a map that is not exact on the domain (a missing or spurious
# harmonic form), essential conditions that are not a subcomplex or select the wrong DOFs
@pytest.mark.parametrize("name,k", BETTI_CASES)
@pytest.mark.parametrize("essential", [False, True])
def test_cohomology_dimensions_are_betti_numbers(name, k, essential):
    build, betti = DOMAINS[name]
    mesh = build()
    # with essential conditions on the whole boundary: the Betti numbers of the domain relative to its boundary,
    # by Poincare-Lefschetz duality those of the domain in reverse order (H^0 = 0, ..., the constants in H^D)
    expected = list(betti[::-1]) if essential else list(betti)
    for chain in _chains(mesh, k, essential):
        assert _cohomology(chain) == expected, (name, k, essential, [A.shape for A in chain])


# catches: the curl and the divergence on a periodic mesh (entities of the quotient): the 3-torus has the Betti
# numbers 1, 3, 3, 1
@pytest.mark.parametrize("k", [1, 2])
def test_periodic_cube_cohomology(k):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=3)
    mesh.make_periodic((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    W, Q, U = FunctionSpace(mesh, "N1curl", k), FunctionSpace(mesh, "RT", k), FunctionSpace(mesh, "DG", k - 1)
    C, D = discrete_curl(W, Q), discrete_divergence(Q, U)
    assert product_ratio(D, C) < 1e-13 * 10 ** (k - 1)
    rank_c, rank_d = _rank(C), _rank(D)
    assert Q.n_dofs - rank_d - rank_c == 3 and U.n_dofs - rank_d == 1


# ======================================================================================
# commuting diagrams
# ======================================================================================
# catches: interpolants that do not commute where they must: G I f = I grad f for f of degree <= k (any f at k = 1),
# C I E = I curl E for E of degree k + 1 (canonical Nedelec and Raviart-Thomas moments), D I F = I div F for F of
# degree k (div F in DG k - 1, div I F its L2 projection); 2-D likewise with rot and the scalar curl
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["ho-tet", "gen-tet", "ho-tri", "gen-tri"])
def test_commuting_diagrams_for_polynomials(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V, W, Q, U = spaces(mesh, k)
    f = Polynomial(D, k, 1, seed=3 * k)
    E = Polynomial(D, k + 1, D, seed=5 * k)
    F = Polynomial(D, k, D, seed=7 * k)
    checks = [(discrete_gradient(V, W) @ V.interpolate(f), W.interpolate(grad(f)))]
    if D == 3:
        checks.append((discrete_curl(W, Q) @ W.interpolate(E), Q.interpolate(curl(E))))
    else:
        checks.append((discrete_rot(V, Q) @ V.interpolate(f), Q.interpolate(rot(f))))
        checks.append((discrete_curl(W, U) @ W.interpolate(F), U.interpolate(curl(F))))
    checks.append((discrete_divergence(Q, U) @ Q.interpolate(F), U.interpolate(div(F))))
    for actual, expected in checks:
        assert relative(actual, expected) < 1e-11


# catches: a gradient that is not the edge difference of the nodal values at k = 1 (exact for any function there)
def test_lowest_order_gradient_commutes_for_smooth_functions():
    mesh = R.fixture("ho-tet10c")
    V, W = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", 1)

    def fn(x):
        return torch.sin(2 * x[:, 0]) * torch.exp(x[:, 1]) + x[:, 2] ** 3

    # the circulation of grad f along a (curved) edge is f(end) - f(start), whatever the moment rule
    G = discrete_gradient(V, W)
    circulation = W.interpolate(lambda x: torch.stack([2 * torch.cos(2 * x[:, 0]) * torch.exp(x[:, 1]),
                                                       torch.sin(2 * x[:, 0]) * torch.exp(x[:, 1]),
                                                       3 * x[:, 2] ** 2], dim=-1))
    assert relative(G @ V.interpolate(fn), circulation) < 1e-6


# ======================================================================================
# weak operators
# ======================================================================================
class Mixed(SpaceAssembler):
    fields = [SpaceField("a", "b"), SpaceField("c", "d")]


def _block(form, space_a, space_c, order):
    """The (d, a) block of the matrix of ``form`` over the fields a (trial, in space_a) and c (in space_c)."""
    cls = type("Form", (Mixed,), {"forward": form})
    asm = cls.from_spaces({"a": space_a, "c": space_c}, quadrature_order=order)
    K = csr(asm())
    o = asm.layout.offsets
    return K[o["c"]:o["c"] + space_c.n_dofs, o["a"]:o["a"] + space_a.n_dofs]


def _mass(space, order):
    def form(self, a, b):
        return (a * b).sum()
    cls = type("Mass", (SpaceAssembler,), {"fields": [SpaceField("a", "b")], "forward": form})
    return csr(cls.from_spaces({"a": space}, quadrature_order=order)())


# catches: maps that disagree with the weak derivatives of the assembler (orientation of the basis functions of the
# evaluators against the numbering of the maps), on straight and curved cells
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("name", ["ho-tet", "ho-tet10c", "ho-tri", "tri6c"])
def test_weak_operators_are_mass_times_maps(name, k):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    curved = R.is_curved(name)
    V, W, Q, U = spaces(mesh, k)
    order = 2 * k + (2 if curved else 0)
    M_W, M_Q, M_U = _mass(W, order), _mass(Q, order), _mass(U, order)
    G = csr(discrete_gradient(V, W))

    def grad_form(self, grada, d):
        return (grada * d).sum()

    pairs = [(_block(grad_form, V, W, order), M_W @ G)]
    if D == 3:
        def curl_form(self, curla, d):
            return (curla * d).sum()
        C = csr(discrete_curl(W, Q))
        pairs.append((_block(curl_form, W, Q, order), M_Q @ C))
        stiffness = [(_mass_like_curl(W, order), C.T @ M_Q @ C)]
    else:
        def rot_form(self, grada, d):
            return grada[1] * d[0] - grada[0] * d[1]
        pairs.append((_block(rot_form, V, Q, order), M_Q @ csr(discrete_rot(V, Q))))
        stiffness = []
    if not curved:
        def div_form(self, diva, d):
            return diva * d
        Dm = csr(discrete_divergence(Q, U))
        pairs.append((_block(div_form, Q, U, order), M_U @ Dm))
        if D == 2:
            def curl2_form(self, curla, d):
                return curla * d
            pairs.append((_block(curl2_form, W, U, order), M_U @ csr(discrete_curl(W, U))))
    stiffness.append((_grad_grad(V, order), G.T @ M_W @ G))
    for weak, product in pairs + stiffness:
        assert maxabs(weak - product) < 1e-12 * maxabs(weak)


def _grad_grad(space, order):
    def form(self, grada, gradb):
        return (grada * gradb).sum()
    cls = type("Stiffness", (SpaceAssembler,), {"fields": [SpaceField("a", "b")], "forward": form})
    return csr(cls.from_spaces({"a": space}, quadrature_order=order)())


def _mass_like_curl(space, order):
    def form(self, curla, curlb):
        return (curla * curlb).sum()
    cls = type("CurlCurl", (SpaceAssembler,), {"fields": [SpaceField("a", "b")], "forward": form})
    return csr(cls.from_spaces({"a": space}, quadrature_order=order)())


# ======================================================================================
# dtype, device, autograd, errors
# ======================================================================================
# catches: matrices in another dtype or on another device than the mesh points (or than asked), index tensors that
# are not long, entries not sorted by row and column
def test_dtype_and_layout():
    mesh = R.fresh("ho-tet").to(dtype=torch.float32)
    V, W, Q, U = spaces(mesh, 2)
    for A in (discrete_gradient(V, W), discrete_curl(W, Q), discrete_divergence(Q, U)):
        assert A.values.dtype == torch.float32 and A.row_indices.dtype == torch.long
        key = A.row_indices * A.shape[1] + A.col_indices
        assert bool((key[1:] > key[:-1]).all())
    G64 = discrete_gradient(V, W, dtype=torch.float64)
    assert G64.values.dtype == torch.float64
    mesh64 = R.fixture("ho-tet")
    assert torch.equal(G64.to_dense(), discrete_gradient(*spaces(mesh64, 2)[:2]).to_dense())


@needs_cuda
def test_cuda():
    mesh = R.fresh("ho-tet").to(device="cuda")
    V, W, Q, U = spaces(mesh, 2)
    cpu = spaces(R.fixture("ho-tet"), 2)
    for fn, (a, b), (c, d) in ((discrete_gradient, (V, W), cpu[:2]), (discrete_curl, (W, Q), cpu[1:3]),
                               (discrete_divergence, (Q, U), cpu[2:])):
        A = fn(a, b, essential=True)
        assert A.values.device.type == "cuda" and A.row_indices.device.type == "cuda"
        assert torch.allclose(A.to_dense().cpu(), fn(c, d, essential=True).to_dense(), rtol=1e-13, atol=1e-13)


# catches: a divergence that is detached from the mesh points (the 1 / det J factor)
def test_divergence_is_differentiable_in_the_points():
    mesh = R.fresh("ho-tet")
    mesh.points.requires_grad_(True)
    Q, U = FunctionSpace(mesh, "RT", 1), FunctionSpace(mesh, "DG", 0)
    D = discrete_divergence(Q, U)
    (gradient,) = torch.autograd.grad(D.values.square().sum(), mesh.points)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    V, W = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", 1)
    assert not discrete_gradient(V, W).values.requires_grad


def test_errors():
    mesh = R.fixture("ho-tet")
    V, W, Q, U = spaces(mesh, 2)
    other = spaces(R.fresh("ho-tet"), 2)
    with pytest.raises(ValueError, match="same mesh"):
        discrete_gradient(V, other[1])
    with pytest.raises(ValueError, match="no discrete derivative"):
        discrete_derivative(Q, W)
    with pytest.raises(ValueError, match="no discrete derivative"):
        discrete_derivative(V, Q)                                    # rot exists in 2-D only
    with pytest.raises(ValueError, match="degree"):
        discrete_gradient(V, FunctionSpace(mesh, "N1curl", 1))
    with pytest.raises(ValueError, match="degree"):
        discrete_divergence(Q, FunctionSpace(mesh, "DG", 0))
    with pytest.raises(ValueError, match="is the grad"):
        discrete_curl(V, W)
    with pytest.raises(ValueError, match="is the curl"):
        discrete_divergence(W, Q)
    with pytest.raises(TypeError):
        discrete_gradient(V, W, dtype=torch.long)
    with pytest.raises(TypeError):
        discrete_gradient(V, "N1curl")
    mesh2 = R.fixture("ho-tri")
    V2, W2, Q2, U2 = spaces(mesh2, 1)
    with pytest.raises(ValueError, match="no discrete derivative"):
        discrete_derivative(W2, Q2)                                  # the 2-D curl goes to DG
    with pytest.raises(KeyError):
        discrete_gradient(V2, W2, essential="no such side set")
