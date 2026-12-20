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
* the geometry of the scalar maps: degenerate cells raise, thin curved cells are rejected, straight (also thin,
  translated and reversed) higher-order cells are accepted;
* dtype (float32 meshes with float64 results, complex results), device, differentiability of the divergence in the
  points (also after a first use under inference mode), essential flags, family subclasses, and the errors.
"""
import itertools

import meshio
import numpy as np
import pytest
import scipy.sparse
import torch

from tensormesh import Mesh
from tensormesh.mesh import structured_box
from tensormesh.space import (FunctionSpace, SpaceAssembler, SpaceField, discrete_curl, discrete_derivative,
                              discrete_divergence, discrete_gradient, discrete_rot)
from tensormesh.space.families import N1curlFamily
from tensormesh.sparse import SparseMatrix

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


def entrywise_ratio(B, A):
    """max over the entries of |(B A)_ij| / (|B| |A|)_ij: the round-off of every entry of the product relative to
    the sum of the magnitudes it cancels (a local defect does not hide behind global norms)."""
    b, a = csr(B), csr(A)
    assert np.isfinite(b.data).all() and np.isfinite(a.data).all()
    P = abs(b @ a).tocoo()
    if P.nnz == 0:
        return 0.0
    Q = np.asarray((abs(b) @ abs(a)).tocsr()[P.row, P.col]).ravel()
    assert bool((Q[P.data > 0] > 0).all())
    return float((P.data / np.where(Q > 0, Q, 1.0)).max())


def one_cell(D, order, transform, dtype=DT):
    """One cell of ``order`` on the reference simplex (its nodes those of ``get_basis(order)``, the node order of
    the element type), the nodes then moved by ``transform`` in ``dtype`` (after the reader's check of the node
    order, which a degenerate cell would fail)."""
    nodes = R.cell_class(D).get_basis(order, DT).clone().numpy()                  # Mesh may share the array
    mesh = Mesh(meshio.Mesh(nodes, [(R.ELEMENT_TYPE[D, order], np.arange(nodes.shape[0])[None, :])]))
    mesh = mesh.to(dtype=dtype)
    with torch.no_grad():
        mesh.points.copy_(transform(mesh.points.clone()))
    return mesh


def thin(D, thickness, shift=0.0):
    """The affine map of R.grid_mesh (AFFINE[D]) followed by a squeeze of the last coordinate and a shift."""
    A, b = R.AFFINE[D]
    S = np.eye(D)
    S[-1, -1] = thickness
    return S @ A, b + shift


def scalar_maps(mesh, k):
    """(function, source, target) of the divergence and, in 2-D, the scalar curl, from degree k."""
    V, W, Q, U = spaces(mesh, k)
    out = [(discrete_divergence, Q, U)]
    if mesh.entities.dim == 2:
        out.append((discrete_curl, W, U))
    return out


def direct(source, q, order):
    """The derivative of the scalar maps at the quadrature points of the evaluator: div (RT) or the 2-D curl."""
    ev = source.evaluator(order)
    return ev.div(q) if source.family.name == "RT" else ev.curl(q)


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


# catches: a lowest-order divergence with the wrong sign on some facet-cell pair (magnitudes and totals agree): the
# entry of cell K and facet f is +1 / |K| where the canonical normal of f (N_c = (t_2, -t_1) in 2-D, t_1 x t_2 in
# 3-D, over its vertices in ascending id) points out of K, away from the vertex of K opposite f, and -1 / |K|
# otherwise; built from the coordinates alone, on meshes with both signs of det J
@pytest.mark.parametrize("name", ["ho-tet", "gen-tet", "tet", "ho-tri", "gen-tri", "tri"])
def test_lowest_order_divergence_is_the_signed_outward_flux(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    D = ent.dim
    Q, U = FunctionSpace(mesh, "RT", 1), FunctionSpace(mesh, "DG", 0)
    points = mesh.points.detach().cpu().to(DT)
    corners = mesh.elements().cpu()[:, :D + 1]
    X = points[corners]                                                       # [E, D + 1, D]
    volume = torch.linalg.det(X[:, 1:] - X[:, :1]).abs() / (2 if D == 2 else 6)
    facets = ent.facets.cpu()                                                 # [n_facet, D] point ids
    ranked = torch.gather(facets, 1, torch.argsort(ent.vertex_g2l.cpu()[facets], dim=1))
    P = points[ranked]                                                        # vertices in ascending id
    t = P[:, 1:] - P[:, :1]
    normal = torch.stack([t[:, 0, 1], -t[:, 0, 0]], -1) if D == 2 else torch.linalg.cross(t[:, 0], t[:, 1])
    expected = torch.zeros(ent.n_cell, Q.n_dofs, dtype=DT)
    dof = Q.entity_dofs(D - 1)[:, 0]
    for side in (0, 1):
        K = ent.facet_cells.cpu()[:, side]
        f = torch.nonzero(K >= 0).reshape(-1)
        K = K[f]
        opposite = ~(corners[K][:, :, None] == facets[f][:, None, :]).any(-1)      # [n, D + 1]
        assert bool((opposite.sum(1) == 1).all())
        x_opp = X[K][opposite]                                                # [n, D]
        out = torch.sign(((P[f].mean(1) - x_opp) * normal[f]).sum(-1))
        expected[K, dof[f]] = out / volume[K]
    actual = discrete_divergence(Q, U).to_dense()
    assert torch.allclose(actual, expected, rtol=1e-12, atol=0.0)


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


#: round-off budgets of the products of the complex, in units of eps: the entries of the reference blocks carry the
#: conditioning of the moment bases, which grows with k (measured: global Frobenius ratios up to 3.5e-18, 8.8e-17,
#: 2.2e-16, 1.8e-15 and entrywise ratios up to 0.2, 19, 495, 2.6e4 eps for k = 1 .. 4; about 50 to 150 times less)
FROBENIUS_BUDGET = {k: 3e-17 * 10 ** k / 2.220446049250313e-16 for k in (1, 2, 3, 4)}
ENTRYWISE_BUDGET = {k: 20 * 50 ** (k - 1) for k in (1, 2, 3, 4)}


# catches: C G != 0 or D C != 0: a wrong sign or scale of a single block, also where the global Frobenius norms
# would hide it (every entry of the product is checked against the magnitudes it cancels), and non-finite entries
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
    eps = torch.finfo(DT).eps
    worst, worst_entry = 0.0, 0.0
    for chain in chains:
        for A, B in zip(chain[:-1], chain[1:]):
            ratio, entry = product_ratio(B, A), entrywise_ratio(B, A)
            worst, worst_entry = max(worst, ratio), max(worst_entry, entry)
            assert ratio < FROBENIUS_BUDGET[k] * eps, (k, ratio)
            assert entry < ENTRYWISE_BUDGET[k] * eps, (k, entry / eps)
    print("[measure] %s k=%d essential=%s: max ||B A||_F / (||B||_F ||A||_F) = %.1e, entrywise %.1f eps"
          % (name, k, "some" if isinstance(essential, torch.Tensor) else essential, worst, worst_entry / eps))


# catches: a restriction that is not a subcomplex (a free column of the source reaching a removed row of the target),
# rows or columns renumbered in another order than the free DOFs
@pytest.mark.parametrize("name", ["ho-tet", "ho-tri", "tet10c"])
@pytest.mark.parametrize("k", [1, 3])
def test_restriction_to_free_dofs(name, k):
    mesh = R.fixture(name)
    V, W, Q, U = spaces(mesh, k)
    pairs = [(V, W), (W, Q if mesh.entities.dim == 3 else U)]
    if mesh.entities.dim == 2:
        pairs.append((V, Q))                                         # rot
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
        for A, B in zip(chain[:-1], chain[1:]):                     # the rank subtraction needs B A = 0
            assert product_ratio(B, A) < FROBENIUS_BUDGET[k] * torch.finfo(DT).eps
        assert _cohomology(chain) == expected, (name, k, essential, [A.shape for A in chain])


# catches: the curl and the divergence on a periodic mesh (entities of the quotient): the 3-torus has the Betti
# numbers 1, 3, 3, 1; only the last two groups are checked, periodic "Lagrange" is not available
@pytest.mark.parametrize("k", [1, 2])
def test_periodic_cube_cohomology(k):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=3)
    mesh.make_periodic((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    W, Q, U = FunctionSpace(mesh, "N1curl", k), FunctionSpace(mesh, "RT", k), FunctionSpace(mesh, "DG", k - 1)
    C, D = discrete_curl(W, Q), discrete_divergence(Q, U)
    eps = torch.finfo(DT).eps
    assert product_ratio(D, C) < FROBENIUS_BUDGET[k] * eps
    assert entrywise_ratio(D, C) < ENTRYWISE_BUDGET[k] * eps
    rank_c, rank_d = _rank(C), _rank(D)
    assert Q.n_dofs - rank_d - rank_c == 3 and U.n_dofs - rank_d == 1


# ======================================================================================
# commuting diagrams
# ======================================================================================
# catches: interpolants that do not commute where they must, on affine meshes and for polynomials the moment rules
# integrate exactly: G I f = I grad f for f of degree <= k, C I E = I curl E for E of degree k + 1 (canonical
# Nedelec and Raviart-Thomas moments), D I F = I div F for F of degree k (div F in DG k - 1, div I F its L2
# projection); 2-D likewise with rot and the scalar curl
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


# catches: a gradient that is not the edge difference of the nodal values at k = 1: G I f is the difference of the
# end values of f along every edge, and I grad f its circulation computed by the moment rule of the edge, so the two
# agree up to the quadrature error of that rule (small for this f; a rapidly varying f differs by much more)
def test_lowest_order_gradient_commutes_for_smooth_functions():
    mesh = R.fixture("ho-tet10c")
    V, W = FunctionSpace(mesh, "Lagrange", 1), FunctionSpace(mesh, "N1curl", 1)

    def fn(x):
        return torch.sin(2 * x[:, 0]) * torch.exp(x[:, 1]) + x[:, 2] ** 3

    # the circulation of grad f along a (curved) edge is f(end) - f(start), up to the quadrature error of the rule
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
        stiffness.append((_div_div(Q, order), Dm.T @ M_U @ Dm))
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


def _div_div(space, order):
    def form(self, diva, divb):
        return diva * divb
    cls = type("DivDiv", (SpaceAssembler,), {"fields": [SpaceField("a", "b")], "forward": form})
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


# ======================================================================================
# geometry of the scalar maps
# ======================================================================================
# catches: an affine check whose tolerance follows a global scale of the cell (its largest Jacobian entry), so that
# a thin cell curved across its thickness passes and the scalar maps return 1 / det J at the centroid where det J
# varies by about 20 % (8 to 13 % errors before): meshes of thin curved P2 cells in float32 and float64
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("dtype, thickness", [(torch.float32, 1e-3), (torch.float64, 1e-8)])
def test_thin_curved_meshes_are_rejected(D, dtype, thickness):
    mesh = R.grid_mesh(D, 2, seed=31 + D, curved=True, affine=thin(D, thickness)).to(dtype=dtype)
    for fn, source, target in scalar_maps(mesh, 1):
        with pytest.raises(ValueError, match="curved"):
            fn(source, target)


# catches: the same for a single thin cell curved across its thickness, F(r, s) = (r, c s (1 + a r)) and its 3-D
# analogue: c = 1e-3, a = 0.25 in float32 (det J varies by 25 %) and c = 1e-8, a = 1 in float64
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("dtype, c, a", [(torch.float32, 1e-3, 0.25), (torch.float64, 1e-8, 1.0)])
def test_a_thin_curved_cell_is_rejected(D, dtype, c, a):
    def squeeze(x):
        y = x.clone()
        y[:, -1] = c * x[:, -1] * (1 + a * x[:, 0])
        return y
    mesh = one_cell(D, 2, squeeze, dtype)
    for fn, source, target in scalar_maps(mesh, 1):
        with pytest.raises(ValueError, match="curved"):
            fn(source, target)


# catches: an affine check that rejects straight cells, or scalar maps that are wrong on them: thin (1e-2 in
# float32, 1e-6 in float64), sheared, translated (float64) and reversed cells of orders 2 to 4, where the maps must
# be exact at every point up to the round-off of the thin geometry (100 eps / thickness)
@pytest.mark.parametrize("D, order", [(2, 2), (2, 3), (3, 2), (3, 3), (3, 4)])
@pytest.mark.parametrize("dtype, thickness, shift", [(torch.float32, 1e-2, 0.0), (torch.float64, 1e-6, 1.0)])
def test_straight_higher_order_cells_are_accepted(D, order, dtype, thickness, shift):
    mesh = R.grid_mesh(D, order, seed=41 + order, n=(2, 2) if D == 2 else (1,),
                       affine=thin(D, thickness, shift)).to(dtype=dtype)
    g = torch.Generator().manual_seed(order)
    tol = 100 * torch.finfo(dtype).eps / thickness
    for fn, source, target in scalar_maps(mesh, 2):
        A = fn(source, target)
        assert A.values.dtype == dtype and bool(torch.isfinite(A.values).all())
        q = torch.randn(source.n_dofs, generator=g, dtype=DT).to(dtype)
        assert relative(target.evaluator(6).value(A @ q), direct(source, q, 6)) < tol


# catches: degenerate cells that put inf or nan into the scalar maps instead of raising as the evaluators do (a flat
# simplex with distinct corners, also of order 1; a non-finite coordinate; a collapsed cell of order 2), and a
# reversed cell (negative det J, a mirror image) taken for a degenerate one
@pytest.mark.parametrize("D", [2, 3])
def test_degenerate_cells_raise_and_reversed_cells_do_not(D):
    def flat(x):
        y = x.clone()
        y[:, -1] = 0.0
        return y

    def nan(x):
        y = x.clone()
        y[0, 0] = float("nan")
        return y

    def collapsed(x):
        return torch.zeros_like(x)

    def mirrored(x):
        y = x.clone()
        y[:, 0] = -y[:, 0]
        return y

    for order, transform in ((1, flat), (1, nan), (2, flat), (2, nan), (2, collapsed)):
        mesh = one_cell(D, order, transform)
        for fn, source, target in scalar_maps(mesh, 1):
            with pytest.raises(ValueError, match="zero or non-finite Jacobian determinant"):
                fn(source, target)
    g = torch.Generator().manual_seed(D)
    for order in (1, 2):
        mesh = one_cell(D, order, mirrored)
        for fn, source, target in scalar_maps(mesh, 2):
            A = fn(source, target)
            q = torch.randn(source.n_dofs, generator=g, dtype=DT)
            assert bool(torch.isfinite(A.values).all())
            assert relative(target.evaluator(6).value(A @ q), direct(source, q, 6)) < 1e-12


# catches: an affine check whose round-off allowance uses a wrong constant: the largest sum over the geometry nodes
# of |dN_n / dxi_i| (over the centroid, the nodes and the directions), against an independent tabulation of the
# nodal basis; 10 for the quadratic triangle by hand (at a vertex: 1 + 1 + 4 + 4)
@pytest.mark.parametrize("D, order", [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4)])
def test_lebesgue_constant_of_the_affine_check(D, order):
    from tensormesh.space.derham import _lebesgue
    nodes = R.cell_class(D).get_basis(order, DT)
    points = torch.cat([torch.full((1, D), 1.0 / (D + 1), dtype=DT), nodes])
    _, grads = R.lagrange_basis(D, order)(points)                                     # [P, n, D]
    expected = float(grads.abs().sum(1).amax())
    assert abs(_lebesgue(R.cell_class(D), order) - expected) < 1e-9 * expected
    if (D, order) == (2, 2):
        assert abs(expected - 10.0) < 1e-12


# catches: cells too small for the precision of the points, whose det J is a non-zero subnormal (its reciprocal
# overflows) or whose entries over det J exceed the range of the dtype: inf in the matrix instead of an error
@pytest.mark.parametrize("D, size, k, match", [(3, 1e-14, 1, "reciprocal overflows"),
                                               (2, 1e-21, 1, "reciprocal overflows"),
                                               (3, 5e-13, 4, "overflows in torch.float32"),
                                               (2, 1e-19, 4, "overflows in torch.float32")])
def test_cells_too_small_for_the_precision_raise(D, size, k, match):
    mesh = structured_box((0,) * D, (size,) * D, cells=1).to(dtype=torch.float32)
    Q, U = FunctionSpace(mesh, "RT", k), FunctionSpace(mesh, "DG", k - 1)
    with pytest.raises(ValueError, match=match):
        discrete_divergence(Q, U)
    if k == 4:                                         # finite at the lowest degree, whose entries are smaller
        Q1, U1 = FunctionSpace(mesh, "RT", 1), FunctionSpace(mesh, "DG", 0)
        assert bool(torch.isfinite(discrete_divergence(Q1, U1).values).all())


# catches: reference blocks first computed under torch.inference_mode and kept in the process-wide cache as
# inference tensors, which break every later differentiable assembly in the process, on any mesh: with an empty
# cache, a first use under inference mode, then the scalar maps of a fresh mesh must stay differentiable
def test_a_first_use_under_inference_mode_keeps_autograd(monkeypatch):
    from tensormesh.space import derham
    monkeypatch.setattr(derham, "_BLOCKS", {})
    for name in ("ho-tri", "ho-tet"):
        with torch.inference_mode():
            for fn, source, target in scalar_maps(R.fresh(name), 1):
                fn(source, target)
        mesh = R.fresh(name)
        mesh.points.requires_grad_(True)
        for fn, source, target in scalar_maps(mesh, 1):
            (gradient,) = torch.autograd.grad(fn(source, target).values.square().sum(), mesh.points)
            assert bool(torch.isfinite(gradient).all()) and float(gradient.abs().max()) > 0
    assert derham._BLOCKS and not any(t.is_inference() for entry in derham._BLOCKS.values() for t in entry)


# catches: a float64 result on a float32 mesh whose determinant or division is done in float32 (the float64
# reference entries rounded to float32 first): on a cell with exactly representable corners and det J != 1, the
# float64 maps of the float32 mesh equal those of the float64 mesh, and the products of the complex vanish to
# float64 round-off
@pytest.mark.parametrize("D", [2, 3])
def test_float64_maps_of_a_float32_mesh(D):
    scale = torch.tensor([1.0, 0.5, 0.25][:D])
    meshes = [one_cell(D, 1, lambda x: x * scale.to(x.dtype), dtype) for dtype in (torch.float32, torch.float64)]
    k = 4
    maps = []
    for mesh in meshes:
        V, W, Q, U = spaces(mesh, k)
        if D == 3:
            chain = [discrete_curl(W, Q, dtype=DT), discrete_divergence(Q, U, dtype=DT)]
        else:
            chain = [discrete_gradient(V, W, dtype=DT), discrete_curl(W, U, dtype=DT),
                     discrete_rot(V, Q, dtype=DT), discrete_divergence(Q, U, dtype=DT)]
        maps.append(chain)
    for A32, A64 in zip(*maps):
        assert A32.values.dtype == DT
        assert torch.allclose(A32.to_dense(), A64.to_dense(), rtol=1e-15, atol=0.0)
    chain = maps[0]
    pairs = [(chain[0], chain[1])] if D == 3 else [(chain[0], chain[1]), (chain[2], chain[3])]
    for A, B in pairs:
        assert product_ratio(B, A) < FROBENIUS_BUDGET[k] * torch.finfo(DT).eps     # 2.6e-9 in 3-D before


# catches: complex dtypes refused, or giving other values than the real maps; complex results that do not compose
# with a complex operator (G^T A G, as an auxiliary-space preconditioner of a complex problem needs)
def test_complex_dtypes():
    mesh = R.fixture("ho-tet")
    V, W, Q, U = spaces(mesh, 2)
    for fn, a, b in ((discrete_gradient, V, W), (discrete_curl, W, Q), (discrete_divergence, Q, U)):
        real = fn(a, b)
        for dtype in (torch.complex128, torch.complex64):
            A = fn(a, b, dtype=dtype)
            assert A.values.dtype == dtype and not bool(A.values.imag.any())
            assert torch.equal(A.row_indices, real.row_indices) and torch.equal(A.col_indices, real.col_indices)
            assert torch.allclose(A.values.real.to(DT), real.values, rtol=1e-7 if dtype == torch.complex64 else 0.0)
    M = _mass(W, 4).tocoo()
    z = 1.0 + 0.5j
    A = SparseMatrix(torch.tensor(M.data * z), torch.tensor(M.row).long(), torch.tensor(M.col).long(), shape=M.shape)
    G = discrete_gradient(V, W, dtype=torch.complex128)
    Gr = csr(discrete_gradient(V, W))
    expected = torch.tensor((z * (Gr.T @ M.tocsr() @ Gr)).toarray())
    assert torch.allclose((G.T @ (A @ G)).to_dense(), expected, rtol=0.0, atol=1e-13 * float(expected.abs().max()))


# catches: an essential flag given as numpy.bool_ or as a 0-d boolean tensor taken for a facet mask
def test_essential_flags_of_numpy_and_torch():
    mesh = R.fixture("ho-tet")
    V, W = spaces(mesh, 1)[:2]
    full, free = discrete_gradient(V, W), discrete_gradient(V, W, essential=True)
    for flag, expected in ((np.bool_(True), free), (np.bool_(False), full), (torch.tensor(True), free),
                           (torch.tensor(False), full)):
        A = discrete_gradient(V, W, essential=flag)
        assert A.shape == expected.shape and torch.equal(A.to_dense(), expected.to_dense())


class ScaledN1curl(N1curlFamily):
    """"N1curl" with every functional times ``s`` and the basis over ``s``: unisolvent, the DOFs scaled by s."""

    def __init__(self, s):
        self.s = s

    def dual(self, cell, degree):
        return [None if e is None else (e[0], e[1] * self.s) for e in super().dual(cell, degree)]

    def tabulate(self, cell, degree, points):
        return {key: value / self.s for key, value in super().tabulate(cell, degree, points).items()}


# catches: reference blocks shared through the process-wide cache between two instances of a family subclass whose
# parameters differ (the cache key sees the class and the degree only): G into the space of scale 2 must follow
# its functionals
def test_family_subclasses_do_not_share_cached_blocks():
    mesh = R.fixture("ho-tet")
    V = FunctionSpace(mesh, "Lagrange", 2)
    u = V.interpolate(lambda x: x[:, 0] ** 2 + x[:, 1] * x[:, 2])
    W1, W2 = FunctionSpace(mesh, ScaledN1curl(1.0), 2), FunctionSpace(mesh, ScaledN1curl(2.0), 2)
    G1, G2 = discrete_gradient(V, W1), discrete_gradient(V, W2)
    grad_u = W2.interpolate(lambda x: torch.stack([2 * x[:, 0], x[:, 2], x[:, 1]], dim=-1))
    assert relative(G2 @ u, grad_u) < 1e-12
    assert relative(G2 @ u, 2.0 * (G1 @ u)) < 1e-14
    assert torch.equal(G1.to_dense(), discrete_gradient(V, FunctionSpace(mesh, "N1curl", 2)).to_dense())
