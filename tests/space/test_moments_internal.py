"""White-box tests of :mod:`tensormesh.space._moments`, the Nédélec and Raviart–Thomas elements of degree 1 to 4.

* The ordered monomials and the orthonormal test bases: orthonormal for ``d! ∫ p q``
  (exact monomial moments), lower triangular with a positive diagonal, the reference
  values ``q_0 = 1``, ``q_1 = √3 (2r − 1)`` on an edge, ``q_1 = √2 (3 r_1 − 1)`` and
  ``q_2 = √6 (r_1 + 2 r_2 − 1)`` on the triangle.
* The general construction at degree 1 reproduces the closed forms of the families to
  round-off and their dual rules bit for bit; the families keep their degree-1 code paths.
* Duality ``ℓ_i(φ̂_j) = δ_ij`` through ``dual()`` and ``tabulate`` with the entity maps of
  :func:`~tensormesh.space.tables.embed`, ``k = 1 … 4``; the residual and the condition
  number of the Vandermonde matrix; the monomial spanning set gives the same basis.
* The basis lies in the space (its top-degree part is in ``S_k`` / ``η P̃_{k−1}``) and
  the functionals reproduce every function of the space (``P_{k−1}^D`` and the
  extension); the derivative tables equal autograd of the value tables, at points with
  zero coordinates too; an empty batch; malformed points.
* ``dual()``: the named rules, the shapes, ``None`` without DOFs, ``q_s e_i`` numbered
  ``j = s · c + i``, copies.
* ``supports`` (integers 1 to 4 on triangles and tetrahedra only), ``dofs_per_entity``;
  ``dofs_per_entity``, ``tabulate`` and ``dual`` raise ``NotImplementedError`` for
  everything ``supports`` rejects, ``True`` and ``1.0`` (equal to 1 in Python) and cells
  that are not simplices included; points given as nested sequences or arrays are read
  as float64, tensors keep the semantics of ``.to()``; the derivative tables are kept
  over the monomials of ``P_{k−1}``; the stored residual is that of the cached tables.
* The per-process cache is built outside inference mode: a first use under
  :func:`torch.inference_mode` leaves ordinary tensors, and autograd works afterwards.
"""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensormesh.element import Hexahedron, Line, Quadrilateral, Tetrahedron, Triangle
from tensormesh.space import FunctionSpace, get_family
from tensormesh.space import _moments
from tensormesh.space.tables import embed, reference_vertices

DT = torch.float64
CELLS = (Triangle, Tetrahedron)
FAMILIES = ("N1curl", "RT")
CASES = [(f, c, k) for f in FAMILIES for c in CELLS for k in (1, 2, 3, 4)]


def _close(a, b, tol):
    err = (a - b).abs().max().item() if a.numel() else 0.0
    assert err <= tol * max(1.0, b.abs().max().item() if b.numel() else 0.0), err


def _points(dim, n, seed):
    """Random points of the reference cell, its vertices, edge midpoints and points on its facets."""
    gen = torch.Generator().manual_seed(seed)
    lam = torch.rand(n, dim + 1, generator=gen, dtype=DT)
    lam = lam / lam.sum(-1, keepdim=True)
    lam[: dim + 1].diagonal().zero_()                   # points with a zero barycentric coordinate
    lam = lam / lam.sum(-1, keepdim=True)
    V = reference_vertices(Triangle if dim == 2 else Tetrahedron)
    return torch.cat([lam[:, 1:], V, 0.5 * (V[:1] + V[1:])])


def _evaluate(el, pts):
    mono = _moments.monomial_values(pts, el.exponents)
    value = torch.einsum("pa,iac->pic", mono, el.value)
    low = mono[:, :el.deriv.shape[1]]                   # the derivative is kept over the monomials of P_{k-1}
    deriv = (torch.einsum("pa,ia->pi", low, el.deriv) if el.deriv.dim() == 2
             else torch.einsum("pa,iac->pic", low, el.deriv))
    return value, deriv


def _functionals_matrix(family, cell, degree, fn):
    """``[n_dofs_ref, ...]``: the functionals of ``dual()`` applied to fields ``fn(η) -> [P, m, D]``,
    with the reference entity maps of ``embed`` and the pull-backs written out here."""
    fam = get_family(family)
    dim = cell.dim
    dual = fam.dual(cell, degree)
    entities = {1: cell.edge.tolist(), dim: [list(range(dim + 1))]}
    if dim == 3:
        entities[2] = [list(f) for f in cell.face]
    rows = []
    for d in range(1, dim + 1):
        if dual[d] is None:
            continue
        r, W = dual[d]
        for loc in entities[d]:
            eta, jac = embed(cell, loc, r)
            g = fn(eta)                                                   # [Q, m, D]
            if family == "N1curl":
                rows.append(torch.einsum("jqs,qms->jm", W, g @ jac))
            elif d == dim - 1:
                t = jac[:, 0]
                normal = torch.stack([t[1], -t[0]]) if dim == 2 else torch.linalg.cross(jac[:, 0], jac[:, 1])
                rows.append(torch.einsum("jq,qm->jm", W, g @ normal))
            else:
                rows.append(torch.einsum("jqs,qms->jm", W, g))
    return torch.cat(rows)


# ----------------------------------------------------------------------------
# monomials and test bases
# ----------------------------------------------------------------------------
def test_monomial_order():
    assert _moments.monomials(2, 2) == ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    assert _moments.monomials(3, 2)[4:] == ((2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2))
    assert _moments.monomials(1, 3) == ((0,), (1,), (2,), (3,))
    assert _moments.monomials(3, -1) == () and _moments.monomials(2, 0) == ((0, 0),)
    for d in (1, 2, 3):
        for m in range(5):
            assert len(_moments.monomials(d, m)) == math.comb(m + d, d)


@pytest.mark.parametrize("d, m", [(1, 0), (1, 3), (2, 1), (2, 3), (3, 0), (3, 2), (3, 3)])
def test_orthonormal_bases(d, m):
    mono = _moments.monomials(d, m)
    C = _moments.orthonormal_basis(d, m)
    assert C.dtype == DT and tuple(C.shape) == (len(mono), len(mono))
    assert torch.equal(C, torch.tril(C)) and bool((C.diagonal() > 0).all())
    # C G C^T in exact arithmetic (the float coefficients are exact rationals), so that only the
    # rounding of the coefficients shows, not the cancellation of a float product
    gram = [[Fraction(math.factorial(d) * math.prod(math.factorial(a + b) for a, b in zip(x, y)),
                      math.factorial(sum(x) + sum(y) + d)) for y in mono] for x in mono]
    coef = [[Fraction(v) for v in row] for row in C.tolist()]
    n = len(mono)
    for i in range(n):
        for j in range(i + 1):
            ip = sum(coef[i][a] * gram[a][b] * coef[j][b] for a in range(i + 1) for b in range(j + 1))
            assert abs(float(ip - (i == j))) < 1e-14, (i, j, float(ip))
    assert C[0, 0].item() == 1.0                                      # q_0 = 1 in every dimension


def test_reference_values_of_the_test_bases():
    r = torch.linspace(0, 1, 9, dtype=DT)[:, None]
    q = _moments.monomial_values(r, torch.tensor(_moments.monomials(1, 2))) @ _moments.orthonormal_basis(1, 2).T
    assert torch.equal(q[:, 0], torch.ones(9, dtype=DT))
    _close(q[:, 1], math.sqrt(3) * (2 * r[:, 0] - 1), 1e-15)
    _close(q[:, 2], math.sqrt(5) * (6 * r[:, 0] ** 2 - 6 * r[:, 0] + 1), 1e-14)     # shifted Legendre
    t = _points(2, 20, seed=1)
    q = _moments.monomial_values(t, torch.tensor(_moments.monomials(2, 1))) @ _moments.orthonormal_basis(2, 1).T
    _close(q[:, 0], torch.ones(len(t), dtype=DT), 0)
    _close(q[:, 1], math.sqrt(2) * (3 * t[:, 0] - 1), 1e-15)
    _close(q[:, 2], math.sqrt(6) * (t[:, 0] + 2 * t[:, 1] - 1), 1e-15)


def test_monomial_values_without_negative_powers():
    pts = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.25]], dtype=DT)
    exps = torch.tensor(_moments.monomials(3, 4))
    v = _moments.monomial_values(pts, exps)
    assert bool(torch.isfinite(v).all())
    expected = torch.tensor([[float(np.prod([p ** a for p, a in zip(row, e)])) for e in exps.tolist()]
                             for row in pts.tolist()], dtype=DT)
    _close(v, expected, 1e-16)
    assert tuple(_moments.monomial_values(pts[:0], exps).shape) == (0, len(exps))


# ----------------------------------------------------------------------------
# degree 1, duality, conditioning, span
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cell", CELLS)
def test_degree_one_reproduces_the_closed_forms(family, cell):
    fam = get_family(family)
    pts = _points(cell.dim, 25, seed=2)
    value, deriv = _evaluate(_moments._build(family, cell, 1), pts)
    closed = fam.tabulate(cell, 1, pts)
    _close(value, closed["value"], 1e-14)
    _close(deriv, closed[fam.derivative], 1e-14)
    for general, today in zip(_moments._functionals(family, cell, 1), fam.dual(cell, 1)):
        assert (general is None) == (today is None)
        if general is not None:
            assert torch.equal(general[0], today[0]) and torch.equal(general[1], today[1])


@pytest.mark.parametrize("family, cell, degree", CASES)
def test_duality_through_dual(family, cell, degree):
    fam = get_family(family)
    L = _functionals_matrix(family, cell, degree, lambda eta: fam.tabulate(cell, degree, eta)["value"])
    nb = sum(k * n for k, n in zip(fam.dofs_per_entity(cell, degree),
                                    (cell.n_vertex, cell.n_edge) + ((len(cell.face),) if cell.dim == 3 else ()) + (1,)))
    assert tuple(L.shape) == (nb, nb)
    _close(L, torch.eye(nb, dtype=DT), 1e-12)
    if degree > 1:
        el = _moments.element(family, cell, degree)
        # the residual of the cached tables (measured at most 1.2e-13, N1curl at k = 4 in 3-D)
        assert el.residual < 1e-12
        assert el.condition < 1e3, el.condition


@pytest.mark.parametrize("family, cell, degree", [c for c in CASES if c[2] > 1])
def test_monomial_spanning_set_gives_the_same_basis(family, cell, degree):
    pts = _points(cell.dim, 15, seed=3)
    a = _evaluate(_moments.element(family, cell, degree), pts)
    b = _evaluate(_moments._build(family, cell, degree, kind="monomial"), pts)
    for x, y in zip(a, b):
        _close(y, x, 1e-11)


def _space_fields(family, dim, degree):
    """[P, m, D] fields at η: the monomial fields of P_{k-1}^D and the extension of the space."""
    def fn(eta):
        low = _moments.monomial_values(eta, torch.tensor(_moments.monomials(dim, degree - 1)))   # [P, n]
        out = [low[:, :, None] * torch.eye(dim, dtype=DT)[c] for c in range(dim)]
        top = low[:, [i for i, a in enumerate(_moments.monomials(dim, degree - 1)) if sum(a) == degree - 1]]
        if family == "RT":
            out.append(top[:, :, None] * eta[:, None, :])
        elif dim == 2:
            out.append(top[:, :, None] * torch.stack([-eta[:, 1], eta[:, 0]], -1)[:, None, :])
        else:
            for i in range(3):
                e = torch.eye(3, dtype=DT)[i].expand_as(eta)
                out.append(top[:, :, None] * torch.linalg.cross(eta, e)[:, None, :])
        return torch.cat(out, dim=1)
    return fn


@pytest.mark.parametrize("family, cell, degree", CASES)
def test_the_functionals_reproduce_the_space(family, cell, degree):
    fam = get_family(family)
    fn = _space_fields(family, cell.dim, degree)
    L = _functionals_matrix(family, cell, degree, fn)                       # [nb, m]: DOFs of each field
    pts = _points(cell.dim, 20, seed=4)
    basis = fam.tabulate(cell, degree, pts)["value"]                        # [P, nb, D]
    _close(torch.einsum("pic,im->pmc", basis, L), fn(pts), 1e-12)


@pytest.mark.parametrize("family, cell, degree", [c for c in CASES if c[2] > 1])
def test_the_basis_lies_in_the_space(family, cell, degree):
    el = _moments.element(family, cell, degree)
    top = torch.tensor([sum(a) == degree for a in _moments.monomials(cell.dim, degree)])
    eta = _points(cell.dim, 30, seed=5)
    mono = _moments.monomial_values(eta, el.exponents)[:, top]
    p = torch.einsum("pa,iac->pic", mono, el.value[:, top])                 # top-degree part [P, nb, D]
    scale = el.value.abs().max().item()
    if family == "N1curl":                                                  # S_k: p(η) · η = 0
        _close((p * eta[:, None, :]).sum(-1) / scale, torch.zeros(p.shape[:2], dtype=DT), 1e-13)
    else:                                                                   # η q: p_c η_d = p_d η_c
        cross = p[..., :, None] * eta[:, None, None, :] - p[..., None, :] * eta[:, None, :, None]
        _close(cross / scale, torch.zeros_like(cross), 1e-13)


@pytest.mark.parametrize("family, cell, degree", CASES)
def test_derivative_tables_equal_autograd(family, cell, degree):
    fam = get_family(family)
    pts = _points(cell.dim, 12, seed=6).requires_grad_(True)
    tab = fam.tabulate(cell, degree, pts)
    value = tab["value"]
    D = cell.dim
    # value[p] depends on pts[p] only: the gradient of a sum over points is the pointwise gradient
    J = torch.stack([torch.stack([torch.autograd.grad(value[:, i, c].sum(), pts, retain_graph=True)[0]
                                  for c in range(D)], -2) for i in range(value.shape[1])], 1)   # [P, nb, c, l]
    if family == "RT":
        expected = sum(J[..., c, c] for c in range(D))
    elif D == 2:
        expected = J[..., 1, 0] - J[..., 0, 1]
    else:
        expected = torch.stack([J[..., 2, 1] - J[..., 1, 2], J[..., 0, 2] - J[..., 2, 0],
                                J[..., 1, 0] - J[..., 0, 1]], -1)
    deriv = tab[fam.derivative]
    assert bool(torch.isfinite(deriv).all()) and bool(torch.isfinite(value).all())
    _close(deriv.detach(), expected, 1e-12)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cell", CELLS)
def test_tabulate_shapes_empty_batch_and_errors(family, cell):
    fam = get_family(family)
    D = cell.dim
    for degree in (2, 3, 4):
        nb = sum(k * n for k, n in zip(fam.dofs_per_entity(cell, degree),
                                        (cell.n_vertex, cell.n_edge) + ((4,) if D == 3 else ()) + (1,)))
        dshape = (3,) if (family == "N1curl" and D == 3) else ()
        for n in (0, 3):
            tab = fam.tabulate(cell, degree, torch.rand(n, D, dtype=DT) / D)
            assert set(tab) == {"value", fam.derivative}
            assert tuple(tab["value"].shape) == (n, nb, D) and tab["value"].dtype == DT
            assert tuple(tab[fam.derivative].shape) == (n, nb) + dshape
        with pytest.raises(ValueError):
            fam.tabulate(cell, degree, torch.rand(3, D + 1, dtype=DT))
    for bad in (0, 5):
        with pytest.raises(NotImplementedError):
            fam.tabulate(cell, bad, torch.rand(3, D, dtype=DT))
        with pytest.raises(NotImplementedError):
            fam.dual(cell, bad)


# ----------------------------------------------------------------------------
# dual(), supports, counts
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("family, cell, degree", [c for c in CASES if c[2] > 1])
def test_dual_rules_shapes_and_copies(family, cell, degree):
    fam = get_family(family)
    D, k = cell.dim, degree
    dual = fam.dual(cell, k)
    counts = fam.dofs_per_entity(cell, k)
    assert len(dual) == D + 1
    rules = {1: Line.get_quadrature(max(9, 2 * k), DT, torch.device("cpu")),
             2: Triangle.get_quadrature(max(8, 2 * k), DT, torch.device("cpu")),
             3: Tetrahedron.get_quadrature(max(8, 2 * k), DT, torch.device("cpu"))}
    for d in range(D + 1):
        if counts[d] == 0:
            assert dual[d] is None, d
            continue
        points, weights = dual[d]
        w, r = rules[d]
        assert torch.equal(points, r)
        if family == "RT" and d == D - 1:
            m, c = k - 1, 0
            assert tuple(weights.shape) == (counts[d], len(w))
        else:
            m, c = (k - d, d) if family == "N1curl" else (k - 2, D)
            assert tuple(weights.shape) == (counts[d], len(w), c)
        q = _moments.monomial_values(r, torch.tensor(_moments.monomials(d, m)).reshape(-1, d)) \
            @ _moments.orthonormal_basis(d, m).T                            # [Q, n_s]
        expected = w[:, None] * q
        if c == 0:
            _close(weights, expected.T, 1e-15)
        else:
            for j in range(counts[d]):
                s, i = divmod(j, c)
                _close(weights[j, :, i], expected[:, s], 1e-15)
                others = [x for x in range(c) if x != i]
                assert bool((weights[j][:, others] == 0).all())
    # copies: changing what dual() returned changes nothing
    first = dual[D - 1][1].clone()
    dual[D - 1][1].mul_(-3.0)
    dual[D - 1][0].add_(1.0)
    again = fam.dual(cell, k)
    assert torch.equal(again[D - 1][1], first)
    assert again[D - 1][1].data_ptr() != _moments.element(family, cell, k).dual[D - 1][1].data_ptr()


def test_supports_and_dofs_per_entity():
    for family in FAMILIES:
        fam = get_family(family)
        for cell in CELLS:
            for k in (1, 2, 3, 4, np.int64(3)):
                assert fam.supports(cell, k)
            for k in (0, -1, 5, True, False, 1.0, 2.5, "2", None):
                assert not fam.supports(cell, k), k
        for cell in (Line, Quadrilateral, Hexahedron):
            assert not fam.supports(cell, 2)
    n1, rt = get_family("N1curl"), get_family("RT")

    def nb(fam, cell, k):
        return sum(a * b for a, b in zip(fam.dofs_per_entity(cell, k), (3, 3, 1) if cell is Triangle else (4, 6, 4, 1)))
    for k in (1, 2, 3, 4):
        assert n1.dofs_per_entity(Triangle, k) == (0, k, k * (k - 1))
        assert n1.dofs_per_entity(Tetrahedron, k) == (0, k, k * (k - 1), k * (k - 1) * (k - 2) // 2)
        assert rt.dofs_per_entity(Triangle, k) == (0, k, k * (k - 1))
        assert rt.dofs_per_entity(Tetrahedron, k) == (0, 0, k * (k + 1) // 2, k * (k - 1) * (k + 1) // 2)
        assert nb(n1, Triangle, k) == k * (k + 2) and nb(rt, Triangle, k) == k * (k + 2)
        assert nb(n1, Tetrahedron, k) == k * (k + 2) * (k + 3) // 2
        assert nb(rt, Tetrahedron, k) == k * (k + 1) * (k + 3) // 2
    with pytest.raises(ValueError):
        _moments.element("Lagrange", Triangle, 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_everything_supports_rejects_raises(family):
    # True == 1 and 1.0 == 1 in Python: the degree-1 branch must not be reached for them, nor for other cells
    fam = get_family(family)
    for cell in CELLS:
        pts = _points(cell.dim, 3, seed=7)
        for k in (0, -1, 5, 6, True, False, 1.0, 2.0, 2.5, "2", None, np.float64(1.0)):
            assert not fam.supports(cell, k), k
            for call in (lambda: fam.tabulate(cell, k, pts), lambda: fam.dual(cell, k),
                         lambda: fam.dofs_per_entity(cell, k)):
                with pytest.raises(NotImplementedError):
                    call()
        # an integer type other than int is supported, and degree 1 stays the closed form bit for bit
        one = fam.tabulate(cell, 1, pts)
        np_one = fam.tabulate(cell, np.int64(1), pts)
        assert all(torch.equal(one[key], np_one[key]) for key in one)
        assert fam.dofs_per_entity(cell, np.int64(3)) == fam.dofs_per_entity(cell, 3)
    for cell in (Line, Quadrilateral, Hexahedron):
        for k in (1, 2):
            pts = torch.full((2, cell.dim), 0.25, dtype=DT)
            for call in (lambda: fam.tabulate(cell, k, pts), lambda: fam.dual(cell, k),
                         lambda: fam.dofs_per_entity(cell, k)):
                with pytest.raises(NotImplementedError):
                    call()


@pytest.mark.parametrize("family, cell, degree", [(f, c, k) for f in FAMILIES for c in CELLS for k in (1, 2, 4)])
def test_points_given_as_sequences_are_read_as_float64(family, cell, degree):
    fam = get_family(family)
    rows = [[0.1, 0.2, 0.3][:cell.dim], [0.7, 0.1, 0.05][:cell.dim], [1 / 3, 1 / 7, 1 / 11][:cell.dim]]
    exact = fam.tabulate(cell, degree, torch.tensor(rows, dtype=DT))
    for given in (rows, tuple(tuple(r) for r in rows), np.array(rows)):
        got = fam.tabulate(cell, degree, given)
        assert all(torch.equal(got[key], exact[key]) for key in exact), type(given)
    # tensors keep the semantics of .to(): a float32 tensor is widened, not re-read
    t32 = torch.tensor(rows, dtype=torch.float32)
    got = fam.tabulate(cell, degree, t32)
    ref = fam.tabulate(cell, degree, t32.to(DT))
    assert all(torch.equal(got[key], ref[key]) for key in ref)


@pytest.mark.parametrize("family, cell, degree", [c for c in CASES if c[2] > 1])
def test_derivative_tables_are_kept_over_the_lower_degree_monomials(family, cell, degree):
    el = _moments.element(family, cell, degree)
    D = cell.dim
    assert el.deriv.shape[1] == math.comb(degree - 1 + D, D) < el.exponents.shape[0] == math.comb(degree + D, D)
    assert torch.equal(el.exponents[:el.deriv.shape[1]].sum(-1) <= degree - 1,
                       torch.ones(el.deriv.shape[1], dtype=torch.bool))


# ----------------------------------------------------------------------------
# the cache and inference mode
# ----------------------------------------------------------------------------
def _mesh(dim):
    import meshio
    from tensormesh import Mesh
    if dim == 2:
        pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1.2]], dtype=float)
        cells = [("triangle", np.array([[0, 1, 2], [3, 2, 1]]))]
    else:
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.1]], dtype=float)
        cells = [("tetra", np.array([[0, 1, 2, 3], [4, 2, 1, 3]]))]
    return Mesh(meshio.Mesh(points=pts, cells=cells))


def test_a_first_use_under_inference_mode_leaves_ordinary_tensors():
    saved = dict(_moments._CACHE)
    _moments._CACHE.clear()
    try:
        mesh = _mesh(3)
        V = FunctionSpace(mesh, "N1curl", 3)
        pts = torch.full((2, 3), 0.2, dtype=DT)
        with torch.inference_mode():
            tab = V.tabulate(pts)
            u = V.interpolate(lambda x: torch.stack([x[:, 1] ** 2, x[:, 0], x[:, 2] * x[:, 0]], -1))
            get_family("RT").tabulate(Triangle, 2, pts[:, :2])
            get_family("RT").dual(Tetrahedron, 4)
        assert tab["value"].is_inference() and u.is_inference()
        assert set(_moments._CACHE) >= {("N1curl", Tetrahedron, 3), ("RT", Triangle, 2), ("RT", Tetrahedron, 4)}
        for el in _moments._CACHE.values():
            tensors = [el.exponents, el.value, el.deriv, el.singular_values]
            tensors += [t for item in el.dual if item is not None for t in item]
            assert not any(t.is_inference() for t in tensors)
        # autograd afterwards, through the space, an evaluator and the family
        points = mesh.points.detach().clone().requires_grad_(True)
        ev = V.evaluator(quadrature_order=6)
        w = torch.randn(V.n_dofs, dtype=DT, requires_grad=True)
        ev.update_points(points)
        (ev.value(w).pow(2).sum() + ev.curl(w).sum()).backward()
        assert points.grad is not None and w.grad is not None
        eta = pts.clone().requires_grad_(True)
        get_family("RT").tabulate(Tetrahedron, 4, eta)["value"].sum().backward()
        assert eta.grad is not None
    finally:
        _moments._CACHE.clear()
        _moments._CACHE.update(saved)
