"""Tests 1 and 2 of section 5 of the high-order design (unit 6, draft 3; sections 1 to 4 and 9 normative, section 9
overriding, item 9.7 for the corrections): the families "N1curl" and "RT" of degree 1 to 4 on the reference cells,
through the family protocol only (``get_family(name)``: ``supports``, ``dofs_per_entity``, ``tabulate``, ``dual``).

Every expected value comes from ``_reference.py`` -- my own dual basis (barycentric monomials times the Whitney
1-forms / the lowest-order RT functions; my own functionals of 2.3 with my own orthonormal test bases, built in exact
rational arithmetic; my own rules and entity parametrisations), validated in ``test_reference.py`` against the
reference values of item 9.1, the closed forms of degree 1 and the monomial spanning set of 2.4 -- from the closed
forms of degree 1 written below, from finite differences, and from the library rules that 2.3 names.

Skipped with "feature not implemented yet" while ``get_family("N1curl").supports(Triangle, 2)`` is false.
"""
import math

import numpy as np
import pytest
import torch

from tensormesh.element import Hexahedron, Line, Prism, Pyramid, Quadrilateral, Tetrahedron, Triangle

from . import _reference as R
from ._reference import DT, close

pytestmark = pytest.mark.skipif(
    not R.ho_available(), reason="feature not implemented yet: get_family('N1curl').supports(Triangle, 2) is False")

CPU = torch.device("cpu")
DER = {"N1curl": "curl", "RT": "div"}
CASES = [(f, D, k) for f in R.HO_FAMILIES for D in (2, 3) for k in R.HO_DEGREES]


def fam(name):
    return R.api("get_family")(name)


def der_shape(family, D):
    return (3,) if (family == "N1curl" and D == 3) else ()


def named_rule(d, k):
    """(w [Q], r [Q, d]) of the library rule 2.3 names for the entities of dimension d at degree k."""
    if d == 1:
        w, r = Line.get_quadrature(max(9, 2 * k), DT, CPU)
    elif d == 2:
        w, r = Triangle.get_quadrature(max(8, 2 * k), DT, CPU)
    else:
        w, r = Tetrahedron.get_quadrature(max(8, 2 * k), DT, CPU)
    return w.clone(), r.clone().reshape(-1, d)


# ======================================================================================
# test 1: the protocol, counts, duality, the basis
# ======================================================================================
# catches (2.2, item 9.2, test 1): supports() that accepts 5, 0, -1, True / False (bool is not an integer here), 1.0,
# 2.0 or 2.5 (not numbers.Integral), a string or None, or other cells (Line, quadrilaterals, hexahedra, prisms,
# pyramids), or that rejects a NumPy integer (numbers.Integral) or a degree of 1 to 4; and the family attributes of
# the protocol changed (name, sorted frame, mapping, value shape, derivative); FunctionSpace builds at every degree of
# 1 to 4 and raises NotImplementedError at 5
@pytest.mark.parametrize("family", R.HO_FAMILIES)
def test_supports_and_attributes(family):
    f = fam(family)
    assert f.name == family and f.frame == "sorted"
    assert f.mapping == ("covariant" if family == "N1curl" else "contravariant")
    assert tuple(f.value_shape) == ("D",) and f.derivative == DER[family]
    for cell in (Triangle, Tetrahedron):
        for k in (1, 2, 3, 4, np.int64(2), np.int32(4)):
            assert f.supports(cell, k), (cell.__name__, k)
        for k in (0, -1, 5, 6, True, False, 1.0, 2.0, 2.5, "2", None):
            assert not f.supports(cell, k), (cell.__name__, k)
    for cell in (Line, Quadrilateral, Hexahedron, Prism, Pyramid):
        for k in (1, 2, 3, 4):
            assert not f.supports(cell, k), (cell.__name__, k)
    FS = R.api("FunctionSpace")
    for name in ("small-tri", "small-tet"):
        mesh = R.fixture(name)
        for k in (1, 2, 3, 4):
            V = FS(mesh, family, k)
            assert V.degree == k and V.nb == R.ho_dimension(family, mesh.entities.dim, k)
        with pytest.raises(NotImplementedError):
            FS(mesh, family, 5)


# catches (item 10.2): tabulate or dual of a degree that supports() rejects returning the degree-1 tables (the
# behaviour before this unit) or anything else instead of raising NotImplementedError: 0, -1, 5, 6, True, False, 1.0,
# 2.0, 2.5 on triangles and tetrahedra
@pytest.mark.parametrize("family", R.HO_FAMILIES)
@pytest.mark.parametrize("D", [2, 3])
def test_unsupported_degrees_raise(family, D):
    f = fam(family)
    cell = R.cell_class(D)
    pts = R.random_ref_points(D, 3, seed=15)
    for k in (0, -1, 5, 6, True, False, 1.0, 2.0, 2.5):
        assert not f.supports(cell, k), k
        with pytest.raises(NotImplementedError):
            f.tabulate(cell, k, pts.clone())
        with pytest.raises(NotImplementedError):
            f.dual(cell, k)


# catches (2.1 to 2.3, test 1): wrong DOF counts per entity (table 2.2), a basis of the wrong size or shape (value
# [P, nb, D], curl [P, nb] in 2-D and [P, nb, 3] in 3-D, div [P, nb]), not float64 on the CPU, a missing key
@pytest.mark.parametrize("family, D, k", CASES)
def test_counts_and_shapes(family, D, k):
    f = fam(family)
    cell = R.cell_class(D)
    kd = tuple(int(v) for v in f.dofs_per_entity(cell, k))
    assert kd == R.ho_dofs_per_entity(family, D, k), kd
    N = R.ho_dimension(family, D, k)
    assert sum(a * b for a, b in zip(kd, R.ho_local_counts(D))) == N
    t = f.tabulate(cell, k, R.random_ref_points(D, 5, seed=1))
    assert "value" in t and DER[family] in t, sorted(t)
    value, der = torch.as_tensor(t["value"]), torch.as_tensor(t[DER[family]])
    assert tuple(value.shape) == (5, N, D) and tuple(der.shape) == (5, N) + der_shape(family, D)
    for x in (value, der):
        assert x.dtype == DT and x.device.type == "cpu"


# catches (2.3, 2.4, test 1): a basis that is not dual to the family's own functionals -- an inaccurate solve, a
# spanning set that misses part of the space, functions of an entity in another order, a face or cell
# parametrisation that does not follow the reference entity tables, the two parameters of a face swapped, N_c with
# the opposite sign or normalised, a basis built for other test functions than dual() reports: the weights of dual()
# applied on every entity of the sorted reference cell (protocol order, canonical parameters, the pull-backs of 2.3
# with J~ = I) to tabulate() give the identity (measured with my mock, which follows the construction of 2.4: at most
# 2.4e-12, for N1curl at k = 4 in 3-D; tolerance 1e-10)
@pytest.mark.parametrize("family, D, k", CASES)
def test_duality_through_dual(family, D, k):
    f = fam(family)
    cell = R.cell_class(D)
    L = R.apply_dual(family, D, f.dual(cell, k), lambda eta: torch.as_tensor(f.tabulate(cell, k, eta)["value"]))
    eye = torch.eye(R.ho_dimension(family, D, k), dtype=DT)
    print("[measure] duality through dual(), %s D=%d k=%d: max |L - I| %.1e" % (family, D, k, float((L - eye).abs().max())))
    close(L, eye, rtol=1e-10, atol=1e-10, what="dual() applied to tabulate()")


# catches (2.3, 2.4, test 1): a basis other than the one of 2.3 / 2.4 -- any wrong test function (order, raw
# monomials, the inner product without d!, a sign, component-major vector tests), a wrong pull-back or N_c on the
# reference entities, a wrong order of the entities or of the functions within one, a missing part of the space, an
# inaccurate solve, a derivative that is not the basis's: tabulate equals my own dual basis to 1e-10 in values and
# derivative, at interior points and at points with zero coordinates (vertices, edge points, face centroids); k = 1 is
# compared with the closed forms (measured against my mock, an independent construction along 2.4: at most 1.2e-12
# relative to the largest value, for the curl of N1curl at k = 4 in 3-D)
@pytest.mark.parametrize("family, D, k", CASES)
def test_tabulate_equals_my_basis(family, D, k):
    f = fam(family)
    eta = torch.cat([R.random_ref_points(D, 12, seed=11, margin=0.0), R.ho_zero_points(D)])
    got = f.tabulate(R.cell_class(D), k, eta.clone())
    ref = R.ho_reference_tabulate(family, D, k, eta)
    print("[measure] tabulate vs my basis, %s D=%d k=%d: max |difference| / max |value| %.1e (values), %.1e (%s)" % (
        family, D, k, float((torch.as_tensor(got["value"]) - ref["value"]).abs().max() / ref["value"].abs().max()),
        float((torch.as_tensor(got[DER[family]]) - ref[DER[family]]).abs().max() / ref[DER[family]].abs().max()),
        DER[family]))
    close(torch.as_tensor(got["value"]), ref["value"], rtol=1e-10, atol=1e-10, what="%s values" % family)
    close(torch.as_tensor(got[DER[family]]), ref[DER[family]], rtol=1e-10, atol=1e-10,
          what="%s %s" % (family, DER[family]))


# catches (2.4, test 1): a derivative table that is not the derivative of the value table (a sign, a missing part of
# the spanning set's derivative, the 2-D curl of the other orientation, the divergence of another field): the curl /
# div of tabulate against the five-point stencil of its values (exact for degree <= 4 up to round-off; step 0.03,
# the stencil inside the cell)
@pytest.mark.parametrize("family, D, k", CASES)
def test_derivative_against_finite_differences(family, D, k):
    f = fam(family)
    cell = R.cell_class(D)
    eta = R.random_ref_points(D, 6, seed=12, margin=0.3)
    jac = R.fd5_jacobian(lambda e: torch.as_tensor(f.tabulate(cell, k, e)["value"]), eta, 0.03)
    fd = R.curl_of(jac) if family == "N1curl" else R.div_of(jac)
    close(torch.as_tensor(f.tabulate(cell, k, eta)[DER[family]]), fd, rtol=1e-9, atol=1e-9,
          what="derivative vs finite differences")


# catches (2.1, 2.4, test 1): a basis that does not span R_k / D_k -- linearly dependent functions (rank below the
# dimension) or a space that misses part of P_{k-1}^D or of S_k = rot(eta) P~_{k-1} (2-D) / eta x P~_{k-1}^3 (3-D) or
# of eta P~_{k-1} (RT): every function of the spanning set of 2.4 is a least-squares combination of the tabulated
# functions to round-off, and these are linearly independent
@pytest.mark.parametrize("family, D, k", CASES)
def test_span_is_the_space(family, D, k):
    f = fam(family)
    N = R.ho_dimension(family, D, k)
    eta = R.random_ref_points(D, 4 * N, seed=13, margin=0.0)
    phi = torch.as_tensor(f.tabulate(R.cell_class(D), k, eta)["value"])
    M = phi.permute(0, 2, 1).reshape(-1, N)
    sv = torch.linalg.svdvals(M)
    assert float(sv[-1] / sv[0]) > 1e-8, "linearly dependent basis functions: %s" % sv.tolist()
    target, _ = R.span_monomial(family, D, k, eta)
    T = target.permute(0, 2, 1).reshape(-1, target.shape[1])
    coef = torch.linalg.lstsq(M, T).solution
    res = (M @ coef - T).norm(dim=0) / T.norm(dim=0)
    assert float(res.max()) < 1e-10, "a function of the space is not in the span: residuals %s" % res.tolist()


# catches (2.4, test 1): tabulate that fails or returns NaN at points with zero coordinates (0 ** -1 in a derivative
# of a monomial), or cannot evaluate an empty batch of points ([0, D]: shapes [0, nb, ...])
@pytest.mark.parametrize("family, D, k", CASES)
def test_zero_coordinates_and_an_empty_batch(family, D, k):
    f = fam(family)
    cell = R.cell_class(D)
    N = R.ho_dimension(family, D, k)
    z = R.ho_zero_points(D)
    got = f.tabulate(cell, k, z.clone())
    ref = R.ho_reference_tabulate(family, D, k, z)
    for key in ("value", DER[family]):
        g = torch.as_tensor(got[key])
        assert bool(torch.isfinite(g).all()), "non-finite %s at points with zero coordinates" % key
        close(g, ref[key], rtol=1e-10, atol=1e-10, what="%s at points with zero coordinates" % key)
    empty = f.tabulate(cell, k, torch.zeros(0, D, dtype=DT))
    assert tuple(torch.as_tensor(empty["value"]).shape) == (0, N, D)
    assert tuple(torch.as_tensor(empty[DER[family]]).shape) == (0, N) + der_shape(family, D)


# catches (2.3, items 9.1, 9.2, test 1): test bases other than those of 2.3 -- the monomials of one degree in another
# order (2-D, and the 3-D degree-2 order of 2.3: only the cell moments of RT at k = 4), raw monomials, the inner product
# without d!, a negative sign, vector test functions ordered component-major (j = i n_s + s instead of s c + i) -- and
# rules other than the named ones (Line.get_quadrature(max(9, 2k)), Triangle / Tetrahedron.get_quadrature(max(8,
# 2k))): the points of dual() equal the named rule's exactly, the weights are w_q q_s(r_q) e_i with my test bases;
# q_0 = 1, the edge q_1 = sqrt3 (2r - 1) and the triangle q_1 = sqrt2 (3 r1 - 1), q_2 = sqrt6 (r1 + 2 r2 - 1) (item
# 9.1) read off the weights directly, and the tests are orthonormal under d! int p q by the rule itself
@pytest.mark.parametrize("family, D, k", CASES)
def test_test_bases_and_rules_of_dual(family, D, k):
    dual = fam(family).dual(R.cell_class(D), k)
    seen = set()
    for d, _, m, c in R.ho_entities(family, D, k):
        if d in seen:
            continue
        seen.add(d)
        r, W = (torch.as_tensor(t) for t in dual[d])
        w, r_lib = named_rule(d, k)
        assert torch.equal(r.to(DT), r_lib), "dual()[%d]: not the points of the named rule" % d
        qm = R.ortho_basis(d, m)(r_lib)                                     # [Q, n_s]
        if c is None:
            expected = (w[:, None] * qm).T
        else:
            expected = torch.einsum("q,qs,ik->siqk", w, qm, torch.eye(c, dtype=DT)).reshape(-1, len(w), c)
        close(W.to(DT), expected, rtol=1e-12, atol=1e-13, what="dual()[%d] weights = w_q q_s(r_q) e_i" % d)
        if c is None:
            q = W.to(DT) / w[None, :]
        else:
            q = (W.to(DT) / w[None, :, None])[0::c, :, 0]                   # q_s from the rows j = s c (component 0)
        close(q[0], torch.ones(len(w), dtype=DT), rtol=1e-13, atol=1e-13, what="q_0 = 1 (d = %d)" % d)
        if m >= 1 and d == 1:
            close(q[1], math.sqrt(3) * (2 * r_lib[:, 0] - 1), rtol=1e-12, atol=1e-12, what="edge q_1 (9.1)")
        if m >= 1 and d == 2:
            close(q[1], math.sqrt(2) * (3 * r_lib[:, 0] - 1), rtol=1e-12, atol=1e-12, what="triangle q_1 (9.1)")
            close(q[2], math.sqrt(6) * (r_lib[:, 0] + 2 * r_lib[:, 1] - 1), rtol=1e-12, atol=1e-12,
                  what="triangle q_2 (9.1)")
        gram = math.factorial(d) * torch.einsum("q,iq,jq->ij", w, q, q)
        close(gram, torch.eye(q.shape[0], dtype=DT), rtol=1e-12, atol=1e-12, what="orthonormal tests (d = %d)" % d)


# catches (2.3, items 9.2, test 1): dual() with entries of the wrong number, a rule where 2.2 has no DOF (vertices,
# the edges of 3-D RT, the cell of 3-D N1curl at k = 2) or None where it has some, weights of the wrong shape ([k, Q,
# 1] on edges of N1curl, [., Q, 2] on faces, [., Q, D] on cells, the scalar [., Q] on facets of RT), not float64 on the
# CPU, or that are not copies: two calls share storage, or a caller who modifies the returned tensors in place changes
# what dual() and tabulate() give next (the modification is undone afterwards, from saved copies)
@pytest.mark.parametrize("family, D, k", CASES)
def test_dual_format_and_copies(family, D, k):
    f = fam(family)
    cell = R.cell_class(D)
    kd = R.ho_dofs_per_entity(family, D, k)
    first = f.dual(cell, k)
    assert len(first) == D + 1
    for d in range(D + 1):
        if kd[d] == 0:
            assert first[d] is None, "dual()[%d] should be None (no DOF there)" % d
            continue
        r, W = first[d]
        Q = named_rule(d, k)[0].shape[0]
        scalar = family == "RT" and d == D - 1
        assert tuple(r.shape) == (Q, d), (d, tuple(r.shape))
        assert tuple(W.shape) == ((kd[d], Q) if scalar else (kd[d], Q, d)), (d, tuple(W.shape))
        for t in (r, W):
            assert t.dtype == DT and t.device.type == "cpu"
    second = f.dual(cell, k)
    for d in range(D + 1):
        if first[d] is not None:
            for a, b in zip(first[d], second[d]):
                assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), "dual() returns shared storage"
    eta = R.random_ref_points(D, 4, seed=14)
    before = {key: torch.as_tensor(v).clone() for key, v in f.tabulate(cell, k, eta).items()}
    saved = [None if e is None else (e[0].clone(), e[1].clone()) for e in first]
    try:
        for e in first:
            if e is not None:
                e[0].add_(0.125)
                e[1].mul_(-3.0)
        third = f.dual(cell, k)
        for d in range(D + 1):
            if saved[d] is not None:
                assert torch.equal(third[d][0], saved[d][0]) and torch.equal(third[d][1], saved[d][1]), \
                    "dual()[%d] changed after its result was modified in place" % d
        after = f.tabulate(cell, k, eta)
        for key in before:
            assert torch.equal(torch.as_tensor(after[key]), before[key]), "tabulate changed after dual() was modified"
    finally:
        for e, s in zip(first, saved):
            if e is not None:
                e[0].copy_(s[0])
                e[1].copy_(s[1])


# ======================================================================================
# test 2: degree 1 unchanged
# ======================================================================================
def closed_forms(family, D, eta):
    """The degree-1 bases written from 3.3 of the foundation design: lambda_a grad lambda_b - lambda_b grad lambda_a
    for the edges (a, b) of Element.edge, curl 2 grad lambda_a x grad lambda_b (the scalar 2-D curl); (-1)^m c (eta -
    v_m), c = 1 (2-D) or 2 (3-D), for the facet opposite vertex m, div (-1)^m c D."""
    eta = eta.to(DT)
    lam = torch.cat([1 - eta.sum(-1, keepdim=True), eta], -1)
    G = torch.cat([-torch.ones(1, D, dtype=DT), torch.eye(D, dtype=DT)])
    P = eta.shape[0]
    if family == "N1curl":
        vals, curls = [], []
        for a, b in Triangle.edge.tolist() if D == 2 else Tetrahedron.edge.tolist():
            vals.append(lam[:, a, None] * G[b] - lam[:, b, None] * G[a])
            if D == 2:
                curls.append(torch.full((P,), 2 * float(G[a, 0] * G[b, 1] - G[a, 1] * G[b, 0]), dtype=DT))
            else:
                curls.append((2 * torch.linalg.cross(G[a], G[b], dim=-1)).expand(P, 3))
        return torch.stack(vals, 1), torch.stack(curls, 1)
    c = 1.0 if D == 2 else 2.0
    V = torch.cat([torch.zeros(1, D, dtype=DT), torch.eye(D, dtype=DT)])
    vals = torch.stack([(-1) ** m * c * (eta - V[m]) for m in range(D + 1)], 1)
    divs = torch.stack([torch.full((P,), (-1) ** m * c * D, dtype=DT) for m in range(D + 1)], 1)
    return vals, divs


# catches (constraint 1, item 9.7, test 2): degree 1 changed -- the closed forms replaced by anything that differs
# beyond round-off (another sign or scale, the factor 2 of 3-D RT, another edge order): tabulate(cell, 1) equals the
# closed forms of 3.3 to 1e-14, at interior points, at points with zero coordinates and on an empty batch
@pytest.mark.parametrize("family", R.HO_FAMILIES)
@pytest.mark.parametrize("D", [2, 3])
def test_degree_one_tabulate_is_the_closed_forms(family, D):
    f = fam(family)
    cell = R.cell_class(D)
    eta = torch.cat([R.random_ref_points(D, 9, seed=21, margin=0.0), R.ho_zero_points(D)])
    value, der = closed_forms(family, D, eta)
    got = f.tabulate(cell, 1, eta.clone())
    close(torch.as_tensor(got["value"]), value, rtol=1e-14, atol=1e-14, what="degree-1 values")
    close(torch.as_tensor(got[DER[family]]), der, rtol=1e-14, atol=1e-14, what="degree-1 %s" % DER[family])
    empty = f.tabulate(cell, 1, torch.zeros(0, D, dtype=DT))
    assert torch.as_tensor(empty["value"]).shape[0] == 0
    assert tuple(f.dofs_per_entity(cell, 1)) == R.ho_dofs_per_entity(family, D, 1)


# catches (constraint 1, 2.3, item 9.7, test 2): the degree-1 functionals changed: dual(cell, 1) is exactly
# Line.get_quadrature(9) on the edges of N1curl (weights [1, Q, 1]) and Line.get_quadrature(9) / Triangle.get_quadrature(8)
# on the facets of RT (weights [1, Q]), None elsewhere -- bit for bit (the named rules of 2.3 at k = 1, q_0 = 1)
@pytest.mark.parametrize("family", R.HO_FAMILIES)
@pytest.mark.parametrize("D", [2, 3])
def test_degree_one_dual_is_the_named_rules(family, D):
    dual = fam(family).dual(R.cell_class(D), 1)
    d = 1 if family == "N1curl" else D - 1
    assert len(dual) == D + 1 and all(dual[e] is None for e in range(D + 1) if e != d)
    w, r = named_rule(d, 1)
    points, weights = dual[d]
    assert points.dtype == DT and weights.dtype == DT
    assert torch.equal(points, r), "degree-1 points"
    assert torch.equal(weights, w.reshape(1, -1, 1) if family == "N1curl" else w.reshape(1, -1)), "degree-1 weights"
