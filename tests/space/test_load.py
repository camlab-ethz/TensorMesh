"""Tests of ``load`` on ``SpaceEvaluator`` and ``TraceEvaluator``: the transpose of evaluation.

Specification: section 2.1 of the DG design (draft 3), with constraint 4 of section 1 and the tests of
section 5, item 1. ``ev.load(*, value=None, derivative=None)`` and ``tr.load(side, *, value=None,
derivative=None)`` return ``r[..., i] = sum_cells sum_q (value . phi_i(x_q) + derivative . Dphi_i(x_q))``
with the mapped basis of the space, no quadrature weight and no conjugation; on a trace the basis of the
cell on ``side``, every listed facet contributing (repeats included).

Every expected value comes from my own mapped bases (``_reference.tables`` / ``trace_basis``: my own
geometry, Whitney / RT / nodal bases, matching points from facet_embed and EMBEDS) through
``_reference.dense_load``, from the already tested ``value`` / ``grad`` / ``curl`` / ``div`` of the same
evaluator (the transpose identity), or from ``SpaceAssembler.assemble_vector`` /
``SpaceFacetAssembler.assemble_vector`` -- never from ``load`` itself.

Skipped with "feature not implemented yet" while ``SpaceEvaluator`` has no attribute ``load``; once it
has one, a missing ``TraceEvaluator.load`` fails.
"""
import copy

import pytest
import torch

from . import _reference as R
from ._reference import DT, close, needs_space

if R.HAVE_SPACE:
    from tensormesh.space import FunctionSpace, SpaceEvaluator
    HAVE_LOAD = hasattr(SpaceEvaluator, "load")
else:                                                    # pragma: no cover - the space layer always exists here
    HAVE_LOAD = False

pytestmark = [needs_space, pytest.mark.skipif(
    not HAVE_LOAD, reason="feature not implemented yet: SpaceEvaluator has no attribute load")]

SIDES = ("minus", "plus")
CELL_ORDER = 3
FACET_ORDER = 3

#: (mesh fixture, family, degree): Lagrange P1 to P3 in 2-D, P1 to P2 in 3-D, DG 0 to 3, N1curl, RT, on
#: straight (sheared, shuffled, both orientations) and curved meshes
CASES_2D = [(name, fam, deg) for name in ("tri", "tri6c")
            for fam, deg in (("Lagrange", 1), ("Lagrange", 2), ("Lagrange", 3), ("DG", 0), ("DG", 1), ("DG", 2),
                             ("DG", 3), ("N1curl", 1), ("RT", 1))]
CASES_3D = [(name, fam, deg) for name in ("tet", "tet10c")
            for fam, deg in (("Lagrange", 1), ("Lagrange", 2), ("DG", 0), ("DG", 1), ("DG", 2), ("DG", 3),
                             ("N1curl", 1), ("RT", 1))]
CASES = CASES_2D + CASES_3D
#: a smaller set for the costlier properties
SOME = [("tri", "N1curl", 1), ("tri6c", "RT", 1), ("tri6c", "Lagrange", 2), ("tri", "DG", 2),
        ("tet", "RT", 1), ("tet10c", "N1curl", 1), ("tet10c", "DG", 1), ("tet", "Lagrange", 2)]


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rand(shape, seed, dtype=DT):
    g = gen(seed)
    if dtype.is_complex:
        real = torch.randn(tuple(shape), generator=g, dtype=DT)
        imag = torch.randn(tuple(shape), generator=g, dtype=DT)
        return torch.complex(real, imag).to(dtype)
    return torch.randn(tuple(shape), generator=g, dtype=DT).to(dtype)


def derivative(ev, u, side=None):
    name = ev.space.derivative
    return getattr(ev, name)(u) if side is None else getattr(ev, name)(u, side)


def value_shape(V):
    return tuple(V.value_shape)


def der_shape(V):
    return tuple(V.derivative_shape)


def cell_args(V, ev, lead=(), seed=0, dtype=DT):
    E, Q = V.cell_dofs.shape[0], ev.n_quadrature
    return (rand(lead + (E, Q) + value_shape(V), seed, dtype), rand(lead + (E, Q) + der_shape(V), seed + 1, dtype))


def trace_args(V, tr, lead=(), seed=0, dtype=DT):
    F, Q = tr.facets.shape[0], tr.n_quadrature
    return (rand(lead + (F, Q) + value_shape(V), seed, dtype), rand(lead + (F, Q) + der_shape(V), seed + 1, dtype))


def my_cell_tables(name, family, degree, order=CELL_ORDER, points=None):
    mesh = R.fixture(name)
    return R.full_tables(mesh, family, degree, R.library_rule(mesh.entities.dim, order), points=points)


def pair_sum(a, b):
    """sum(a * b) over all entries (no conjugation), complex-safe."""
    dtype = torch.promote_types(a.dtype, b.dtype)
    return (a.to(dtype) * b.to(dtype)).sum()


# ======================================================================================
# cells: the transpose of value and of the derivative
# ======================================================================================
# catches (test 1): a load that applies the quadrature weight (JxW), pulls the arguments back with the
# untransposed Jacobian (N1curl, RT: the fixtures' Jacobians are not symmetric), with |det J| instead of
# the signed det J~ on negatively oriented cells (the fixtures have both orientations), with the
# reference tables of another group of cells (cell_perm), scatters into the wrong DOFs, or drops the
# derivative or the value when both are given: load equals the transpose of my own mapped tables
# (dense_load) for the value, the derivative and both together, and satisfies the transpose identity
# with the already tested value / derivative for random u
@pytest.mark.parametrize("name, family, degree", CASES)
def test_cell_load_is_the_transpose_of_evaluation(name, family, degree):
    mesh = R.fixture(name)
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    tables = my_cell_tables(name, family, degree)
    w_val, w_der = cell_args(V, ev, seed=3)
    r_val = ev.load(value=w_val)
    r_der = ev.load(derivative=w_der)
    r_both = ev.load(value=w_val, derivative=w_der)
    for r in (r_val, r_der, r_both):
        assert tuple(r.shape) == (V.n_dofs,) and r.dtype == DT
    close(r_val, R.dense_load(tables, V.cell_dofs, V.n_dofs, value=w_val), what="load(value=w)")
    close(r_der, R.dense_load(tables, V.cell_dofs, V.n_dofs, derivative=w_der), what="load(derivative=w)")
    close(r_both, R.dense_load(tables, V.cell_dofs, V.n_dofs, value=w_val, derivative=w_der),
          what="load(value=, derivative=)")
    for seed in (5, 6):
        u = rand((V.n_dofs,), seed)
        close(pair_sum(r_val, u), pair_sum(w_val, ev.value(u)), what="(load(value=w) u) = (w value(u))")
        close(pair_sum(r_der, u), pair_sum(w_der, derivative(ev, u)), what="(load(derivative=w) u) = (w Du)")
    assert torch.equal(mesh.points, R.fixture(name).points)


# catches (test 1): conjugation of the arguments or of the result (a Hermitian transpose), a real part
# taken somewhere, the imaginary part dropped: with complex u and w that both have imaginary parts,
# (load(w) * u).sum() == (w * value(u)).sum() without conjugation, and load is complex-linear
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tri6c", "DG", 2), ("tet10c", "RT", 1),
                                                  ("tet", "Lagrange", 2)])
def test_cell_load_complex_without_conjugation(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    tables = my_cell_tables(name, family, degree)
    w_val, w_der = cell_args(V, ev, seed=11, dtype=torch.complex128)
    u = rand((V.n_dofs,), 13, torch.complex128)
    assert float(w_val.imag.abs().max()) > 0.1 and float(u.imag.abs().max()) > 0.1
    r = ev.load(value=w_val, derivative=w_der)
    assert r.dtype == torch.complex128
    close(r, R.dense_load(tables, V.cell_dofs, V.n_dofs, value=w_val, derivative=w_der), what="complex load")
    close(pair_sum(r, u), pair_sum(w_val, ev.value(u)) + pair_sum(w_der, derivative(ev, u)),
          what="no conjugation")
    close(r, ev.load(value=w_val.real, derivative=w_der.real) + 1j * ev.load(value=w_val.imag, derivative=w_der.imag),
          what="complex linearity")


# catches (test 1): batch dimensions lost, flattened in the wrong order or summed: arguments with two
# leading dimensions give [B1, B2, n_dofs] equal to a loop over the batch
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet", "DG", 1), ("tri", "Lagrange", 3)])
def test_cell_load_batched(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    w_val, w_der = cell_args(V, ev, lead=(2, 3), seed=17)
    r = ev.load(value=w_val, derivative=w_der)
    assert tuple(r.shape) == (2, 3, V.n_dofs)
    for i in range(2):
        for j in range(3):
            close(r[i, j], ev.load(value=w_val[i, j], derivative=w_der[i, j]), what="batch entry (%d, %d)" % (i, j))
    close(r, R.dense_load(my_cell_tables(name, family, degree), V.cell_dofs, V.n_dofs, value=w_val, derivative=w_der),
          what="batched load")


# ======================================================================================
# traces: both sides, repeats, boundary facets
# ======================================================================================
# catches (test 1): a trace load that scatters the plus side into the minus cell (or the reverse), uses
# the basis of the wrong cell or the cell's own local facet points instead of the matching points,
# loses repeated facets (a facet listed twice contributes twice), applies FxW or conjugates: on a
# shuffled list of interior facets with repeats both sides equal dense_load of my own side tables; on all
# facets (interior and boundary mixed, shuffled, repeats) the minus side does, and the plus side raises
# ValueError as value does
@pytest.mark.parametrize("name, family, degree", CASES)
def test_trace_load_on_both_sides_with_repeats(name, family, degree):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = R.space(name, family, degree)
    interior = R.shuffled(ent.interior_facets, seed=21, repeats=3)
    tr = V.trace(interior, FACET_ORDER)
    for s, side in enumerate(SIDES):
        tables, cells = R.side_full_tables(mesh, family, degree, interior, side, FACET_ORDER)
        dofs = V.cell_dofs[cells]
        w_val, w_der = trace_args(V, tr, seed=23 + s)
        close(tr.load(side, value=w_val), R.dense_load(tables, dofs, V.n_dofs, value=w_val), what="%s value" % side)
        close(tr.load(side, derivative=w_der), R.dense_load(tables, dofs, V.n_dofs, derivative=w_der),
              what="%s derivative" % side)
        r = tr.load(side, value=w_val, derivative=w_der)
        close(r, R.dense_load(tables, dofs, V.n_dofs, value=w_val, derivative=w_der), what="%s both" % side)
        u = rand((V.n_dofs,), 29 + s)
        close(pair_sum(r, u), pair_sum(w_val, tr.value(u, side)) + pair_sum(w_der, derivative(tr, u, side)),
              what="%s transpose identity" % side)
    every = R.shuffled(torch.arange(ent.n_facet), seed=31, repeats=3)
    tr = V.trace(every, FACET_ORDER)
    tables, cells = R.side_full_tables(mesh, family, degree, every, "minus", FACET_ORDER)
    w_val, w_der = trace_args(V, tr, seed=37)
    close(tr.load("minus", value=w_val, derivative=w_der),
          R.dense_load(tables, V.cell_dofs[cells], V.n_dofs, value=w_val, derivative=w_der), what="mixed facets")
    with pytest.raises(ValueError):
        tr.load("plus", value=w_val)
    with pytest.raises(ValueError):
        tr.load("plus", derivative=w_der)


# catches (test 1): repeated facets counted once (a scatter that overwrites instead of accumulating, or
# that deduplicates facet ids): a trace listing every interior facet twice loads exactly twice what the
# trace of the facets listed once loads, for both sides
@pytest.mark.parametrize("name, family, degree", [("tri6c", "DG", 1), ("tet", "N1curl", 1)])
def test_trace_load_counts_repeats(name, family, degree):
    ent = R.fixture(name).entities
    V = R.space(name, family, degree)
    once = ent.interior_facets.cpu()
    twice = torch.cat([once, once])
    tr1, tr2 = V.trace(once, FACET_ORDER), V.trace(twice, FACET_ORDER)
    w_val, w_der = trace_args(V, tr1, seed=41)
    for side in SIDES:
        close(tr2.load(side, value=torch.cat([w_val, w_val]), derivative=torch.cat([w_der, w_der])),
              2 * tr1.load(side, value=w_val, derivative=w_der), what="repeats, %s" % side)


# catches (test 1): conjugation on facets, batch dimensions of trace arguments mishandled
@pytest.mark.parametrize("name, family, degree", [("tri6c", "RT", 1), ("tet10c", "DG", 2)])
def test_trace_load_complex_and_batched(name, family, degree):
    mesh = R.fixture(name)
    V = R.space(name, family, degree)
    facets = R.shuffled(mesh.entities.interior_facets, seed=43)
    tr = V.trace(facets, FACET_ORDER)
    for side in SIDES:
        w_val, w_der = trace_args(V, tr, lead=(2,), seed=47, dtype=torch.complex128)
        u = rand((V.n_dofs,), 53, torch.complex128)
        r = tr.load(side, value=w_val, derivative=w_der)
        assert tuple(r.shape) == (2, V.n_dofs) and r.dtype == torch.complex128
        tables, cells = R.side_full_tables(mesh, family, degree, facets, side, FACET_ORDER)
        close(r, R.dense_load(tables, V.cell_dofs[cells], V.n_dofs, value=w_val, derivative=w_der),
              what="complex batched trace load, %s" % side)
        close(pair_sum(r[1], u), pair_sum(w_val[1], tr.value(u, side)) + pair_sum(w_der[1], derivative(tr, u, side)),
              what="no conjugation on facets, %s" % side)


# ======================================================================================
# against the assemblers
# ======================================================================================
def _vector_form(base, derivative_name, name):
    """A one-field linear form f . v + g . Dv (D the space's derivative), base SpaceAssembler or
    SpaceFacetAssembler; the derivative argument is requested by name (gradv, curlv, divv)."""
    if derivative_name == "grad":
        def forward_vector(self, v, gradv, f, g):
            return (f * v).sum() + (g * gradv).sum()
    elif derivative_name == "curl":
        def forward_vector(self, v, curlv, f, g):
            return (f * v).sum() + (g * curlv).sum()
    else:
        def forward_vector(self, v, divv, f, g):
            return (f * v).sum() + (g * divv).sum()
    return type(name, (base,), {"fields": [R.sfield("u", "v")], "forward_vector": forward_vector})


def _weighted(w, weights, shape):
    """w [..., N, Q, *shape] times the weights [N, Q]."""
    return w * weights.reshape(tuple(weights.shape) + (1,) * len(shape))


# catches (test 1): a load that is not the linear form the assemblers integrate -- the quadrature
# weight applied twice or not at all by the caller's convention, other basis functions, another
# numbering: ev.load(value=f JxW, derivative=g JxW) equals SpaceAssembler.assemble_vector of f . v + g . Dv
# at the same order, and the boundary trace's load the vector of SpaceFacetAssembler
@pytest.mark.parametrize("name, family, degree", [("tri", "Lagrange", 2), ("tri6c", "DG", 2), ("tri", "N1curl", 1),
                                                  ("tri6c", "RT", 1), ("tet10c", "Lagrange", 2), ("tet", "DG", 1),
                                                  ("tet10c", "N1curl", 1), ("tet", "RT", 1)])
def test_load_equals_the_assembled_vectors(name, family, degree):
    mesh = R.fixture(name)
    V = R.space(name, family, degree)
    Vol = _vector_form(R.feature("SpaceAssembler"), V.derivative, "LoadVol")
    asm = Vol.from_spaces({"u": V}, quadrature_order=CELL_ORDER)
    assert asm.layout.n_dofs == V.n_dofs
    ev = V.evaluator(CELL_ORDER)
    close(asm.x, ev.x, what="same points")
    f, g = cell_args(V, ev, seed=59)
    b = asm.assemble_vector(quadrature_data={"f": f, "g": g})
    close(ev.load(value=_weighted(f, ev.JxW, value_shape(V)), derivative=_weighted(g, ev.JxW, der_shape(V))), b,
          what="cells: load against assemble_vector")
    Bnd = _vector_form(R.facet_feature(), V.derivative, "LoadBnd")
    bnd = Bnd.from_spaces({"u": V}, quadrature_order=FACET_ORDER)
    tr = V.trace(bnd.facets, FACET_ORDER)
    close(bnd.x, tr.x, what="same facet points")
    f, g = trace_args(V, tr, seed=61)
    b = bnd.assemble_vector(quadrature_data={"f": f, "g": g})
    close(tr.load("minus", value=_weighted(f, tr.FxW, value_shape(V)), derivative=_weighted(g, tr.FxW, der_shape(V))),
          b, what="boundary facets: load against SpaceFacetAssembler.assemble_vector")


# ======================================================================================
# derivatives
# ======================================================================================
def _directional_second(J, p, d, eps=1e-5):
    """(autograd d^2/ds^2 J(p + s d) at s = 0, central difference of the first derivative)."""
    pp = p.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(J(pp), pp, create_graph=True)[0]
    h = torch.autograd.grad((g * d).sum(), pp)[0]
    exact = float((h * d).sum())

    def first(q):
        qq = q.detach().clone().requires_grad_(True)
        return float((torch.autograd.grad(J(qq), qq)[0] * d).sum())
    return exact, (first(p + eps * d) - first(p - eps * d)) / (2 * eps)


# catches (test 1): a load that is not differentiable in its arguments (computed without a graph, under
# no_grad, as the VJP of value without create_graph) or whose gradient is not the evaluation: the
# gradient of c . load(value=w) with respect to w is value(c) and that of c . load(derivative=w) is the
# derivative of c; the second derivative of c . load(w)^2 in w matches finite differences of the first
# (twice differentiable in its arguments)
@pytest.mark.parametrize("name, family, degree", SOME)
def test_load_gradients_with_respect_to_the_arguments(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    ent = R.fixture(name).entities
    tr = V.trace(R.shuffled(ent.interior_facets, seed=67), FACET_ORDER)
    c = rand((V.n_dofs,), 71)
    for obj, args, extra in ((ev, cell_args(V, ev, seed=73), ()), (tr, trace_args(V, tr, seed=79), ("plus",))):
        w_val, w_der = (a.clone().requires_grad_(True) for a in args)
        r = obj.load(*extra, value=w_val, derivative=w_der)
        g_val, g_der = torch.autograd.grad((c * r).sum(), (w_val, w_der))
        close(g_val, obj.value(c, *extra), what="d(c . load)/d value = value(c)")
        close(g_der, derivative(obj, c, *extra), what="d(c . load)/d derivative = D c")
        e = rand(tuple(w_der.shape), 83)

        def J(w):
            return (c * obj.load(*extra, value=w_val.detach(), derivative=w) ** 2).sum()
        w = w_der.detach().clone().requires_grad_(True)
        gw = torch.autograd.grad(J(w), w, create_graph=True)[0]
        hw = torch.autograd.grad((gw * e).sum(), w)[0]
        eps = 1e-6

        def first(x):
            x = x.detach().clone().requires_grad_(True)
            return float((torch.autograd.grad(J(x), x)[0] * e).sum())
        fd = (first(w_der.detach() + eps * e) - first(w_der.detach() - eps * e)) / (2 * eps)
        assert abs(float((hw * e).sum()) - fd) <= 1e-6 * max(1.0, abs(fd)), (float((hw * e).sum()), fd)


# catches (test 1): a load whose geometry is detached from the points (tables mapped with a cached or
# detached Jacobian), or an in-place scatter / in-place pull-back that breaks the second derivative:
# the directional first and second derivatives of c . load(derivative=w) (and of the mapped values of
# N1curl / RT) with respect to the points match central finite differences, on cells and on both sides
# of facets
@pytest.mark.parametrize("name, family, degree", SOME)
def test_load_derivatives_with_respect_to_the_points(name, family, degree):
    mesh = R.fixture(name)
    V = R.space(name, family, degree)
    ent = mesh.entities
    facets = R.shuffled(ent.interior_facets, seed=89)
    c = rand((V.n_dofs,), 97)
    d = rand(tuple(mesh.points.shape), 101) * 0.1
    p0 = mesh.points.detach().clone()
    for kind in ("cells", "minus", "plus"):
        obj = V.evaluator(CELL_ORDER) if kind == "cells" else V.trace(facets, FACET_ORDER)
        extra = () if kind == "cells" else (kind,)
        w_val, w_der = cell_args(V, obj, seed=103) if kind == "cells" else trace_args(V, obj, seed=107)

        def J(points):
            obj.update_points(points)
            r = obj.load(*extra, value=w_val, derivative=w_der)
            return (c * r).sum() + 0.1 * (r ** 2).sum()
        pp = p0.clone().requires_grad_(True)
        g = torch.autograd.grad(J(pp), pp)[0]
        eps = 1e-6
        fd = (float(J(p0 + eps * d)) - float(J(p0 - eps * d))) / (2 * eps)
        got = float((g * d).sum())
        assert abs(got - fd) <= 1e-6 * max(1.0, abs(fd)), (kind, got, fd)
        exact, fd2 = _directional_second(J, p0, d)
        assert abs(exact - fd2) <= 1e-5 * max(1.0, abs(fd2)), (kind, exact, fd2)
        obj.update_points(p0)


# catches (section 2.1, "the scatter is out of place"): an in-place scatter into a buffer kept by the
# evaluator (or into an argument), which changes an earlier result when load is called again, breaks
# its backward, or modifies the arguments: two successive calls give independent results, the first
# still differentiable after the second, and the arguments are unchanged
@pytest.mark.parametrize("name, family, degree", [("tri", "DG", 1), ("tet10c", "N1curl", 1)])
def test_load_is_out_of_place(name, family, degree):
    V = R.space(name, family, degree)
    ent = R.fixture(name).entities
    for obj, make, extra in ((V.evaluator(CELL_ORDER), cell_args, ()),
                             (V.trace(ent.interior_facets, FACET_ORDER), trace_args, ("minus",))):
        w1, d1 = (a.requires_grad_(True) for a in make(V, obj, seed=109))
        w2, d2 = make(V, obj, seed=113)
        keep = (w1.detach().clone(), d1.detach().clone(), w2.clone(), d2.clone())
        r1 = obj.load(*extra, value=w1, derivative=d1)
        first = r1.detach().clone()
        r2 = obj.load(*extra, value=w2, derivative=d2)
        assert r1.data_ptr() != r2.data_ptr()
        close(r1, first, what="the first result after a second call")
        r1.sum().backward()
        close(w1.grad, obj.value(torch.ones(V.n_dofs, dtype=DT), *extra), what="backward of the first result")
        for a, b in zip((w1, d1, w2, d2), keep):
            assert torch.equal(a.detach(), b), "load modified its argument"


# ======================================================================================
# without cells or facets
# ======================================================================================
# catches (section 2.1): an evaluator without cells or a trace without facets that raises, returns a
# tensor of the wrong shape or dtype, or a result detached from the arguments: zeros [..., n_dofs] that
# still depend differentiably on the arguments
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("family, degree", [("DG", 1), ("Lagrange", 1), ("N1curl", 1), ("RT", 1)])
def test_load_without_cells_or_facets(D, family, degree):
    V = FunctionSpace(R.empty_mesh(D), family, degree)
    ev = V.evaluator(2)
    w_val, w_der = (a.requires_grad_(True) for a in cell_args(V, ev, lead=(2,), seed=127))
    assert w_val.shape[1] == 0
    r = ev.load(value=w_val, derivative=w_der)
    assert tuple(r.shape) == (2, V.n_dofs) and r.dtype == DT and bool((r == 0).all())
    assert r.requires_grad
    grads = torch.autograd.grad(r.sum(), (w_val, w_der), allow_unused=False)
    assert [tuple(g.shape) for g in grads] == [tuple(w_val.shape), tuple(w_der.shape)]
    V = R.space("small-tri" if D == 2 else "small-tet", family, degree)
    tr = V.trace([], 2)
    for side in SIDES:
        w_val, w_der = (a.requires_grad_(True) for a in trace_args(V, tr, lead=(3,), seed=131))
        assert w_val.shape[1] == 0
        r = tr.load(side, value=w_val, derivative=w_der)
        assert tuple(r.shape) == (3, V.n_dofs) and bool((r == 0).all()) and r.requires_grad
        torch.autograd.grad(r.sum(), (w_val, w_der), allow_unused=False)


# ======================================================================================
# errors, dtypes, devices
# ======================================================================================
# catches (section 2.1): positional value / derivative accepted (they are keyword-only), non-tensors,
# boolean or integer tensors accepted (TypeError); no argument, different leading dimensions, a wrong
# trailing shape accepted (ValueError); an invalid side, or "plus" on a trace with boundary facets
# (ValueError, as value)
@pytest.mark.parametrize("name, family, degree", [("tri", "DG", 1), ("tet", "N1curl", 1), ("tri", "RT", 1)])
def test_load_errors(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    w_val, w_der = cell_args(V, ev, seed=137)
    with pytest.raises(TypeError):
        ev.load(w_val)
    with pytest.raises(TypeError):
        ev.load(w_val, w_der)
    with pytest.raises(TypeError):
        ev.load(value=w_val.tolist())
    for bad in (w_val > 0, w_val.long(), w_val.to(torch.int32)):
        with pytest.raises(TypeError):
            ev.load(value=bad)
    with pytest.raises(TypeError):
        ev.load(derivative=w_der > 0)
    with pytest.raises(ValueError):
        ev.load()
    with pytest.raises(ValueError):
        ev.load(value=None, derivative=None)
    with pytest.raises(ValueError):
        ev.load(value=w_val, derivative=w_der.expand((2,) + tuple(w_der.shape)))
    E, Q = w_val.shape[:2]
    for bad in (w_val[:, :Q - 1], w_val[:E - 1], w_val[..., None], torch.zeros(E, Q, 5, dtype=DT)):
        with pytest.raises(ValueError):
            ev.load(value=bad)
    for bad in (w_der[:, :Q - 1], torch.zeros(E, Q, 7, dtype=DT), w_der[..., None]):
        with pytest.raises(ValueError):
            ev.load(derivative=bad)
    ent = R.fixture(name).entities
    tr = V.trace(torch.arange(ent.n_facet), FACET_ORDER)
    t_val, t_der = trace_args(V, tr, seed=139)
    with pytest.raises(TypeError):
        tr.load("minus", t_val)
    with pytest.raises(TypeError):
        tr.load(value=t_val)
    for side in ("left", "MINUS", 0, None):
        with pytest.raises(ValueError):
            tr.load(side, value=t_val)
    with pytest.raises(ValueError):
        tr.load("plus", value=t_val)
    with pytest.raises(ValueError):
        tr.load("minus")
    with pytest.raises(ValueError):
        tr.load("minus", value=t_val[:, :1])


# catches (section 2.1): a result in the evaluator's dtype whatever the arguments, or in the
# arguments' dtype whatever the evaluator, a complex argument truncated to real: the result has the
# promotion of the evaluator's precision with the dtypes of the arguments given
@pytest.mark.parametrize("name, family, degree", [("tri", "N1curl", 1), ("tet", "DG", 1)])
def test_load_dtypes(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    w_val, w_der = cell_args(V, ev, seed=149)
    cases = [(torch.float64, torch.float32, None, torch.float64),
             (torch.float64, None, torch.complex64, torch.complex128),
             (torch.float32, torch.float64, None, torch.float64),
             (torch.float32, torch.float32, None, torch.float32),
             (torch.float32, None, torch.complex64, torch.complex64),
             (torch.float32, torch.complex128, None, torch.complex128),
             (torch.float32, torch.float32, torch.complex64, torch.complex64),
             (torch.float32, torch.float64, torch.complex64, torch.complex128)]
    reference = ev.load(value=w_val, derivative=w_der)
    for ev_dtype, val_dtype, der_dtype, expected in cases:
        e = copy.deepcopy(ev).to(ev_dtype)
        assert e.dtype == ev_dtype
        kwargs = {}
        if val_dtype is not None:
            kwargs["value"] = w_val.to(val_dtype)
        if der_dtype is not None:
            kwargs["derivative"] = w_der.to(der_dtype)
        r = e.load(**kwargs)
        assert r.dtype == expected, (ev_dtype, val_dtype, der_dtype, r.dtype)
        want = ev.load(**{k: v.to(torch.complex128 if v.is_complex() else DT) for k, v in kwargs.items()})
        close(r, want, rtol=1e-5, atol=1e-5, what="load in %s" % expected)
    assert reference.dtype == DT


# catches (section 2.1): arguments on another device not moved to the evaluator's (or the result left
# on the arguments' device), results that differ between the CPU and the GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet", "DG", 2)])
def test_load_on_cuda(name, family, degree):
    V = R.space(name, family, degree)
    ev = V.evaluator(CELL_ORDER)
    ent = R.fixture(name).entities
    tr = V.trace(R.shuffled(ent.interior_facets, seed=151), FACET_ORDER)
    for obj, make, extra in ((ev, cell_args, ()), (tr, trace_args, ("plus",))):
        w_val, w_der = make(V, obj, seed=157)
        cpu = obj.load(*extra, value=w_val, derivative=w_der)
        gpu_obj = copy.deepcopy(obj).cuda()
        for args in ((w_val, w_der), (w_val.cuda(), w_der.cuda())):
            r = gpu_obj.load(*extra, value=args[0], derivative=args[1])
            assert r.device.type == "cuda"
            close(r, cpu, what="CUDA load")
