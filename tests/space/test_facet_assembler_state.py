"""Mechanics and state of ``SpaceFacetAssembler``: chunking and layout identity (test 12), gradients
(test 14), facet selection (test 15), ``from_assembler`` (test 16) and state (test 17) of section 5 of the
facet-forms design (draft 3), with the items of its section 9 (2, 4 and the from_assembler, selection and
autograd parts of 9).

Expected values come from my own references (_reference.py), from the same assembler unchunked / on
the CPU / freshly built at the reference points, or from finite differences. Measured before writing
them (job 4070411, torch 2.14.1): pickling a weak reference raises TypeError and deepcopy keeps its
referent. Skipped while ``from tensormesh.space import SpaceFacetAssembler`` raises ImportError; the
CUDA tests also need a GPU.
"""
import copy
import pickle

import pytest
import torch

from tensormesh import Mesh
from tensormesh.mesh import MeshEntities
from tensormesh.operator import Condenser

from . import _reference as R
from .test_facet_assembler import facet_class, lib_rule, n1_facet, n1_facet_vector, ref_n1_facet, some_boundary_facets, tan
from ._reference import DT, close

pytestmark = R.needs_facet
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def chunk_form(self, E, F, n, x, A, Z, g, rho, gradrho, w, divw):
    return (n1_facet(self, E, F, n, x, A, Z, g) + rho * (E * F).sum() + (gradrho * E).sum() * (n @ F)
            + (w * E).sum() * (w * F).sum() + divw * (tan(n, E) * tan(n, F)).sum())


def vector_all(self, F, n, x, h, Z, rho, gradrho, w, divw, s):
    return (h * F).sum() + Z * (x * F).sum() + rho * (n @ F) + (gradrho * F).sum() + (w * F).sum() * divw + s * F[0]


def chunk_data(mesh, bnd, W, seed, cplx=False):
    gen = torch.Generator().manual_seed(seed)
    D = mesh.entities.dim
    F_, Q = int(bnd.facets.shape[0]), bnd.n_quadrature

    def rn(*shape):
        t = torch.randn(*shape, generator=gen, dtype=DT)
        return t + 1j * torch.randn(*shape, generator=gen, dtype=DT) if cplx else t
    return dict(A=rn(D, D), Z=rn(F_), g=rn(F_, Q), h=rn(F_, Q, D), rho=rn(mesh.n_points), w=rn(W.n_dofs))


def call(bnd, W, d, **kw):
    return bnd(scalar_data={"A": d["A"]}, facet_data={"Z": d["Z"]}, quadrature_data={"g": d["g"]},
               point_data={"rho": d["rho"]}, field_data={"w": (W, d["w"])}, **kw)


def call_vector(bnd, W, d, **kw):
    return bnd.assemble_vector(scalar_data={"s": 0.7}, facet_data={"Z": d["Z"]}, quadrature_data={"h": d["h"]},
                               point_data={"rho": d["rho"]}, field_data={"w": (W, d["w"])}, **kw)


def n1_bnd(mesh, facets=None, V=None):
    V = FS(mesh, "N1curl", 1) if V is None else V
    return V, facet_class([R.sfield("E", "F")], forward=chunk_form, forward_vector=vector_all).from_spaces(
        {"E": V}, facets=facets)


# ======================================================================================
# test 12: chunked and unchunked; layout identity
# ======================================================================================
# catches (test 12, 2.3): the last, smaller chunk dropped, facet_data / quadrature_data / point_data /
# field_data not sliced with the chunk, values scattered with the edge ids of another chunk, batch_size
# >= F not one chunk -- for the matrix and the vector, real and complex data, every batch size including
# sizes that do not divide the number of facets and sizes beyond it
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_chunked_and_unchunked_agree(name):
    mesh = R.fixture(name)
    W = space(name, "RT", 1)
    facets = some_boundary_facets(mesh, seed=121)
    V, bnd = n1_bnd(mesh, facets=facets, V=space(name, "N1curl", 1))
    F_ = int(bnd.facets.shape[0])
    for cplx in (False, True):
        d = chunk_data(mesh, bnd, W, seed=122, cplx=cplx)
        ref, ref_b = R.dense(call(bnd, W, d)), call_vector(bnd, W, d)
        for bs in (1, 2, 5, F_ - 1, F_, F_ + 3, 10 * F_):
            close(R.dense(call(bnd, W, d, batch_size=bs)), ref, what="batch_size %d of %d facets" % (bs, F_), **TIGHT)
            close(call_vector(bnd, W, d, batch_size=bs), ref_b, what="vector, batch_size %d" % bs, **TIGHT)


# catches (test 12, 2.3): index tensors rebuilt per call (a Condenser built on the first matrix rejects
# the next), other index tensors for complex data, another batch_size, func= with the same executed
# pairs, or after a no-op cast or move; another set of executed pairs sharing them
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_layout_signature_is_stable(name):
    mesh = R.fixture(name)
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    fields = [R.sfield("E", "F"), R.sfield("phi", "psi")]
    bnd = facet_class(fields, forward=lambda self, E, F, phi, psi, n, k: (tan(n, E) * tan(n, F)).sum() * k
                      + phi * psi + (E @ n) * psi).from_spaces({"E": VE, "phi": VP})
    K1 = bnd(scalar_data={"k": 1.0})
    sig = K1.layout_signature
    N = bnd.layout.n_dofs
    cond = Condenser(bnd.layout.boundary_mask("E", selector=torch.tensor([0])), torch.zeros(N, dtype=DT))
    b = torch.ones(N, dtype=DT)
    cond(K1, b)
    F_ = int(bnd.facets.shape[0])
    for kw in ({}, {"batch_size": 3}, {"batch_size": F_ - 1}, {"batch_size": 1}):
        K = bnd(scalar_data={"k": 2.0}, **kw)
        assert K.layout_signature == sig, "repeated call %s: new index tensors" % kw
        cond(K, b)
    assert bnd(scalar_data={"k": 1.0 + 2.0j}).layout_signature == sig, "complex data"
    permuted = lambda k, psi, n, F, phi, E: (tan(n, E) * tan(n, F)).sum() * k + phi * psi + (E @ n) * psi  # noqa: E731
    assert bnd(func=permuted, scalar_data={"k": 1.0}).layout_signature == sig, "func= with the same executed pairs"
    other = bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum())
    assert other.layout_signature != sig
    bnd.double()
    bnd.to("cpu")
    bnd.to(DT)
    K = bnd(scalar_data={"k": 1.0})
    assert K.layout_signature == sig, "a no-op cast or move rebuilt the index tensors"
    cond(K, b)


# catches (test 12, 2.3): the pattern of a pair not "the unique (row DOF, column DOF) pairs among the DOFs
# of the cells behind the selected facets" -- only the facet's closure stored (lowest-order N1curl: 4
# times fewer entries in 3-D; DG has no DOF on a facet at all), repeated entries for a cell behind two
# selected facets, unexecuted pairs stored
@pytest.mark.parametrize("name, family", [("tri", "N1curl"), ("tet", "N1curl"), ("tet", "RT"), ("tri6c", "DG")])
def test_the_pattern_is_every_dof_pair_of_the_cells_behind(name, family):
    mesh = R.fixture(name)
    V = space(name, family, 1)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: (u * v).sum()).from_spaces({"u": V})
    K = bnd()
    cells = mesh.entities.facet_cells.cpu()[mesh.entities.boundary_facets.cpu(), 0]
    cd = V.cell_dofs[cells]
    expected = {(int(a), int(b)) for row in cd.tolist() for a in row for b in row}
    stored = list(zip(K.row_indices.cpu().tolist(), K.col_indices.cpu().tolist()))
    assert len(stored) == len(set(stored)), "repeated entries in the assembler's own pattern"
    assert set(stored) == expected


# catches (test 12, 2.3 of unit 2): an executed pair whose values are zero not stored (sparsity is decided by
# the signature alone; nothing is pruned by value), a pair that is not executed stored
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_executed_pairs_with_zero_values_are_stored(name):
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    bnd = facet_class([R.sfield("E", "F"), R.sfield("phi", "psi")],
                      forward=lambda self, E, F, phi, psi, n: (tan(n, E) * tan(n, F)).sum() + 0.0 * phi * psi
                      ).from_spaces({"E": VE, "phi": VP})
    nE = VE.n_dofs
    K = bnd()
    rows, cols = K.row_indices.cpu(), K.col_indices.cpu()
    for rb, cb in ((0, 0), (0, 1), (1, 0), (1, 1)):
        block = ((rows >= nE) == bool(rb)) & ((cols >= nE) == bool(cb))
        assert bool(block.any()), "the executed pair (%d, %d) must be stored, zeros included" % (rb, cb)
    assert float(K.values[(rows >= nE) & (cols >= nE)].abs().max()) == 0.0
    only = bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum())
    assert bool(((only.row_indices < nE) & (only.col_indices < nE)).all()), "only the executed pair is stored"


# catches (amendment 8 of unit 2 on facets): batch_size >= F not one chunk -- once the verdict is cached the
# integrand is evaluated as often for F, F + 1 and 10 F as unchunked, and more often for F - 1
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_batch_size_beyond_the_facets_is_one_chunk(name):
    V = space(name, "Lagrange", 1)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v: u * v).from_spaces({"u": V})
    F_ = int(bnd.facets.shape[0])
    calls = []

    def counted(u, v, gradu, n):
        calls.append(1)
        return u * v + (gradu @ n) * v
    ref = R.dense(bnd(func=counted))
    counts = {}
    for bs in (-1, F_, F_ + 1, 10 * F_, F_ - 1):
        calls.clear()
        close(R.dense(bnd(func=counted, batch_size=bs)), ref, what="batch_size %d" % bs, **TIGHT)
        counts[bs] = len(calls)
    assert counts[-1] == counts[F_] == counts[F_ + 1] == counts[10 * F_] < counts[F_ - 1], counts


# ======================================================================================
# test 14: gradients with respect to data and points
# ======================================================================================
def functional(K, weights):
    return (K.values * weights[K.row_indices, K.col_indices]).sum()


def gradient_check(bnd, W, base, batch_size, seed):
    """Autograd gradients of a matrix and a vector functional with respect to every data argument and the
    points (the normal and FxW depend on them), against central finite differences in random directions."""
    gen = torch.Generator().manual_seed(seed)
    N = bnd.layout.n_dofs
    weights = torch.randn(N, N, generator=gen, dtype=DT)
    wvec = torch.randn(N, generator=gen, dtype=DT)

    def matrix(t):
        K = bnd(points=t["points"], scalar_data={"A": t["A"]}, facet_data={"Z": t["Z"]}, quadrature_data={"g": t["g"]},
                point_data={"rho": t["rho"]}, field_data={"w": (W, t["w"])}, batch_size=batch_size)
        return functional(K, weights)

    def vector(t):
        b = bnd.assemble_vector(points=t["points"], scalar_data={"s": 0.7}, facet_data={"Z": t["Z"]},
                                quadrature_data={"h": t["h"]}, point_data={"rho": t["rho"]},
                                field_data={"w": (W, t["w"])}, batch_size=batch_size)
        return (b * wvec).sum()
    for run, keys in ((matrix, ["A", "Z", "g", "rho", "w", "points"]), (vector, ["Z", "h", "rho", "w", "points"])):
        theta = {k: v.detach().clone().requires_grad_(k in keys) for k, v in base.items()}
        grads = torch.autograd.grad(run(theta), [theta[k] for k in keys], allow_unused=True)
        for key, g in zip(keys, grads):
            assert g is not None, "no gradient with respect to %s (%s, batch_size %s)" % (key, run.__name__, batch_size)
            direction = torch.randn(base[key].shape, generator=gen, dtype=DT)
            h = 1e-7 if key == "points" else 1e-5
            with torch.no_grad():
                fd = (run(dict(base, **{key: base[key] + h * direction}))
                      - run(dict(base, **{key: base[key] - h * direction}))) / (2 * h)
            close((g * direction).sum(), fd, rtol=1e-5, atol=1e-7,
                  what="d/d%s of the %s functional, batch_size %s" % (key, run.__name__, batch_size))
    bnd.update_points(base["points"])


# catches (test 14): gradients with respect to scalar, facet, quadrature, point and field data and to the
# points (through x, the curved FxW and the normal) that are lost or wrong, unchunked and chunked
# (chunk values detached, the in-place scatter breaking the graph)
@pytest.mark.parametrize("name, batch_size", [("small-tri6c", -1), ("small-tet", -1), ("small-tri6c", 3),
                                              ("small-tet10c", 2)])
def test_gradients_against_finite_differences(name, batch_size):
    mesh = R.fresh(name)
    W = FS(mesh, "RT", 1)
    V, bnd = n1_bnd(mesh)
    base = chunk_data(mesh, bnd, W, seed=141)
    base["points"] = mesh.points.detach().clone()
    gradient_check(bnd, W, base, batch_size=batch_size, seed=142)


# catches (section 9 item 9, test 14): the gradient with respect to the points through the normal alone
# lost (n detached, or treated as a constant): (n . c) v integrates n FxW, whose derivative is not that of
# FxW-weighted constants; the matrix (n . c) u v as well; against finite differences, chunked too
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet10c", "small-tet"])
def test_gradient_through_the_normal(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    V = FS(mesh, "Lagrange", R.facts(name)[1])
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v, n, c: (n @ c) * u * v,
                      forward_vector=lambda self, v, n, c: (n @ c) * v).from_spaces({"u": V})
    c = torch.tensor([0.4, -0.9, 0.6][:D], dtype=DT)
    gen = torch.Generator().manual_seed(143)
    wv = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    base = mesh.points.detach().clone()
    for bs in (-1, 2):
        for kind in ("vector", "matrix"):
            def f(p):
                if kind == "vector":
                    return (bnd.assemble_vector(points=p, scalar_data={"c": c}, batch_size=bs) * wv).sum()
                K = bnd(points=p, scalar_data={"c": c}, batch_size=bs)
                return (K.values * wv[K.row_indices] * wv[K.col_indices]).sum()
            p = base.clone().requires_grad_(True)
            (g,) = torch.autograd.grad(f(p), [p])
            d = torch.randn(base.shape, generator=gen, dtype=DT)
            with torch.no_grad():
                fd = (f(base + 1e-7 * d) - f(base - 1e-7 * d)) / 2e-7
            close((g * d).sum(), fd, rtol=1e-5, atol=1e-8, what="through n (%s, batch_size %d)" % (kind, bs))
            assert abs(float(fd)) > 1e-6, "control: the functional depends on the points"
    bnd.update_points(base)


# catches (section 9 item 9, test 17 of unit 2): geometry cached from points that require grad (the second
# backward raises), gradients that do not accumulate over two calls with the same leaf points, a warm
# cache that serves the old geometry after points=moved; matrix and vector
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet"])
def test_a_second_backward_and_a_warm_cache(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    W = FS(mesh, "RT", 1)
    V, bnd = n1_bnd(mesh)
    d = chunk_data(mesh, bnd, W, seed=144)
    N = bnd.layout.n_dofs
    weights = torch.randn(N, N, generator=torch.Generator().manual_seed(145), dtype=DT)

    def loss(points):
        return functional(call(bnd, W, d, points=points), weights) + call_vector(bnd, W, d, points=points).sum()
    once = mesh.points.detach().clone().requires_grad_(True)
    loss(once).backward()
    leaf = mesh.points.detach().clone().requires_grad_(True)
    loss(leaf).backward()
    loss(leaf).backward()
    close(leaf.grad, 2 * once.grad, what="two backwards accumulate", **TIGHT)
    bnd.update_points(mesh.points)
    facets = mesh.entities.boundary_facets
    form = lambda E, F, n, x, A, Z, g: n1_facet(None, E, F, n, x, A, Z, g)          # noqa: E731
    data = dict(scalar_data={"A": d["A"]}, facet_data={"Z": d["Z"]}, quadrature_data={"g": d["g"]})
    R.dense(bnd(func=form, **data))                                                   # every cache warm
    bnd.assemble_vector(func=lambda F, n, x, h: n1_facet_vector(None, F, n, x, h), quadrature_data={"h": d["h"]})
    A_ref, _ = ref_n1_facet(mesh, V, facets, lib_rule(bnd, D), d["A"], d["Z"], d["g"], d["h"])
    moved = mesh.points + 0.02 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(146), dtype=DT)
    A_moved, b_moved = ref_n1_facet(mesh, V, facets, lib_rule(bnd, D), d["A"], d["Z"], d["g"], d["h"], points=moved)
    K = R.dense(bnd(points=moved, func=form, **data))
    close(K, A_moved, what="matrix after bnd(points=moved) with a warm cache", **TIGHT)
    close(bnd.assemble_vector(func=lambda F, n, x, h: n1_facet_vector(None, F, n, x, h), quadrature_data={"h": d["h"]}),
          b_moved, what="vector after points=moved", **TIGHT)
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, lib_rule(bnd, D), points=moved)
    close(bnd.x, t["x"], what="x after points=moved", **TIGHT)
    close(bnd.normal, t["normal"], what="normal after points=moved", **TIGHT)
    close(bnd.FxW, t["FxW"], what="FxW after points=moved", **TIGHT)
    assert float((K - A_ref).abs().max()) > 1e-6, "control: the moved geometry differs"


# ======================================================================================
# test 15: facet selection
# ======================================================================================
# catches (test 15, 2.1, section 9 item 4): selector forms normalised differently from
# FunctionSpace.boundary_dofs -- None, a side-set name, a boolean mask, ids as a long or int32 tensor, a
# list, a tuple, a NumPy array, a 0-d and a 2-d tensor; ids from a mask, a side set or None not
# ascending, given ids not kept in their order; asm.facets not long or not on the assembler's device
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_every_selector_form(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "N1curl", 1)
    cls = facet_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum())
    bf = ent.boundary_facets.cpu()
    ids = R.shuffled(bf, seed=151, repeats=0)[:5]
    mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    mask[ids] = True
    cases = [(None, bf), ("boundary_part", ent.side_set_facets("boundary_part").cpu()), (mask, torch.sort(ids).values),
             (ids, ids), (ids.to(torch.int32), ids), (ids.tolist(), ids), (tuple(ids.tolist()), ids),
             (ids.numpy(), ids), (ids[2], ids[2:3]), (ids[:4].reshape(2, 2), ids[:4]), (mask.numpy(), torch.sort(ids).values)]
    for selector, expected in cases:
        bnd = cls.from_spaces({"E": V}, facets=selector)
        got = bnd.facets
        assert got.dtype == torch.long and got.device == bnd.device
        assert torch.equal(got.cpu(), torch.as_tensor(expected).reshape(-1)), "selector %r" % type(selector).__name__
        assert tuple(bnd.x.shape[:1]) == (len(expected.reshape(-1)),)


# catches (test 15, 2.1, section 9 item 9): interior facets accepted (as ids, in a mask, through a side set
# of interior facets), a repeated id accepted, and the error types of boundary_dofs: an unknown side set
# (KeyError), a floating selector, also empty (TypeError), an id out of range, negative ones included
# (IndexError), a mask of the wrong length (ValueError)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_selection_errors(name):
    mesh = R.fixture(name)
    ent = mesh.entities
    V = space(name, "N1curl", 1)
    cls = facet_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum())
    bf, inner = ent.boundary_facets.cpu(), ent.interior_facets.cpu()
    mask = torch.zeros(ent.n_facet, dtype=torch.bool)
    mask[bf[:3]] = True
    mask[inner[0]] = True
    for selector in (inner[:1], torch.cat([bf[:2], inner[:1]]), mask, "interface", bf[[0, 1, 0]], [int(bf[2])] * 2):
        with pytest.raises(ValueError):
            cls.from_spaces({"E": V}, facets=selector)
    with pytest.raises(KeyError):
        cls.from_spaces({"E": V}, facets="no_such_side_set")
    for selector in (torch.tensor([0.0, 1.0]), torch.zeros(0, dtype=DT), bf.double(), torch.tensor([1.0 + 0j])):
        with pytest.raises(TypeError):
            cls.from_spaces({"E": V}, facets=selector)
    for selector in (torch.tensor([ent.n_facet]), torch.tensor([int(bf[0]), -1]), [-ent.n_facet - 1]):
        with pytest.raises(IndexError):
            cls.from_spaces({"E": V}, facets=selector)
    for n in (ent.n_facet - 1, ent.n_facet + 1):
        with pytest.raises(ValueError):
            cls.from_spaces({"E": V}, facets=torch.zeros(n, dtype=torch.bool))


# catches (test 15, 2.3, section 9 item 9): an empty selection that raises or gives other shapes -- an
# empty [N, N] matrix, a zero vector [N], x [0, Q, D] --, a probe that runs on it (a non-bilinear form is
# accepted: nothing to probe), errors of the signature not raised (unknown names, no trial argument); a
# mesh without cells likewise; the dtype of the empty result from the data the integrand uses
@pytest.mark.parametrize("which", ["tri-list", "tet-mask", "tet-tensor", "empty-mesh-2", "empty-mesh-3"])
def test_empty_selections(which):
    if which.startswith("empty-mesh"):
        mesh = R.empty_mesh(int(which[-1]))
        selector = None
    else:
        mesh = R.fixture(which.split("-")[0])
        selector = {"list": [], "mask": torch.zeros(mesh.entities.n_facet, dtype=torch.bool),
                    "tensor": torch.zeros(0, dtype=torch.long)}[which.split("-")[1]]
    D = mesh.entities.dim
    P, V = FS(mesh, "Lagrange", 1), FS(mesh, "N1curl", 1)
    fields = [R.sfield("u", "v"), R.sfield("E", "F")]
    bnd = facet_class(fields, forward=lambda self, u, v, E, F, n: u * v + (E * F).sum() * n[0],
                      forward_vector=lambda self, v, s: s * v).from_spaces({"u": P, "E": V}, facets=selector)
    N = bnd.layout.n_dofs
    assert int(bnd.facets.shape[0]) == 0 and bnd.facets.dtype == torch.long
    assert tuple(bnd.x.shape) == (0, bnd.n_quadrature, D) and tuple(bnd.FxW.shape) == (0, bnd.n_quadrature)
    for bs in (-1, 2):
        K = bnd(batch_size=bs)
        assert tuple(K.shape) == (N, N) and K.values.numel() == 0 and K.values.dtype == DT
        b = bnd.assemble_vector(scalar_data={"s": 1.0}, batch_size=bs)
        assert tuple(b.shape) == (N,) and N > 0 and b.dtype == DT and float(b.abs().max()) == 0.0
    assert bnd(func=lambda u, v: u * u * v).values.numel() == 0, "the probe is skipped"
    assert bnd(func=lambda u, v, k: k * u * v, scalar_data={"k": 1j}).values.dtype == torch.complex128
    assert bnd.assemble_vector(scalar_data={"s": 2j}).dtype == torch.complex128
    for func in (lambda u, k: u * k, lambda v, k: v * k, lambda u, v, nope: u * v, lambda u, v, gradn: u * v):
        with pytest.raises(ValueError):
            bnd(func=func, scalar_data={"k": 1.0} if "k" in func.__code__.co_varnames else None)
    with pytest.raises(ValueError):
        bnd.assemble_vector(func=lambda u, v: u * v)


# catches (test 15): a side set on a curved boundary (the generator's circle, curved P2 facets) whose
# geometry is the straight chord or whose facets are not the side set's, ascending
def test_a_side_set_on_a_curved_boundary():
    mesh = R.fixture("gen-tri6c")
    D = 2
    V = space("gen-tri6c", "Lagrange", 2)
    bnd = facet_class([R.sfield("u", "v")], forward=lambda self, u, v, n, gradu: u * v + (gradu @ n) * v).from_spaces(
        {"u": V}, facets="boundary_part")
    facets = mesh.entities.side_set_facets("boundary_part").cpu()
    assert torch.equal(bnd.facets.cpu(), facets) and bool((facets[1:] > facets[:-1]).all())
    t = R.facet_space_tables(mesh, "Lagrange", 2, facets, lib_rule(bnd, D))
    close(bnd.FxW, t["FxW"], what="curved FxW", **TIGHT)
    close(bnd.normal, t["normal"], what="curved normal", **TIGHT)
    w, P, G, nrm = t["FxW"], t["value"], t["der"], t["normal"]
    local = torch.einsum("fq,fqi,fqj->fij", w, P, P) + torch.einsum("fq,fqjd,fqd,fqi->fij", w, G, nrm, P)
    close(R.dense(bnd()), R.facet_place(local, V.cell_dofs, V.cell_dofs, t["cells"], (V.n_dofs, V.n_dofs)),
          what="side set on a curved boundary", **TIGHT)
    chord = (t["N"][:, :1] - t["N"]).norm(dim=-1).max()
    assert float(chord) > 1e-4, "control: the facets are curved"


# ======================================================================================
# test 16: from_assembler
# ======================================================================================
def vol_n1_p1(mesh):
    VE, VP = FS(mesh, "N1curl", 1), FS(mesh, "Lagrange", 1)
    fields = [R.sfield("E", "F"), R.sfield("phi", "psi")]
    vol = R.form_class(fields, forward=lambda self, E, F, phi, psi: (E * F).sum() + phi * psi).from_spaces(
        {"E": VE, "phi": VP}, quadrature_order=3)
    return VE, VP, vol


def bnd_form(self, E, G, phi, chi, n):
    return (tan(n, E) * tan(n, G)).sum() + phi * chi + (E @ n) * chi


# catches (test 16, 2.1): from_assembler that does not accept a SpaceAssembler or a SpaceFacetAssembler,
# requires the same test names, accepts other trial names, another order or other components
# (ValueError), accepts a non-assembler (TypeError); that inherits the facets or the quadrature order
# (None always means every boundary facet and the default); layouts that differ, or are one object
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_from_assembler_rules(name):
    mesh = R.fixture(name)
    VE, VP, vol = vol_n1_p1(mesh)
    SF = R.feature("SpaceField")
    cls = facet_class([SF("E", "G"), SF("phi", "chi")], forward=bnd_form)
    bnd = cls.from_assembler(vol)
    assert bnd.layout is not vol.layout
    assert bnd.layout.names == vol.layout.names and bnd.layout.offsets == vol.layout.offsets
    assert bnd.layout.n_dofs == vol.layout.n_dofs == bnd.n_dofs
    assert bnd.layout.space("E") is VE and bnd.layout.space("phi") is VP
    assert torch.equal(bnd.facets.cpu(), mesh.entities.boundary_facets.cpu())
    assert bnd.quadrature_order == 2, "the default order, not the volume assembler's 3"
    side = cls.from_assembler(vol, facets="boundary_part", quadrature_order=4)
    again = cls.from_assembler(side)
    assert torch.equal(again.facets.cpu(), mesh.entities.boundary_facets.cpu()), "facets are not inherited"
    assert again.quadrature_order == 2, "the quadrature order is not inherited"
    close(R.dense(again()), R.dense(bnd()), **TIGHT)
    for fields in ([SF("E", "G")], [SF("phi", "chi"), SF("E", "G")], [SF("E", "G"), SF("p", "chi")],
                   [SF("E", "G"), SF("phi", "chi", components=2)], [SF("E", "G"), SF("phi", "chi"), SF("w", "z")]):
        with pytest.raises(ValueError):
            facet_class(fields, forward=lambda self, E, G: (E * G).sum()).from_assembler(vol)
    for bad in (None, mesh, VE, {"E": VE}, vol.layout):
        with pytest.raises(TypeError):
            cls.from_assembler(bad)


# catches (test 16, section 9 item 2): from_assembler that starts at mesh.points instead of the current
# points of asm (after asm.update_points), in another dtype (after asm.float()) or on another device
# (CUDA test), state applied after __post_init__ (which must see it), extra arguments not reaching
# __post_init__; later update_points / casts of either assembler propagating to the other; the alias of
# mesh.points kept when asm still has it (an in-place edit of the mesh is seen by both)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_from_assembler_state(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    VE, VP, vol = vol_n1_p1(mesh)
    seen = {}

    def post(self, a=None, scale=1.0):
        seen.update(a=a, scale=scale, dtype=self.dtype, device=self.device, x=self.x.detach().clone())
        self.scale = scale
    cls = facet_class([R.sfield("E", "F"), R.sfield("phi", "psi")],
                      forward=lambda self, E, F, phi, psi, n: self.scale * (tan(n, E) * tan(n, F)).sum() + phi * psi,
                      __post_init__=post)
    facets = mesh.entities.boundary_facets.cpu()
    rule = R.library_facet_rule(D, 2)
    moved = mesh.points.detach() + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(161),
                                                      dtype=DT)
    vol.update_points(moved)
    bnd = cls.from_assembler(vol, None, None, 7.0, scale=2.0)
    assert seen["a"] == 7.0 and seen["scale"] == 2.0
    geo_moved = R.facet_geometry(mesh, facets, rule, points=moved)
    close(seen["x"], geo_moved["x"], what="__post_init__ sees the inherited points", **TIGHT)
    close(bnd.x, geo_moved["x"], what="the current points of asm", **TIGHT)
    vol.update_points(mesh.points)
    close(bnd.x, geo_moved["x"], what="a later update_points of asm does not propagate", **TIGHT)
    bnd.update_points(moved * 1.1)
    xi, _ = R.library_rule(D, vol.quadrature_order)
    close(vol.x, R.Geometry(mesh).map(xi)[0], what="nor in the other direction", **TIGHT)
    vol.float()
    b32 = cls.from_assembler(vol)
    assert b32.dtype == torch.float32 and seen["dtype"] == torch.float32 and b32().values.dtype == torch.float32
    vol.double()
    assert b32.dtype == torch.float32, "a later cast of asm does not propagate"
    b32.double()
    assert vol.dtype == DT
    fresh = R.fresh(name)
    VE2, VP2, vol2 = vol_n1_p1(fresh)
    bnd2 = cls.from_assembler(vol2)
    with torch.no_grad():
        fresh.points.add_(0.02)
    geo = R.facet_geometry(fresh, fresh.entities.boundary_facets, rule)
    close(bnd2.x, geo["x"], what="the alias of mesh.points is kept", **TIGHT)
    close(vol2.x, R.Geometry(fresh).map(R.library_rule(D, 3)[0])[0], what="and the volume assembler sees it", **TIGHT)


# ======================================================================================
# test 17: state
# ======================================================================================
# catches (test 17): float32 geometry kept after float(); double() (float32 precision is all it can give)
# not restored by update_points with float64 points; x, FxW and normal not following update_points; an
# in-place change of mesh.points not seen
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_casts_update_points_and_in_place_changes(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    V, bnd = n1_bnd(mesh)
    W = FS(mesh, "RT", 1)
    d = chunk_data(mesh, bnd, W, seed=171)
    facets = mesh.entities.boundary_facets.cpu()

    def form(E, F, n, x, A, Z, g):
        return n1_facet(None, E, F, n, x, A, Z, g)

    def K_of():
        return bnd(func=form, scalar_data={"A": d["A"]}, facet_data={"Z": d["Z"]}, quadrature_data={"g": d["g"]})
    A_ref, _ = ref_n1_facet(mesh, V, facets, lib_rule(bnd, D), d["A"], d["Z"], d["g"], d["h"])
    bnd.float()
    K32 = K_of()
    assert K32.values.dtype == torch.float32 and bnd.dtype == torch.float32
    close(R.dense(K32), A_ref, rtol=1e-4, atol=1e-4, what="float32")
    bnd.double()
    gap = float((R.dense(K_of()) - A_ref).abs().max() / A_ref.abs().max())
    assert gap > 1e-12, "control: after float() and double() the points carry float32 precision (%.2e)" % gap
    bnd.update_points(mesh.points.detach().clone())
    close(R.dense(K_of()), A_ref, what="double accuracy after update_points", **TIGHT)
    moved = mesh.points.detach() * 1.05 + 0.01
    bnd.update_points(moved)
    t = R.facet_space_tables(mesh, "N1curl", 1, facets, lib_rule(bnd, D), points=moved)
    for key in ("x", "FxW", "normal"):
        close(getattr(bnd, key), t[key], what="%s after update_points" % key, **TIGHT)
    fresh = R.fresh(name)
    V2, bnd2 = n1_bnd(fresh)
    K_of2 = lambda: bnd2(func=form, scalar_data={"A": d["A"]}, facet_data={"Z": d["Z"]}, quadrature_data={"g": d["g"]})  # noqa: E731
    K_of2()
    with torch.no_grad():
        fresh.points.add_(0.03 * torch.randn(fresh.points.shape, generator=torch.Generator().manual_seed(172), dtype=DT))
    A2, _ = ref_n1_facet(fresh, V2, facets, lib_rule(bnd2, D), d["A"], d["Z"], d["g"], d["h"])
    close(R.dense(K_of2()), A2, what="after an in-place change of mesh.points", **TIGHT)


# catches (test 17, 25 of unit 2 on facets): update_points that reaches only the evaluators of the fields the
# last integrand used, a field_data space first used after update_points (or after a cast) evaluated at
# the mesh points or in another dtype instead of the assembler's current points and precision
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_update_points_reaches_every_evaluator(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    VE, VP = FS(mesh, "N1curl", 1), FS(mesh, "Lagrange", 1)
    bnd = facet_class([R.sfield("E", "F"), R.sfield("phi", "psi")],
                      forward=lambda self, E, F, phi, psi: (E * F).sum() + phi * psi).from_spaces({"E": VE, "phi": VP})
    bnd(func=lambda E, F: (E * F).sum())                          # only the E evaluator used
    moved = mesh.points.detach() + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(177),
                                                      dtype=DT)
    bnd.update_points(moved)
    facets = mesh.entities.boundary_facets.cpu()
    rule = lib_rule(bnd, D)
    nE = VE.n_dofs
    K = R.dense(bnd(func=lambda phi, psi: phi * psi))
    t = R.facet_space_tables(mesh, "Lagrange", 1, facets, rule, points=moved)
    M_ref = R.facet_place(torch.einsum("fq,fqi,fqj->fij", t["FxW"], t["value"], t["value"]), VP.cell_dofs, VP.cell_dofs,
                          t["cells"], (VP.n_dofs, VP.n_dofs))
    close(K[nE:, nE:], M_ref, what="an evaluator not used before update_points", **TIGHT)
    W = FS(mesh, "RT", 1)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(179), dtype=DT)

    def wref(points):
        tw = R.facet_space_tables(mesh, "RT", 1, facets, rule, points=points)
        tp = R.facet_space_tables(mesh, "Lagrange", 1, facets, rule, points=points)
        wq = R.facet_field(tw["value"], w, W.cell_dofs, tw["cells"])
        local = torch.einsum("fq,fq,fqi,fqj->fij", tp["FxW"], wq.sum(-1), tp["value"], tp["value"])
        return R.facet_place(local, VP.cell_dofs, VP.cell_dofs, tp["cells"], (VP.n_dofs, VP.n_dofs))
    Kw = R.dense(bnd(func=lambda phi, psi, w: w.sum() * phi * psi, field_data={"w": (W, w)}))   # first used now
    close(Kw[nE:, nE:], wref(moved), what="a field_data space first used after update_points", **TIGHT)
    bnd.float()
    W2 = FS(mesh, "RT", 1)
    Kf = bnd(func=lambda phi, psi, w: w.sum() * phi * psi, field_data={"w": (W2, w)})
    assert Kf.values.dtype == torch.float32
    close(R.dense(Kf)[nE:, nE:], wref(moved), rtol=1e-4, atol=1e-4, what="a field_data space first used after a cast")
    bnd.double()
    moved2 = moved * 1.1
    bnd.update_points(moved2)
    close(R.dense(bnd(func=lambda phi, psi, w: w.sum() * phi * psi, field_data={"w": (W, w)}))[nE:, nE:], wref(moved2),
          what="an existing field_data evaluator after a second update_points", **TIGHT)


def snapshot(asm):
    return {k: (v.detach().clone(), v.dtype, v.device) for k, v in asm.state_dict().items()}


def same_state(a, b):
    assert list(a) == list(b), "state_dict keys changed: %s" % sorted(set(a) ^ set(b))
    for k in a:
        assert a[k][1] == b[k][1] and a[k][2] == b[k][2] and torch.equal(a[k][0], b[k][0]), "state_dict[%s]" % k


# catches (test 17, 2.2): index tensors created inside inference mode on a first call (layout_signature,
# a Condenser and later calls then fail outside), geometry cached in inference mode that breaks a
# backward outside, a state_dict changed by calls (index tensors and lazily created evaluators of
# field_data spaces must not be part of it)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_a_first_call_in_inference_mode_and_the_state_dict(name):
    mesh = R.fresh(name)
    VE, VP = FS(mesh, "N1curl", 1), FS(mesh, "Lagrange", 1)
    bnd = facet_class([R.sfield("E", "F"), R.sfield("phi", "psi")],
                      forward=lambda self, E, F, phi, psi, n, k: k * (tan(n, E) * tan(n, F)).sum() + phi * psi,
                      forward_vector=lambda self, F, psi, s: s * (F.sum() + psi)).from_spaces({"E": VE, "phi": VP})
    before = snapshot(bnd)
    with torch.inference_mode():
        K0 = bnd(scalar_data={"k": 1.0})
        b0 = bnd.assemble_vector(scalar_data={"s": 1.0})
        K0b = bnd(scalar_data={"k": 1.0}, batch_size=3)
    sig = K0.layout_signature
    assert K0b.layout_signature == sig
    K1 = bnd(scalar_data={"k": 1.0})
    assert K1.layout_signature == sig
    close(R.dense(K1), R.dense(K0), **TIGHT)
    N = bnd.layout.n_dofs
    cond = Condenser(bnd.layout.boundary_mask("phi"), torch.zeros(N, dtype=DT))
    cond(K1, b0.clone())
    cond(K0, b0.clone())
    k = torch.tensor(1.5, dtype=DT, requires_grad=True)
    points = mesh.points.detach().clone().requires_grad_(True)
    K2 = bnd(points=points, scalar_data={"k": k})
    (K2.values.sum() + bnd.assemble_vector(points=points, scalar_data={"s": k}).sum()).backward()
    assert points.grad is not None and k.grad is not None
    bnd.update_points(mesh.points)
    for W in (FS(mesh, "RT", 1), FS(mesh, "DG", 1)):
        bnd(field_data={"w": (W, torch.zeros(W.n_dofs, dtype=DT))},
            func=lambda E, F, w, n: (tan(n, E) * tan(n, F)).sum() * (1 + w.sum()))
    same_state(before, snapshot(bnd))


def fd_form(self, E, F, n, w):
    return (tan(n, E) * tan(n, F)).sum() + (w * E).sum() * (w * F).sum()


def picklable_class():
    cls = globals().get("PicklableFacetForm")
    if cls is None:
        cls = facet_class([R.sfield("E", "F")], forward=fd_form, name="PicklableFacetForm")
        cls.__module__ = __name__
        cls.__qualname__ = "PicklableFacetForm"
        globals()["PicklableFacetForm"] = cls
    return cls


# catches (test 17, amendment 3 of unit 2): more than one geometry after load_state_dict -- an evaluator of
# a field_data space created at p1 that keeps its points when a state saved at p0 is loaded, after
# float() / double(), with assign=True, in a deepcopy or a pickled copy --, lazily created evaluators in
# the state_dict (the strict load fails), a copy that does not assemble like the original
@pytest.mark.parametrize("name", ["tri6c", "tet"])
@pytest.mark.parametrize("case", ["float-double", "assign", "deepcopy", "pickle"])
def test_one_geometry_after_load_state_dict_and_copies(name, case):
    mesh = R.fresh(name)
    cls = picklable_class()
    bnd = cls.from_spaces({"E": FS(mesh, "N1curl", 1)})
    W = FS(mesh, "RT", 1)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(173), dtype=DT)
    sd0 = {k: v.detach().clone() for k, v in bnd.state_dict().items()}
    keys0 = list(bnd.state_dict())
    p1 = mesh.points.detach() + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(174),
                                                   dtype=DT)
    bnd.update_points(p1)
    K1 = R.dense(bnd(field_data={"w": (W, w)}))
    assert list(bnd.state_dict()) == keys0
    target, Wt = bnd, W
    if case == "float-double":
        bnd.float()
        bnd.double()
    elif case == "deepcopy":
        target, Wt = copy.deepcopy((bnd, W))
    elif case == "pickle":
        target, Wt = pickle.loads(pickle.dumps((bnd, W)))
    close(R.dense(target(field_data={"w": (Wt, w)})), K1, rtol=1e-6 if case == "float-double" else 1e-12,
          atol=1e-6 if case == "float-double" else 1e-12, what="the copy assembles like the original")
    target.load_state_dict(sd0, assign=case == "assign")
    K = R.dense(target(field_data={"w": (Wt, w)}))
    ref_mesh = R.fresh(name)
    ref = R.dense(cls.from_spaces({"E": FS(ref_mesh, "N1curl", 1)})(field_data={"w": (FS(ref_mesh, "RT", 1), w)}))
    assert float((K1 - ref).abs().max()) > 1e-6, "control: the geometry at p1 differs"
    close(K, ref, what="after load_state_dict (%s): every evaluator at p0" % case, **TIGHT)


# catches (test 17, amendment 8 of unit 2, 2.2): asm.type(dtype) that casts the index buffers (facets
# included) or rebuilds the index tensors when nothing changes, points of another dtype that do not
# change asm.dtype; an assembler that holds the mesh or its entities as a submodule, so that casts and
# moves touch them
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_type_points_dtype_and_the_mesh_untouched(name):
    mesh = R.fresh(name)
    V = FS(mesh, "N1curl", 1)
    bnd = facet_class([R.sfield("E", "F")], forward=lambda self, E, F, n: (tan(n, E) * tan(n, F)).sum() + (E @ n) * F.sum()
                      ).from_spaces({"E": V})
    K = bnd()
    sig = K.layout_signature
    assert not any(isinstance(m, (Mesh, MeshEntities)) for m in bnd.modules())
    ent = mesh.entities
    snap = [(n, b.data_ptr(), b.dtype) for n, b in ent.named_buffers()]
    points, ptr = mesh.points, mesh.points.data_ptr()
    bnd.type(DT)
    assert bnd().layout_signature == sig, "type(dtype) on the current dtype keeps the index tensors"
    bnd.type(torch.float32)
    assert bnd.dtype == torch.float32 and bnd.facets.dtype == torch.long
    K32 = bnd()
    assert K32.values.dtype == torch.float32 and K32.row_indices.dtype == torch.long
    close(R.dense(K32), R.dense(K), rtol=2e-5, atol=2e-5)
    for cast in (bnd.double, lambda: bnd.to(torch.complex128), lambda: bnd.to("cpu"), bnd.float, bnd.double):
        cast()
        assert mesh.entities is ent and [(n, b.data_ptr(), b.dtype) for n, b in ent.named_buffers()] == snap
        assert mesh.points is points and mesh.points.data_ptr() == ptr and mesh.points.dtype == DT
    bnd.update_points(mesh.points)
    close(R.dense(bnd()), R.dense(K), **TIGHT)
    K32p = bnd(points=mesh.points.float())
    assert bnd.dtype == torch.float32 and K32p.values.dtype == torch.float32, "points of another dtype"
    K64p = bnd(points=mesh.points.double())
    assert bnd.dtype == DT
    close(R.dense(K64p), R.dense(K), **TIGHT)


# catches (test 17, 15): bnd.to("cuda") that leaves facets, index tensors, evaluators (also of field_data
# spaces) or the layout on the CPU, results that differ from the CPU ones, data and points on the CPU not
# moved; an assembler built on a GPU mesh; a selector on another device; from_assembler of a CUDA volume
# assembler starting on the CPU
@needs_cuda
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_cuda_runs(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    W = FS(mesh, "RT", 1)
    V, bnd = n1_bnd(mesh)
    d = chunk_data(mesh, bnd, W, seed=175)
    K_cpu, b_cpu = R.dense(call(bnd, W, d)), call_vector(bnd, W, d)
    bnd.to("cuda")
    assert bnd.device.type == "cuda" and bnd.facets.device.type == "cuda" and bnd.x.device.type == "cuda"
    K = call(bnd, W, d)
    assert K.values.device.type == "cuda" and K.row_indices.device.type == "cuda"
    close(R.dense(K), K_cpu, what="on CUDA", **TIGHT)
    close(call_vector(bnd, W, d, batch_size=3), b_cpu, what="vector on CUDA", **TIGHT)
    assert bnd.layout.boundary_mask("E").device.type == "cuda"
    W2 = FS(mesh, "DG", 1)
    w2 = torch.randn(W2.n_dofs, generator=torch.Generator().manual_seed(176), dtype=DT)
    Kw = bnd(func=lambda E, F, n, w: (tan(n, E) * tan(n, F)).sum() * (1 + w), field_data={"w": (W2, w2)})
    assert Kw.values.device.type == "cuda"
    gpu_mesh = R.fresh(name).cuda()
    Vg = FS(gpu_mesh, "N1curl", 1)
    sel = gpu_mesh.entities.boundary_facets[:4].cuda()
    bg = facet_class([R.sfield("E", "F")], forward=chunk_form, forward_vector=vector_all).from_spaces({"E": Vg}, facets=sel)
    assert bg.device.type == "cuda"
    vol = R.form_class([R.sfield("E", "F")], forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": V})
    vol.to("cuda")
    bf = facet_class([R.sfield("E", "F")], forward=lambda self, E, F, n: (tan(n, E) * tan(n, F)).sum()).from_assembler(vol)
    assert bf.device.type == "cuda" and bf().values.device.type == "cuda"
