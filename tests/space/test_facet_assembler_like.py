"""Tests of ``like=`` (section 2.3 of the facet-forms design, draft 3): test 11 of its section 5 and the
``like`` items of section 9 item 9.

The values of a boundary form on the pattern of K are checked against the same assembler without
``like`` (its own pattern, pinned against my references in test_facet_assembler.py), entry by entry on
dense matrices, and -- for repeated entries -- on ``B.values`` against my own search for the first
occurrence in storage order. Measured before writing them (job 4070411, torch 2.14.1, CPU): freed long
tensors of one size get the same address again (11 to 19 hits in 20 rounds), so freed patterns collide
in ``layout_signature`` (17 of 20); an in-place copy_ into ``K.row_indices`` changes the signature and
keeps the tensor object; pickling a weak reference raises TypeError and deepcopy keeps its referent;
``index_add_`` of complex values into a real buffer raises. Job 4070355 (in the design): ``K + B`` keeps
the left operand's tensors, also for cloned index tensors of equal content -- so ``K + B`` working does
not show that B is on the tensors of K. Skipped while ``from tensormesh.space import
SpaceFacetAssembler`` raises ImportError; the CUDA test also needs a GPU.
"""
import copy
import gc
import pickle

import pytest
import torch
import torch_sla

from tensormesh.operator import Condenser
from tensormesh.sparse import SparseMatrix

from . import _reference as R
from .test_facet_assembler import facet_class, tan
from ._reference import DT, close

pytestmark = R.needs_facet
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
space = R.space
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def maxwell_volume(self, curlE, curlF, E, F, k2):
    return (curlE * curlF).sum() - k2 * (E * F).sum()


def absorbing(self, E, F, n, gamma):
    return gamma * (tan(n, E) * tan(n, F)).sum() + 0.3 * gamma * (n @ E) * F.sum()


def one_field(name, facets=None, mesh=None):
    V = space(name, "N1curl", 1) if mesh is None else FS(mesh, "N1curl", 1)
    vol = R.form_class([R.sfield("E", "F")], forward=maxwell_volume).from_spaces({"E": V})
    K = vol(scalar_data={"k2": 2.0})
    bnd = facet_class([R.sfield("E", "F")], forward=absorbing).from_assembler(vol, facets=facets)
    return V, vol, K, bnd


def two_field_volume(self, curlE, curlF, E, F, gradphi, gradpsi, phi, psi):
    return (curlE * curlF).sum() + (E * F).sum() + (gradphi * F).sum() + (E * gradpsi).sum() + phi * psi


def two_fields(name):
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    fields = [R.sfield("E", "F"), R.sfield("phi", "psi")]
    vol = R.form_class(fields, forward=two_field_volume).from_spaces({"E": VE, "phi": VP})
    bnd = facet_class(fields, forward=lambda self, E, F, n: (tan(n, E) * tan(n, F)).sum()).from_assembler(vol)
    return VE, VP, vol, vol(), bnd


def own_entries(B):
    """{(row, col): value} of a matrix on the assembler's own pattern (unique entries)."""
    out = {}
    for r, c, v in zip(B.row_indices.tolist(), B.col_indices.tolist(), B.values.detach().cpu().tolist()):
        assert (r, c) not in out, "the own pattern repeats an entry"
        out[(r, c)] = v
    return out


def first_occurrence_values(K, own, dtype):
    """What B.values must be on K: the boundary value at the first position k (storage order) with
    (row[k], col[k]) equal to the entry, zero elsewhere."""
    expected = torch.zeros(K.row_indices.shape[0], dtype=dtype)
    seen = set()
    for k, (r, c) in enumerate(zip(K.row_indices.tolist(), K.col_indices.tolist())):
        if (r, c) in own and (r, c) not in seen:
            expected[k] = own[(r, c)]
        seen.add((r, c))
    return expected


# ======================================================================================
# test 11: K + B
# ======================================================================================
# catches (test 11, 2.3): a result not on the row and column tensor objects of K (cloned index tensors
# of the same content: K + B still works, measured, but the signature differs), values not at the
# matching positions, a real K with a complex form not giving a complex matrix, K + B that differs from
# the dense sum or loses the signature of K, a Condenser built on K that rejects K + B (or K after it)
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_k_plus_b_on_the_tensors_of_k(name):
    V, vol, K, bnd = one_field(name, facets="boundary_part")
    k = 1.7
    B = bnd(scalar_data={"gamma": 1j * k}, like=K)
    assert isinstance(B, SparseMatrix)
    assert B.row_indices is K.row_indices and B.col_indices is K.col_indices, "not the tensor objects of K"
    assert B.layout_signature == K.layout_signature
    assert K.values.dtype == DT and B.values.dtype == torch.complex128
    own = bnd(scalar_data={"gamma": 1j * k})
    close(R.dense(B), R.dense(own), what="values on the pattern of K", **TIGHT)
    close(R.dense(B), 1j * k * R.dense(bnd(scalar_data={"gamma": 1.0})), rtol=1e-14, atol=1e-14,
          what="a Python complex scalar in double precision")
    assert float(R.dense(own).abs().max()) > 1e-3
    A = K + B
    assert A.layout_signature == K.layout_signature and A.values.dtype == torch.complex128
    close(R.dense(A), R.dense(K) + R.dense(B), what="K + B", **TIGHT)
    mask = vol.layout.boundary_mask("E", selector=torch.tensor([0, 1]))
    b = torch.ones(vol.layout.n_dofs, dtype=DT)
    cond = Condenser(mask, torch.zeros(vol.layout.n_dofs, dtype=DT))
    cond(K, b)
    cond(A, b.to(torch.complex128))                    # accepted (AssertionError otherwise)
    cond(K, b)


# catches (test 11): forms with two fields on a K whose pattern has more blocks than the boundary form,
# and integrands with different executed pairs through func= on the same K -- a map cached by the
# signature of K alone (without the set of executed pairs) reused for another integrand: values at
# wrong positions or a map of another length
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_two_fields_and_different_executed_pairs(name):
    VE, VP, vol, K, bnd = two_fields(name)
    funcs = [lambda E, F, n: (tan(n, E) * tan(n, F)).sum(),
             lambda phi, psi: phi * psi,
             lambda E, psi, n: (E @ n) * psi,
             lambda E, F, phi, psi, n, gradphi: (E * F).sum() + phi * psi + (gradphi * F).sum() + (E @ n) * psi,
             lambda E, F, n: (tan(n, E) * tan(n, F)).sum()]
    for func in funcs + funcs[::-1]:
        B = bnd(func=func, like=K)
        assert B.row_indices is K.row_indices and B.col_indices is K.col_indices
        close(R.dense(B), R.dense(bnd(func=func)), what="func= with like", **TIGHT)
    assert len(K.values) > len(bnd(func=funcs[3]).values), "control: K has more entries"


# catches (test 11): gradients through like lost or wrong (the scatter onto the pattern of K detached,
# the map applied to the gradient in the wrong direction), with respect to a scalar coefficient and to
# the points (the normal and FxW depend on them), against central finite differences; chunked too
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet"])
def test_gradients_through_like(name):
    mesh = R.fresh(name)
    V, vol, K, bnd = one_field(name, mesh=mesh)
    gen = torch.Generator().manual_seed(111)
    weights = torch.randn(K.values.shape[0], generator=gen, dtype=DT)
    base_points = mesh.points.detach().clone()

    def f(gamma, points, bs=-1):
        B = bnd(points=points, scalar_data={"gamma": gamma}, like=K, batch_size=bs)
        return (B.values.real * weights).sum()
    for bs in (-1, 2):
        g0 = torch.tensor(0.8, dtype=DT, requires_grad=True)
        p0 = base_points.clone().requires_grad_(True)
        gg, gp = torch.autograd.grad(f(g0, p0, bs), [g0, p0])
        h = 1e-6
        with torch.no_grad():
            fd = (f(torch.tensor(0.8 + h, dtype=DT), base_points, bs) - f(torch.tensor(0.8 - h, dtype=DT), base_points, bs)) / (2 * h)
            close(gg, fd, rtol=1e-6, atol=1e-8, what="d/dgamma through like")
            d = torch.randn(base_points.shape, generator=gen, dtype=DT)
            h = 1e-7
            fd = (f(torch.tensor(0.8, dtype=DT), base_points + h * d, bs)
                  - f(torch.tensor(0.8, dtype=DT), base_points - h * d, bs)) / (2 * h)
        close((gp * d).sum(), fd, rtol=1e-5, atol=1e-7, what="d/dpoints through like, batch_size %d" % bs)
    bnd.update_points(base_points)


# catches (test 11, 2.3): the map from the assembler's entries to positions in K built inside inference
# mode on a first call there (measured: an index tensor created in inference mode cannot be used by
# index_add_ under autograd), so that a later call outside raises or cannot be differentiated
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_a_first_like_call_in_inference_mode(name):
    V, vol, K, bnd = one_field(name)
    with torch.inference_mode():
        B0 = bnd(scalar_data={"gamma": 1.0}, like=K)
    assert B0.layout_signature == K.layout_signature
    gamma = torch.tensor(0.5, dtype=DT, requires_grad=True)
    B = bnd(scalar_data={"gamma": gamma}, like=K)
    B.values.sum().backward()
    assert gamma.grad is not None
    close(R.dense(B.detach()), 0.5 * R.dense(B0), **TIGHT)


# catches (test 11, 2.3): K with repeated (row, column) entries where the boundary value does not go to
# the first occurrence in storage order (the last one, every one, or one chosen by an unstable sort),
# checked on B.values (not on the dense sum, which cannot tell); duplicates not adjacent, entries of K
# permuted
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_repeated_entries_of_k(name):
    V, vol, K, bnd = one_field(name)
    gen = torch.Generator().manual_seed(112)
    nnz = K.values.shape[0]
    perm = torch.randperm(nnz, generator=gen)
    extra = torch.randint(0, nnz, (nnz // 2,), generator=gen)
    rows = torch.cat([K.row_indices[perm], K.row_indices[extra], K.row_indices[extra[:5]]])
    cols = torch.cat([K.col_indices[perm], K.col_indices[extra], K.col_indices[extra[:5]]])
    order = torch.randperm(rows.shape[0], generator=gen)
    rows, cols = rows[order].contiguous(), cols[order].contiguous()
    K_rep = SparseMatrix(torch.randn(rows.shape[0], generator=gen, dtype=DT), rows, cols, tuple(K.shape))
    own = own_entries(bnd(scalar_data={"gamma": 1.3}))
    B = bnd(scalar_data={"gamma": 1.3}, like=K_rep)
    assert B.row_indices is rows and B.col_indices is cols
    expected = first_occurrence_values(K_rep, own, DT)
    keys = rows * K.shape[0] + cols
    assert int(torch.unique(keys).numel()) < keys.numel(), "control: K_rep has repeated entries"
    close(B.values, expected, what="the value in the first of repeated entries", **TIGHT)
    last = first_occurrence_values(SparseMatrix(K_rep.values.flip(0), rows.flip(0), cols.flip(0), tuple(K.shape)),
                                   own, DT).flip(0)
    assert float((last - expected).abs().max()) > 1e-6, "control: first and last occurrences differ"


# catches (test 11, 2.3): an entry of the boundary form missing from K accepted (values dropped or
# written to a wrong position) instead of ValueError: a pair the volume form does not execute, a matrix
# on another numbering, a missing key larger than every key of K (a search that runs off the end), a K
# without entries; the message names the missing (row, column)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_missing_entries_raise(name):
    VE, VP = space(name, "N1curl", 1), space(name, "Lagrange", 1)
    fields = [R.sfield("E", "F"), R.sfield("phi", "psi")]
    vol = R.form_class(fields, forward=lambda self, E, F: (E * F).sum()).from_spaces({"E": VE, "phi": VP})
    K = vol()                                            # the pair (F, E) only
    bnd = facet_class(fields, forward=lambda self, E, psi, n: (E @ n) * psi).from_assembler(vol)
    with pytest.raises(ValueError):
        bnd(like=K)                                      # (psi, E) is not executed by the volume form
    ok = bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum(), like=K)
    assert ok.row_indices is K.row_indices
    N = K.shape[0]
    own = bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum())
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(113))
    K_perm = SparseMatrix(K.values, perm[K.row_indices], perm[K.col_indices], tuple(K.shape))
    have = set(zip(K_perm.row_indices.tolist(), K_perm.col_indices.tolist()))
    assert any(rc not in have for rc in zip(own.row_indices.tolist(), own.col_indices.tolist())), "control"
    with pytest.raises(ValueError):
        bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum(), like=K_perm)
    own_keys = own.row_indices * N + own.col_indices
    top = int(own_keys.max())
    keys = K.row_indices * N + K.col_indices
    keep = keys < top
    K_cut = SparseMatrix(K.values[keep], K.row_indices[keep].contiguous(), K.col_indices[keep].contiguous(), (N, N))
    assert int((K_cut.row_indices * N + K_cut.col_indices).max()) < top, "control: the missing key is beyond the last"
    with pytest.raises(ValueError) as info:
        bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum(), like=K_cut)
    r, c = divmod(top, N)
    assert str(r) in str(info.value) and str(c) in str(info.value), "the message names the missing entry"
    K_empty = SparseMatrix(torch.zeros(0, dtype=DT), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                           (N, N))
    with pytest.raises(ValueError):
        bnd(func=lambda E, F, n: (tan(n, E) * tan(n, F)).sum(), like=K_empty)


# catches (test 11, 2.3, section 9 item 9): like of a wrong type (a dense tensor, a torch_sla.SparseTensor
# that is not a SparseMatrix) not TypeError; a wrong shape not ValueError; K with index tensors created
# in inference mode not ValueError (reading its layout_signature raises RuntimeError, measured, so the
# check must come first)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_like_type_shape_and_inference_errors(name):
    V, vol, K, bnd = one_field(name)
    N = K.shape[0]
    for bad in (R.dense(K), torch_sla.SparseTensor(K.values, K.row_indices, K.col_indices, tuple(K.shape)),
                K.values, "K", 3):
        with pytest.raises(TypeError):
            bnd(scalar_data={"gamma": 1.0}, like=bad)
    for shape in ((N + 1, N + 1), (N, N + 1), (N + 1, N)):
        with pytest.raises(ValueError):
            bnd(scalar_data={"gamma": 1.0}, like=SparseMatrix(K.values, K.row_indices, K.col_indices, shape))
    with torch.inference_mode():
        r, c = K.row_indices.clone(), K.col_indices.clone()
    K_inf = SparseMatrix(K.values, r, c, tuple(K.shape))
    assert r.is_inference()
    with pytest.raises(ValueError):
        bnd(scalar_data={"gamma": 1.0}, like=K_inf)


# catches (test 11, 2.3): a K freed and another pattern of the same size created in a loop receiving the
# old map (a cache keyed by layout_signature alone, without live weak references identical to K's
# tensors). A freed pattern's address is reused in practice (measured: 17 of 20 signatures came back,
# but not reliably for every size), so the reuse is also made certain: every pattern is written into
# the same storage through .data (no version bump) and wrapped in new view objects -- identical
# signatures (the control), other content, other tensor objects
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_a_freed_pattern_never_gives_its_map_to_another(name):
    V, vol, K, bnd = one_field(name)
    gen = torch.Generator().manual_seed(114)
    nnz = K.values.shape[0]
    own = R.dense(bnd(scalar_data={"gamma": 1.1}))
    perms = [torch.randperm(nnz, generator=gen) for _ in range(12)]
    for perm in perms:                                  # freed patterns whose addresses the allocator may reuse
        r, c = K.row_indices[perm], K.col_indices[perm]
        Ki = SparseMatrix(K.values[perm], r, c, tuple(K.shape))
        B = bnd(scalar_data={"gamma": 1.1}, like=Ki)
        assert B.row_indices is r
        close(R.dense(B), own, what="a new pattern of the same size", **TIGHT)
        del Ki, r, c, B
        gc.collect()
    base_r, base_c = torch.empty(nnz, dtype=torch.long), torch.empty(nnz, dtype=torch.long)
    sigs = []
    for perm in perms[:4]:                              # the same addresses and versions for certain
        base_r.data.copy_(K.row_indices[perm])
        base_c.data.copy_(K.col_indices[perm])
        r, c = base_r[:], base_c[:]
        Ki = SparseMatrix(K.values[perm], r, c, tuple(K.shape))
        sigs.append(Ki.layout_signature)
        B = bnd(scalar_data={"gamma": 1.1}, like=Ki)
        assert B.row_indices is r
        close(R.dense(B), own, what="a pattern written into a freed pattern's storage", **TIGHT)
        del Ki, r, c, B
        gc.collect()
    assert len(set(sigs)) == 1, "control: the patterns must share one signature (%d distinct)" % len(set(sigs))


# catches (section 9 item 9): an in-place change of K.row_indices / K.col_indices (same tensor objects,
# new version, hence a new signature) that is served the old map
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_an_in_place_change_of_k_gives_a_new_map(name):
    V, vol, K, bnd = one_field(name)
    K2 = SparseMatrix(K.values.clone(), K.row_indices.clone(), K.col_indices.clone(), tuple(K.shape))
    own = R.dense(bnd(scalar_data={"gamma": 0.9}))
    close(R.dense(bnd(scalar_data={"gamma": 0.9}, like=K2)), own, **TIGHT)
    perm = torch.randperm(K2.values.shape[0], generator=torch.Generator().manual_seed(115))
    r_obj, sig = K2.row_indices, K2.layout_signature
    K2.row_indices.copy_(K2.row_indices[perm].clone())
    K2.col_indices.copy_(K2.col_indices[perm].clone())
    assert K2.row_indices is r_obj and K2.layout_signature != sig
    B = bnd(scalar_data={"gamma": 0.9}, like=K2)
    assert B.row_indices is r_obj
    close(R.dense(B), own, what="after an in-place change of the index tensors", **TIGHT)


# catches (section 9 item 9): K = bnd() (the assembler's own pattern) given back as like: a result that
# differs from bnd() entry by entry, not on K's tensors, or that writes into (aliases) K.values
@pytest.mark.parametrize("name", ["tri", "tet10c"])
def test_like_on_the_own_pattern(name):
    V, vol, K, bnd = one_field(name)
    K0 = bnd(scalar_data={"gamma": 1.0})
    before = K0.values.clone()
    B = bnd(scalar_data={"gamma": 2.0}, like=K0)
    assert B.row_indices is K0.row_indices and B.col_indices is K0.col_indices
    close(B.values, 2.0 * before, what="entry by entry", **TIGHT)
    assert B.values.data_ptr() != K0.values.data_ptr() and torch.equal(K0.values, before), "a fresh values tensor"


# catches (section 9 item 9): the values of K read -- NaN in K.values propagated, the dtype taken from K
# (a complex or float32 K with a real form must give a float64 result, a real K with a complex form a
# complex one)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_the_values_of_k_are_not_read(name):
    V, vol, K, bnd = one_field(name)
    own = R.dense(bnd(scalar_data={"gamma": 1.0}))
    for values in (torch.full_like(K.values, float("nan")), K.values.to(torch.complex128) * (1 + 1j),
                   K.values.float()):
        Kv = SparseMatrix(values, K.row_indices, K.col_indices, tuple(K.shape))
        B = bnd(scalar_data={"gamma": 1.0}, like=Kv)
        assert B.values.dtype == DT, "dtype from the integrand, not from K (%s)" % values.dtype
        close(R.dense(B), own, what="K.values = %s" % values.dtype, **TIGHT)
    assert bnd(scalar_data={"gamma": 1j}, like=K).values.dtype == torch.complex128


# catches (section 9 item 9, 2.3): more than four patterns used in turn and then the first again (an
# eviction that drops the wrong entry or keeps a stale one), and chunked like
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_eviction_and_chunked_like(name):
    V, vol, K, bnd = one_field(name)
    gen = torch.Generator().manual_seed(116)
    nnz = K.values.shape[0]
    own = R.dense(bnd(scalar_data={"gamma": 1.4}))
    Ks = []
    for _ in range(6):
        perm = torch.randperm(nnz, generator=gen)
        Ks.append(SparseMatrix(K.values[perm], K.row_indices[perm], K.col_indices[perm], tuple(K.shape)))
    for Ki in Ks + Ks[:2] + Ks[::-1]:
        B = bnd(scalar_data={"gamma": 1.4}, like=Ki)
        assert B.row_indices is Ki.row_indices
        close(R.dense(B), own, **TIGHT)
    for bs in (1, 3, 1000):
        close(R.dense(bnd(scalar_data={"gamma": 1.4}, like=Ks[0], batch_size=bs)), own, what="chunked like", **TIGHT)


# catches (test 11, 2.3, section 9 item 9): an empty selection with like -- not zeros on the tensors of K,
# not validated (wrong type / shape still raise), in the dtype of K instead of the rule for empty
# results (complex data used: complex; real data: real, also on a complex K), raising for a K without
# entries (none is missing)
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_like_with_an_empty_selection(name):
    V, vol, K, bnd = one_field(name, facets=[])
    assert int(bnd.facets.shape[0]) == 0
    B = bnd(scalar_data={"gamma": 1j}, like=K)
    assert B.row_indices is K.row_indices and B.col_indices is K.col_indices
    assert B.values.dtype == torch.complex128 and float(B.values.abs().max()) == 0.0
    Kc = SparseMatrix(K.values.to(torch.complex128), K.row_indices, K.col_indices, tuple(K.shape))
    Br = bnd(scalar_data={"gamma": 1.0}, like=Kc)
    assert Br.values.dtype == DT and Br.values.shape == K.values.shape
    N = K.shape[0]
    K_empty = SparseMatrix(torch.zeros(0, dtype=DT), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                           (N, N))
    E = bnd(scalar_data={"gamma": 1j}, like=K_empty)
    assert E.row_indices is K_empty.row_indices and E.values.numel() == 0 and E.values.dtype == torch.complex128
    with pytest.raises(TypeError):
        bnd(scalar_data={"gamma": 1.0}, like=R.dense(K))
    with pytest.raises(ValueError):
        bnd(scalar_data={"gamma": 1.0}, like=SparseMatrix(K.values, K.row_indices, K.col_indices, (N + 1, N + 1)))


def _like_form(self, E, F, n, gamma):
    return gamma * (tan(n, E) * tan(n, F)).sum()


def picklable_class():
    """A SpaceFacetAssembler subclass that pickle can find by name in this module."""
    cls = globals().get("PicklableAbsorbing")
    if cls is None:
        cls = facet_class([R.sfield("E", "F")], forward=_like_form, name="PicklableAbsorbing")
        cls.__module__ = __name__
        cls.__qualname__ = "PicklableAbsorbing"
        globals()["PicklableAbsorbing"] = cls
    return cls


# catches (section 9 item 9): after a call with like, a deepcopy or a pickle that fails (the cache holds
# weak references: pickling them raises TypeError, measured) or whose copy assembles wrongly -- with and
# without like on the copy's K
@pytest.mark.parametrize("name", ["tri", "tet"])
@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
def test_copies_after_a_call_with_like(name, how):
    mesh = R.fresh(name)
    V = FS(mesh, "N1curl", 1)
    vol = R.form_class([R.sfield("E", "F")], forward=maxwell_volume).from_spaces({"E": V})
    K = vol(scalar_data={"k2": 2.0})
    bnd = picklable_class().from_assembler(vol)
    B = bnd(scalar_data={"gamma": 1.5}, like=K)
    if how == "deepcopy":
        bnd2, K2 = copy.deepcopy((bnd, K))
    else:
        bnd2, K2 = pickle.loads(pickle.dumps((bnd, K)))
    B2 = bnd2(scalar_data={"gamma": 1.5}, like=K2)
    assert B2.row_indices is K2.row_indices
    close(R.dense(B2), R.dense(B), what="the copy on its K", **TIGHT)
    close(R.dense(bnd2(scalar_data={"gamma": 1.5})), R.dense(bnd(scalar_data={"gamma": 1.5})), **TIGHT)
    close(R.dense(bnd(scalar_data={"gamma": 1.5}, like=K)), R.dense(B), what="the original afterwards", **TIGHT)


# catches (section 9 item 9, 2.3): after bnd(like=K_cpu) and bnd.to("cuda"), like=K_cuda failing or
# served the CPU map (the cache is emptied by a device move), like=K_cpu accepted (another device:
# ValueError); the result on the tensors of the CUDA K
@needs_cuda
@pytest.mark.parametrize("name", ["tri", "tet"])
def test_like_after_a_device_move(name):
    mesh = R.fresh(name)
    V = FS(mesh, "N1curl", 1)
    vol = R.form_class([R.sfield("E", "F")], forward=maxwell_volume).from_spaces({"E": V})
    K_cpu = vol(scalar_data={"k2": 2.0})
    bnd = facet_class([R.sfield("E", "F")], forward=_like_form).from_assembler(vol)
    B_cpu = bnd(scalar_data={"gamma": 1.5}, like=K_cpu)
    vol.to("cuda")
    bnd.to("cuda")
    K_cuda = vol(scalar_data={"k2": 2.0})
    B = bnd(scalar_data={"gamma": 1.5}, like=K_cuda)
    assert B.row_indices is K_cuda.row_indices and B.values.device.type == "cuda"
    close(R.dense(B), R.dense(B_cpu), what="like on CUDA", **TIGHT)
    with pytest.raises(ValueError):
        bnd(scalar_data={"gamma": 1.5}, like=K_cpu)
    bnd.to("cpu")
    with pytest.raises(ValueError):
        bnd(scalar_data={"gamma": 1.5}, like=K_cuda)
    close(R.dense(bnd(scalar_data={"gamma": 1.5}, like=K_cpu)), R.dense(B_cpu), what="back on the CPU", **TIGHT)
