"""``Condenser`` holds the index tensors of the matrix it computed its layout from.

``Condenser`` computes its masks from the first matrix it condenses, the layout
matrix, and afterwards accepts a matrix when
``matrix.has_same_layout(cond.layout_signature)``. ``layout_signature``
(``tensormesh/sparse/mixin.py``) is made of the addresses and the version
counters of the row and column index tensors, with no liveness. Once the index
tensors of the layout matrix are freed, the allocator can give their addresses
to the index tensors of another pattern with as many entries and the same
shape, whose version counters start again at 0: the signature recurs and the
cached masks are applied to the other pattern, a silently wrong condensed
system. The fix keeps references to the index tensors of the layout matrix, as
plain attributes, so their memory cannot be reused while the condenser lives,
and also requires the index tensors of a matrix to have the shapes and strides
of the held ones (the signature has no strides); a condenser without references
(a copy, or after a failed layout computation) shows no signature and
recomputes its layout from the matrix of its next call. The tests below pin, in
the order of the specification (sections 4 and 5):

1. the defect, deterministically. (a) The central test, with no allocator and
   no write into any memory (section 5.1): two live matrices on views of the
   same storages from the same addresses with other strides have equal
   signatures (control) and other patterns; the second is rejected. (b) The
   freed-memory defect of section 1 with the test playing the allocator: the
   index tensors are views of storages the test keeps, like the ``edges``
   buffer of an assembler; only once nothing holds that memory does the test
   reuse it, writing another pattern into it through ``.data``, which leaves
   the version counter alone, so the new matrix has the stored signature
   (control). When a view, or any tensor the condenser keeps, is still on that
   memory, the memory is in use and the other pattern goes elsewhere. The
   condenser never returns the cached masks applied to another pattern;
2. the same with the real allocator, in a bounded loop that passes whether or
   not the addresses recur;
3. the references: plain attributes, not buffers, parameters or ``state_dict``
   entries; the very tensor objects of the layout matrix, which they keep
   alive; neither the layout matrix nor its values are kept; they survive
   every call that does not recompute the layout, rejections included, follow
   a recomputed layout, and for an assembler's matrix lie in the assembler's
   own index memory; a failed layout computation leaves no signature (5.2);
4. copies (``copy.deepcopy``, ``copy.copy``, a pickle round trip) carry no
   references and show no signature (5.2), recompute their layout from the
   matrix of their next call, also when that matrix has the signature the
   original stored (a live strided view, or reused freed memory); they keep
   ``condense_rhs`` and ``recover`` and leave the original intact; a shallow
   copy has its own buffer dictionary and its own non-persistent names (5.4);
5. unchanged behaviour, which the code before the fix already has: the same
   matrix again, matrices sharing the index tensors, ``update_dirichlet`` +
   ``condense_rhs``, ``recover``, re-assembly by an assembler; a matrix whose
   index tensors were changed in place, or with another pattern (or the same
   pattern) at other addresses, is rejected with the unchanged message, and the
   rejection changes nothing.

The test never writes into memory that the condenser holds: through ``.data``
that would be an untracked change of the index tensors of the layout matrix
itself, which no signature sees and which is outside the fix (section 5.5).
In 1 (a) the write goes only into memory that nothing holds any more, as the
allocator would reuse it; with the fix that memory is held and is not touched.
The distributed bridge (5.3) and the known limits of 5.6 are not tested here.

Expected values come from dense linear algebra done here (the dense matrix of a
pattern and its values, blocks selected with the Dirichlet mask) or from a
freshly built ``Condenser``, never from the condenser under test. Every
accepted call is first compared with the stale system, the dense condensation
of the cached pattern carrying the new values, which is exactly what the cached
masks give.
"""

import copy
import gc
import pickle
import weakref

import meshio
import numpy as np
import pytest
import torch
import torch.nn as nn

from tensormesh import Condenser, Mesh
from tensormesh.assemble import LaplaceElementAssembler, MassElementAssembler
from tensormesh.sparse import SparseMatrix


F64, C128 = torch.float64, torch.complex128

N_DOF   = 14
OUTER   = [0, 3, 4, 9, 13]                 # scattered, so local numbering matters
N_OUTER = len(OUTER)
N_INNER = N_DOF - N_OUTER

LAYOUT_MESSAGE = "the layout of the matrix is changed, please recompute the condensed matrix"
TOL            = 1e-12

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICES    = [pytest.param("cpu", id="cpu"), pytest.param("cuda", id="cuda", marks=needs_cuda)]


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #

def _mask(n, outer):
    mask        = torch.zeros(n, dtype=torch.bool)
    mask[outer] = True
    return mask


MASK = _mask(N_DOF, OUTER)


def _values(shape, dtype, seed):
    """Deterministic values whose real (and imaginary) parts lie in ±[0.5, 1.5]."""
    gen   = torch.Generator().manual_seed(seed)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)

    def part():
        magnitude = 0.5 + torch.rand(shape, generator=gen, dtype=F64)
        sign      = (torch.rand(shape, generator=gen, dtype=F64) < 0.5).to(F64) * 2 - 1
        return magnitude * sign

    real = part()
    if dtype.is_complex:
        return torch.complex(real, part()).to(dtype)
    return real.to(dtype)


class _Pattern:
    """A sparsity pattern given by its COO positions (duplicates only where
    said so, they are summed).

    ``dense(values)`` is the matrix with ``values`` at these positions, in COO
    order: the source of every reference. ``matrix(values)`` is a
    :class:`SparseMatrix` on freshly allocated index tensors.
    """

    def __init__(self, rows, cols, n):
        self.rows, self.cols, self.n = list(rows), list(cols), n
        self.nnz = len(self.rows)

    @classmethod
    def random(cls, seed, n, outer, density):
        gen     = torch.Generator().manual_seed(seed)
        mask    = _mask(n, outer)
        pattern = torch.rand(n, n, generator=gen) < density
        pattern |= torch.eye(n, dtype=torch.bool)
        for k, i in enumerate((~mask).nonzero().flatten().tolist()):    # every inner row reaches the boundary
            pattern[i, outer[k % len(outer)]] = True
        rows, cols = pattern.nonzero(as_tuple=True)
        return cls(rows.tolist(), cols.tolist(), n)

    def shifted(self, dr, dc):
        """Another pattern with as many entries: every position moved by
        ``(dr, dc)`` modulo ``n`` (a bijection, so still no duplicates)."""
        n = self.n
        return _Pattern([(r + dr) % n for r in self.rows], [(c + dc) % n for c in self.cols], n)

    def rotated(self, k):
        """The same set of positions, the COO list starting at entry ``k``."""
        return _Pattern(self.rows[k:] + self.rows[:k], self.cols[k:] + self.cols[:k], self.n)

    def positions(self):
        return set(zip(self.rows, self.cols))

    def entries(self):
        """The positions with their multiplicities."""
        return sorted(zip(self.rows, self.cols))

    def matrix(self, values, device="cpu"):
        row = torch.tensor(self.rows, device=device)
        col = torch.tensor(self.cols, device=device)
        return SparseMatrix(values.to(device), row, col, (self.n, self.n))

    def dense(self, values):
        dense = torch.zeros(self.n, self.n, dtype=values.dtype)
        dense.index_put_((torch.tensor(self.rows), torch.tensor(self.cols)), values.detach().cpu(),
                         accumulate=True)
        return dense


A      = _Pattern.random(seed=0, n=N_DOF, outer=OUTER, density=0.35)
B_BOTH = A.shifted(1, 2)        # another pattern: other rows and other columns
B_COLS = A.shifted(0, 1)        # the rows of A (B can share A's row index tensor), other columns
B_ROWS = A.shifted(1, 0)        # the columns of A, other rows

# Large enough that the index storage [2, nnz] (> 1 MiB) is the only block of
# its size in a trial (the large pool of the CUDA caching allocator).
N_LARGE     = 400
OUTER_LARGE = list(range(0, N_LARGE, 7))
MASK_LARGE  = _mask(N_LARGE, OUTER_LARGE)
A_LARGE     = _Pattern.random(seed=1, n=N_LARGE, outer=OUTER_LARGE, density=0.45)
B_LARGE     = A_LARGE.shifted(1, 2)

# Strided views (section 5.1 of the specification). A, its first entry inner in
# both row and column, so that the expanded view below has inner entries.
A_ROT = A.rotated(next(e for e in range(A.nnz) if A.rows[e] not in OUTER and A.cols[e] not in OUTER))


def _strided_storages(layout):
    """Row and column index lists of length ``2 m`` (``m = layout.nnz``). The
    first ``m`` entries are the layout's, so the views ``[:m]`` carry it; the
    even entries from ``m`` on are positions outside the layout, so the views
    ``[::2]``, from the same addresses with stride 2, carry the layout's even
    entries followed by those positions: another pattern of ``m`` entries."""
    m, k  = layout.nnz, (layout.nnz + 1) // 2
    taken = layout.positions()
    fill  = [(i, j) for i in range(layout.n) for j in range(layout.n) if (i, j) not in taken][: m - k]
    rows, cols = layout.rows + [0] * m, layout.cols + [0] * m
    for t, (i, j) in enumerate(fill):
        rows[2 * (k + t)], cols[2 * (k + t)] = i, j
    return rows, cols


STRIDED_ROWS, STRIDED_COLS = _strided_storages(A_ROT)
STRIDED_PATTERNS = {
    "contiguous": A_ROT,
    "stride-2":   _Pattern(STRIDED_ROWS[::2], STRIDED_COLS[::2], N_DOF),
    "expanded":   _Pattern([STRIDED_ROWS[0]] * A_ROT.nnz, STRIDED_COLS[:A_ROT.nnz], N_DOF),   # duplicates
}


def _strided_views(rows, cols, kind):
    """Views of the row and column storages: ``contiguous`` ``[:m]``,
    ``stride-2`` ``[::2]``, ``expanded`` rows ``[:1].expand(m)`` (stride 0)
    with contiguous columns. All start at the addresses of the storages."""
    m = A_ROT.nnz
    if kind == "contiguous":
        return rows[:m], cols[:m]
    if kind == "stride-2":
        return rows[::2], cols[::2]
    return rows[:1].expand(m), cols[:m]


def _condensed(dense, mask, g, f):
    """``(K_ii, f_i - K_io g)`` from a dense matrix, in its dtype, on the CPU."""
    mask = mask.cpu()
    K_ii = dense[~mask][:, ~mask]
    K_io = dense[~mask][:, mask]
    f    = f.detach().cpu().to(dense.dtype)
    return K_ii, f[~mask] - K_io @ g.detach().cpu().to(dense.dtype)


# --------------------------------------------------------------------------- #
# Outcomes                                                                    #
# --------------------------------------------------------------------------- #

def _call(cond, matrix, rhs):
    """``("rejected", message)`` if the call raises an ``AssertionError``, else
    ``("accepted", (K_inner as a dense CPU tensor, f_inner on the CPU))``. Keeps
    no reference to ``matrix`` or to the exception."""
    try:
        K_inner, f_inner = cond(matrix, rhs)
    except AssertionError as error:
        return "rejected", str(error)
    return "accepted", (K_inner.to_dense().detach().cpu(), f_inner.detach().cpu())


def _failing_call(cond, matrix, rhs):
    """The exception that ``cond(matrix, rhs)`` raises, as text; the call must fail."""
    try:
        cond(matrix, rhs)
    except Exception as error:                      # whatever the layout computation raises
        return f"{type(error).__name__}: {error}"
    pytest.fail("control: the call with a row index out of range for the mask did not fail")


def _same(system, expected):
    """The condensed systems agree to ``TOL`` (exactly, without duplicate entries)."""
    (K, f), (K_e, f_e) = system, expected
    if K.dtype != K_e.dtype or f.dtype != f_e.dtype or K.shape != K_e.shape or f.shape != f_e.shape:
        return False
    for got, ref in ((K, K_e), (f, f_e)):
        if (got - ref).abs().max().item() > TOL * max(1.0, ref.abs().max().item()):
            return False
    return True


def _assert_correct(outcome, expected, what):
    kind, payload = outcome
    assert kind == "accepted", f"{what}: rejected ({payload})"
    assert _same(payload, expected), f"{what}: wrong condensed system"


def _assert_rejected(outcome, what):
    kind, payload = outcome
    assert kind == "rejected", f"{what}: accepted, expected the layout assertion"
    assert payload == LAYOUT_MESSAGE, \
        f"{what}: rejected with {payload!r}, expected the unchanged message {LAYOUT_MESSAGE!r}"


def _assert_not_stale(outcome, expected, stale, what):
    """Rejected with the layout message, or the correct system; never the
    cached masks applied to the new pattern."""
    kind, payload = outcome
    if kind == "rejected":
        assert payload == LAYOUT_MESSAGE, \
            f"{what}: rejected with {payload!r}, expected the unchanged message {LAYOUT_MESSAGE!r}"
        return
    assert not _same(payload, stale), (
        f"{what}: accepted and returned the condensed system of the cached masks applied to the "
        f"new pattern (the stale layout)")
    assert _same(payload, expected), \
        f"{what}: accepted and returned a wrong condensed system (neither the correct nor the stale one)"


# --------------------------------------------------------------------------- #
# Memory the test reuses, and what the condenser holds                        #
# --------------------------------------------------------------------------- #

class _Storage:
    """Index memory owned by the test and handed out as views, like the
    ``edges`` buffer of an assembler, whose rows are the index tensors of every
    matrix it assembles.

    ``reuse(rows, *holders)`` plays the allocator for another pattern. The
    memory is in use while a view handed out is alive (after
    ``gc.collect()``) or while one of ``holders`` (condensers) keeps any
    tensor on it; otherwise it is free, and ``rows`` are written into it
    through ``.data``, which leaves the version counter alone: the new views
    have the addresses and the version of the old ones, as tensors that the
    allocator places in freed memory, with their counters back at 0. Memory in
    use is not touched; ``rows`` go to a fresh tensor elsewhere.
    """

    def __init__(self, rows, device):
        self.device = device
        self.base   = torch.tensor(rows, device=device)          # [k, nnz], version 0
        self._views = []

    def views(self):
        views       = [self.base[i] for i in range(self.base.shape[0])]
        self._views = [weakref.ref(v) for v in views]
        return views

    def held(self, *holders):
        gc.collect()
        if any(w() is not None for w in self._views):
            return True
        return any(_tensors_sharing_memory(holder, self.base) for holder in holders)

    def reuse(self, rows, *holders):
        """``(views, True)`` in this memory if it is free, else ``(fresh tensors, False)``."""
        if self.held(*holders):
            fresh = torch.tensor(rows, device=self.device)
            return [fresh[i] for i in range(fresh.shape[0])], False
        self.base.data.copy_(torch.tensor(rows, device=self.device))
        return self.views(), True


_MODULE_STATE = frozenset(vars(nn.Module()))     # buffers, parameters, submodules, hooks, ...


_LEAVES = (torch.Tensor, nn.Module, type, weakref.ref, str, bytes, int, float, complex, bool)


def _walk_attributes(cond, visit, depth=4):
    """Call ``visit(obj, path)`` on every object reachable from the plain
    attributes of ``cond`` (its ``__dict__`` without the bookkeeping of
    ``nn.Module``: buffers, parameters, submodules, hooks), through tuples,
    lists, dicts, sets and the attributes (``__dict__`` and ``__slots__``) of
    plain objects. Tensors are visited, not entered; weak references are not
    followed."""
    seen = set()

    def walk(obj, path, left):
        visit(obj, path)
        if left == 0 or obj is None or id(obj) in seen or isinstance(obj, _LEAVES):
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            items = [(f"{path}[{key!r}]", value) for key, value in obj.items()]
        elif isinstance(obj, (list, tuple, set, frozenset)):
            items = [(f"{path}[{i}]", value) for i, value in enumerate(obj)]
        else:
            items = [(f"{path}.{key}", value) for key, value in getattr(obj, "__dict__", {}).items()]
            for cls in type(obj).__mro__:
                slots = getattr(cls, "__slots__", ())
                for slot in (slots,) if isinstance(slots, str) else slots:
                    if slot not in ("__dict__", "__weakref__") and hasattr(obj, slot):
                        items.append((f"{path}.{slot}", getattr(obj, slot)))
        for sub, value in items:
            walk(value, sub, left - 1)

    for name, value in vars(cond).items():
        if name not in _MODULE_STATE:
            walk(value, name, depth)


def _attribute_paths(cond, target):
    """Paths from the plain attributes of ``cond`` to an object that *is*
    ``target``. Buffers and weak references do not count."""
    found = []
    _walk_attributes(cond, lambda obj, path: found.append(path) if obj is target else None)
    return found


def _assert_holds(cond, matrix, what):
    """Plain attributes of ``cond`` are the row and the column index tensors of ``matrix``."""
    for name, tensor in (("row", matrix.row_indices), ("column", matrix.col_indices)):
        assert _attribute_paths(cond, tensor), \
            f"{what}: no plain attribute of the condenser is the {name} index tensor"


def _assert_holds_neither(cond, matrix, what):
    """No plain attribute of ``cond`` is an index tensor of ``matrix``."""
    for name, tensor in (("row", matrix.row_indices), ("column", matrix.col_indices)):
        paths = _attribute_paths(cond, tensor)
        assert not paths, f"{what}: the condenser holds the {name} index tensor in {paths}"


def _same_memory(t, tensor):
    return (isinstance(t, torch.Tensor) and t.numel() > 0 and t.device == tensor.device
            and t.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr())


def _assert_not_registered(cond, tensor, what):
    """``tensor`` is neither a buffer, a parameter nor a ``state_dict`` entry of
    ``cond``, and none of those shares its memory."""
    registries = (
        ("buffer", list(cond.named_buffers())),
        ("parameter", list(cond.named_parameters())),
        ("state_dict entry", list(cond.state_dict(keep_vars=True).items())),
    )
    for kind, entries in registries:
        for name, value in entries:
            assert value is not tensor, f"the {what} of the layout matrix is the {kind} {name!r}"
            assert not _same_memory(value, tensor), \
                f"the {kind} {name!r} shares the memory of the {what} of the layout matrix"


def _tensors_sharing_memory(cond, tensor):
    """Names of the buffers of ``cond``, and paths of the tensors reachable
    from its plain attributes, that share the memory of ``tensor``."""
    names = [name for name, buf in cond.named_buffers() if _same_memory(buf, tensor)]
    _walk_attributes(cond, lambda obj, path: names.append(path) if _same_memory(obj, tensor) else None)
    return names


# --------------------------------------------------------------------------- #
# The fixture itself                                                          #
# --------------------------------------------------------------------------- #

def test_fixture():
    """Guards the tests below against data that cannot show the defect: every
    other pattern has as many entries as the layout pattern, is another set of
    positions without duplicates, and the stale system (cached masks on the new
    values) differs from the correct one, in ``K_inner`` and in ``f_inner``; the
    shared-tensor patterns really have the rows (columns) of ``A``; every inner
    row of ``A`` is coupled to the boundary; the large pattern's index storage
    exceeds 1 MiB."""
    g, f = _values(N_OUTER, F64, 1), _values(N_DOF, F64, 2)
    for name, (layout, other) in {"both": (A, B_BOTH), "cols": (A, B_COLS), "rows": (A, B_ROWS),
                                  "large": (A_LARGE, B_LARGE)}.items():
        mask = MASK if layout is A else MASK_LARGE
        gg   = g if layout is A else _values(len(OUTER_LARGE), F64, 1)
        ff   = f if layout is A else _values(N_LARGE, F64, 2)
        assert other.nnz == layout.nnz, f"{name}: another number of entries"
        assert len(other.positions()) == other.nnz and len(layout.positions()) == layout.nnz, \
            f"{name}: duplicate entries"
        assert other.positions() != layout.positions(), f"{name}: the same pattern"
        v       = _values(other.nnz, F64, 3)
        correct = _condensed(other.dense(v), mask, gg, ff)
        stale   = _condensed(layout.dense(v), mask, gg, ff)
        assert not torch.equal(correct[0], stale[0]), f"{name}: the stale K_inner equals the correct one"
        assert (correct[1] - stale[1]).abs().max().item() > 1e-3, f"{name}: the stale f_inner equals the correct one"
    assert B_COLS.rows == A.rows and B_ROWS.cols == A.cols
    coupled = A.dense(torch.ones(A.nnz, dtype=F64))[~MASK][:, MASK] != 0
    assert bool(coupled.any(dim=1).all()), "an inner row of A has no coupling to the boundary"
    assert 2 * A_LARGE.nnz * 8 > 2 ** 20, f"the large index storage has only {2 * A_LARGE.nnz * 8} bytes"

    # strided views: each view carries the pattern it is said to, the patterns
    # differ, and the stale system differs from the correct one
    rows, cols = torch.tensor(STRIDED_ROWS), torch.tensor(STRIDED_COLS)
    assert A_ROT.positions() == A.positions() and A_ROT.rows[0] not in OUTER
    for kind, pattern in STRIDED_PATTERNS.items():
        row, col = _strided_views(rows, cols, kind)
        assert row.tolist() == pattern.rows and col.tolist() == pattern.cols, f"{kind}: views and pattern differ"
        assert row.data_ptr() == rows.data_ptr() and col.data_ptr() == cols.data_ptr(), \
            f"{kind}: the views do not start at the storages"
    assert len(STRIDED_PATTERNS["stride-2"].positions()) == A_ROT.nnz, "the stride-2 pattern has duplicates"
    v = _values(A_ROT.nnz, F64, 3)
    for first, second in STRIDED.values():
        assert STRIDED_PATTERNS[first].entries() != STRIDED_PATTERNS[second].entries(), f"{first}, {second}: same"
        correct = _condensed(STRIDED_PATTERNS[second].dense(v), MASK, g, f)
        stale   = _condensed(STRIDED_PATTERNS[first].dense(v), MASK, g, f)
        assert not _same(correct, stale), f"{first} then {second}: the stale system equals the correct one"


# --------------------------------------------------------------------------- #
# 1. The defect, deterministically                                            #
# --------------------------------------------------------------------------- #

# name: (other pattern, index tensor of the layout matrix that the other matrix shares)
SCENARIOS = {
    "one-storage":  (B_BOTH, None),    # row and col: views of one [2, nnz] storage, like assembler edges
    "two-storages": (B_BOTH, None),    # row and col: views of two storages
    "cols-reused":  (B_COLS, "row"),   # shares the row tensor; its columns land in the col memory
    "rows-reused":  (B_ROWS, "col"),   # shares the col tensor; its rows land in the row memory
}

# name: (views of the layout matrix, views of the other matrix), see _strided_views
STRIDED = {
    "contiguous-then-stride-2": ("contiguous", "stride-2"),
    "stride-2-then-contiguous": ("stride-2", "contiguous"),
    "contiguous-then-expanded": ("contiguous", "expanded"),
}


class TestDefect:

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("case", list(STRIDED))
    def test_live_views_with_other_strides(self, case, device):
        """The central deterministic test (section 5.1), without any allocator
        and without writing into any memory: the layout matrix and another
        matrix are both alive, on views of the same two storages that start at
        the same addresses with other strides (``[:m]``, ``[::2]``, rows
        ``[:1].expand(m)``), so the layout signatures are equal (control) while
        the patterns differ (control). The condenser rejects the other matrix
        with the unchanged message and never returns the stale system; another
        view object with the strides of the held ones is accepted with its
        correct condensation.

        Catches the defect (before the fix the other matrix is accepted with
        the masks of the first), a fix whose check ignores shapes and strides,
        and one that demands the held tensor objects themselves.
        """
        first, second = STRIDED[case]
        rows       = torch.tensor(STRIDED_ROWS, device=device)
        cols       = torch.tensor(STRIDED_COLS, device=device)
        g, f       = _values(N_OUTER, F64, 16).to(device), _values(N_DOF, F64, 17).to(device)
        v1, v2, v3 = (_values(A_ROT.nnz, F64, seed) for seed in (18, 19, 20))
        cond       = Condenser(MASK.to(device), g)

        K = SparseMatrix(v1.to(device), *_strided_views(rows, cols, first), (N_DOF, N_DOF))
        _assert_correct(_call(cond, K, f), _condensed(STRIDED_PATTERNS[first].dense(v1), MASK, g, f),
                        f"control: {case} on {device}, the layout matrix")
        K_other = SparseMatrix(v2.to(device), *_strided_views(rows, cols, second), (N_DOF, N_DOF))
        assert K_other.layout_signature == K.layout_signature, \
            f"control: the {second} views do not have the layout signature of the {first} views"
        assert STRIDED_PATTERNS[second].entries() != STRIDED_PATTERNS[first].entries(), \
            "control: the two views carry the same pattern"

        outcome = _call(cond, K_other, f)
        what    = f"{case} on {device}: a live matrix on {second} views of the layout matrix's storages"
        _assert_not_stale(outcome, _condensed(STRIDED_PATTERNS[second].dense(v2), MASK, g, f),
                          _condensed(STRIDED_PATTERNS[first].dense(v2), MASK, g, f), what)
        _assert_rejected(outcome, what)

        K_same = SparseMatrix(v3.to(device), *_strided_views(rows, cols, first), (N_DOF, N_DOF))
        assert K_same.row_indices is not K.row_indices, "fixture: not another view object"
        _assert_correct(_call(cond, K_same, f), _condensed(STRIDED_PATTERNS[first].dense(v3), MASK, g, f),
                        f"{case} on {device}: another view object with the strides of the held ones")

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("scenario", list(SCENARIOS))
    def test_freed_layout_memory_reused_for_another_pattern(self, scenario, device):
        """The freed-memory defect of section 1, made deterministic by playing
        the allocator. A condenser computes its layout from a matrix on views
        of storages the test keeps; the matrix and the test's own views are
        dropped. Only if nothing holds that memory any more (before the fix)
        does the test reuse it: it writes another pattern into it through
        ``.data``, as the allocator places new tensors in freed memory with
        their version counters at 0, and the new matrix has the stored layout
        signature (control). If the condenser holds that memory (the fix), the
        test does not touch it (writing there would be the known limit of
        section 5.5, not this defect): the other pattern goes to fresh memory
        and its signature differs (control). Either way the condenser must not
        return the stale system. Covers both index tensors in one storage (an
        assembler's ``edges``), in two, and only one of them in the freed
        memory while the other is shared.

        Catches the defect (before the fix the stale system is returned) and a
        fix that holds clones, weak references, or only one of the two index
        tensors.
        """
        other, shared = SCENARIOS[scenario]
        g, f_a, f_b   = (_values(N_OUTER, F64, 11).to(device), _values(N_DOF, F64, 12).to(device),
                         _values(N_DOF, F64, 13).to(device))
        v_a, v_b      = _values(A.nnz, F64, 14), _values(other.nnz, F64, 15)
        cond          = Condenser(MASK.to(device), g)

        if scenario == "one-storage":
            storage  = _Storage([A.rows, A.cols], device)
            row, col = storage.views()
            storages = {"row": storage, "col": storage}
        else:
            storages = {"row": _Storage([A.rows], device), "col": _Storage([A.cols], device)}
            (row,), (col,) = storages["row"].views(), storages["col"].views()
        K = SparseMatrix(v_a.to(device), row, col, (N_DOF, N_DOF))
        _assert_correct(_call(cond, K, f_a), _condensed(A.dense(v_a), MASK, g, f_a),
                        f"control: {scenario} on {device}, the layout matrix")
        signature = K.layout_signature
        kept      = {"row": K.row_indices, "col": K.col_indices}.get(shared)
        del K, row, col

        if scenario == "one-storage":
            (row, col), reused = storages["row"].reuse([other.rows, other.cols], cond)
            flags = [reused]
        else:
            new, flags = {}, []
            for name, rows in (("row", other.rows), ("col", other.cols)):
                if name == shared:
                    new[name] = kept
                    continue
                (new[name],), reused = storages[name].reuse([rows], cond)
                flags.append(reused)
            row, col = new["row"], new["col"]
        K_other  = SparseMatrix(v_b.to(device), row, col, (N_DOF, N_DOF))
        recurred = K_other.layout_signature == signature
        assert recurred == all(flags), (
            f"control: the other pattern {'reuses' if all(flags) else 'does not reuse'} the memory of the "
            f"layout matrix, yet its signature {'differs' if all(flags) else 'is equal'}")

        where = ("in the freed memory of the layout matrix, with its signature" if recurred
                 else "at other addresses, the memory of the layout matrix being held")
        _assert_not_stale(_call(cond, K_other, f_b), _condensed(other.dense(v_b), MASK, g, f_b),
                          _condensed(A.dense(v_b), MASK, g, f_b),
                          f"{scenario} on {device}: another pattern {where}")


# --------------------------------------------------------------------------- #
# 2. Allocator reuse, in a bounded loop                                       #
# --------------------------------------------------------------------------- #

REUSE_TRIALS = 50       # bound on the trials
REUSE_ENOUGH = 5        # stop once the signature has recurred this often


def _one_storage(pattern, device):
    """Each call: both index tensors as views of one fresh [2, nnz] storage."""
    return lambda: tuple(torch.tensor([pattern.rows, pattern.cols], device=device))


def _one_storage_cloned(pattern, device):
    """Each call: a clone of a [2, nnz] template, both index tensors its views."""
    template = torch.tensor([pattern.rows, pattern.cols], device=device)
    return lambda: tuple(template.clone())


def _two_tensors(pattern, device):
    """Each call: two fresh tensors, row then col."""
    return lambda: (torch.tensor(pattern.rows, device=device), torch.tensor(pattern.cols, device=device))


# name: (layout pattern, other pattern, mask, allocation)
CONSTRUCTIONS = {
    "one-storage":       (A, B_BOTH, MASK, _one_storage),
    "one-storage-large": (A_LARGE, B_LARGE, MASK_LARGE, _one_storage_cloned),
    "two-tensors":       (A, B_BOTH, MASK, _two_tensors),
}


class TestAllocatorReuse:

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("construction", list(CONSTRUCTIONS))
    def test_a_freed_pattern_never_lends_its_masks(self, construction, device):
        """Repeated trials: a fresh condenser condenses a matrix on freshly
        allocated index tensors (pattern A); every other reference to that
        matrix and its index tensors is dropped; a matrix of another pattern
        with as many entries and the same shape is built on freshly allocated
        index tensors and condensed. Whether or not the allocator gave it the
        addresses of A (then its signature is the stored one), the condenser
        must reject it or return its correct condensation, never A's masks
        applied to it. Stops after a few recurrences or a fixed number of
        trials, and passes when the addresses never recur. Constructions: one
        [2, nnz] storage like an assembler's ``edges`` (small, and above 1 MiB
        for the large pool of the CUDA caching allocator), two tensors.

        Catches the defect with the real allocator wherever it reuses the
        memory (before the fix, and with a fix that holds clones or weak
        references).
        """
        layout, other, mask, allocation = CONSTRUCTIONS[construction]
        n        = layout.n
        g        = _values(int(mask.sum()), F64, 21).to(device)
        f        = _values(n, F64, 22).to(device)
        v_a      = _values(layout.nnz, F64, 23).to(device)
        v_b      = _values(other.nnz, F64, 24).to(device)
        expected = _condensed(other.dense(v_b), mask, g, f)
        stale    = _condensed(layout.dense(v_b), mask, g, f)
        mask     = mask.to(device)
        new_a, new_b = allocation(layout, device), allocation(other, device)

        recurrences = 0
        for trial in range(REUSE_TRIALS):
            cond     = Condenser(mask, g)
            row, col = new_a()
            K        = SparseMatrix(v_a, row, col, (n, n))
            cond(K, f)
            signature = K.layout_signature
            del K, row, col
            row, col = new_b()
            K_other  = SparseMatrix(v_b, row, col, (n, n))
            recurred = K_other.layout_signature == signature
            outcome  = _call(cond, K_other, f)
            _assert_not_stale(outcome, expected, stale,
                              f"{construction} on {device}, trial {trial}: another pattern whose signature "
                              f"{'is the one of the freed layout matrix' if recurred else 'differs'}")
            recurrences += recurred
            del cond, K_other, row, col, outcome
            if recurrences >= REUSE_ENOUGH:
                break


# --------------------------------------------------------------------------- #
# 3. The references                                                           #
# --------------------------------------------------------------------------- #

class TestReferences:

    @pytest.mark.parametrize("device", DEVICES)
    def test_plain_attributes_that_keep_the_index_tensors_alive(self, device):
        """After the first call the condenser holds, as plain attributes, the
        very row and column index tensors of its layout matrix (identity),
        which are neither buffers, parameters nor ``state_dict`` entries (and
        share no memory with any of those); the ``state_dict`` keys and the
        parameters are those of a condenser without the fix. When the test
        drops the matrix and its own references, the matrix and its values are
        garbage collected (no attribute or buffer shares the memory of the
        values) while the two index tensors stay alive.

        Catches the references kept as buffers (persistent or not), clones or
        weak references instead of the tensor objects, a missing reference,
        and the layout matrix itself or its values kept alive.
        """
        g    = _values(N_OUTER, F64, 31).to(device)
        f    = _values(N_DOF, F64, 32).to(device)
        K    = A.matrix(_values(A.nnz, F64, 33), device)
        cond = Condenser(MASK.to(device), g)
        _assert_correct(_call(cond, K, f), _condensed(A.dense(K.values), MASK, g, f), "control: the first call")

        _assert_not_registered(cond, K.row_indices, "row index tensor")
        _assert_not_registered(cond, K.col_indices, "column index tensor")
        _assert_holds(cond, K, "the layout matrix")
        assert set(cond.state_dict()) == {"dirichlet_mask", "dirichlet_value"}, \
            f"the state_dict has the keys {sorted(cond.state_dict())}"
        assert list(cond.parameters()) == []
        sharing = _tensors_sharing_memory(cond, K.values)
        assert not sharing, f"the condenser keeps the memory of the values of the layout matrix in {sharing}"

        w_matrix, w_values = weakref.ref(K), weakref.ref(K.values)
        w_row, w_col       = weakref.ref(K.row_indices), weakref.ref(K.col_indices)
        del K
        gc.collect()
        assert w_matrix() is None, "the condenser keeps the layout matrix alive"
        assert w_values() is None, "the condenser keeps the values of the layout matrix alive"
        assert w_row() is not None and w_col() is not None, \
            "an index tensor of the layout matrix was released: its memory can be reused"
        assert _attribute_paths(cond, w_row()) and _attribute_paths(cond, w_col())

    def test_references_kept_through_calls_and_rejections(self):
        """The references stay those of the layout matrix through everything
        that does not recompute the layout: the same matrix again, a matrix
        sharing its index tensors, ``update_dirichlet`` + ``condense_rhs``,
        ``recover``, a rejected matrix at other addresses, a rejected change in
        place of the index tensors (the held tensors are those very objects).

        Catches references dropped or replaced by a later call, by a rejection,
        or by the other methods.
        """
        g, f = _values(N_OUTER, F64, 35), _values(N_DOF, F64, 36)
        K    = A.matrix(_values(A.nnz, F64, 37))
        cond = Condenser(MASK, g)
        cond(K, f)
        steps = (
            ("the same matrix again", lambda: cond(K, f)),
            ("a matrix sharing the index tensors",
             lambda: cond(SparseMatrix(_values(A.nnz, F64, 38), K.row_indices, K.col_indices, K.shape), f)),
            ("update_dirichlet + condense_rhs",
             lambda: (cond.update_dirichlet(_values(N_OUTER, F64, 39)), cond.condense_rhs(f))),
            ("recover", lambda: cond.recover(_values(N_INNER, F64, 40))),
            ("a rejected matrix at other addresses", lambda: _call(cond, B_BOTH.matrix(_values(A.nnz, F64, 41)), f)),
            ("a rejected change in place", lambda: (K.col_indices.add_(0), _call(cond, K, f))),
        )
        for what, step in steps:
            step()
            _assert_holds(cond, K, f"after {what}")

    def test_references_follow_a_recomputed_layout(self):
        """The cached layout is invalidated the way the code does it today
        (``inner_row`` back to ``None``); the next call recomputes the layout
        from its matrix (another pattern) and returns its correct condensation;
        the condenser then holds the index tensors of that matrix and keeps
        them alive, and no longer those of the previous layout matrix (they are
        released).

        Catches a recomputation that keeps the old references (the new layout
        then unprotected, the old index tensors held for nothing).
        """
        g, f = _values(N_OUTER, F64, 42), _values(N_DOF, F64, 43)
        K_a  = A.matrix(_values(A.nnz, F64, 44))
        cond = Condenser(MASK, g)
        _assert_correct(_call(cond, K_a, f), _condensed(A.dense(K_a.values), MASK, g, f), "control: the first call")

        cond.inner_row = None
        storage        = _Storage([B_BOTH.rows, B_BOTH.cols], "cpu")
        row, col       = storage.views()
        K_b            = SparseMatrix(_values(B_BOTH.nnz, F64, 45), row, col, (N_DOF, N_DOF))
        _assert_correct(_call(cond, K_b, f), _condensed(B_BOTH.dense(K_b.values), MASK, g, f),
                        "the first call after the layout was invalidated")
        _assert_holds(cond, K_b, "after recomputing its layout, the new layout matrix")
        _assert_holds_neither(cond, K_a, "after recomputing its layout, the old layout matrix")
        assert cond.layout_signature == K_b.layout_signature, "the signature is not the new layout matrix's"

        w_old = (weakref.ref(K_a.row_indices), weakref.ref(K_a.col_indices))
        del K_a, K_b, row, col
        assert storage.held(cond), \
            "the index tensors of the recomputed layout matrix were released: their memory can be reused"
        assert all(w() is None for w in w_old), "the index tensors of the old layout matrix are still kept alive"

    def test_no_signature_after_a_failed_layout_computation(self):
        """Section 5.2: a layout computation that fails (a matrix with a row
        index out of range for the mask; on the CPU, since on CUDA that is a
        device-side assert) leaves no signature, on a condenser whose layout
        was invalidated (``inner_row`` back to ``None``) and on a copy; the
        next call with a valid matrix recomputes the layout, returns its
        correct condensation and holds that matrix's index tensors.

        Catches a failed computation that leaves the previous signature in
        place, which the condenser would then trust without holding its
        tensors.
        """
        g, f = _values(N_OUTER, F64, 46), _values(N_DOF, F64, 47)
        K_a  = A.matrix(_values(A.nnz, F64, 48))
        K_b  = B_BOTH.matrix(_values(B_BOTH.nnz, F64, 49))
        rows = list(A.rows)
        rows[-1] = N_DOF                                     # out of range for the mask
        bad  = SparseMatrix(_values(A.nnz, F64, 50), torch.tensor(rows), torch.tensor(A.cols), (N_DOF, N_DOF))

        invalidated = Condenser(MASK, g)
        invalidated(K_a, f)
        invalidated.inner_row = None
        original = Condenser(MASK, g)
        original(K_a, f)
        for name, cond in (("a condenser whose layout was invalidated", invalidated),
                           ("a deepcopy", copy.deepcopy(original))):
            error = _failing_call(cond, bad, f)
            assert cond.layout_signature is None, (
                f"{name}: after a failed layout computation ({error}) it shows the signature "
                f"{cond.layout_signature}")
            _assert_correct(_call(cond, K_b, f), _condensed(B_BOTH.dense(K_b.values), MASK, g, f),
                            f"{name}: the first call after the failure")
            _assert_holds(cond, K_b, f"{name}: after the recomputation")
            assert cond.layout_signature == K_b.layout_signature

    @pytest.mark.parametrize("device", DEVICES)
    def test_assembler_matrices_add_no_memory(self, device):
        """For a matrix of a Laplace assembler the held index tensors are views
        of the assembler's cached ``edges``, so the condenser holds no memory of
        its own; after a re-assembly (new view objects on the same memory) the
        held tensors are still on that memory.

        Catches copies of the assembler's indices held instead of the tensors
        of the layout matrix.
        """
        mesh = _square(4).to(device)
        asm  = LaplaceElementAssembler.from_mesh(mesh)
        K1   = asm()
        cond = Condenser(mesh.boundary_mask)
        cond(K1, torch.ones(mesh.n_points, dtype=F64, device=device))
        _assert_holds(cond, K1, "K1")
        sharing = _tensors_sharing_memory(cond, asm.edges)
        assert len(sharing) >= 2, f"the condenser holds no index tensor on the memory of asm.edges ({sharing})"
        K2 = asm()
        cond(K2, torch.ones(mesh.n_points, dtype=F64, device=device))
        del K1, K2
        gc.collect()
        assert len(_tensors_sharing_memory(cond, asm.edges)) >= 2, \
            "after a re-assembly the condenser holds no index tensor on the memory of asm.edges"


# --------------------------------------------------------------------------- #
# 4. Copies                                                                   #
# --------------------------------------------------------------------------- #

COPIERS = {
    "deepcopy":  copy.deepcopy,
    "copy.copy": copy.copy,
    "pickle":    lambda cond: pickle.loads(pickle.dumps(cond)),
}

# What section 5.4 says a shallow copy may do without changing the original.
SHALLOW_CHANGES = {
    "update_dirichlet":                  lambda c: c.update_dirichlet(_values(N_OUTER, F64, 85)),
    "register_buffer":                   lambda c: c.register_buffer("extra", torch.ones(3)),
    "register_buffer(persistent=False)": lambda c: c.register_buffer("extra", torch.ones(3), persistent=False),
    "double()":                          lambda c: c.double(),
    "to(float64)":                       lambda c: c.to(torch.float64),
    "to(cuda)":                          lambda c: c.to("cuda"),
}
SHALLOW_PARAMS = [pytest.param(name, id=name, marks=(needs_cuda,) if name == "to(cuda)" else ())
                  for name in SHALLOW_CHANGES]


class TestCopies:

    @pytest.mark.parametrize("next_matrix", ("original", "same-pattern-elsewhere", "other-pattern"))
    @pytest.mark.parametrize("copier", list(COPIERS))
    def test_copy_recomputes_from_its_next_matrix(self, copier, next_matrix):
        """A condenser has condensed ``K_a`` (still alive) and is copied. The
        copy holds no reference to the index tensors of ``K_a``. Its first call,
        with ``K_a`` itself, with the same pattern on cloned index tensors, or
        with another pattern of the same size, returns the correct condensation
        (dense reference, and a freshly built condenser); afterwards the copy
        holds the index tensors of that matrix, accepts it again and rejects
        another pattern elsewhere, like a fresh condenser. The original is
        untouched: it still holds the index tensors of ``K_a``, condenses
        ``K_a`` correctly and rejects the other matrix.

        Catches a copy that carries the references (``copy.copy``: the same
        tensors; ``deepcopy`` and pickle: copies elsewhere, so it rejects the
        cloned and the other pattern), a copy that compares signatures instead
        of recomputing, and a ``copy.copy`` whose recomputation rewrites the
        cached masks of the original (``nn.Module`` copies share ``_buffers``).
        """
        g, f_a = _values(N_OUTER, F64, 51), _values(N_DOF, F64, 52)
        f      = _values(N_DOF, F64, 53)
        K_a    = A.matrix(_values(A.nnz, F64, 54))
        cond   = Condenser(MASK, g)
        _assert_correct(_call(cond, K_a, f_a), _condensed(A.dense(K_a.values), MASK, g, f_a), "control: the original")

        clone = COPIERS[copier](cond)
        _assert_holds_neither(clone, K_a, f"the {copier} copy, the original's layout matrix")
        assert clone.layout_signature is None, \
            f"the {copier} copy holds no references but shows the signature {clone.layout_signature}"

        if next_matrix == "original":
            K, pattern = K_a, A
        elif next_matrix == "same-pattern-elsewhere":
            K, pattern = SparseMatrix(_values(A.nnz, F64, 55), K_a.row_indices.clone(), K_a.col_indices.clone(),
                                      (N_DOF, N_DOF)), A
        else:
            K, pattern = B_BOTH.matrix(_values(B_BOTH.nnz, F64, 56)), B_BOTH
        expected = _condensed(pattern.dense(K.values), MASK, g, f)
        fresh    = _call(Condenser(MASK, g), K, f)
        _assert_correct(fresh, expected, "control: a fresh condenser")

        outcome = _call(clone, K, f)
        assert outcome[0] == "accepted", (
            f"the {copier} copy rejected its first matrix ({next_matrix}): {outcome[1]}; a copy holds no "
            f"references and must recompute its layout from the matrix of its next call")
        _assert_correct(outcome, expected, f"the {copier} copy, first call ({next_matrix})")
        assert _same(outcome[1], fresh[1]), f"the {copier} copy differs from a fresh condenser"
        _assert_holds(clone, K, f"the {copier} copy after its first call ({next_matrix})")
        assert clone.layout_signature == K.layout_signature, \
            f"after its first call the {copier} copy does not show the signature of that matrix"
        _assert_correct(_call(clone, K, f), expected, f"the {copier} copy, second call with the same matrix")

        elsewhere = B_ROWS.matrix(_values(B_ROWS.nnz, F64, 57))
        _assert_rejected(_call(clone, elsewhere, f), f"the {copier} copy, another pattern at other addresses")

        _assert_holds(cond, K_a, f"the original after its {copier} copy was used")
        assert cond.layout_signature == K_a.layout_signature, \
            f"the original's signature changed when its {copier} copy was used"
        _assert_correct(_call(cond, K_a, f_a), _condensed(A.dense(K_a.values), MASK, g, f_a),
                        f"the original after its {copier} copy condensed {next_matrix}")
        if K.row_indices is not K_a.row_indices:
            _assert_rejected(_call(cond, K, f), f"the original, with the matrix its {copier} copy took")

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("copier", list(COPIERS))
    def test_copy_after_the_original_and_its_matrix_are_gone(self, copier, device):
        """The deterministic construction of test 1 through a copy: a condenser
        condenses a matrix on views of a storage the test keeps and is copied;
        the original and the matrix are dropped. The views must then be free
        (the copy does not hold them), so the test writes another pattern into
        that memory; the new matrix has the signature the original had stored
        (control). The copy holds no references, so it must recompute and
        return the correct condensation, not the stale one.

        Catches a copy that trusts an equal signature (it compares instead of
        recomputing, or accepts an equal signature and recomputes otherwise),
        and ``deepcopy`` or pickle carrying copies of the references, which
        protect nothing.
        """
        g, f_a, f_b = (_values(N_OUTER, F64, 61).to(device), _values(N_DOF, F64, 62).to(device),
                       _values(N_DOF, F64, 63).to(device))
        v_a, v_b    = _values(A.nnz, F64, 64), _values(B_BOTH.nnz, F64, 65)
        storage     = _Storage([A.rows, A.cols], device)
        row, col    = storage.views()
        K           = SparseMatrix(v_a.to(device), row, col, (N_DOF, N_DOF))
        cond        = Condenser(MASK.to(device), g)
        _assert_correct(_call(cond, K, f_a), _condensed(A.dense(v_a), MASK, g, f_a), "control: the original")
        signature = K.layout_signature

        clone = COPIERS[copier](cond)
        del cond, K, row, col
        assert not storage.held(clone), \
            f"the {copier} copy keeps the index tensors of the original's layout matrix alive"
        (row, col), reused = storage.reuse([B_BOTH.rows, B_BOTH.cols], clone)
        assert reused
        K_other = SparseMatrix(v_b.to(device), row, col, (N_DOF, N_DOF))
        assert K_other.layout_signature == signature, "control: the other pattern does not have the stored signature"

        outcome = _call(clone, K_other, f_b)
        assert outcome[0] == "accepted", (
            f"the {copier} copy rejected its first matrix: {outcome[1]}; a copy holds no references and must "
            f"recompute its layout from the matrix of its next call")
        _assert_not_stale(outcome, _condensed(B_BOTH.dense(v_b), MASK, g, f_b),
                          _condensed(A.dense(v_b), MASK, g, f_b),
                          f"the {copier} copy on {device}, another pattern with the signature the original stored")

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("copier", list(COPIERS))
    def test_copy_recomputes_for_a_live_matrix_with_the_stored_signature(self, copier, device):
        """The strided construction of section 5.1 through a copy, without any
        allocator: a condenser condenses a matrix on contiguous views and is
        copied; another live matrix, on stride-2 views of the same storages,
        has the signature the original stores (control). The copy holds no
        references and shows no signature, so it recomputes its layout from
        that matrix and returns its correct condensation, never the stale
        system; the original, which holds the contiguous views, rejects it.

        Catches a copy that compares signatures (or trusts an equal one), and
        ``deepcopy``, ``copy.copy`` or pickle carrying the references.
        """
        rows   = torch.tensor(STRIDED_ROWS, device=device)
        cols   = torch.tensor(STRIDED_COLS, device=device)
        g, f   = _values(N_OUTER, F64, 66).to(device), _values(N_DOF, F64, 67).to(device)
        v1, v2 = _values(A_ROT.nnz, F64, 68), _values(A_ROT.nnz, F64, 69)
        cond   = Condenser(MASK.to(device), g)
        K      = SparseMatrix(v1.to(device), *_strided_views(rows, cols, "contiguous"), (N_DOF, N_DOF))
        _assert_correct(_call(cond, K, f), _condensed(STRIDED_PATTERNS["contiguous"].dense(v1), MASK, g, f),
                        "control: the original")

        clone   = COPIERS[copier](cond)
        K_other = SparseMatrix(v2.to(device), *_strided_views(rows, cols, "stride-2"), (N_DOF, N_DOF))
        assert K_other.layout_signature == K.layout_signature, "control: the stride-2 views have another signature"
        outcome = _call(clone, K_other, f)
        what    = f"the {copier} copy on {device}, a live matrix with the signature the original stores"
        _assert_not_stale(outcome, _condensed(STRIDED_PATTERNS["stride-2"].dense(v2), MASK, g, f),
                          _condensed(STRIDED_PATTERNS["contiguous"].dense(v2), MASK, g, f), what)
        assert outcome[0] == "accepted", \
            f"{what}: rejected ({outcome[1]}); a copy holds no references and must recompute its layout"
        _assert_rejected(_call(cond, K_other, f), "the original, with the stride-2 views")

    @pytest.mark.parametrize("change", SHALLOW_PARAMS)
    def test_shallow_copy_has_its_own_buffers(self, change):
        """Section 5.4: right after ``copy.copy`` the copy shares the tensors of
        the original but has its own buffer dictionary and its own set of
        non-persistent buffer names, so ``update_dirichlet``,
        ``register_buffer`` (persistent or not), a cast and a move on the copy
        leave the original's buffers (names and tensor objects), its
        non-persistent names and its ``state_dict`` keys as they were, and the
        original keeps condensing correctly.

        Catches a shallow copy that shares ``_buffers`` or
        ``_non_persistent_buffers_set`` with the original, through which the
        copy's recomputed masks, values, casts and moves land in the original.
        """
        g32  = _values(N_OUTER, torch.float32, 86)
        f    = _values(N_DOF, F64, 87)
        K    = A.matrix(_values(A.nnz, F64, 88))
        cond = Condenser(MASK, g32)
        expected = _condensed(A.dense(K.values), MASK, g32, f)
        _assert_correct(_call(cond, K, f), expected, "control: the original")
        buffers       = dict(cond._buffers)
        nonpersistent = set(cond._non_persistent_buffers_set)

        clone = copy.copy(cond)
        assert clone._buffers is not cond._buffers, "copy.copy shares the buffer dictionary of the original"
        assert clone._non_persistent_buffers_set is not cond._non_persistent_buffers_set, \
            "copy.copy shares the set of non-persistent buffer names of the original"
        assert clone.dirichlet_value is cond.dirichlet_value and clone.dirichlet_mask is cond.dirichlet_mask, \
            "right after copy.copy the copy does not share the tensors of the original"

        SHALLOW_CHANGES[change](clone)
        assert set(cond._buffers) == set(buffers), \
            f"{change} on the copy changed the original's buffer names ({sorted(set(cond._buffers) ^ set(buffers))})"
        for name, tensor in buffers.items():
            assert cond._buffers[name] is tensor, f"{change} on the copy replaced the original's buffer {name!r}"
        assert cond._non_persistent_buffers_set == nonpersistent, \
            f"{change} on the copy changed the original's non-persistent buffer names"
        assert set(cond.state_dict()) == {"dirichlet_mask", "dirichlet_value"}
        _assert_correct(_call(cond, K, f), expected, f"the original after {change} on its copy")

    @pytest.mark.parametrize("copier", list(COPIERS))
    def test_copy_keeps_condense_rhs_and_recover(self, copier):
        """Before its first call a copy still condenses right-hand sides with
        the copied ``K_io`` and recovers solutions with the copied masks, as it
        does today; they do not depend on the matrix.

        Catches a copy that drops the whole cached layout instead of only the
        references (``condense_rhs`` asserts, ``recover`` fails).
        """
        g, f = _values(N_OUTER, F64, 71), _values(N_DOF, F64, 72)
        K    = A.matrix(_values(A.nnz, F64, 73))
        cond = Condenser(MASK, g)
        cond(K, f)
        clone = COPIERS[copier](cond)

        f2  = _values((N_DOF, 3), F64, 74)
        got = clone.condense_rhs(f2)
        for k in range(3):
            _, expected = _condensed(A.dense(K.values), MASK, g, f2[:, k])
            err = (got[:, k] - expected).abs().max().item()
            assert err <= TOL * max(1.0, expected.abs().max().item()), \
                f"the {copier} copy: condense_rhs column {k} is off by {err:.3e}"

        u_inner      = _values(N_INNER, F64, 75)
        u            = clone.recover(u_inner)
        full         = torch.zeros(N_DOF, dtype=F64)
        full[~MASK]  = u_inner
        full[MASK]   = g
        assert torch.equal(u, full), f"the {copier} copy: recover differs from the dense reference"


# --------------------------------------------------------------------------- #
# 5. Unchanged behaviour                                                      #
# --------------------------------------------------------------------------- #

def _sharing(K, other):
    """Matrices on the index tensors of ``K`` (``other`` shares them too)."""
    return {
        "K + B":           lambda: K + other,
        "B + K":           lambda: other + K,
        "K - B":           lambda: K - other,
        "2 * K":           lambda: 2.0 * K,
        "K.detach()":      lambda: K.detach(),
        "SparseMatrix(values, K.row_indices, K.col_indices, K.shape)":
            lambda: SparseMatrix(_values(A.nnz, F64, 81), K.row_indices, K.col_indices, K.shape),
        "complex values":  lambda: SparseMatrix(_values(A.nnz, C128, 82), K.row_indices, K.col_indices, K.shape),
        "K.to(dtype=complex128)": lambda: K.to(dtype=C128),
    }


SHARING = list(_sharing(None, None))


def _in_place(tensor, which, how):
    """Change an index tensor in place, in a way its version counter records."""
    if how == "copy_ (another pattern)":
        tensor.copy_(torch.tensor(B_ROWS.rows if which == "row" else B_COLS.cols))
    elif how == "add_(0) (same values)":
        tensor.add_(0)
    else:                                                  # one entry, through indexing
        tensor[0] = (int(tensor[0]) + 1) % N_DOF


class TestUnchangedBehaviour:

    def test_same_matrix_again(self):
        """The same matrix, again and again, with ``condense_rhs`` and
        ``recover`` in between: always its correct condensation, and the
        condenser's ``layout_signature`` stays the matrix's.

        Catches a fix that recomputes or rejects on a repeated call.
        """
        g, f = _values(N_OUTER, F64, 91), _values(N_DOF, F64, 92)
        K    = A.matrix(_values(A.nnz, F64, 93))
        cond = Condenser(MASK, g)
        for step in range(3):
            rhs = _values(N_DOF, F64, 94 + step)
            _assert_correct(_call(cond, K, rhs), _condensed(A.dense(K.values), MASK, g, rhs), f"call {step}")
            cond.condense_rhs(f)
            cond.recover(_values(N_INNER, F64, 97))
            assert cond.layout_signature == K.layout_signature, f"after call {step}: layout_signature changed"

    @pytest.mark.parametrize("name", SHARING)
    def test_matrices_sharing_the_index_tensors(self, name):
        """A matrix built on the index tensors of the layout matrix (``K + B``,
        ``B + K``, ``K - B``, ``2 * K``, ``K.detach()``, a new ``SparseMatrix``
        on ``K.row_indices`` / ``K.col_indices``, complex values, a dtype
        cast) is accepted with its correct condensation, also after the layout
        matrix itself has been dropped. Control: each construction really
        shares the index tensors.

        Catches a fix that compares the matrix object or its values instead of
        the signature, or that keeps the layout matrix rather than its index
        tensors.
        """
        g, f  = _values(N_OUTER, F64, 101), _values(N_DOF, F64, 102)
        K     = A.matrix(_values(A.nnz, F64, 103))
        other = SparseMatrix(_values(A.nnz, F64, 104), K.row_indices, K.col_indices, K.shape)
        cond  = Condenser(MASK, g)
        _assert_correct(_call(cond, K, f), _condensed(A.dense(K.values), MASK, g, f), "control: the layout matrix")

        M = _sharing(K, other)[name]()
        assert M.row_indices is K.row_indices and M.col_indices is K.col_indices, \
            f"control: {name} does not share the index tensors of K"
        expected = _condensed(A.dense(M.values), MASK, g, f)
        _assert_correct(_call(cond, M, f), expected, name)

        del K, other
        gc.collect()
        _assert_correct(_call(cond, M, f), expected, f"{name}, after the layout matrix was dropped")

    def test_update_dirichlet_condense_rhs_recover(self):
        """``update_dirichlet`` (boundary-length and full-length), then
        ``condense_rhs`` (vector and ``[n, 3]``) and ``recover``: the dense
        references with the new values, without another ``__call__``.

        Catches a fix that ties ``condense_rhs`` or ``recover`` to the
        references or recomputes the layout on them.
        """
        g, f = _values(N_OUTER, F64, 111), _values(N_DOF, F64, 112)
        K    = A.matrix(_values(A.nnz, F64, 113))
        cond = Condenser(MASK, g)
        cond(K, f)
        for step, full_length in enumerate((False, True)):
            g2 = _values(N_OUTER, F64, 114 + step)
            if full_length:
                vector       = _values(N_DOF, F64, 116)
                vector[MASK] = g2
                cond.update_dirichlet(vector)
            else:
                cond.update_dirichlet(g2)
            rhs = _values((N_DOF, 3), F64, 117 + step)
            got = cond.condense_rhs(rhs)
            for k in range(3):
                _, expected = _condensed(A.dense(K.values), MASK, g2, rhs[:, k])
                err = (got[:, k] - expected).abs().max().item()
                assert err <= TOL * max(1.0, expected.abs().max().item()), \
                    f"condense_rhs after update_dirichlet (step {step}, column {k}) is off by {err:.3e}"
            _, expected = _condensed(A.dense(K.values), MASK, g2, rhs[:, 0])
            err = (cond.condense_rhs(rhs[:, 0]) - expected).abs().max().item()
            assert err <= TOL * max(1.0, expected.abs().max().item()), f"condense_rhs (vector) is off by {err:.3e}"

            u_inner     = _values(N_INNER, F64, 119 + step)
            full        = torch.zeros(N_DOF, dtype=F64)
            full[~MASK] = u_inner
            full[MASK]  = g2
            assert torch.equal(cond.recover(u_inner), full), f"recover after update_dirichlet (step {step})"

    @pytest.mark.parametrize("how", ("copy_ (another pattern)", "add_(0) (same values)", "setitem"))
    @pytest.mark.parametrize("which", ("row", "col"))
    def test_index_tensors_changed_in_place_are_rejected(self, which, how):
        """The index tensors of the layout matrix itself (the ones the
        condenser holds) are changed in place in a way the version counter
        records (to another pattern, to the same values, one entry): the matrix
        is rejected with the unchanged message, twice, and the rejection
        changes nothing (``condense_rhs`` still uses the cached ``K_io``).

        Catches a check weakened to addresses or contents (it would accept the
        changed indices and apply the old masks), and a rejection that drops
        the references so that the next call recomputes.
        """
        g, f = _values(N_OUTER, F64, 121), _values(N_DOF, F64, 122)
        K    = A.matrix(_values(A.nnz, F64, 123))
        cond = Condenser(MASK, g)
        cond(K, f)
        _, expected_rhs = _condensed(A.dense(K.values), MASK, g, f)

        _in_place(K.row_indices if which == "row" else K.col_indices, which, how)
        for attempt in range(2):
            _assert_rejected(_call(cond, K, f), f"{which} indices changed in place by {how}, attempt {attempt}")
        err = (cond.condense_rhs(f) - expected_rhs).abs().max().item()
        assert err <= TOL * max(1.0, expected_rhs.abs().max().item()), \
            f"after the rejection condense_rhs is off by {err:.3e}"

    @pytest.mark.parametrize("other", ("other pattern", "same pattern, cloned indices",
                                       "same pattern, int32 indices"))
    def test_other_addresses_are_rejected(self, other):
        """With the layout matrix alive, a matrix at other addresses (another
        pattern with as many entries; the same pattern on cloned indices; the
        same pattern on int32 indices, which ``SparseMatrix`` converts) is
        rejected with the unchanged message, twice; afterwards the condenser
        still condenses the layout matrix correctly, and ``condense_rhs`` uses
        its ``K_io``.

        Catches a fix that recomputes (or accepts) instead of rejecting, a
        content comparison, and a rejection that changes the state.
        """
        g, f = _values(N_OUTER, F64, 131), _values(N_DOF, F64, 132)
        K    = A.matrix(_values(A.nnz, F64, 133))
        cond = Condenser(MASK, g)
        expected = _condensed(A.dense(K.values), MASK, g, f)
        _assert_correct(_call(cond, K, f), expected, "control: the layout matrix")

        values = _values(A.nnz, F64, 134)
        if other == "other pattern":
            M = B_BOTH.matrix(values)
        elif other == "same pattern, cloned indices":
            M = SparseMatrix(values, K.row_indices.clone(), K.col_indices.clone(), K.shape)
        else:
            M = SparseMatrix(values, K.row_indices.to(torch.int32), K.col_indices.to(torch.int32), K.shape)
        for attempt in range(2):
            _assert_rejected(_call(cond, M, f), f"{other}, attempt {attempt}")
        _assert_correct(_call(cond, K, f), expected, "the layout matrix after the rejections")
        err = (cond.condense_rhs(f) - expected[1]).abs().max().item()
        assert err <= TOL * max(1.0, expected[1].abs().max().item()), f"condense_rhs is off by {err:.3e}"

    @pytest.mark.parametrize("device", DEVICES)
    def test_assembler_reassembly(self, device):
        """The usual workflow: a Laplace assembler assembles ``K1`` and the
        condenser condenses it; a re-assembly ``K2`` (new view objects on the
        assembler's cached ``edges``, the same memory), a mass matrix of an
        assembler built ``from_assembler`` and their sum are accepted with
        their correct condensations, also after ``K1`` is dropped; a matrix
        assembled on another mesh with as many entries is rejected.

        Catches a fix that requires the tensor objects of the layout matrix
        (identity) instead of comparing signatures.
        """
        mesh = _square(4).to(device)
        mask = mesh.boundary_mask
        g    = _values(int(mask.sum()), F64, 141).to(device)
        f    = _values(mesh.n_points, F64, 142).to(device)
        asm  = LaplaceElementAssembler.from_mesh(mesh)
        K1   = asm()
        cond = Condenser(mask, g)
        _assert_correct(_call(cond, K1, f), _condensed(K1.to_dense().cpu(), mask, g, f), "K1")
        assert _same_memory(K1.row_indices, asm.edges) and _same_memory(K1.col_indices, asm.edges), \
            "fixture: the index tensors of K1 are not views of asm.edges"

        K2 = asm()
        assert K2.row_indices is not K1.row_indices and K2.layout_signature == K1.layout_signature, \
            "fixture: a re-assembly is not new views of the same memory"
        mass = MassElementAssembler.from_assembler(asm)
        M    = mass()
        for name, matrix in (("K2", K2), ("M", M), ("K2 + M", K2 + M)):
            _assert_correct(_call(cond, matrix, f), _condensed(matrix.to_dense().cpu(), mask, g, f), name)
        del K1
        gc.collect()
        _assert_correct(_call(cond, K2, f), _condensed(K2.to_dense().cpu(), mask, g, f), "K2 after K1 was dropped")

        other = LaplaceElementAssembler.from_mesh(_square(4, flip=True).to(device))()
        assert other.row_indices.numel() == K2.row_indices.numel() and other.shape == K2.shape, \
            "fixture: the other mesh has another number of entries"
        _assert_rejected(_call(cond, other, f), "a matrix assembled on another mesh")


def _square(n, flip=False):
    """Unit square, ``n`` x ``n`` cells, each split into two triangles along
    one diagonal (the other one with ``flip``): the same points and boundary,
    as many entries, another pattern."""
    x    = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    nid  = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = nid[:-1, :-1].ravel(), nid[1:, :-1].ravel(), nid[1:, 1:].ravel(), nid[:-1, 1:].ravel()
    if flip:
        cells = np.concatenate([np.stack([a, b, d], 1), np.stack([b, c, d], 1)])
    else:
        cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return Mesh(meshio.Mesh(np.stack([X.ravel(), Y.ravel()], 1), [("triangle", cells)]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
