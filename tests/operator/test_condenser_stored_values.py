"""``Condenser`` never replaces or modifies its stored Dirichlet values.

``Condenser`` keeps the prescribed boundary values in the buffer
``dirichlet_value``. ``__call__``, ``condense_rhs`` and ``recover`` only read
that buffer: each call casts a local copy to the precision and the device it
needs, and the buffer stays the tensor that was handed over (to the
constructor or to ``update_dirichlet``), with its dtype, device, values and
autograd graph. The tests below pin that and its consequences:

1. after any sequence of calls ``cond.dirichlet_value`` is the very same
   tensor (``is``), with the same dtype, device, version counter, values and
   graph; only the constructor, ``update_dirichlet`` and module casts replace
   it;
2. the dtype rule of the results is unchanged: precision of the matrix (of
   ``K_io`` in ``condense_rhs``, of ``u`` in ``recover``), complex as soon as
   one operand is complex;
3. ``__call__`` returns on the device of the matrix, ``condense_rhs`` on the
   device of the cached ``K_io``, ``recover`` on the device of ``u``, wherever
   the stored values, the right-hand side and the cached layout are, also when
   device and precision differ at once; the cached masks and index tensors
   never move;
4. when precision and device already agree, the results are bit-identical to
   the condensation formula evaluated in that precision;
5. a call in one precision does not truncate the values that a later call in
   another precision uses;
6. a call under ``torch.no_grad()`` does not cut the graph of later calls;
7. a boundary-length tensor of the user stays aliased, so in-place updates of
   it (``copy_``, ``mul_``, an optimiser step) reach every later call;
8. ``K_inner``, its index tensors and its layout signature are unchanged.

Reference values come from dense linear algebra done here (the dense matrix,
blocks selected with the Dirichlet mask, complex128). Bit identity is checked
on data for which the condensation formula has a single correctly rounded
result in the working precision (one boundary entry per inner row, or
multiples of 1/8). Nothing is computed with the ``Condenser`` itself.
"""

import pytest
import torch

from tensormesh import Condenser
from tensormesh.sparse import SparseMatrix


F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128

ALL_DTYPES      = [F32, F64, C64, C128]
NAME            = {F32: "f32", F64: "f64", C64: "c64", C128: "c128", None: "none"}
REAL_OF         = {F32: F32, F64: F64, C64: F32,  C128: F64}
COMPLEX_OF      = {F32: C64, F64: C128, C64: C64, C128: C128}
OTHER_PRECISION = {F32: F64, F64: F32, C64: C128, C128: C64}
DOUBLE_OF       = {F32: F64, F64: F64, C64: C128, C128: C128}
IS_SINGLE       = {F32: True, F64: False, C64: True, C128: False}

N_DOF   = 14
OUTER   = [0, 3, 4, 9, 13]                 # scattered, so local numbering matters
N_OUTER = len(OUTER)
N_INNER = N_DOF - N_OUTER

# Quantities that are only selected / added once. A value truncated to single
# precision is off by about 1e-8, far above TOL_DOUBLE.
TOL_SINGLE, TOL_DOUBLE = 1e-4, 1e-11
# Quantities that went through a dense solve, and gradients.
SOLVE_TOL_DOUBLE, GRAD_TOL_DOUBLE = 1e-9, 1e-9

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #

def _shape(shape):
    return (shape,) if isinstance(shape, int) else tuple(shape)


def _values(shape, dtype, seed):
    """Deterministic values whose real (and imaginary) parts lie in ±[0.5, 1.5].

    Nothing is close to zero, so an ignored update is an error of order one;
    double-precision draws are not representable in single precision (checked
    where it matters), so a truncation is an error of about 1e-8.
    """
    gen   = torch.Generator().manual_seed(seed)
    shape = _shape(shape)

    def part():
        magnitude = 0.5 + torch.rand(shape, generator=gen, dtype=F64)
        sign      = (torch.rand(shape, generator=gen, dtype=F64) < 0.5).to(F64) * 2 - 1
        return magnitude * sign

    real = part()
    if dtype.is_complex:
        return torch.complex(real, part()).to(dtype)
    return real.to(dtype)


def _dyadic(shape, dtype, seed):
    """Like ``_values``, but multiples of 1/8 in ±[0.5, 1.5]: every product and
    every sum the condensation forms on such data is exact, even in single
    precision, so a correct result has exactly one bit pattern."""
    gen   = torch.Generator().manual_seed(seed)
    shape = _shape(shape)

    def part():
        eighths = torch.randint(4, 13, shape, generator=gen).to(F64)
        sign    = (torch.rand(shape, generator=gen, dtype=F64) < 0.5).to(F64) * 2 - 1
        return eighths * sign / 8

    real = part()
    if dtype.is_complex:
        return torch.complex(real, part()).to(dtype)
    return real.to(dtype)


def _assert_not_single(values, what):
    """The double-precision ``values`` lose information in single precision."""
    parts = (values.real, values.imag) if values.is_complex() else (values,)
    for part in parts:
        part = part.detach()
        assert bool((part.to(F32).to(F64) != part).all()), \
            f"fixture: some {what} are representable in single precision"


class _Layout:
    """One sparsity pattern with inner / boundary coupling, and a matrix of
    every dtype on it.

    ``matrix(dtype, device)`` is a :class:`SparseMatrix` built on one pair of
    index tensors per device, so one condenser accepts the matrices of every
    dtype (same layout signature). ``dense(dtype)`` holds exactly the values of
    ``matrix(dtype)`` and is the source of every reference. The matrix is not
    symmetric and is strictly diagonally dominant; every inner row and every
    boundary column is coupled. With ``single_coupling`` every inner row has
    exactly one entry in the boundary columns, so ``K_io u_o`` is one product
    per row; with ``dyadic`` every entry is a multiple of 1/8.
    """

    def __init__(self, seed=0, single_coupling=False, dyadic=False):
        gen  = torch.Generator().manual_seed(100 + seed)
        mask = torch.zeros(N_DOF, dtype=torch.bool)
        mask[OUTER] = True

        pattern = torch.rand(N_DOF, N_DOF, generator=gen) < 0.35
        inner   = (~mask).nonzero().flatten().tolist()
        if single_coupling:
            for i in inner:
                pattern[i, mask] = False
        for k, i in enumerate(inner):
            pattern[i, OUTER[k % N_OUTER]] = True
        pattern |= torch.eye(N_DOF, dtype=torch.bool)

        make  = _dyadic if dyadic else _values
        eye   = torch.eye(N_DOF, dtype=F64)
        real  = make((N_DOF, N_DOF), F64, seed=200 + seed)
        cplx  = make((N_DOF, N_DOF), C128, seed=300 + seed)
        dense = {
            F64:  torch.where(pattern, real, torch.zeros_like(real)) + 3.0 * N_DOF * eye,
            C128: torch.where(pattern, cplx, torch.zeros_like(cplx))
                  + (3.0 * N_DOF + 4.0j) * eye.to(C128),
        }
        dense[F32] = dense[F64].to(F32)
        dense[C64] = dense[C128].to(C64)

        self.mask          = mask
        self.row, self.col = pattern.nonzero(as_tuple=True)
        self._dense        = dense
        self._indices      = {}

    def dense(self, dtype):
        """Dense matrix (CPU) with exactly the values of ``matrix(dtype)``."""
        return self._dense[dtype]

    def inner_block(self, dtype):
        return self._dense[dtype][~self.mask][:, ~self.mask]

    def matrix(self, dtype, device="cpu"):
        key = str(device)
        if key not in self._indices:
            self._indices[key] = (self.row.to(device), self.col.to(device))
        row, col = self._indices[key]
        values   = self._dense[dtype][self.row, self.col].to(device)
        return SparseMatrix(values, row, col, (N_DOF, N_DOF))


def _embed(mask, g, seed):
    """Full-length vector equal to ``g`` on the mask and to unrelated non-zero
    numbers elsewhere (those must be ignored). Differentiable in ``g``."""
    full = _values(N_DOF, g.dtype, seed).to(g.device)
    full[mask.to(g.device)] = g
    return full


def _make_condenser(layout, g, via, device="cpu"):
    """A condenser holding the boundary values ``g``.

    ``init-*``: given to the constructor; ``update-*``: given to
    ``update_dirichlet`` after a first call that cached the layout (with other
    values). ``*-boundary`` passes ``g`` itself, ``*-full`` passes it inside a
    full-length vector, which the condenser restricts with the mask (a copy).
    """
    mask  = layout.mask.to(device)
    value = _embed(mask, g, seed=7) if via.endswith("-full") else g
    if via.startswith("init"):
        return Condenser(mask, value)
    cond = Condenser(mask, _values(N_OUTER, F32, seed=8).to(device))
    cond(layout.matrix(F64, device), _values(N_DOF, F64, seed=9).to(device))
    cond.update_dirichlet(value)
    return cond


# --------------------------------------------------------------------------- #
# References and checks                                                       #
# --------------------------------------------------------------------------- #

def _reference_rhs(dense, mask, g, rhs):
    """``f_i - K_io g`` from dense blocks, in complex128 (differentiable)."""
    K_io = dense.to(C128)[~mask][:, mask]
    f    = torch.zeros(N_DOF, dtype=C128) if rhs is None else rhs.to(C128)
    f_i  = f[~mask]
    corr = K_io @ g.to(C128)
    return f_i - corr.reshape([-1] + [1] * (f_i.dim() - 1))


def _reference_recover(mask, g, u):
    """Full solution from dense indexing, in complex128 (differentiable)."""
    trailing    = tuple(u.shape[1:])
    full        = torch.zeros((N_DOF,) + trailing, dtype=C128)
    full[~mask] = u.to(C128)
    full[mask]  = g.to(C128).reshape((-1,) + (1,) * len(trailing)).expand((N_OUTER,) + trailing)
    return full


def _assert_close(actual, expected, tol, what):
    assert tuple(actual.shape) == tuple(expected.shape), \
        f"{what}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    a, e  = actual.detach().cpu().to(C128), expected.detach().cpu().to(C128)
    err   = (a - e).abs().max().item()
    scale = max(1.0, e.abs().max().item())
    assert err <= tol * scale, f"{what}: max abs error {err:.3e} exceeds {tol:.0e} * {scale:.3g}"


def _bits(tensor):
    """The bit patterns of a real or complex tensor, as integers."""
    t = tensor.detach().cpu().contiguous()
    if t.is_complex():
        t = torch.view_as_real(t).contiguous()
    return t.view(torch.int32 if t.dtype == F32 else torch.int64)


def _assert_bit_identical(actual, expected, what):
    assert actual.dtype == expected.dtype, f"{what}: dtype {actual.dtype}, expected {expected.dtype}"
    assert tuple(actual.shape) == tuple(expected.shape), \
        f"{what}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    if not torch.equal(_bits(actual), _bits(expected)):
        diff = (actual.detach().cpu().to(C128) - expected.detach().cpu().to(C128)).abs().max().item()
        pytest.fail(f"{what}: not bit-identical to the reference (max abs difference {diff:.3e})")


def _on(tensor, device, what):
    assert tensor.device.type == torch.device(device).type, \
        f"{what} is on {tensor.device}, expected {device}"


def _any_complex(*dtypes):
    return any(d is not None and d.is_complex for d in dtypes)


def _rhs_dtype(matrix_dtype, *operand_dtypes):
    """Dtype of ``f_inner`` / of ``condense_rhs``: the precision of the matrix
    (``K_io``), complex as soon as one operand is complex."""
    if _any_complex(matrix_dtype, *operand_dtypes):
        return COMPLEX_OF[matrix_dtype]
    return matrix_dtype


def _condense_rhs_dtype(kio_dtype, g_dtype, rhs_dtype):
    """Dtype of ``condense_rhs``: the rule of ``_rhs_dtype`` with the
    precision of ``K_io``, except in the all-real case with a single-precision
    ``K_io`` and a double-precision ``rhs``, which keeps the float64 of the
    base branch (there the float64 ``rhs`` promotes the result)."""
    if not _any_complex(kio_dtype, g_dtype, rhs_dtype) and kio_dtype == F32 and rhs_dtype == F64:
        return F64
    return _rhs_dtype(kio_dtype, g_dtype, rhs_dtype)


def _recover_dtype(u_dtype, g_dtype):
    """Dtype of ``recover(u)``: that of ``u``, complex if the values are."""
    return COMPLEX_OF[u_dtype] if g_dtype.is_complex else u_dtype


def _tol(*dtypes):
    """Single-precision tolerance as soon as one operand is single precision."""
    return TOL_SINGLE if any(d is not None and IS_SINGLE[d] for d in dtypes) else TOL_DOUBLE


class _Stored:
    """Snapshot of ``cond.dirichlet_value``; ``check`` asserts that it is still
    the very same tensor, unmodified."""

    def __init__(self, cond):
        tensor             = cond.dirichlet_value
        self.cond          = cond
        self.tensor        = tensor
        self.dtype         = tensor.dtype
        self.device        = tensor.device
        self.version       = tensor._version
        self.values        = tensor.detach().clone()
        self.requires_grad = tensor.requires_grad
        self.is_leaf       = tensor.is_leaf

    def check(self, after):
        now = self.cond.dirichlet_value
        assert now is self.tensor, (
            f"after {after}: dirichlet_value was replaced by another tensor "
            f"({self.dtype} on {self.device} before, {now.dtype} on {now.device} now)")
        assert now.dtype == self.dtype and now.device == self.device, (
            f"after {after}: dirichlet_value changed from {self.dtype} on {self.device} "
            f"to {now.dtype} on {now.device}")
        assert now._version == self.version, f"after {after}: dirichlet_value was modified in place"
        assert torch.equal(now.detach(), self.values), f"after {after}: the values of dirichlet_value changed"
        assert now.requires_grad == self.requires_grad and now.is_leaf == self.is_leaf, \
            f"after {after}: the autograd state of dirichlet_value changed"


_CACHED_LAYOUT = ("inner_row", "inner_col", "ou2in_row", "ou2in_col",
                  "is_inner_edge", "is_ou2in_edge", "is_inner_dof", "is_outer_dof")


class _Cached:
    """Snapshot of the cached layout of a condenser (index tensors and
    masks); ``check`` asserts that each is still the same tensor, on the same
    device, unmodified."""

    def __init__(self, cond):
        self.cond     = cond
        self.tensors  = {name: getattr(cond, name) for name in _CACHED_LAYOUT}
        self.devices  = {name: t.device for name, t in self.tensors.items()}
        self.versions = {name: t._version for name, t in self.tensors.items()}

    def check(self, after):
        for name, tensor in self.tensors.items():
            now = getattr(self.cond, name)
            assert now is tensor, f"after {after}: the cached {name} was replaced"
            assert now.device == self.devices[name], \
                f"after {after}: the cached {name} moved from {self.devices[name]} to {now.device}"
            assert now._version == self.versions[name], f"after {after}: the cached {name} was modified"


class _RecordingBuffers(dict):
    """Stand-in for ``Module._buffers`` that logs every write of
    ``dirichlet_value``."""

    def __init__(self, buffers, log):
        super().__init__(buffers)
        self.log = log

    def __setitem__(self, key, value):
        if key == "dirichlet_value":
            self.log.append("write into _buffers")
        super().__setitem__(key, value)


class _RecordingCondenser(Condenser):
    """A :class:`Condenser` that logs in ``assignments`` every assignment of
    its ``dirichlet_value`` buffer made after construction, whatever the
    route: attribute assignment (``nn.Module.__setattr__``),
    ``register_buffer``, or a direct write into ``_buffers``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        log = []
        object.__setattr__(self, "assignments", log)
        object.__setattr__(self, "_buffers", _RecordingBuffers(self._buffers, log))

    def __setattr__(self, name, value):
        if name == "dirichlet_value" and "assignments" in self.__dict__:
            self.assignments.append("attribute assignment")
        super().__setattr__(name, value)

    def register_buffer(self, name, tensor, persistent=True):
        if name == "dirichlet_value" and "assignments" in self.__dict__:
            self.assignments.append("register_buffer")
        super().register_buffer(name, tensor, persistent)


def _assert_recorder_works(cond):
    """Control: every route of assigning the buffer, the same tensor included,
    is logged, so an empty log after the calls means that they assigned
    nothing. Fails (never skips) if a route goes unnoticed."""
    routes = (
        ("an attribute assignment",
         lambda: setattr(cond, "dirichlet_value", cond.dirichlet_value)),
        ("a register_buffer call",
         lambda: cond.register_buffer("dirichlet_value", cond.dirichlet_value)),
        ("a write into _buffers",
         lambda: cond._buffers.__setitem__("dirichlet_value", cond.dirichlet_value)),
    )
    for name, assign in routes:
        assign()
        assert cond.assignments, f"control: the recorder did not log {name}"
        cond.assignments.clear()


def _leaf(tensor):
    return tensor.detach().clone().requires_grad_(True)


def _coupled_loss(out, seed):
    """Real scalar of a real or complex tensor in which every entry interacts
    with every other one, so a single wrong entry changes the gradient with
    respect to every input."""
    z = out.to(C128)
    w = _values(tuple(z.shape), C128, seed).to(z.device)
    s = (z * w).sum()
    return s.real ** 2 + s.imag ** 2 + (z.real ** 2 + z.imag ** 2).sum()


def _assert_gradient(out, reference, leaf, reference_leaf, tol, what, seed=0):
    """The loss of ``out`` and its gradient with respect to ``leaf`` equal the
    loss of the dense ``reference`` and its gradient with respect to
    ``reference_leaf``."""
    assert out.requires_grad, \
        f"{what}: the result does not depend on the Dirichlet values (the graph is cut)"
    loss, expected_loss = _coupled_loss(out, seed), _coupled_loss(reference, seed)
    _assert_close(loss, expected_loss, tol, f"{what}: loss")
    (gradient,) = torch.autograd.grad(loss, [leaf], allow_unused=True)
    (expected,) = torch.autograd.grad(expected_loss, [reference_leaf])
    assert gradient is not None, f"{what}: no gradient reaches the Dirichlet values"
    assert gradient.dtype == expected.dtype, f"{what}: gradient is {gradient.dtype}, expected {expected.dtype}"
    assert expected.abs().max().item() > 1e-3          # the reference is not trivially zero
    _assert_close(gradient, expected, tol, f"{what}: gradient")


def _every_call(cond, layout, seed=0):
    """Every method in every precision and complexness, each precision followed
    by the other one, repeated; yields a description after each call."""
    for step, mat in enumerate((F32, F64, C64, C128, F64, F32, C128, C64)):
        s = seed + 10 * step
        K = layout.matrix(mat)
        for rhs in (None, F32, F64, C64, C128):
            cond(K, None if rhs is None else _values(N_DOF, rhs, s + 1))
            yield f"cond(K-{NAME[mat]}, rhs-{NAME[rhs]})"
        cond(K, _values((N_DOF, 3), C128, s + 2))
        yield f"cond(K-{NAME[mat]}, rhs-c128[n, 3])"
        for rhs in ALL_DTYPES:
            cond.condense_rhs(_values(N_DOF, rhs, s + 3))
            yield f"condense_rhs(rhs-{NAME[rhs]}) after cond(K-{NAME[mat]})"
        cond.condense_rhs(_values((N_DOF, 3), F32, s + 4))
        yield f"condense_rhs(rhs-f32[n, 3]) after cond(K-{NAME[mat]})"
        for u in ALL_DTYPES:
            cond.recover(_values(N_INNER, u, s + 5))
            yield f"recover(u-{NAME[u]})"
        cond.recover(_values((N_INNER, 3), F64, s + 6))
        yield "recover(u-f64[n, 3])"


# --------------------------------------------------------------------------- #
# The fixture itself                                                          #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kind", ("generic", "single-coupling", "dyadic"))
def test_fixture(kind):
    """Guards the tests below against a fixture that cannot see the bugs: the
    matrices of every dtype of one ``_Layout`` share their layout signature (so
    one condenser takes all of them), each is its dense twin, every inner row
    and every boundary column is coupled (exactly once per inner row for
    ``single-coupling``), dyadic data is exact in single precision, and generic
    double-precision values are not."""
    L         = _Layout(seed=0, single_coupling=(kind == "single-coupling"), dyadic=(kind == "dyadic"))
    signature = L.matrix(F64).layout_signature
    for dtype in ALL_DTYPES:
        K = L.matrix(dtype)
        assert K.edata.dtype == dtype
        assert K.layout_signature == signature, f"{NAME[dtype]}: the matrix has other index tensors"
        assert torch.equal(K.to_dense(), L.dense(dtype))
        coupled = L.dense(dtype)[~L.mask][:, L.mask] != 0
        assert bool((coupled.sum(dim=1) >= 1).all()), "an inner row has no coupling to the boundary"
        assert bool((coupled.sum(dim=0) >= 1).all()), "a boundary column has no coupling to the interior"
        if kind == "single-coupling":
            assert bool((coupled.sum(dim=1) == 1).all()), "an inner row has several boundary entries"
    if kind == "dyadic":
        assert torch.equal(L.dense(F32).to(F64), L.dense(F64))
        assert torch.equal(L.dense(C64).to(C128), L.dense(C128))
    else:
        _assert_not_single(L.dense(F64)[L.dense(F64) != 0], "matrix entries")
        for dtype in (F64, C128):
            _assert_not_single(_values(N_OUTER, dtype, seed=1), "values")


# --------------------------------------------------------------------------- #
# 1. The stored tensor is never replaced, never modified                      #
# --------------------------------------------------------------------------- #

VIA = ("init-boundary", "init-full", "update-boundary", "update-full")

STORED_CASES = (
    [pytest.param(dtype, via, False, id=f"values-{NAME[dtype]}_{via}")
     for dtype in ALL_DTYPES for via in VIA]
    + [pytest.param(dtype, via, True, id=f"values-{NAME[dtype]}_{via}_requires-grad")
       for dtype in (F64, C128) for via in ("init-boundary", "update-full")]
)

# (matrix, values) of one precision: the calls need no cast, so a tensor that is
# assigned back is the same object and only the assignment recorder sees it.
ONE_PRECISION_PAIRS = [
    (F32, F32), (F64, F64), (C64, C64), (C128, C128),
    (F32, C64), (F64, C128), (C64, F32), (C128, F64),
]


class TestStoredTensorIsKept:

    @pytest.mark.parametrize("g_dtype, via, requires_grad", STORED_CASES)
    def test_same_tensor_after_every_call(self, g_dtype, via, requires_grad):
        """Values of every dtype, given to the constructor or to
        ``update_dirichlet``, as the boundary vector itself or inside a full
        vector, leaf or not: after every call of a long sequence that mixes
        matrices, right-hand sides and solutions of both precisions and both
        complexnesses (``__call__`` with and without rhs, ``condense_rhs``,
        ``recover``, vectors and ``[n, 3]``), ``cond.dirichlet_value`` is the
        same tensor, with the same dtype, device, version counter, values and
        autograd state.

        Catches the old ``self.dirichlet_value = self.dirichlet_value.type(...)
        .to(...)`` in ``__call__``, ``condense_rhs`` and ``_condense_complex``
        (a new tensor as soon as the precision differs), an in-place cast such
        as ``copy_`` or ``.data =``, and a requires-grad leaf turned into a
        non-leaf copy.
        """
        L    = _Layout(seed=1)
        g    = _values(N_OUTER, g_dtype, seed=11).requires_grad_(requires_grad)
        cond = _make_condenser(L, g, via)
        if via.endswith("-boundary"):
            assert cond.dirichlet_value is g, "the boundary-length tensor of the user is not the stored one"
        stored = _Stored(cond)
        for after in _every_call(cond, L, seed=12):
            stored.check(after)

    def test_default_zero_values(self):
        """No values given: the default zeros stay the tensor the constructor
        made, whatever the precision of the calls.

        Catches the default (single-precision) zeros being replaced by zeros
        in the precision of the first double-precision matrix.
        """
        L      = _Layout(seed=1)
        cond   = Condenser(L.mask)
        stored = _Stored(cond)
        for after in _every_call(cond, L, seed=13):
            stored.check(after)

    def test_only_update_dirichlet_and_module_casts_replace_it(self):
        """``cond.double()`` replaces float32 values by float64 ones and
        ``update_dirichlet`` stores the new tensor; after each, the calls keep
        that tensor.

        Catches the calls replacing the tensor installed by a module cast or
        by ``update_dirichlet``, and a module cast that no longer reaches the
        buffer.
        """
        L    = _Layout(seed=1)
        g32  = _values(N_OUTER, F32, seed=14)
        cond = Condenser(L.mask, g32)
        assert cond.dirichlet_value is g32

        cond.double()
        cast = cond.dirichlet_value
        assert cast.dtype == F64 and torch.equal(cast, g32.double())
        stored = _Stored(cond)
        for after in _every_call(cond, L, seed=15):
            stored.check(after)

        g2 = _values(N_OUTER, C128, seed=16)
        cond.update_dirichlet(g2)
        assert cond.dirichlet_value is g2
        stored = _Stored(cond)
        for after in _every_call(cond, L, seed=17):
            stored.check(after)

    @pytest.mark.parametrize("mat, g_dtype", ONE_PRECISION_PAIRS, ids=lambda d: NAME[d])
    def test_calls_in_one_precision_never_assign_the_buffer(self, mat, g_dtype):
        """The literal statement of the specification, where it is strictest:
        matrix, values, right-hand sides and solutions of one precision (real
        and complex), so that no cast is needed. ``__call__`` (with and
        without rhs), ``condense_rhs`` and ``recover`` must not assign
        ``dirichlet_value`` at all, not even the same tensor. A ``Condenser``
        subclass logs every assignment (attribute, ``register_buffer``, write
        into ``_buffers``); a control first checks that each route is logged,
        so the test cannot pass by not seeing anything.

        Catches an assignment of the same object back (the base branch does
        it in every ``__call__`` and ``condense_rhs``), which the identity
        checks cannot see.
        """
        L    = _Layout(seed=2)
        cond = _RecordingCondenser(L.mask, _values(N_OUTER, g_dtype, seed=21))
        _assert_recorder_works(cond)
        stored     = _Stored(cond)
        K          = L.matrix(mat)
        real, cplx = REAL_OF[mat], COMPLEX_OF[mat]
        calls = (
            ("cond(K, real rhs)",         lambda: cond(K, _values(N_DOF, real, 22))),
            ("cond(K, complex rhs)",      lambda: cond(K, _values(N_DOF, cplx, 23))),
            ("cond(K)",                   lambda: cond(K)),
            ("condense_rhs(real rhs)",    lambda: cond.condense_rhs(_values(N_DOF, real, 24))),
            ("condense_rhs(complex rhs)", lambda: cond.condense_rhs(_values(N_DOF, cplx, 25))),
            ("recover(real u)",           lambda: cond.recover(_values(N_INNER, real, 26))),
            ("recover(complex u)",        lambda: cond.recover(_values(N_INNER, cplx, 27))),
        )
        for name, call in calls:
            call()
            stored.check(name)
            assert not cond.assignments, \
                f"{name} assigned dirichlet_value ({', '.join(cond.assignments)})"

    @pytest.mark.parametrize("g_dtype", ALL_DTYPES, ids=NAME.get)
    def test_no_call_assigns_the_buffer(self, g_dtype):
        """The same recorder over the long sequence of calls of every
        precision and complexness used above.

        Catches an assignment in any branch of the three methods (cast or no
        cast, real or complex path, ``rhs=None``, ``[n, 3]``).
        """
        L    = _Layout(seed=2)
        cond = _RecordingCondenser(L.mask, _values(N_OUTER, g_dtype, seed=28))
        _assert_recorder_works(cond)
        for after in _every_call(cond, L, seed=29):
            assert not cond.assignments, \
                f"{after} assigned dirichlet_value ({', '.join(cond.assignments)})"


# --------------------------------------------------------------------------- #
# 2. The dtype rule, in every call order                                      #
# --------------------------------------------------------------------------- #

class TestDtypeRule:
    """Unchanged by the fix; these pass on the base branch too. They guard a
    fix that keeps the stored values intact but changes the dtypes of the
    results (for example the precision of the values leaking into them)."""

    @pytest.mark.parametrize("via", ("init-boundary", "update-boundary"))
    @pytest.mark.parametrize("g_dtype", ALL_DTYPES, ids=NAME.get)
    def test_dtype_rule_in_every_call_order(self, g_dtype, via):
        """Values of one dtype, then ``__call__`` / ``condense_rhs`` /
        ``recover`` with matrices, right-hand sides and solutions of every
        dtype, the precision alternating: each result has the precision of
        the matrix (``K_io``, ``u``) and is complex as soon as one operand is,
        except that the all-real ``condense_rhs`` with a float32 ``K_io`` and a
        float64 ``rhs`` is float64 (the base branch's dtype); the values are
        right to single-precision tolerance.

        Catches a result dtype that depends on the stored values' precision
        or on an earlier call, and a local copy that is wrong altogether.
        """
        L    = _Layout(seed=4)
        g    = _values(N_OUTER, g_dtype, seed=41)
        cond = _make_condenser(L, g, via)
        for step, mat in enumerate((F32, F64, C64, C128, F64, F32, C128)):
            K = L.matrix(mat)
            for rhs_dtype in (None, F32, F64, C64, C128):
                rhs  = None if rhs_dtype is None else _values(N_DOF, rhs_dtype, seed=42 + step)
                what = f"cond(K-{NAME[mat]}, rhs-{NAME[rhs_dtype]}) with values-{NAME[g_dtype]}"
                K_inner, f_inner = cond(K, rhs)
                expected = _rhs_dtype(mat, g_dtype, rhs_dtype)
                assert K_inner.edata.dtype == mat, f"{what}: K_inner is {K_inner.edata.dtype}"
                assert f_inner.dtype == expected, f"{what}: f_inner is {f_inner.dtype}, expected {expected}"
                _assert_close(f_inner, _reference_rhs(L.dense(mat), L.mask, g, rhs), TOL_SINGLE, what)

            for rhs_dtype in ALL_DTYPES:
                rhs      = _values(N_DOF, rhs_dtype, seed=43 + step)
                what     = f"condense_rhs(rhs-{NAME[rhs_dtype]}) with K_io-{NAME[mat]}, values-{NAME[g_dtype]}"
                f_inner  = cond.condense_rhs(rhs)
                expected = _condense_rhs_dtype(mat, g_dtype, rhs_dtype)
                assert f_inner.dtype == expected, f"{what}: {f_inner.dtype}, expected {expected}"
                _assert_close(f_inner, _reference_rhs(L.dense(mat), L.mask, g, rhs), TOL_SINGLE, what)

            for u_dtype in ALL_DTYPES:
                u_inner  = _values(N_INNER, u_dtype, seed=44 + step)
                what     = f"recover(u-{NAME[u_dtype]}) with values-{NAME[g_dtype]}"
                u        = cond.recover(u_inner)
                expected = _recover_dtype(u_dtype, g_dtype)
                assert u.dtype == expected, f"{what}: {u.dtype}, expected {expected}"
                _assert_close(u, _reference_recover(L.mask, g, u_inner), TOL_SINGLE, what)

    @pytest.mark.parametrize("via", ("init-boundary", "update-boundary"))
    @pytest.mark.parametrize("g_dtype", (F32, F64), ids=NAME.get)
    def test_all_real_condense_rhs_with_float32_K_io_and_float64_rhs_is_float64(self, g_dtype, via):
        """The one dtype the general rule does not give: all real, the cached
        ``K_io`` in float32 (from a float32 ``__call__``) and ``rhs`` in
        float64. The result is float64, the dtype of the base branch (where
        the float64 ``rhs`` promotes it), for values of either precision,
        vector and ``[n, 3]``, repeated; the values are right to
        single-precision tolerance.

        Catches a fix that returns float32 there (the precision of ``K_io``),
        or a dtype that depends on the precision of the stored values.
        """
        L    = _Layout(seed=3)
        g    = _values(N_OUTER, g_dtype, seed=31)
        cond = _make_condenser(L, g, via)
        cond(L.matrix(F32), _values(N_DOF, F32, seed=32))
        for k, shape in enumerate((N_DOF, (N_DOF, 3), N_DOF)):
            rhs     = _values(shape, F64, seed=33 + k)
            what    = f"condense_rhs(rhs-f64{list(_shape(shape)[1:]) or ''}) with K_io-f32, values-{NAME[g_dtype]}"
            f_inner = cond.condense_rhs(rhs)
            assert f_inner.dtype == F64, f"{what}: {f_inner.dtype}, expected {F64}"
            _assert_close(f_inner, _reference_rhs(L.dense(F32), L.mask, g, rhs), TOL_SINGLE, what)


# --------------------------------------------------------------------------- #
# 3. Devices                                                                  #
# --------------------------------------------------------------------------- #

DEVICE_DATA = [
    pytest.param(mat, data_complex, id=f"K-{NAME[mat]}_data-{'complex' if data_complex else 'real'}")
    for mat in ALL_DTYPES for data_complex in (False, True)
]

CROSS_DEVICES = [
    pytest.param("cuda", "cpu", id="matrix-cuda_other-cpu"),
    pytest.param("cpu", "cuda", id="matrix-cpu_other-cuda"),
]


def _data_dtype(mat, data_complex):
    return COMPLEX_OF[mat] if data_complex else REAL_OF[mat]


def _check_stored_values_elsewhere(matrix_device, stored_device, mat, data_complex):
    """Matrix and mask on ``matrix_device``; boundary-length values on
    ``stored_device``, given to the constructor. ``__call__`` (with and
    without rhs) and ``condense_rhs`` return on the matrix device, ``recover``
    on the device of ``u``; the stored values do not move."""
    L     = _Layout(seed=5)
    dtype = _data_dtype(mat, data_complex)
    g     = _values(N_OUTER, dtype, seed=51)
    f     = _values(N_DOF, dtype, seed=52)
    f2    = _values(N_DOF, REAL_OF[mat], seed=53)
    u_in  = _values(N_INNER, REAL_OF[mat], seed=54)
    tol   = _tol(mat)

    g_there = g.to(stored_device)
    cond    = Condenser(L.mask.to(matrix_device), g_there)
    assert cond.dirichlet_value is g_there
    stored  = _Stored(cond)
    K       = L.matrix(mat, matrix_device)

    K_inner, f_inner = cond(K, f.to(matrix_device))
    _on(K_inner.edata, matrix_device, "K_inner")
    _on(f_inner, matrix_device, "f_inner")
    assert K_inner.edata.dtype == mat
    assert torch.equal(K_inner.to_dense().cpu(), L.inner_block(mat))
    assert f_inner.dtype == _rhs_dtype(mat, dtype, dtype), f"f_inner is {f_inner.dtype}"
    _assert_close(f_inner, _reference_rhs(L.dense(mat), L.mask, g, f), tol, "f_inner")
    stored.check("__call__")
    cached = _Cached(cond)

    _, f_none = cond(K)
    _on(f_none, matrix_device, "f_inner of rhs=None")
    assert f_none.dtype == _rhs_dtype(mat, dtype), f"f_inner of rhs=None is {f_none.dtype}"
    _assert_close(f_none, _reference_rhs(L.dense(mat), L.mask, g, None), tol, "f_inner of rhs=None")
    stored.check("__call__ with rhs=None")
    cached.check("__call__ with rhs=None")

    f_cond = cond.condense_rhs(f2.to(matrix_device))
    _on(f_cond, matrix_device, "condensed rhs")
    assert f_cond.dtype == _rhs_dtype(mat, dtype, REAL_OF[mat]), f"condensed rhs is {f_cond.dtype}"
    _assert_close(f_cond, _reference_rhs(L.dense(mat), L.mask, g, f2), tol, "condensed rhs")
    stored.check("condense_rhs")
    cached.check("condense_rhs")

    u = cond.recover(u_in.to(matrix_device))
    _on(u, matrix_device, "recovered solution")
    assert u.dtype == _recover_dtype(REAL_OF[mat], dtype), f"recovered solution is {u.dtype}"
    _assert_close(u, _reference_recover(L.mask, g, u_in), tol, "recovered solution")
    stored.check("recover")
    cached.check("recover")
    _on(cond.dirichlet_value, stored_device, "stored Dirichlet values")


def _check_rhs_elsewhere(matrix_device, rhs_device, mat, data_complex):
    """Matrix, mask and values on ``matrix_device``; right-hand sides (vector,
    ``[n, 3]``, real with complex data) on ``rhs_device``. ``__call__`` and
    ``condense_rhs`` return on the matrix device (the device of ``K_io``)."""
    L      = _Layout(seed=6)
    dtype  = _data_dtype(mat, data_complex)
    g      = _values(N_OUTER, dtype, seed=61)
    tol    = _tol(mat)
    cond   = Condenser(L.mask.to(matrix_device), g.to(matrix_device))
    stored = _Stored(cond)
    K      = L.matrix(mat, matrix_device)
    cases  = (
        ("rhs", _values(N_DOF, dtype, seed=62)),
        ("rhs[n, 3]", _values((N_DOF, 3), dtype, seed=63)),
        ("real rhs", _values(N_DOF, REAL_OF[mat], seed=64)),
    )
    cached = None
    for name, rhs in cases:
        what = f"__call__ with the {name} on {rhs_device}"
        K_inner, f_inner = cond(K, rhs.to(rhs_device))
        _on(K_inner.edata, matrix_device, f"{what}: K_inner")
        _on(f_inner, matrix_device, f"{what}: f_inner")
        assert f_inner.dtype == _rhs_dtype(mat, dtype, rhs.dtype), f"{what}: f_inner is {f_inner.dtype}"
        _assert_close(f_inner, _reference_rhs(L.dense(mat), L.mask, g, rhs), tol, what)
        stored.check(what)
        cached = cached or _Cached(cond)
        cached.check(what)

        what   = f"condense_rhs with the {name} on {rhs_device}"
        f_cond = cond.condense_rhs(rhs.to(rhs_device))
        _on(f_cond, matrix_device, what)
        assert f_cond.dtype == _rhs_dtype(mat, dtype, rhs.dtype), f"{what}: {f_cond.dtype}"
        _assert_close(f_cond, _reference_rhs(L.dense(mat), L.mask, g, rhs), tol, what)
        stored.check(what)
        cached.check(what)


def _check_recover_elsewhere(device, stored_device, mat, data_complex):
    """Matrix, mask and ``u`` on ``device``; values on ``stored_device``,
    handed over with ``update_dirichlet`` right before ``recover``. The result
    is on the device of ``u`` and the stored values do not move."""
    L    = _Layout(seed=7)
    cond = Condenser(L.mask.to(device), _values(N_OUTER, REAL_OF[mat], seed=71).to(device))
    cond(L.matrix(mat, device), _values(N_DOF, REAL_OF[mat], seed=72).to(device))
    cached = _Cached(cond)

    dtype   = _data_dtype(mat, data_complex)
    g       = _values(N_OUTER, dtype, seed=73)
    g_there = g.to(stored_device)
    cond.update_dirichlet(g_there)
    assert cond.dirichlet_value is g_there
    stored  = _Stored(cond)

    for u_dtype in (REAL_OF[mat], COMPLEX_OF[mat]):
        for trailing in ((), (3,)):
            u_in = _values((N_INNER,) + trailing, u_dtype, seed=74)
            what = f"recover(u-{NAME[u_dtype]}{list(trailing) or ''}) on {device}"
            u    = cond.recover(u_in.to(device))
            _on(u, device, what)
            assert u.dtype == _recover_dtype(u_dtype, dtype), f"{what}: {u.dtype}"
            _assert_close(u, _reference_recover(L.mask, g, u_in), _tol(mat), what)
            stored.check(what)
            cached.check(what)
    _on(cond.dirichlet_value, stored_device, "stored Dirichlet values")


def _check_recover_on_other_device(layout_device, u_device, stored_device, mat, data_complex):
    """Matrix and mask, hence the cached layout and ``K_io``, on
    ``layout_device``; ``u`` on ``u_device``; values on ``stored_device``,
    given with ``update_dirichlet``. ``recover`` returns on the device of
    ``u``, and neither the stored values nor the cached masks, index tensors
    and ``K_io`` are replaced or moved."""
    L    = _Layout(seed=20)
    cond = Condenser(L.mask.to(layout_device), _values(N_OUTER, REAL_OF[mat], seed=201).to(layout_device))
    cond(L.matrix(mat, layout_device), _values(N_DOF, REAL_OF[mat], seed=202).to(layout_device))
    cached = _Cached(cond)
    K_io   = cond.K_ou2in

    dtype   = _data_dtype(mat, data_complex)
    g       = _values(N_OUTER, dtype, seed=203)
    g_there = g.to(stored_device)
    cond.update_dirichlet(g_there)
    assert cond.dirichlet_value is g_there
    stored  = _Stored(cond)

    for u_dtype in (REAL_OF[mat], COMPLEX_OF[mat]):
        for trailing in ((), (3,)):
            u_in = _values((N_INNER,) + trailing, u_dtype, seed=204)
            what = (f"recover(u-{NAME[u_dtype]}{list(trailing) or ''} on {u_device}) with the layout "
                    f"on {layout_device} and the values on {stored_device}")
            u    = cond.recover(u_in.to(u_device))
            _on(u, u_device, what)
            assert u.dtype == _recover_dtype(u_dtype, dtype), f"{what}: {u.dtype}"
            _assert_close(u, _reference_recover(L.mask, g, u_in), _tol(mat), what)
            stored.check(what)
            cached.check(what)
            assert cond.K_ou2in is K_io, f"after {what}: the cached K_io was replaced"
            _on(cond.K_ou2in.edata, layout_device, f"after {what}: the cached K_io")
    _on(cond.dirichlet_value, stored_device, "stored Dirichlet values")


def _check_solve_on_other_device(layout_device, solve_device, stored_device, data_complex):
    """Condense on ``layout_device``, solve the condensed system with dense
    linear algebra on ``solve_device``, recover there: the manufactured
    solution, on ``solve_device``, with the cached layout left in place."""
    L      = _Layout(seed=21)
    dtype  = C128 if data_complex else F64
    u_true = _values(N_DOF, dtype, seed=211)
    f      = L.dense(F64).to(dtype) @ u_true
    cond   = Condenser(L.mask.to(layout_device), u_true[L.mask].to(stored_device))
    stored = _Stored(cond)

    K_inner, f_inner = cond(L.matrix(F64, layout_device), f.to(layout_device))
    _on(K_inner.edata, layout_device, "K_inner")
    _on(f_inner, layout_device, "f_inner")
    stored.check("__call__")
    cached, K_io = _Cached(cond), cond.K_ou2in

    A       = K_inner.to_dense().to(device=solve_device, dtype=f_inner.dtype)
    u_inner = torch.linalg.solve(A, f_inner.to(solve_device))
    u       = cond.recover(u_inner)
    what    = (f"recover after a solve on {solve_device} (layout on {layout_device}, "
               f"values on {stored_device})")
    _on(u, solve_device, what)
    assert u.dtype == dtype, f"{what}: {u.dtype}"
    _assert_close(u, u_true, SOLVE_TOL_DOUBLE, what)
    stored.check(what)
    cached.check(what)
    assert cond.K_ou2in is K_io, f"after {what}: the cached K_io was replaced"


def _check_device_and_precision_both_differ(matrix_device, other_device, g_dtype, single):
    """Double-precision values on ``other_device``; matrices on
    ``matrix_device``, first in single precision, then in double precision on
    the same layout; right-hand sides and solutions of both precisions on
    both devices. Every result has the device and dtype of the rule and the
    right values (double precision once the matrix and ``u`` are double); the
    stored values and the cached layout never move."""
    L       = _Layout(seed=22)
    double  = DOUBLE_OF[single]
    g       = _values(N_OUTER, g_dtype, seed=221)
    _assert_not_single(g, "Dirichlet values")
    g_there = g.to(other_device)
    cond    = Condenser(L.mask.to(matrix_device), g_there)
    stored  = _Stored(cond)
    f_s, f_d = _values(N_DOF, REAL_OF[single], seed=222), _values(N_DOF, F64, seed=223)
    u_s, u_d = _values(N_INNER, REAL_OF[single], seed=224), _values(N_INNER, F64, seed=225)

    def check(out, device, dtype, reference, tol, what):
        _on(out, device, what)
        assert out.dtype == dtype, f"{what}: {out.dtype}, expected {dtype}"
        _assert_close(out, reference, tol, what)
        stored.check(what)

    K_s = L.matrix(single, matrix_device)
    for f, where in ((f_s, matrix_device), (f_d, other_device)):
        what = f"cond(K-{NAME[single]} on {matrix_device}, rhs-{NAME[f.dtype]} on {where})"
        K_inner, f_inner = cond(K_s, f.to(where))
        _on(K_inner.edata, matrix_device, f"{what}: K_inner")
        check(f_inner, matrix_device, _rhs_dtype(single, g_dtype, f.dtype),
              _reference_rhs(L.dense(single), L.mask, g, f), TOL_SINGLE, what)
    cached = _Cached(cond)

    for f, where in ((f_s, matrix_device), (f_d, other_device), (f_d, matrix_device)):
        what = f"condense_rhs(rhs-{NAME[f.dtype]} on {where}) with K_io-{NAME[single]} on {matrix_device}"
        check(cond.condense_rhs(f.to(where)), matrix_device, _condense_rhs_dtype(single, g_dtype, f.dtype),
              _reference_rhs(L.dense(single), L.mask, g, f), TOL_SINGLE, what)

    for u_in, where, tol in ((u_s, matrix_device, TOL_SINGLE), (u_s, other_device, TOL_SINGLE),
                             (u_d, matrix_device, TOL_DOUBLE), (u_d, other_device, TOL_DOUBLE)):
        what = f"recover(u-{NAME[u_in.dtype]} on {where}) after the single-precision calls"
        check(cond.recover(u_in.to(where)), where, _recover_dtype(u_in.dtype, g_dtype),
              _reference_recover(L.mask, g, u_in), tol, what)

    K_d = L.matrix(double, matrix_device)
    for where in (matrix_device, other_device):
        what = f"cond(K-{NAME[double]} on {matrix_device}, rhs-f64 on {where}) after the single-precision calls"
        _, f_inner = cond(K_d, f_d.to(where))
        check(f_inner, matrix_device, _rhs_dtype(double, g_dtype, F64),
              _reference_rhs(L.dense(double), L.mask, g, f_d), TOL_DOUBLE, what)
        what = f"condense_rhs(rhs-f64 on {where}) with K_io-{NAME[double]} on {matrix_device}"
        check(cond.condense_rhs(f_d.to(where)), matrix_device, _rhs_dtype(double, g_dtype, F64),
              _reference_rhs(L.dense(double), L.mask, g, f_d), TOL_DOUBLE, what)
    cached.check("the calls of both precisions")
    _on(cond.dirichlet_value, other_device, "stored Dirichlet values")


class TestDevices:
    """The ``_cpu`` tests run the shared bodies with everything on the CPU, so
    that they are exercised without a GPU (all but the mixed-precision
    ``test_device_and_precision_both_differ_cpu`` pass on the base branch
    too); the ``_cuda`` tests put operands on the other device."""

    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_stored_values_cpu(self, mat, data_complex):
        """Shared body of the next test, everything on the CPU.

        Catches wrong values, dtypes or a replaced stored tensor on the plain
        single-device path.
        """
        _check_stored_values_elsewhere("cpu", "cpu", mat, data_complex)

    @needs_cuda
    @pytest.mark.parametrize("matrix_device, stored_device", CROSS_DEVICES)
    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_stored_values_on_other_device_cuda(self, matrix_device, stored_device, mat, data_complex):
        """Values on the CPU with the matrix on the GPU, and the reverse:
        results on the device of the matrix (``recover``: of ``u``), the
        stored values stay where the user put them.

        Catches the old move of the stored values to the device of the matrix,
        and a local copy that is not moved (a device-mismatch error).
        """
        _check_stored_values_elsewhere(matrix_device, stored_device, mat, data_complex)

    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_rhs_cpu(self, mat, data_complex):
        """Shared body of the next test, everything on the CPU.

        Catches a broken ``__call__`` / ``condense_rhs`` for vector, ``[n, 3]``
        and real right-hand sides on one device.
        """
        _check_rhs_elsewhere("cpu", "cpu", mat, data_complex)

    @needs_cuda
    @pytest.mark.parametrize("matrix_device, rhs_device", CROSS_DEVICES)
    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_rhs_on_other_device_cuda(self, matrix_device, rhs_device, mat, data_complex):
        """Right-hand side on the CPU with the matrix on the GPU, and the
        reverse, in ``__call__`` and ``condense_rhs``: results on the device
        of the matrix (of ``K_io``).

        Catches the old all-real path of ``condense_rhs``, which moved the
        stored values to the device of ``rhs`` and ``rhs`` to the device of
        ``K_io`` and then failed with a device mismatch, and a result left on
        the device of ``rhs``.
        """
        _check_rhs_elsewhere(matrix_device, rhs_device, mat, data_complex)

    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_recover_cpu(self, mat, data_complex):
        """Shared body of the next test, everything on the CPU.

        Catches a broken ``recover`` after ``update_dirichlet`` on one device.
        """
        _check_recover_elsewhere("cpu", "cpu", mat, data_complex)

    @needs_cuda
    @pytest.mark.parametrize("device, stored_device", [
        pytest.param("cuda", "cpu", id="u-cuda_values-cpu"),
        pytest.param("cpu", "cuda", id="u-cpu_values-cuda"),
    ])
    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_recover_with_values_on_other_device_cuda(self, device, stored_device, mat, data_complex):
        """``u`` (and the layout) on the GPU with the values on the CPU, and
        the reverse: the result is on the device of ``u``.

        Catches ``recover`` writing the stored values without moving them to
        the device of ``u`` (a device-mismatch error), which the old code hid
        whenever a ``__call__`` had moved them first.
        """
        _check_recover_elsewhere(device, stored_device, mat, data_complex)

    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_recover_with_u_on_another_device_cpu(self, mat, data_complex):
        """Shared body of the next test, everything on the CPU.

        Catches ``recover`` replacing or modifying the cached masks, index
        tensors or ``K_io``.
        """
        _check_recover_on_other_device("cpu", "cpu", "cpu", mat, data_complex)

    @needs_cuda
    @pytest.mark.parametrize("layout_device, u_device", [
        pytest.param("cuda", "cpu", id="layout-cuda_u-cpu"),
        pytest.param("cpu", "cuda", id="layout-cpu_u-cuda"),
    ])
    @pytest.mark.parametrize("stored_device", ("cpu", "cuda"), ids=lambda d: f"values-{d}")
    @pytest.mark.parametrize("mat, data_complex", DEVICE_DATA)
    def test_recover_with_u_on_another_device_cuda(self, layout_device, u_device, stored_device,
                                                   mat, data_complex):
        """``u`` on another device than the matrix and the cached masks (a
        CPU solution after a GPU condensation, and the reverse), the values on
        either device: the result is on the device of ``u``, with the right
        dtype and values, and the cached masks, index tensors and ``K_io`` are
        neither replaced nor moved.

        Catches ``recover`` indexing a tensor on the device of ``u`` with
        masks on another device (an index error), writing values from another
        device, and a fix that moves the cached layout to the device of ``u``.
        """
        _check_recover_on_other_device(layout_device, u_device, stored_device, mat, data_complex)

    @pytest.mark.parametrize("data_complex", (False, True), ids=("real", "complex"))
    def test_solve_on_another_device_cpu(self, data_complex):
        """Shared body of the next test, everything on the CPU.

        Catches a broken condense / solve / recover round trip.
        """
        _check_solve_on_other_device("cpu", "cpu", "cpu", data_complex)

    @needs_cuda
    @pytest.mark.parametrize("layout_device, solve_device", [
        pytest.param("cuda", "cpu", id="condense-cuda_solve-cpu"),
        pytest.param("cpu", "cuda", id="condense-cpu_solve-cuda"),
    ])
    @pytest.mark.parametrize("stored_device", ("cpu", "cuda"), ids=lambda d: f"values-{d}")
    @pytest.mark.parametrize("data_complex", (False, True), ids=("real", "complex"))
    def test_solve_on_another_device_cuda(self, layout_device, solve_device, stored_device, data_complex):
        """Condense on one device, solve the condensed system densely on the
        other one and recover there (real and complex data, the values on
        either device): the recovered solution is the manufactured one, on
        the device of the solve, to double precision.

        Catches the same defects as above in the workflow they come from.
        """
        _check_solve_on_other_device(layout_device, solve_device, stored_device, data_complex)

    @pytest.mark.parametrize("single", (F32, C64), ids=NAME.get)
    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_device_and_precision_both_differ_cpu(self, g_dtype, single):
        """Shared body of the next test, on the CPU only (so only the
        precision differs there).

        Catches the precision defects of the next test without a GPU.
        """
        _check_device_and_precision_both_differ("cpu", "cpu", g_dtype, single)

    @needs_cuda
    @pytest.mark.parametrize("matrix_device, other_device", [
        pytest.param("cuda", "cpu", id="matrix-cuda_values-cpu"),
        pytest.param("cpu", "cuda", id="matrix-cpu_values-cuda"),
    ])
    @pytest.mark.parametrize("single", (F32, C64), ids=NAME.get)
    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_device_and_precision_both_differ_cuda(self, matrix_device, other_device, g_dtype, single):
        """Values in double precision on one device, the matrix in single
        precision on the other (then in double precision), right-hand sides
        and solutions of both precisions on both devices: every result is on
        the device of the rule, with its dtype and values, and the stored
        values and the cached layout stay where they are.

        Catches an implementation that handles "the dtype differs" and "the
        device differs" in mutually exclusive branches (a device-mismatch
        error, or a result on the wrong device), and the truncation of the
        values across devices.
        """
        _check_device_and_precision_both_differ(matrix_device, other_device, g_dtype, single)


# --------------------------------------------------------------------------- #
# 4. Agreeing precision and device: bit-identical results                     #
# --------------------------------------------------------------------------- #

BIT_RHS_KINDS = ("none", "real", "complex", "real-2d", "complex-2d")

BIT_CASES = [
    pytest.param(data, mat, g_complex, rhs_kind,
                 id=f"{data}_K-{NAME[mat]}_values-{'complex' if g_complex else 'real'}_rhs-{rhs_kind}")
    for data in ("single-coupling", "dyadic")
    for mat in ALL_DTYPES
    for g_complex in (False, True)
    for rhs_kind in BIT_RHS_KINDS
]


def _single_product_reference(layout, mat, g, rhs, out_dtype, device):
    """``f_i - K_io g`` when every inner row has one boundary entry: one
    product per row, formed in the working precision as the condensation
    formula reads it (a complex matrix multiplies the values promoted to its
    dtype; a real matrix multiplies the real and the imaginary part of complex
    values separately), then one subtraction. Each step is a single IEEE
    operation, so a correct result in that precision has one bit pattern."""
    mask    = layout.mask.to(device)
    K_io    = layout.dense(mat).to(device)[~mask][:, mask]
    col     = (K_io != 0).to(torch.int64).argmax(dim=1)
    entry   = K_io[torch.arange(N_INNER, device=device), col]
    g_col   = g.to(device)[col]
    if mat.is_complex:
        product = entry * g_col.to(mat)
    elif g_col.is_complex():
        product = torch.complex(entry * g_col.real, entry * g_col.imag)
    else:
        product = entry * g_col
    f   = (torch.zeros(N_DOF, dtype=out_dtype, device=device) if rhs is None
           else rhs.to(device=device, dtype=out_dtype))
    f_i = f[~mask]
    return f_i - product.reshape([-1] + [1] * (f_i.dim() - 1))


def _check_bit_identical(device, data, mat, g_complex, rhs_kind):
    L       = _Layout(seed=8, single_coupling=(data == "single-coupling"), dyadic=(data == "dyadic"))
    make    = _dyadic if data == "dyadic" else _values
    g_dtype = COMPLEX_OF[mat] if g_complex else REAL_OF[mat]
    g       = make(N_OUTER, g_dtype, seed=81).to(device)
    if rhs_kind == "none":
        rhs = None
    else:
        rhs_dtype = COMPLEX_OF[mat] if rhs_kind.startswith("complex") else REAL_OF[mat]
        rhs = make((N_DOF, 3) if rhs_kind.endswith("-2d") else N_DOF, rhs_dtype, seed=82).to(device)

    def reference(f):
        out = _rhs_dtype(mat, g_dtype, None if f is None else f.dtype)
        if data == "dyadic":       # exact: the complex128 result is the answer in every dtype
            exact = _reference_rhs(L.dense(mat), L.mask, g.cpu(), None if f is None else f.cpu())
            return (exact if out.is_complex else exact.real).to(out)
        return _single_product_reference(L, mat, g, f, out, device)

    cond = Condenser(L.mask.to(device), g)
    K    = L.matrix(mat, device)
    for call in ("first", "second"):
        K_inner, f_inner = cond(K, rhs)
        _on(f_inner, device, f"{call} f_inner")
        _assert_bit_identical(K_inner.to_dense(), L.inner_block(mat).to(device), f"{call} K_inner")
        _assert_bit_identical(f_inner, reference(rhs), f"{call} f_inner")

    f_cond = rhs if rhs is not None else make(N_DOF, REAL_OF[mat], seed=83).to(device)
    _assert_bit_identical(cond.condense_rhs(f_cond), reference(f_cond), "condensed rhs")

    mask = L.mask.to(device)
    for u_dtype, trailing in ((REAL_OF[mat], ()), (COMPLEX_OF[mat], ()), (REAL_OF[mat], (3,))):
        u_in     = make((N_INNER,) + trailing, u_dtype, seed=84).to(device)
        out      = _recover_dtype(u_dtype, g_dtype)
        expected = torch.zeros((N_DOF,) + trailing, dtype=out, device=device)
        expected[~mask] = u_in.to(out)
        expected[mask]  = g.to(out).reshape((-1,) + (1,) * len(trailing)).expand((N_OUTER,) + trailing)
        _assert_bit_identical(cond.recover(u_in), expected, f"recover(u-{NAME[u_dtype]}{list(trailing) or ''})")


class TestBitIdentical:
    """Precision and device agree (real / complex mixes of one precision,
    ``rhs`` absent, vector or ``[n, 3]``, every method, repeated): every result
    has the dtype of the base branch and its bits. Unchanged by the fix; these
    pass on the base branch too."""

    @pytest.mark.parametrize("data, mat, g_complex, rhs_kind", BIT_CASES)
    def test_cpu(self, data, mat, g_complex, rhs_kind):
        """Catches a fix that, even when nothing needs casting, computes in
        another precision and rounds back (visible on the one-product data),
        changes the formula or its operand order, or changes a dtype.
        """
        _check_bit_identical("cpu", data, mat, g_complex, rhs_kind)

    @needs_cuda
    @pytest.mark.parametrize("data, mat, g_complex, rhs_kind", BIT_CASES)
    def test_cuda(self, data, mat, g_complex, rhs_kind):
        """The same with matrix, mask, values and data on the GPU (one
        product per row, so the scatter-add is deterministic there too).

        Catches the same defects on the GPU path.
        """
        _check_bit_identical("cuda", data, mat, g_complex, rhs_kind)


# --------------------------------------------------------------------------- #
# 5. Full precision across calls of different precisions                      #
# --------------------------------------------------------------------------- #

PRECISION_CASES = [
    pytest.param(g_dtype, single, double, via,
                 id=f"values-{NAME[g_dtype]}_single-K-{NAME[single]}_double-K-{NAME[double]}_{via}")
    for g_dtype in (F64, C128)
    for single in (F32, C64)
    for double in (F64, C128)
    for via in ("init-boundary", "update-boundary", "init-full")
]


class TestFullPrecision:

    @pytest.mark.parametrize("g_dtype, single, double, via", PRECISION_CASES)
    def test_double_precision_calls_after_a_single_precision_call(self, g_dtype, single, double, via):
        """Double-precision values not representable in single precision; one
        ``__call__`` with a single-precision matrix (real or complex), then,
        on the same layout: ``recover`` of a double-precision solution, a
        double-precision ``__call__``, ``condense_rhs`` and ``recover``, all
        accurate to double precision against the dense reference.

        Catches the old cast of the stored values to the precision of the
        single-precision matrix, which every later call then used.
        """
        L = _Layout(seed=9)
        g = _values(N_OUTER, g_dtype, seed=91)
        _assert_not_single(g, "Dirichlet values")
        cond = _make_condenser(L, g, via)
        f_s  = _values(N_DOF, REAL_OF[single], seed=92)
        f_d  = _values(N_DOF, F64, seed=93)
        u_d  = _values(N_INNER, F64, seed=94)

        _, f_single = cond(L.matrix(single), f_s)
        _assert_close(f_single, _reference_rhs(L.dense(single), L.mask, g, f_s), TOL_SINGLE,
                      "f_inner of the single-precision call")

        u = cond.recover(u_d)
        assert u.dtype == _recover_dtype(F64, g_dtype), f"recovered solution is {u.dtype}"
        _assert_close(u, _reference_recover(L.mask, g, u_d), TOL_DOUBLE,
                      "recover(u-f64) right after the single-precision call")

        K_inner, f_inner = cond(L.matrix(double), f_d)
        assert f_inner.dtype == _rhs_dtype(double, g_dtype, F64), f"f_inner is {f_inner.dtype}"
        _assert_close(f_inner, _reference_rhs(L.dense(double), L.mask, g, f_d), TOL_DOUBLE,
                      "f_inner of the double-precision call")

        f_cond = cond.condense_rhs(f_d)
        assert f_cond.dtype == _rhs_dtype(double, g_dtype, F64), f"condensed rhs is {f_cond.dtype}"
        _assert_close(f_cond, _reference_rhs(L.dense(double), L.mask, g, f_d), TOL_DOUBLE,
                      "condense_rhs(f64) with the double-precision K_io")

        u = cond.recover(u_d)
        _assert_close(u, _reference_recover(L.mask, g, u_d), TOL_DOUBLE,
                      "recover(u-f64) after the double-precision call")

    @pytest.mark.parametrize("single", (F32, C64), ids=NAME.get)
    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_single_precision_call_between_double_precision_calls(self, g_dtype, single):
        """The reverse order: a double-precision ``__call__``, a
        single-precision ``__call__`` and ``recover`` of a single-precision
        solution, then the double-precision ``__call__`` again (same input, so
        the same bits as the first one), ``condense_rhs`` and ``recover``
        accurate to double precision.

        Catches the truncation left by a single-precision call that comes
        after correct double-precision ones.
        """
        L      = _Layout(seed=10)
        double = DOUBLE_OF[single]
        g      = _values(N_OUTER, g_dtype, seed=101)
        _assert_not_single(g, "Dirichlet values")
        cond   = Condenser(L.mask, g)
        f_d    = _values(N_DOF, F64, seed=102)
        f_s    = _values(N_DOF, REAL_OF[single], seed=103)
        u_d    = _values(N_INNER, F64, seed=104)
        u_s    = _values(N_INNER, F32, seed=105)
        ref_d  = _reference_rhs(L.dense(double), L.mask, g, f_d)

        _, first = cond(L.matrix(double), f_d)
        _assert_close(first, ref_d, TOL_DOUBLE, "first double-precision f_inner")

        _, middle = cond(L.matrix(single), f_s)
        _assert_close(middle, _reference_rhs(L.dense(single), L.mask, g, f_s), TOL_SINGLE,
                      "single-precision f_inner")
        _assert_close(cond.recover(u_s), _reference_recover(L.mask, g, u_s), TOL_SINGLE,
                      "recover(u-f32)")

        _, last = cond(L.matrix(double), f_d)
        _assert_close(last, ref_d, TOL_DOUBLE, "double-precision f_inner after the single-precision call")
        assert torch.equal(last, first), "the same double-precision call gives other bits the second time"

        _assert_close(cond.condense_rhs(f_d), ref_d, TOL_DOUBLE, "condense_rhs(f64)")
        _assert_close(cond.recover(u_d), _reference_recover(L.mask, g, u_d), TOL_DOUBLE, "recover(u-f64)")

    def test_double_precision_after_a_single_precision_rhs(self):
        """All real: values, matrix and ``K_io`` in float64, then
        ``condense_rhs`` with a float32 right-hand side (float64 result, the
        precision of ``K_io``, accurate to double precision since float32
        numbers are float64 numbers), then float64 ``condense_rhs``,
        ``recover`` and ``__call__``, all accurate to double precision.

        Catches the old all-real path of ``condense_rhs``, which cast the
        stored values to the dtype of ``rhs``, truncating them for that call
        and every later one. (The complex path already followed ``K_io`` on
        the base branch, so only real data is relevant here.)
        """
        L    = _Layout(seed=11)
        g    = _values(N_OUTER, F64, seed=111)
        _assert_not_single(g, "Dirichlet values")
        cond = Condenser(L.mask, g)
        K    = L.matrix(F64)
        f_d  = _values(N_DOF, F64, seed=112)
        f_s  = _values(N_DOF, F32, seed=113)
        u_d  = _values(N_INNER, F64, seed=114)
        cond(K, f_d)

        mixed = cond.condense_rhs(f_s)
        assert mixed.dtype == F64, f"condensed rhs is {mixed.dtype}"
        _assert_close(mixed, _reference_rhs(L.dense(F64), L.mask, g, f_s), TOL_DOUBLE,
                      "condense_rhs(f32) with a float64 K_io")
        _assert_close(cond.condense_rhs(f_d), _reference_rhs(L.dense(F64), L.mask, g, f_d), TOL_DOUBLE,
                      "condense_rhs(f64) after condense_rhs(f32)")
        _assert_close(cond.recover(u_d), _reference_recover(L.mask, g, u_d), TOL_DOUBLE,
                      "recover(u-f64) after condense_rhs(f32)")
        _, f_inner = cond(K, f_d)
        _assert_close(f_inner, _reference_rhs(L.dense(F64), L.mask, g, f_d), TOL_DOUBLE,
                      "__call__ after condense_rhs(f32)")

    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_manufactured_solution_after_a_single_precision_call(self, g_dtype):
        """End to end: a double-precision solution ``u_true`` (complex for
        complex values), ``f = K u_true`` with the float64 matrix, its boundary
        values prescribed; one ``__call__`` with the float32 matrix of the
        same layout, then the float64 ``__call__``, a dense solve of the
        condensed system and ``recover`` give ``u_true`` to double precision.

        Catches the truncated boundary values of the single-precision call
        reaching the double-precision solve and the recovered solution.
        """
        L      = _Layout(seed=12)
        u_true = _values(N_DOF, g_dtype, seed=121)
        _assert_not_single(u_true[L.mask], "Dirichlet values")
        f      = L.dense(F64).to(g_dtype) @ u_true
        cond   = Condenser(L.mask, u_true[L.mask])

        cond(L.matrix(F32), f.to(F32 if g_dtype == F64 else C64))
        K_inner, f_inner = cond(L.matrix(F64), f)
        u_inner = torch.linalg.solve(K_inner.to_dense().to(f_inner.dtype), f_inner)
        u       = cond.recover(u_inner)

        assert u.dtype == g_dtype, f"recovered solution is {u.dtype}"
        _assert_close(u, u_true, SOLVE_TOL_DOUBLE, "recovered solution")


# --------------------------------------------------------------------------- #
# 6. Autograd                                                                 #
# --------------------------------------------------------------------------- #

# Branches of the differentiable double-precision calls:
# name -> (matrix, Dirichlet values, rhs of __call__ / condense_rhs, u of recover).
GRAD_BRANCHES = {
    "K-f64_values-f64":          (F64,  F64,  F64,  F64),    # all real
    "K-f64_values-c128":         (F64,  C128, F64,  F64),    # real matrix on both parts of the values
    "K-c128_values-f64":         (C128, F64,  F64,  C128),   # complex matrix, real values
    "K-c128_values-c128":        (C128, C128, C128, C128),   # complex matrix, complex values
    "K-f64_values-f64_rhs-c128": (F64,  F64,  C128, C128),   # real data, complex right-hand side
}

GRAD_METHODS = ("__call__", "condense_rhs", "recover")

NO_GRAD_CASES = [
    pytest.param(method, branch, single, via, id=f"{method}_{branch}_no-grad-K-{NAME[single]}_{via}")
    for method in GRAD_METHODS
    for branch in GRAD_BRANCHES
    for single in (F32, C64)
    for via in ("init-boundary", "update-boundary", "init-full")
]


def _differentiable_call(cond, layout, method, mat, rhs, u, g_ref):
    """Run ``method`` (``condense_rhs`` uses the ``K_io`` cached by an earlier
    ``__call__`` of the matrix ``mat``) and return its result with the dense
    reference built on the leaf ``g_ref``."""
    if method == "__call__":
        out       = cond(layout.matrix(mat), rhs)[1]
        reference = _reference_rhs(layout.dense(mat), layout.mask, g_ref, rhs)
    elif method == "condense_rhs":
        out       = cond.condense_rhs(rhs)
        reference = _reference_rhs(layout.dense(mat), layout.mask, g_ref, rhs)
    else:
        out       = cond.recover(u)
        reference = _reference_recover(layout.mask, g_ref, u)
    return out, reference


def _check_gradient_across_devices_and_precisions(matrix_device, other_device, g_dtype, single, method):
    """Double-precision values that require grad on ``other_device``; a call
    with the single-precision matrix on ``matrix_device`` under
    ``torch.no_grad()``; then a differentiable call with the double-precision
    matrix (``rhs`` or ``u`` on ``other_device``): the gradient with respect to
    the values matches the dense reference."""
    L      = _Layout(seed=23)
    double = DOUBLE_OF[single]
    g_data = _values(N_OUTER, g_dtype, seed=231)
    f_s    = _values(N_DOF, REAL_OF[single], seed=232)
    f_d    = _values(N_DOF, F64, seed=233)
    u_d    = _values(N_INNER, F64, seed=234)

    g    = _leaf(g_data.to(other_device))
    cond = Condenser(L.mask.to(matrix_device), g)
    with torch.no_grad():
        cond(L.matrix(single, matrix_device), f_s.to(matrix_device))
        if method == "condense_rhs":
            cond(L.matrix(double, matrix_device), f_d.to(matrix_device))

    g_ref = _leaf(g_data)
    if method == "__call__":
        out       = cond(L.matrix(double, matrix_device), f_d.to(other_device))[1]
        reference = _reference_rhs(L.dense(double), L.mask, g_ref, f_d)
    elif method == "condense_rhs":
        out       = cond.condense_rhs(f_d.to(other_device))
        reference = _reference_rhs(L.dense(double), L.mask, g_ref, f_d)
    else:
        out       = cond.recover(u_d.to(other_device))
        reference = _reference_recover(L.mask, g_ref, u_d)
    _assert_gradient(out, reference, g, g_ref, GRAD_TOL_DOUBLE,
                     f"{method} with the values on {other_device}, the matrix on {matrix_device}, "
                     f"after a no_grad call with K-{NAME[single]}", seed=235)


class TestAutograd:

    @pytest.mark.parametrize("method, branch, single, via", NO_GRAD_CASES)
    def test_gradient_after_a_no_grad_call(self, method, branch, single, via):
        """``with torch.no_grad(): cond(K_single, f)``, with values that
        require grad, then a differentiable double-precision ``__call__``,
        ``condense_rhs`` (after a ``__call__`` of the double matrix, also
        without grad) or ``recover``, through every branch: real matrix with
        real or complex values, complex matrix with real or complex values,
        real matrix and values with a complex right-hand side. The result
        depends on the values and the gradient of a loss of it matches the
        gradient of the dense reference formula.

        Catches the old replacement of the stored values by a cast copy made
        without a graph, after which no later call reached the user's tensor,
        in any of the branches (a fix that keeps the graph on the real path
        only, for instance).
        """
        mat, g_dtype, rhs_dtype, u_dtype = GRAD_BRANCHES[branch]
        L      = _Layout(seed=13)
        g_data = _values(N_OUTER, g_dtype, seed=131)
        f_s    = _values(N_DOF, REAL_OF[single], seed=132)
        f_d    = _values(N_DOF, rhs_dtype, seed=133)
        u_d    = _values(N_INNER, u_dtype, seed=134)

        g    = _leaf(g_data)
        cond = _make_condenser(L, g, via)
        with torch.no_grad():
            cond(L.matrix(single), f_s)
            if method == "condense_rhs":
                cond(L.matrix(mat), f_d)       # caches a double-precision K_io, still without a graph

        g_ref = _leaf(g_data)
        out, reference = _differentiable_call(cond, L, method, mat, f_d, u_d, g_ref)
        _assert_gradient(out, reference, g, g_ref, GRAD_TOL_DOUBLE,
                         f"{method} ({branch}) after a call under torch.no_grad()", seed=135)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("single", (F32, C64), ids=NAME.get)
    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_gradient_across_devices_and_precisions_cpu(self, g_dtype, single, method):
        """Shared body of the next test, on the CPU only (so only the
        precision differs there).

        Catches a graph cut by a mixed-precision ``no_grad`` call without a
        GPU.
        """
        _check_gradient_across_devices_and_precisions("cpu", "cpu", g_dtype, single, method)

    @needs_cuda
    @pytest.mark.parametrize("matrix_device, other_device", [
        pytest.param("cuda", "cpu", id="matrix-cuda_values-cpu"),
        pytest.param("cpu", "cuda", id="matrix-cpu_values-cuda"),
    ])
    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("single", (F32, C64), ids=NAME.get)
    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_gradient_across_devices_and_precisions_cuda(self, matrix_device, other_device,
                                                         g_dtype, single, method):
        """Double-precision values that require grad on one device, the
        matrix on the other: a ``no_grad`` call with the single-precision
        matrix, then a differentiable ``__call__``, ``condense_rhs`` or
        ``recover`` in double precision with ``rhs`` / ``u`` on the device of
        the values. The gradient reaches the values on their device and
        matches the dense reference.

        Catches a cast or a move that cuts the graph when the dtype and the
        device differ at once, and the old replacement of the stored values.
        """
        _check_gradient_across_devices_and_precisions(matrix_device, other_device, g_dtype, single, method)

    @pytest.mark.parametrize("g_dtype, rhs_dtype", [(F64, F32), (F32, F64)], ids=NAME.get)
    def test_gradient_after_a_no_grad_condense_rhs(self, g_dtype, rhs_dtype):
        """All real: values that require grad and a matrix of their precision;
        ``with torch.no_grad(): cond.condense_rhs(rhs)`` with ``rhs`` in the
        other precision; then differentiable ``condense_rhs``, ``recover`` and
        ``__call__`` in the precision of the values, each with the gradient of
        the dense reference.

        Catches the old all-real path of ``condense_rhs`` replacing the stored
        values by a copy in the dtype of ``rhs`` made without a graph.
        """
        L      = _Layout(seed=14)
        K      = L.matrix(g_dtype)
        tol    = TOL_SINGLE if IS_SINGLE[g_dtype] else GRAD_TOL_DOUBLE
        g_data = _values(N_OUTER, g_dtype, seed=141)
        f      = _values(N_DOF, g_dtype, seed=142)
        u_in   = _values(N_INNER, g_dtype, seed=143)

        g    = _leaf(g_data)
        cond = Condenser(L.mask, g)
        with torch.no_grad():
            cond(K, f)
            cond.condense_rhs(_values(N_DOF, rhs_dtype, seed=144))

        for name in ("condense_rhs", "recover", "__call__"):
            g_ref = _leaf(g_data)
            if name == "condense_rhs":
                out, reference = cond.condense_rhs(f), _reference_rhs(L.dense(g_dtype), L.mask, g_ref, f)
            elif name == "recover":
                out, reference = cond.recover(u_in), _reference_recover(L.mask, g_ref, u_in)
            else:
                out, reference = cond(K, f)[1], _reference_rhs(L.dense(g_dtype), L.mask, g_ref, f)
            _assert_gradient(out, reference, g, g_ref, tol,
                             f"{name} after condense_rhs under torch.no_grad()", seed=145)

    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_gradients_through_calls_of_both_precisions(self, g_dtype):
        """No ``no_grad``: double-precision values that require grad, then
        ``__call__`` with the float32 and the float64 matrix, ``condense_rhs``
        of a float32 and a float64 right-hand side, ``recover`` of a float32
        and a float64 solution. The gradient of each result with respect to
        the values matches the dense reference, to the tolerance of the
        precision of that call.

        Catches a local copy that is detached (``.detach()``, ``.data``) or
        rebuilt without a graph, and the truncation of the base branch, which
        shows in the float64 results after the float32 call.
        """
        L      = _Layout(seed=15)
        g_data = _values(N_OUTER, g_dtype, seed=151)
        g      = _leaf(g_data)
        cond   = Condenser(L.mask, g)
        f_s, f_d = _values(N_DOF, F32, seed=152), _values(N_DOF, F64, seed=153)
        u_s, u_d = _values(N_INNER, F32, seed=154), _values(N_INNER, F64, seed=155)

        def call(mat, f):
            return lambda: cond(L.matrix(mat), f)[1], \
                   lambda g_ref: _reference_rhs(L.dense(mat), L.mask, g_ref, f)

        steps = [
            ("cond(K-f32)",          *call(F32, f_s), TOL_SINGLE),
            ("condense_rhs(f32) with K_io-f32",
             lambda: cond.condense_rhs(f_s),
             lambda g_ref: _reference_rhs(L.dense(F32), L.mask, g_ref, f_s), TOL_SINGLE),
            ("recover(u-f32)",
             lambda: cond.recover(u_s),
             lambda g_ref: _reference_recover(L.mask, g_ref, u_s), TOL_SINGLE),
            ("cond(K-f64)",          *call(F64, f_d), GRAD_TOL_DOUBLE),
            ("condense_rhs(f64) with K_io-f64",
             lambda: cond.condense_rhs(f_d),
             lambda g_ref: _reference_rhs(L.dense(F64), L.mask, g_ref, f_d), GRAD_TOL_DOUBLE),
            ("recover(u-f64)",
             lambda: cond.recover(u_d),
             lambda g_ref: _reference_recover(L.mask, g_ref, u_d), GRAD_TOL_DOUBLE),
        ]
        for k, (name, run, reference, tol) in enumerate(steps):
            g_ref = _leaf(g_data)
            _assert_gradient(run(), reference(g_ref), g, g_ref, tol, name, seed=156 + k)


# --------------------------------------------------------------------------- #
# 7. A boundary-length tensor of the user stays aliased                       #
# --------------------------------------------------------------------------- #

def _update_in_place(g, how, seed):
    """Change ``g`` in place by an amount of order one."""
    with torch.no_grad():
        if how == "copy_":
            g.copy_(_values(N_OUTER, g.dtype, seed).to(g.device))
        else:
            g.mul_(-2.0)


def _check_calls_use(cond, layout, g_now, g_dtype, matrices, what, seed):
    """``__call__``, ``condense_rhs`` and ``recover`` with each matrix dtype in
    ``matrices`` use the values ``g_now``."""
    for k, mat in enumerate(matrices):
        tol  = _tol(mat, g_dtype)
        f    = _values(N_DOF, mat, seed + 3 * k)
        f2   = _values(N_DOF, mat, seed + 3 * k + 1)
        u_in = _values(N_INNER, mat, seed + 3 * k + 2)

        _, f_inner = cond(layout.matrix(mat), f)
        _assert_close(f_inner, _reference_rhs(layout.dense(mat), layout.mask, g_now, f), tol,
                      f"{what}: cond(K-{NAME[mat]})")
        _assert_close(cond.condense_rhs(f2), _reference_rhs(layout.dense(mat), layout.mask, g_now, f2), tol,
                      f"{what}: condense_rhs with K_io-{NAME[mat]}")
        _assert_close(cond.recover(u_in), _reference_recover(layout.mask, g_now, u_in), tol,
                      f"{what}: recover(u-{NAME[mat]})")


class TestAliasing:

    @pytest.mark.parametrize("how", ("copy_", "mul_"))
    @pytest.mark.parametrize("via", ("init-boundary", "update-boundary"))
    @pytest.mark.parametrize("g_dtype", ALL_DTYPES, ids=NAME.get)
    def test_in_place_update_after_a_cross_precision_call(self, g_dtype, via, how):
        """Boundary-length values of the user (constructor or
        ``update_dirichlet``), a ``__call__`` with a matrix of the other
        precision, then two rounds of in-place updates of the user's tensor:
        after each, ``__call__``, ``condense_rhs`` and ``recover`` with the
        matrix of either precision use the new values.

        Catches the old replacement of the stored values by a cast copy in the
        first cross-precision call, after which updates of the user's tensor
        were silently ignored.
        """
        L     = _Layout(seed=16)
        g     = _values(N_OUTER, g_dtype, seed=161)
        cond  = _make_condenser(L, g, via)
        assert cond.dirichlet_value is g
        same  = REAL_OF[g_dtype]
        other = REAL_OF[OTHER_PRECISION[g_dtype]]

        cond(L.matrix(other), _values(N_DOF, other, seed=162))
        for round_ in range(2):
            before = g.detach().clone()
            _update_in_place(g, how, seed=163 + round_)
            assert (g - before).abs().max().item() > 0.1, "fixture: the update is too small to see"
            _check_calls_use(cond, L, g.detach().clone(), g_dtype, (same, other),
                             f"after {how} number {round_ + 1}", seed=170 + 10 * round_)

    @pytest.mark.parametrize("g_dtype", (F32, F64), ids=NAME.get)
    def test_in_place_update_after_a_cross_precision_condense_rhs(self, g_dtype):
        """All real: a ``__call__`` in the precision of the values, then
        ``condense_rhs`` with a right-hand side of the other precision, then
        ``g.copy_(...)``: the later calls use the new values.

        Catches the old all-real path of ``condense_rhs``, which replaced the
        stored values by a copy in the dtype of ``rhs``. (The complex path
        kept the tensor when ``K_io`` had the precision of the values.)
        """
        L    = _Layout(seed=17)
        g    = _values(N_OUTER, g_dtype, seed=171)
        cond = Condenser(L.mask, g)
        cond(L.matrix(g_dtype), _values(N_DOF, g_dtype, seed=172))
        cond.condense_rhs(_values(N_DOF, OTHER_PRECISION[g_dtype], seed=173))

        _update_in_place(g, "copy_", seed=174)
        _check_calls_use(cond, L, g.detach().clone(), g_dtype, (g_dtype, OTHER_PRECISION[g_dtype]),
                         "after copy_", seed=175)

    @pytest.mark.parametrize("g_dtype", (F64, C128), ids=NAME.get)
    def test_optimiser_step_reaches_later_calls(self, g_dtype):
        """Values that are an optimisation variable: two rounds of a loss of a
        float32 ``__call__`` (cross precision, differentiable), ``backward``
        and an SGD step on the leaf; after each step the float64 ``__call__``,
        ``condense_rhs`` and ``recover`` use the updated values, to double
        precision.

        Catches the stored values being a copy made by the first
        cross-precision call, which the optimiser never updates (the user's
        leaf moves, the condenser keeps the old values).
        """
        L    = _Layout(seed=18)
        g    = _values(N_OUTER, g_dtype, seed=181).requires_grad_(True)
        cond = Condenser(L.mask, g)
        opt  = torch.optim.SGD([g], lr=0.05)
        f_s  = _values(N_DOF, F32, seed=182)
        f_d  = _values(N_DOF, F64, seed=183)
        u_d  = _values(N_INNER, F64, seed=184)

        for step in range(2):
            opt.zero_grad()
            _, f_inner = cond(L.matrix(F32), f_s)
            _coupled_loss(f_inner, seed=185).backward()
            assert g.grad is not None and g.grad.abs().max().item() > 0, \
                "no gradient reached the values through the float32 call"
            before = g.detach().clone()
            opt.step()
            assert not torch.equal(g.detach(), before), "fixture: the optimiser step did not change the values"

            g_now = g.detach().clone()
            what  = f"after optimiser step {step + 1}"
            with torch.no_grad():
                _, f_inner = cond(L.matrix(F64), f_d)
                _assert_close(f_inner, _reference_rhs(L.dense(F64), L.mask, g_now, f_d), TOL_DOUBLE,
                              f"{what}: cond(K-f64)")
                _assert_close(cond.condense_rhs(f_d), _reference_rhs(L.dense(F64), L.mask, g_now, f_d),
                              TOL_DOUBLE, f"{what}: condense_rhs(f64)")
                _assert_close(cond.recover(u_d), _reference_recover(L.mask, g_now, u_d), TOL_DOUBLE,
                              f"{what}: recover(u-f64)")


# --------------------------------------------------------------------------- #
# 8. K_inner and the layout are untouched                                     #
# --------------------------------------------------------------------------- #

class TestInnerMatrixAndLayout:
    """Unchanged by the fix; these pass on the base branch too. They guard a
    fix that rebuilds, clones or casts the cached index tensors while it
    reorganises the casts."""

    @pytest.mark.parametrize("g_dtype", ALL_DTYPES, ids=NAME.get)
    def test_inner_matrix_index_tensors_and_signature(self, g_dtype):
        """Values of one dtype, matrices of every dtype in turn (same layout),
        each followed by ``condense_rhs`` and ``recover`` of the other
        precision: every ``K_inner`` is exactly the dense inner block in the
        dtype of its matrix, is built on the cached ``inner_row`` /
        ``inner_col`` and carries the signature of the first one; the cached
        index buffers and the condenser's ``layout_signature`` never change;
        a downstream condenser that cached the first ``K_inner`` accepts all
        of them.

        Catches a ``K_inner`` cast with the data, and index tensors that are
        rebuilt, cloned or modified (a new signature trips the layout
        assertion of every cache downstream).
        """
        L    = _Layout(seed=19)
        cond = Condenser(L.mask, _values(N_OUTER, g_dtype, seed=191))

        first, _  = cond(L.matrix(F64), _values(N_DOF, F64, seed=192))
        signature = first.layout_signature
        names     = ("inner_row", "inner_col", "ou2in_row", "ou2in_col",
                     "is_inner_edge", "is_ou2in_edge", "is_inner_dof", "is_outer_dof")
        buffers   = {name: getattr(cond, name) for name in names}
        versions  = {name: buffer._version for name, buffer in buffers.items()}
        cached    = cond.layout_signature

        downstream_mask     = torch.zeros(N_INNER, dtype=torch.bool)
        downstream_mask[:2] = True
        downstream          = Condenser(downstream_mask)
        downstream(first, torch.zeros(N_INNER, dtype=F64))

        for step, mat in enumerate((F32, C64, C128, F64, F32)):
            rhs_dtype = OTHER_PRECISION[COMPLEX_OF[mat] if step % 2 else REAL_OF[mat]]
            K_inner, _ = cond(L.matrix(mat), _values(N_DOF, rhs_dtype, seed=193 + step))
            cond.condense_rhs(_values(N_DOF, OTHER_PRECISION[mat], seed=194 + step))
            cond.recover(_values(N_INNER, OTHER_PRECISION[mat], seed=195 + step))

            what = f"K_inner of cond(K-{NAME[mat]})"
            assert isinstance(K_inner, SparseMatrix)
            assert K_inner.edata.dtype == mat, f"{what} is {K_inner.edata.dtype}"
            assert torch.equal(K_inner.to_dense(), L.inner_block(mat)), f"{what}: values differ"
            assert K_inner.row is cond.inner_row and K_inner.col is cond.inner_col, \
                f"{what}: not built on the cached index tensors"
            assert K_inner.layout_signature == signature, f"{what}: the layout signature changed"
            for name, buffer in buffers.items():
                assert getattr(cond, name) is buffer, f"after cond(K-{NAME[mat]}): {name} was replaced"
                assert buffer._version == versions[name], f"after cond(K-{NAME[mat]}): {name} was modified"
            assert cond.layout_signature == cached
            downstream(K_inner, torch.zeros(N_INNER, dtype=mat))        # must not assert


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
