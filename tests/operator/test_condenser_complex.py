"""Complex Dirichlet values and right-hand sides in :class:`Condenser`.

The condensed system is :math:`K_{ii} u_i = f_i - K_{io} u_o`. These tests pin
the dtype rule of the condensation and the values it returns when the matrix,
the prescribed boundary values and the right-hand side do not all share one
dtype:

* precision (single / double) follows the matrix;
* the result is complex as soon as one operand is complex, so a real matrix
  with complex boundary values or a complex right-hand side gives a complex
  condensed right-hand side, and no imaginary part is dropped;
* the stored boundary values are never cast from complex to real, so
  ``recover`` writes the true complex values back;
* all-real input keeps its dtypes and emits no warning.

Every reference value is computed here with dense linear algebra (a dense
matrix built in the test, explicit block extraction with the Dirichlet mask,
everything promoted to ``complex128``), never with the ``Condenser`` itself.
"""

import contextlib
import warnings

import pytest
import torch

from tensormesh import Mesh, Condenser
from tensormesh.sparse import SparseMatrix
from tensormesh.assemble import LaplaceElementAssembler


F32, F64, C64, C128 = torch.float32, torch.float64, torch.complex64, torch.complex128

ALL_DTYPES      = [F32, F64, C64, C128]
REAL_DTYPES     = [F32, F64]
COMPLEX_DTYPES  = [C64, C128]
NAME            = {F32: "f32", F64: "f64", C64: "c64", C128: "c128"}
REAL_OF         = {F32: F32, F64: F64, C64: F32,  C128: F64}
COMPLEX_OF      = {F32: C64, F64: C128, C64: C64, C128: C128}
OTHER_PRECISION = {F32: F64, F64: F32, C64: C128, C128: C64}
IS_SINGLE       = {F32: True, F64: False, C64: True, C128: False}

N_DOF   = 14
OUTER   = [0, 3, 4, 9, 13]                 # scattered, so local numbering matters
N_OUTER = len(OUTER)
N_INNER = N_DOF - N_OUTER

# Quantities that are only selected / added once.
TOL_SINGLE, TOL_DOUBLE             = 1e-4, 1e-11
# Quantities that went through a dense solve of the inner system.
SOLVE_TOL_SINGLE, SOLVE_TOL_DOUBLE = 1e-3, 1e-9


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _values(shape, dtype, seed):
    """Deterministic values whose real (and imaginary) parts lie in ±[0.5, 1.5].

    Nothing is close to zero, so a discarded imaginary part is an O(1) error
    and cannot hide below a tolerance.
    """
    gen = torch.Generator().manual_seed(seed)

    def part():
        magnitude = 0.5 + torch.rand(shape, generator=gen, dtype=F64)
        sign      = (torch.rand(shape, generator=gen, dtype=F64) < 0.5).to(F64) * 2 - 1
        return magnitude * sign

    real = part()
    if dtype.is_complex:
        return torch.complex(real, part()).to(dtype)
    return real.to(dtype)


class _System:
    """Random non-symmetric sparse matrix with inner / boundary coupling.

    ``dense`` is the matrix as a dense tensor and the source of every
    reference value; ``K`` is the :class:`SparseMatrix` built from its
    non-zeros. Each inner row is coupled to at least one Dirichlet DOF, the
    matrix is strictly diagonally dominant (so ``K_ii`` is well conditioned),
    and it is not symmetric (so ``K_io`` cannot be confused with ``K_oi^T``).
    """

    def __init__(self, dtype, seed=0):
        gen  = torch.Generator().manual_seed(100 + seed)
        mask = torch.zeros(N_DOF, dtype=torch.bool)
        mask[OUTER] = True

        pattern = torch.rand(N_DOF, N_DOF, generator=gen) < 0.35
        for k, i in enumerate((~mask).nonzero().flatten().tolist()):
            pattern[i, OUTER[k % N_OUTER]] = True
        pattern |= torch.eye(N_DOF, dtype=torch.bool)

        values = _values((N_DOF, N_DOF), dtype, seed=200 + seed)
        dense  = torch.where(pattern, values, torch.zeros_like(values))
        shift  = (3.0 * N_DOF + 4.0j) if dtype.is_complex else 3.0 * N_DOF
        dense  = dense + shift * torch.eye(N_DOF, dtype=dtype)

        row, col    = pattern.nonzero(as_tuple=True)
        self.dtype  = dtype
        self.mask   = mask
        self.dense  = dense
        self.row    = row
        self.col    = col
        self.values = dense[row, col]
        self.K      = SparseMatrix(self.values, row, col, (N_DOF, N_DOF))


def _operand_dtype(matrix_dtype, is_complex, cross_precision):
    """Dtype of a boundary-value / rhs operand relative to the matrix."""
    base = OTHER_PRECISION[matrix_dtype] if cross_precision else matrix_dtype
    return COMPLEX_OF[base] if is_complex else REAL_OF[base]


def _expected_dtype(matrix_dtype, *operand_dtypes):
    """The dtype rule: precision of the matrix, complex if anything is complex."""
    if any(d is not None and d.is_complex for d in operand_dtypes):
        return COMPLEX_OF[matrix_dtype]
    return matrix_dtype


def _tol(*dtypes, solve=False):
    """Single-precision tolerance as soon as one operand is single precision."""
    single = any(d is not None and IS_SINGLE[d] for d in dtypes)
    if solve:
        return SOLVE_TOL_SINGLE if single else SOLVE_TOL_DOUBLE
    return TOL_SINGLE if single else TOL_DOUBLE


def _reference_rhs(dense, mask, boundary_values, rhs):
    """``f_i - K_io u_o`` from dense blocks, in complex128."""
    K_io   = dense.to(C128)[~mask][:, mask]
    f      = torch.zeros(N_DOF, dtype=C128) if rhs is None else rhs.to(C128)
    f_i    = f[~mask]
    K_io_g = K_io @ boundary_values.to(C128)
    return f_i - K_io_g.reshape([-1] + [1] * (f_i.dim() - 1))


def _assert_close(actual, expected, tol, what):
    assert tuple(actual.shape) == tuple(expected.shape), \
        f"{what}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    a, e  = actual.detach().cpu().to(C128), expected.detach().cpu().to(C128)
    err   = (a - e).abs().max().item()
    scale = max(1.0, e.abs().max().item())
    assert err <= tol * scale, \
        f"{what}: max abs error {err:.3e} exceeds {tol:.0e} * {scale:.3g} " \
        f"(max abs error of the imaginary part {(a.imag - e.imag).abs().max().item():.3e})"


def _dense_solve(K_inner, f_inner):
    """Solve the condensed system with dense linear algebra."""
    A     = K_inner.to_dense()
    dtype = torch.promote_types(A.dtype, f_inner.dtype)
    return torch.linalg.solve(A.to(dtype), f_inner.to(dtype))


def _full_vector(mask, boundary_values, seed):
    """Length-``n_dof`` vector equal to ``boundary_values`` on the mask and to
    unrelated non-zero numbers elsewhere (those must be ignored)."""
    full = _values(N_DOF, boundary_values.dtype, seed)
    full[mask] = boundary_values
    return full


@contextlib.contextmanager
def _warn_always():
    """PyTorch emits most of its warnings once per process. Force them on, so
    that a warning already triggered by an earlier test cannot stay hidden."""
    previous = torch.is_warn_always_enabled()
    torch.set_warn_always(True)
    try:
        yield
    finally:
        torch.set_warn_always(previous)


@contextlib.contextmanager
def _warnings_as_errors(message=None):
    """Turn every warning (or those matching ``message``) into an exception.

    Only ``Condenser`` calls go inside: the dense solves of the tests stay
    outside, so that the check is about the condenser alone."""
    with _warn_always(), warnings.catch_warnings():
        if message is None:
            warnings.simplefilter("error")
        else:
            warnings.filterwarnings("error", message=message)
        yield


# --------------------------------------------------------------------------- #
# The fixture itself                                                          #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
def test_fixture_couples_inner_and_boundary_dofs(mat):
    """Guards the tests below against a fixture that cannot see the bug: the
    sparse matrix is the dense reference, every inner row has an entry in
    ``K_io``, and complex data has an imaginary part of order one."""
    s = _System(mat)
    assert s.K.edata.dtype == mat
    assert torch.equal(s.K.to_dense(), s.dense)

    K_io = s.dense[~s.mask][:, s.mask]
    assert tuple(K_io.shape) == (N_INNER, N_OUTER)
    assert bool((K_io != 0).any(dim=1).all()), "an inner row has no coupling to the boundary"
    assert bool((K_io != 0).any(dim=0).all()), "a boundary column has no coupling to the interior"
    # Not symmetric: K_io and K_oi^T differ.
    assert not torch.equal(K_io, s.dense[s.mask][:, ~s.mask].T)

    g = _values(N_OUTER, COMPLEX_OF[mat], seed=11)
    assert g.imag.abs().min().item() >= 0.5
    assert (K_io.to(C128) @ g.to(C128)).imag.abs().max().item() > 0.1


# --------------------------------------------------------------------------- #
# __call__                                                                    #
# --------------------------------------------------------------------------- #

RHS_KINDS = ("none", "real", "complex", "real-2d", "complex-2d")


def _make_rhs(kind, matrix_dtype, cross_precision, seed):
    if kind == "none":
        return None
    shape = (N_DOF, 3) if kind.endswith("-2d") else (N_DOF,)
    dtype = _operand_dtype(matrix_dtype, kind.startswith("complex"), cross_precision)
    return _values(shape, dtype, seed)


CALL_CASES = [
    pytest.param(
        mat, bc_complex, rhs_kind, cross,
        id=f"K-{NAME[mat]}_bc-{'complex' if bc_complex else 'real'}"
           f"_rhs-{rhs_kind}_{'other' if cross else 'same'}-precision",
    )
    for mat in ALL_DTYPES
    for bc_complex in (False, True)
    for rhs_kind in RHS_KINDS
    for cross in (False, True)
]

# (matrix, Dirichlet values, rhs, expected f_inner), written out by hand so
# that this table does not depend on ``_expected_dtype``.
DTYPE_RULE_EXAMPLES = [
    # all real: the dtype of the matrix
    (F32, F32,  F32,  F32),
    (F64, F64,  F64,  F64),
    (F32, F64,  F64,  F32),
    (F64, F32,  None, F64),
    (F64, F32,  F32,  F64),
    # real matrix, complex boundary values
    (F32, C64,  F32,  C64),
    (F32, C128, F64,  C64),
    (F32, C128, None, C64),
    (F64, C128, F64,  C128),
    (F64, C64,  F32,  C128),
    (F64, C64,  None, C128),
    # real matrix, complex right-hand side
    (F32, F32,  C64,  C64),
    (F32, F64,  C128, C64),
    (F64, F64,  C128, C128),
    (F64, F32,  C64,  C128),
    # real matrix, both complex, mixed precision
    (F32, C128, C64,  C64),
    (F64, C64,  C128, C128),
    # complex matrix: always the dtype of the matrix
    (C64,  F32,  F32,  C64),
    (C64,  F64,  None, C64),
    (C64,  C128, C128, C64),
    (C64,  F64,  C128, C64),
    (C128, F64,  F64,  C128),
    (C128, C64,  F32,  C128),
    (C128, F32,  C64,  C128),
    (C128, F32,  None, C128),
]


class TestCall:
    """``K_inner, f_inner = condenser(K, rhs)``."""

    @pytest.mark.parametrize("mat, bc_complex, rhs_kind, cross", CALL_CASES)
    def test_rhs_dtype_and_value(self, mat, bc_complex, rhs_kind, cross):
        """Every real / complex combination of matrix, boundary values and
        right-hand side (absent, vector, ``[n_dof, m]``), with the operands in
        the precision of the matrix or in the other one.

        Catches: a real matrix forcing ``f_inner`` to be real (imaginary part
        of ``K_io u_o`` or of ``f`` dropped), the precision following an
        operand instead of the matrix, a wrong sign or a transposed coupling
        block, a correction that does not broadcast over trailing dimensions,
        and ``rhs=None`` not meaning zero.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, cross), seed=11)
        rhs  = _make_rhs(rhs_kind, mat, cross, seed=12)
        cond = Condenser(s.mask, g)

        _, f_inner = cond(s.K, rhs)

        rhs_dtype = None if rhs is None else rhs.dtype
        reference = _reference_rhs(s.dense, s.mask, g, rhs)
        if bc_complex:
            # the case can only pass if the imaginary part survives
            assert reference.imag.abs().max().item() > 0.1

        expected = _expected_dtype(mat, g.dtype, rhs_dtype)
        assert f_inner.dtype == expected, f"f_inner is {f_inner.dtype}, expected {expected}"
        _assert_close(f_inner, reference, _tol(mat, g.dtype, rhs_dtype), "f_inner")

    @pytest.mark.parametrize(
        "mat, bc, rhs, expected", DTYPE_RULE_EXAMPLES,
        ids=[f"K-{NAME[m]}_bc-{NAME[b]}_rhs-{NAME.get(r, 'none')}_gives-{NAME[e]}"
             for m, b, r, e in DTYPE_RULE_EXAMPLES],
    )
    def test_dtype_rule_examples(self, mat, bc, rhs, expected):
        """The dtype rule on a hand-written table, including boundary values
        and right-hand side of different precision and complexness.

        Catches the same defects as above without relying on the rule being
        re-implemented correctly in this file.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, bc, seed=13)
        f    = None if rhs is None else _values(N_DOF, rhs, seed=14)
        cond = Condenser(s.mask, g)

        K_inner, f_inner = cond(s.K, f)

        assert K_inner.edata.dtype == mat
        assert f_inner.dtype == expected, f"f_inner is {f_inner.dtype}, expected {expected}"
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, f), _tol(mat, bc, rhs), "f_inner")

    @pytest.mark.parametrize("rhs_complex", (False, True), ids=("rhs-real", "rhs-complex"))
    @pytest.mark.parametrize("bc_complex", (False, True), ids=("bc-real", "bc-complex"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_inner_matrix_is_unchanged(self, mat, bc_complex, rhs_complex):
        """``K_inner`` keeps the dtype of the matrix and is exactly the dense
        inner block, whatever the dtype of the data.

        Catches a fix that promotes the condensed matrix to complex (or
        touches its values) when only the data is complex.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, False), seed=15)
        rhs  = _values(N_DOF, _operand_dtype(mat, rhs_complex, False), seed=16)
        cond = Condenser(s.mask, g)

        K_inner, _ = cond(s.K, rhs)

        assert isinstance(K_inner, SparseMatrix)
        assert tuple(K_inner.shape) == (N_INNER, N_INNER)
        assert K_inner.edata.dtype == mat
        assert torch.equal(K_inner.to_dense(), s.dense[~s.mask][:, ~s.mask])


# --------------------------------------------------------------------------- #
# The stored Dirichlet values are never cast from complex to real             #
# --------------------------------------------------------------------------- #

class TestStoredDirichletValues:

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_real_matrix_call_keeps_complex_values(self, mat):
        """After ``__call__`` with a real matrix, ``dirichlet_value`` is still
        complex and still holds the prescribed values.

        Catches the overwrite of the stored values by their real part.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, COMPLEX_OF[mat], seed=21)
        cond = Condenser(s.mask, g)

        cond(s.K, _values(N_DOF, mat, seed=22))

        stored = cond.dirichlet_value
        assert stored.is_complex(), f"stored Dirichlet values became {stored.dtype}"
        _assert_close(stored, g, _tol(mat), "stored Dirichlet values")

    @pytest.mark.parametrize("u_complex", (False, True), ids=("u-real", "u-complex"))
    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_recover_after_real_matrix_call_returns_complex_boundary(self, mat, u_complex):
        """After ``__call__`` with a real matrix, ``recover`` writes the complex
        boundary values, for a real and for a complex inner solution.

        Catches the truncated stored values reaching the recovered solution,
        and ``recover`` allocating a real result for a real inner solution.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, COMPLEX_OF[mat], seed=23)
        cond = Condenser(s.mask, g)
        cond(s.K, _values(N_DOF, mat, seed=24))

        u_inner = _values(N_INNER, COMPLEX_OF[mat] if u_complex else mat, seed=25)
        u       = cond.recover(u_inner)

        assert u.dtype == COMPLEX_OF[mat], f"recovered solution is {u.dtype}"
        assert tuple(u.shape) == (N_DOF,)
        _assert_close(u[s.mask], g, _tol(mat), "boundary entries")
        _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_second_call_uses_untruncated_values(self, mat):
        """Two consecutive ``__call__`` with a real matrix and real right-hand
        sides both use the complex boundary values.

        Catches state corrupted by the first call even if the first result
        happens to be computed before the truncation.
        """
        s      = _System(mat)
        g      = _values(N_OUTER, COMPLEX_OF[mat], seed=26)
        f1, f2 = _values(N_DOF, mat, seed=27), _values(N_DOF, mat, seed=28)
        cond   = Condenser(s.mask, g)

        _, first  = cond(s.K, f1)
        _, second = cond(s.K, f2)

        for name, f_inner, f in (("first", first, f1), ("second", second, f2)):
            assert f_inner.dtype == COMPLEX_OF[mat], f"{name} f_inner is {f_inner.dtype}"
            _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, f), _tol(mat), f"{name} f_inner")

    @pytest.mark.parametrize("mat", COMPLEX_DTYPES, ids=NAME.get)
    def test_condense_rhs_with_real_rhs_keeps_complex_values(self, mat):
        """``condense_rhs`` with a real right-hand side leaves complex stored
        values complex. The matrix is complex, so ``__call__`` itself has no
        reason to truncate anything and the test isolates ``condense_rhs``.

        Catches the cast of the stored values to the dtype of ``rhs``.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, mat, seed=29)
        cond = Condenser(s.mask, g)
        cond(s.K, _values(N_DOF, mat, seed=30))

        f_real = _values(N_DOF, REAL_OF[mat], seed=31)
        first  = cond.condense_rhs(f_real)
        second = cond.condense_rhs(f_real)

        reference = _reference_rhs(s.dense, s.mask, g, f_real)
        for name, f_inner in (("first", first), ("second", second)):
            assert f_inner.dtype == mat, f"{name} condensed rhs is {f_inner.dtype}"
            _assert_close(f_inner, reference, _tol(mat), f"{name} condensed rhs")

        stored = cond.dirichlet_value
        assert stored.is_complex(), f"stored Dirichlet values became {stored.dtype}"
        _assert_close(stored, g, _tol(mat), "stored Dirichlet values")

        u_inner = _values(N_INNER, mat, seed=32)
        u       = cond.recover(u_inner)
        assert u.dtype == mat
        _assert_close(u[s.mask], g, _tol(mat), "boundary entries")


# --------------------------------------------------------------------------- #
# condense_rhs                                                                #
# --------------------------------------------------------------------------- #

CONDENSE_CASES = [
    pytest.param(
        mat, bc_complex, rhs_complex, cross, via,
        id=f"K-{NAME[mat]}_bc-{'complex' if bc_complex else 'real'}"
           f"_rhs-{'complex' if rhs_complex else 'real'}"
           f"_{'other' if cross else 'same'}-precision_values-from-{via}",
    )
    for mat in ALL_DTYPES
    for bc_complex in (False, True)
    for rhs_complex in (False, True)
    for cross in (False, True)
    for via in ("init", "update")
]


def _condenser_with_cached_block(s, g, via):
    """A condenser that has seen the matrix (real first right-hand side) and
    holds the boundary values ``g``, given at construction or afterwards."""
    f0 = _values(N_DOF, REAL_OF[s.dtype], seed=41)
    if via == "init":
        cond = Condenser(s.mask, g)
        cond(s.K, f0)
    else:
        cond = Condenser(s.mask, _values(N_OUTER, REAL_OF[s.dtype], seed=42))
        cond(s.K, f0)
        cond.update_dirichlet(g)
    return cond


def _assert_condensed_rhs_dtype(f_inner, mat, g, rhs):
    all_real = not (mat.is_complex or g.dtype.is_complex or rhs.dtype.is_complex)
    if all_real and mat == F32 and rhs.dtype == F64:
        # Two readings of the specification disagree here. "Precision of
        # K_io" gives float32; "all-real input behaves exactly as before"
        # gives float64, which is what the type promotion of the unfixed code
        # returns. Only the realness is pinned.
        assert f_inner.dtype in (F32, F64), f"condensed rhs is {f_inner.dtype}"
        return
    expected = _expected_dtype(mat, g.dtype, rhs.dtype)
    assert f_inner.dtype == expected, f"condensed rhs is {f_inner.dtype}, expected {expected}"


class TestCondenseRhs:
    """``condense_rhs(rhs)`` after a first ``__call__``."""

    @pytest.mark.parametrize("mat, bc_complex, rhs_complex, cross, via", CONDENSE_CASES)
    def test_dtype_and_value(self, mat, bc_complex, rhs_complex, cross, via):
        """Every real / complex combination of the cached ``K_io``, the
        boundary values and ``rhs``; boundary values set at construction or
        with ``update_dirichlet``; operands in either precision.

        Catches: the boundary values cast to the dtype of a real ``rhs``, a
        complex ``rhs`` cast to the dtype of a real ``K_io``, the precision
        following ``rhs`` instead of ``K_io``, and boundary values already
        truncated by the preceding ``__call__``.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, cross), seed=43)
        rhs  = _values(N_DOF, _operand_dtype(mat, rhs_complex, cross), seed=44)
        cond = _condenser_with_cached_block(s, g, via)

        f_inner = cond.condense_rhs(rhs)

        _assert_condensed_rhs_dtype(f_inner, mat, g, rhs)
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs),
                      _tol(mat, g.dtype, rhs.dtype), "condensed rhs")

    @pytest.mark.parametrize("rhs_complex", (False, True), ids=("rhs-real", "rhs-complex"))
    @pytest.mark.parametrize("bc_complex", (False, True), ids=("bc-real", "bc-complex"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_trailing_dimensions(self, mat, bc_complex, rhs_complex):
        """``rhs`` of shape ``[n_dof, m]``: the correction is the same for
        every column.

        Catches a correction term that is not broadcast (or is broadcast along
        the wrong axis) once its dtype handling is rewritten.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, False), seed=45)
        rhs  = _values((N_DOF, 3), _operand_dtype(mat, rhs_complex, False), seed=46)
        cond = _condenser_with_cached_block(s, g, "update")

        f_inner = cond.condense_rhs(rhs)

        _assert_condensed_rhs_dtype(f_inner, mat, g, rhs)
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs),
                      _tol(mat), "condensed rhs")


# --------------------------------------------------------------------------- #
# recover                                                                     #
# --------------------------------------------------------------------------- #

def _broadcast_boundary(boundary_values, trailing):
    """Boundary values repeated over the trailing dimensions of ``u``."""
    trailing = tuple(trailing)
    return boundary_values.to(C128).reshape((-1,) + (1,) * len(trailing)).expand((N_OUTER,) + trailing)


def _check_recover(mat, u_dtype, bc_dtype, trailing=()):
    trailing = tuple(trailing)
    s    = _System(mat)
    g    = _values(N_OUTER, bc_dtype, seed=51)
    cond = Condenser(s.mask, g)
    cond(s.K, _values(N_DOF, REAL_OF[mat], seed=52))        # caches the layout

    u_inner = _values((N_INNER,) + trailing, u_dtype, seed=53)
    u       = cond.recover(u_inner)

    # Real boundary values stay real whatever the matrix they were condensed
    # with, so only the boundary values and ``u`` decide.
    expected = COMPLEX_OF[u_dtype] if bc_dtype.is_complex else u_dtype
    assert u.dtype == expected, f"recovered solution is {u.dtype}, expected {expected}"

    assert tuple(u.shape) == (N_DOF,) + trailing
    _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")
    _assert_close(u[s.mask], _broadcast_boundary(g, trailing),
                  _tol(mat, u_dtype, bc_dtype), "boundary entries")


RECOVER_KIND_CASES = [
    pytest.param(
        mat, u_complex, bc_complex, two_d,
        id=f"K-{NAME[mat]}_u-{'complex' if u_complex else 'real'}"
           f"_bc-{'complex' if bc_complex else 'real'}_{'2d' if two_d else '1d'}",
    )
    for mat in ALL_DTYPES
    for u_complex in (False, True)
    for bc_complex in (False, True)
    for two_d in (False, True)
]

# Real matrix; at least one of matrix, u, boundary values in the other precision.
RECOVER_PRECISION_CASES = [
    pytest.param(mat, u_dtype, bc_dtype, id=f"K-{NAME[mat]}_u-{NAME[u_dtype]}_bc-{NAME[bc_dtype]}")
    for mat in REAL_DTYPES
    for u_dtype in ALL_DTYPES
    for bc_dtype in ALL_DTYPES
    if len({IS_SINGLE[mat], IS_SINGLE[u_dtype], IS_SINGLE[bc_dtype]}) > 1
]


class TestRecover:
    """``recover(u)``: complex if ``u`` or the boundary values are complex,
    precision of ``u``; inner entries are ``u``, boundary entries the
    prescribed values."""

    @pytest.mark.parametrize("mat, u_complex, bc_complex, two_d", RECOVER_KIND_CASES)
    def test_dtype_and_value(self, mat, u_complex, bc_complex, two_d):
        """Real / complex inner solution against real / complex boundary
        values, after condensing a real or a complex matrix, everything in one
        precision, for ``u`` of shape ``[n_inner]`` and ``[n_inner, m]``.

        Catches: a real result for a real ``u`` with complex boundary values
        (or an exception when writing them into a real tensor), boundary
        values without their imaginary part, and inner entries that are not
        exactly ``u``.
        """
        _check_recover(
            mat,
            COMPLEX_OF[mat] if u_complex else REAL_OF[mat],
            COMPLEX_OF[mat] if bc_complex else REAL_OF[mat],
            (3,) if two_d else (),
        )

    @pytest.mark.parametrize("mat, u_dtype, bc_dtype", RECOVER_PRECISION_CASES)
    def test_precision_follows_u(self, mat, u_dtype, bc_dtype):
        """Matrix, inner solution and boundary values not all in one
        precision: the result has the precision of ``u``.

        Catches a result allocated in the precision of the stored boundary
        values, and a write of the boundary values that requires them to have
        the dtype of ``u``.
        """
        _check_recover(mat, u_dtype, bc_dtype)


# --------------------------------------------------------------------------- #
# update_dirichlet                                                            #
# --------------------------------------------------------------------------- #

class TestUpdateDirichlet:

    @pytest.mark.parametrize("full_vector", (False, True), ids=("boundary-vector", "full-vector"))
    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_complex_update_after_real_call(self, mat, full_vector):
        """A first, entirely real ``__call__``; then complex values through
        ``update_dirichlet`` (as a boundary vector or as a full vector), then
        ``condense_rhs``, a dense solve and ``recover``.

        Catches: ``condense_rhs`` dropping the imaginary part of the new
        values because ``rhs`` and ``K_io`` are real, ``recover`` failing or
        truncating, and a full-length vector not being restricted to the mask.
        The recovered solution is checked against the full dense system.
        """
        s    = _System(mat)
        f    = _values(N_DOF, mat, seed=61)
        cond = Condenser(s.mask, _values(N_OUTER, mat, seed=62))

        K_inner, f_first = cond(s.K, f)
        assert f_first.dtype == mat                      # real so far

        g = _values(N_OUTER, COMPLEX_OF[mat], seed=63)
        cond.update_dirichlet(_full_vector(s.mask, g, seed=64) if full_vector else g)

        f_inner = cond.condense_rhs(f)
        assert f_inner.dtype == COMPLEX_OF[mat], f"condensed rhs is {f_inner.dtype}"
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, f), _tol(mat), "condensed rhs")

        u = cond.recover(_dense_solve(K_inner, f_inner))
        assert u.dtype == COMPLEX_OF[mat], f"recovered solution is {u.dtype}"
        _assert_close(u[s.mask], g, _tol(mat), "boundary entries")
        # Independent of the Condenser: the inner rows of K u = f hold.
        residual_lhs = (s.dense.to(C128) @ u.to(C128))[~s.mask]
        _assert_close(residual_lhs, f[~s.mask], _tol(mat, solve=True), "inner rows of K u")

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_recover_real_inner_solution_after_complex_update(self, mat):
        """``recover`` straight after a complex ``update_dirichlet``, with a
        real inner solution and no ``condense_rhs`` in between.

        Catches ``recover`` relying on ``condense_rhs`` (or ``__call__``) to
        bring the stored values to a usable dtype.
        """
        s    = _System(mat)
        cond = Condenser(s.mask, _values(N_OUTER, mat, seed=65))
        cond(s.K, _values(N_DOF, mat, seed=66))

        g = _values(N_OUTER, COMPLEX_OF[mat], seed=67)
        cond.update_dirichlet(g)

        u_inner = _values(N_INNER, mat, seed=68)
        u       = cond.recover(u_inner)
        assert u.dtype == COMPLEX_OF[mat], f"recovered solution is {u.dtype}"
        _assert_close(u[s.mask], g, _tol(mat), "boundary entries")
        _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_real_update_after_complex_values_gives_real_results(self, mat):
        """Complexness is decided by the current operands, not remembered:
        after complex values are replaced by real ones, a real matrix and a
        real right-hand side give real results again.

        Catches a "sticky" complex dtype cached on the condenser.
        """
        s    = _System(mat)
        f    = _values(N_DOF, mat, seed=69)
        cond = Condenser(s.mask, _values(N_OUTER, COMPLEX_OF[mat], seed=70))
        cond(s.K, f)

        g = _values(N_OUTER, mat, seed=71)
        cond.update_dirichlet(g)
        reference = _reference_rhs(s.dense, s.mask, g, f)

        f_inner = cond.condense_rhs(f)
        assert f_inner.dtype == mat, f"condensed rhs is {f_inner.dtype}"
        _assert_close(f_inner, reference, _tol(mat), "condensed rhs")

        K_inner, f_inner = cond(s.K, f)
        assert K_inner.edata.dtype == mat
        assert f_inner.dtype == mat, f"f_inner is {f_inner.dtype}"
        _assert_close(f_inner, reference, _tol(mat), "f_inner")

        u_inner = _values(N_INNER, mat, seed=72)
        u       = cond.recover(u_inner)
        assert u.dtype == mat, f"recovered solution is {u.dtype}"
        _assert_close(u[s.mask], g, _tol(mat), "boundary entries")


# --------------------------------------------------------------------------- #
# End to end                                                                  #
# --------------------------------------------------------------------------- #

class TestEndToEnd:

    @pytest.mark.parametrize("two_d", (False, True), ids=("1d", "2d"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_manufactured_complex_solution(self, mat, two_d):
        """Choose a complex solution, build ``f = K u``, prescribe its boundary
        values, condense, solve the inner system densely, recover: the result
        is the chosen solution. Real matrix with complex data, and complex
        matrix; one right-hand side and three at once.

        Catches any loss of the imaginary part anywhere along the pipeline
        (correction term, right-hand side, stored values, recovered boundary).
        """
        s      = _System(mat)
        cdtype = COMPLEX_OF[mat]
        u_true = _values((N_DOF, 3) if two_d else (N_DOF,), cdtype, seed=81)
        if two_d:
            # one set of boundary values serves every column
            u_true[s.mask] = u_true[s.mask][:, :1]
            cond = Condenser(s.mask, u_true[s.mask][:, 0])
        else:
            cond = Condenser(s.mask, u_true)             # full vector, masked inside
        f = s.dense.to(cdtype) @ u_true

        K_inner, f_inner = cond(s.K, f)
        assert K_inner.edata.dtype == mat
        assert f_inner.dtype == cdtype, f"f_inner is {f_inner.dtype}, expected {cdtype}"

        u = cond.recover(_dense_solve(K_inner, f_inner))
        assert u.dtype == cdtype, f"recovered solution is {u.dtype}, expected {cdtype}"
        _assert_close(u, u_true, _tol(mat, solve=True), "recovered solution")

    def test_laplace_with_complex_linear_boundary_data(self):
        """Analytical reference: the P1 Laplace matrix (real, float64) with
        the boundary values of a linear function with complex coefficients
        and no load. Linear functions are reproduced exactly, so the solution
        is that function at every node.

        Catches the bug on an assembled FEM matrix, with ``rhs=None`` and a
        full-length complex vector of prescribed values.
        """
        mesh = Mesh.gen_rectangle(chara_length=0.2, element_type="tri")
        K    = LaplaceElementAssembler.from_mesh(mesh, quadrature_order=2)()
        assert K.edata.dtype == F64
        mask = mesh.boundary_mask
        x, y = mesh.points[:, 0].double(), mesh.points[:, 1].double()
        u_exact = (1.0 + 2.0j) * x + (-0.5 + 0.75j) * y + (0.3 - 1.1j)
        assert u_exact.dtype == C128

        cond = Condenser(mask, u_exact)
        K_inner, f_inner = cond(K)
        assert K_inner.edata.dtype == F64
        assert f_inner.dtype == C128, f"f_inner is {f_inner.dtype}"

        u = cond.recover(_dense_solve(K_inner, f_inner))
        assert u.dtype == C128, f"recovered solution is {u.dtype}"
        _assert_close(u, u_exact, SOLVE_TOL_DOUBLE, "recovered solution")
        # and it solves the full system on the inner rows
        inner_rows = (K.to_dense().to(C128) @ u)[~mask]
        _assert_close(inner_rows, torch.zeros_like(inner_rows), SOLVE_TOL_DOUBLE, "inner rows of K u")


# --------------------------------------------------------------------------- #
# All-real input is unchanged                                                 #
# --------------------------------------------------------------------------- #

class TestAllRealRegression:
    """Real matrix, real boundary values, real right-hand side: same dtypes
    and values as before, and no warning at all. Every test here also passes
    on the library before the fix."""

    @pytest.mark.parametrize("rhs_kind", ("none", "real", "real-2d"))
    @pytest.mark.parametrize("cross", (False, True), ids=("same-precision", "other-precision"))
    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_call(self, mat, cross, rhs_kind):
        """Results have the dtype of the matrix even when the data comes in
        the other precision, and the stored values stay real.

        Catches a fix that promotes real results (to complex, or to the
        precision of the data) or that warns on real input.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, False, cross), seed=91)
        rhs  = _make_rhs(rhs_kind, mat, cross, seed=92)
        cond = Condenser(s.mask, g)

        with _warnings_as_errors():
            K_inner, f_inner = cond(s.K, rhs)

        assert K_inner.edata.dtype == mat
        assert torch.equal(K_inner.to_dense(), s.dense[~s.mask][:, ~s.mask])
        assert f_inner.dtype == mat, f"f_inner is {f_inner.dtype}, expected {mat}"
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs),
                      _tol(mat, g.dtype), "f_inner")
        assert not cond.dirichlet_value.is_complex()

    def test_float64_values_with_float32_matrix(self):
        """The example of the specification: float64 boundary values and
        right-hand side with a float32 matrix give float32 results, and
        ``recover`` of the float32 solution is float32.

        Catches the precision of the data leaking into the results.
        """
        s    = _System(F32)
        g    = _values(N_OUTER, F64, seed=93)
        f    = _values(N_DOF, F64, seed=94)
        cond = Condenser(s.mask, g)

        with _warnings_as_errors():
            K_inner, f_inner = cond(s.K, f)
        u_inner = _dense_solve(K_inner, f_inner)
        with _warnings_as_errors():
            u = cond.recover(u_inner)

        assert K_inner.edata.dtype == F32
        assert f_inner.dtype == F32
        assert u_inner.dtype == F32
        assert u.dtype == F32
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, f), TOL_SINGLE, "f_inner")
        _assert_close(u[s.mask], g, TOL_SINGLE, "boundary entries")
        _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_condense_rhs_update_and_recover(self, mat):
        """``condense_rhs``, ``update_dirichlet`` and ``recover`` on real data
        of one precision keep that dtype, vector and ``[n, m]`` alike.

        Catches a changed dtype or a warning on the time-stepping path
        (update the values, re-condense the right-hand side, recover).
        """
        s      = _System(mat)
        g0, g1 = _values(N_OUTER, mat, seed=95), _values(N_OUTER, mat, seed=96)
        f0, f1 = _values(N_DOF, mat, seed=97), _values(N_DOF, mat, seed=98)
        f2     = _values((N_DOF, 3), mat, seed=99)
        u1     = _values(N_INNER, mat, seed=100)
        u2     = _values((N_INNER, 3), mat, seed=101)
        cond   = Condenser(s.mask, g0)

        with _warnings_as_errors():
            _, first  = cond(s.K, f0)
            second    = cond.condense_rhs(f1)
            cond.update_dirichlet(_full_vector(s.mask, g1, seed=102))
            third     = cond.condense_rhs(f2)
            full_1d   = cond.recover(u1)
            full_2d   = cond.recover(u2)

        for name, value, g, f in (("__call__", first, g0, f0),
                                  ("condense_rhs", second, g0, f1),
                                  ("condense_rhs after update", third, g1, f2)):
            assert value.dtype == mat, f"{name}: {value.dtype}, expected {mat}"
            _assert_close(value, _reference_rhs(s.dense, s.mask, g, f), _tol(mat), name)

        assert full_1d.dtype == mat and full_2d.dtype == mat
        assert tuple(full_1d.shape) == (N_DOF,) and tuple(full_2d.shape) == (N_DOF, 3)
        _assert_close(full_1d[~s.mask], u1, 0.0, "inner entries")
        _assert_close(full_2d[~s.mask], u2, 0.0, "inner entries")
        _assert_close(full_1d[s.mask], g1, _tol(mat), "boundary entries")
        _assert_close(full_2d[s.mask], g1[:, None].expand(N_OUTER, 3), _tol(mat), "boundary entries")
        assert not cond.dirichlet_value.is_complex()

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_default_zero_values(self, mat):
        """No prescribed values (the default, float32 zeros): ``f_inner`` is
        the inner part of ``f`` in the dtype of the matrix, and the recovered
        boundary is zero.

        Catches the default values dictating the dtype of the results.
        """
        s    = _System(mat)
        f    = _values(N_DOF, mat, seed=103)
        cond = Condenser(s.mask)

        with _warnings_as_errors():
            _, f_inner = cond(s.K, f)
            u_inner    = _values(N_INNER, mat, seed=104)
            u          = cond.recover(u_inner)

        assert f_inner.dtype == mat
        assert torch.equal(f_inner, f[~s.mask])
        assert u.dtype == mat
        assert torch.equal(u[s.mask], torch.zeros(N_OUTER, dtype=mat))
        assert torch.equal(u[~s.mask], u_inner)

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_manufactured_real_solution(self, mat):
        """The end-to-end pipeline on real data: real results, right values,
        no warning.

        Catches a regression of the ordinary real workflow.
        """
        s      = _System(mat)
        u_true = _values(N_DOF, mat, seed=105)
        f      = s.dense @ u_true
        cond   = Condenser(s.mask, u_true)

        with _warnings_as_errors():
            K_inner, f_inner = cond(s.K, f)
        u_inner = _dense_solve(K_inner, f_inner)
        with _warnings_as_errors():
            u = cond.recover(u_inner)

        assert f_inner.dtype == mat and u.dtype == mat
        _assert_close(u, u_true, _tol(mat, solve=True), "recovered solution")


# --------------------------------------------------------------------------- #
# No complex-to-real cast                                                     #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
def test_complex_data_with_real_matrix_discards_no_imaginary_part(mat):
    """A real matrix with complex data must not trigger PyTorch's "Casting
    complex values to real discards the imaginary part" anywhere in
    ``__call__``, ``condense_rhs`` or ``recover``.

    Catches a complex-to-real cast that survives the fix in a code path whose
    result happens not to be compared above.
    """
    s         = _System(mat)
    g         = _values(N_OUTER, COMPLEX_OF[mat], seed=111)
    f_complex = _values(N_DOF, COMPLEX_OF[mat], seed=112)
    f_real    = _values(N_DOF, mat, seed=113)
    cond      = Condenser(s.mask, g)

    with _warnings_as_errors(message=".*discards the imaginary part"):
        cond(s.K, f_complex)
        cond(s.K, f_real)
        cond.condense_rhs(f_real)
        cond.condense_rhs(f_complex)
        cond.recover(_values(N_INNER, mat, seed=114))
        cond.recover(_values(N_INNER, COMPLEX_OF[mat], seed=115))


# --------------------------------------------------------------------------- #
# Complexness never sticks to real stored values                              #
# --------------------------------------------------------------------------- #

def _assert_real_values_give_real_results(cond, s, g):
    """With a real matrix: the stored values are the real ``g``, and
    ``recover``, ``condense_rhs`` and ``__call__`` on real operands are real."""
    mat    = s.dtype
    stored = cond.dirichlet_value
    assert not stored.is_complex(), f"stored Dirichlet values became {stored.dtype}"
    _assert_close(stored, g, _tol(mat), "stored Dirichlet values")

    u_inner = _values(N_INNER, mat, seed=201)
    u       = cond.recover(u_inner)
    assert u.dtype == mat, f"recovered solution is {u.dtype}, expected {mat}"
    _assert_close(u[s.mask], g, _tol(mat), "boundary entries")
    _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")

    f_real    = _values(N_DOF, mat, seed=202)
    reference = _reference_rhs(s.dense, s.mask, g, f_real)
    f_inner   = cond.condense_rhs(f_real)
    assert f_inner.dtype == mat, f"condensed rhs is {f_inner.dtype}, expected {mat}"
    _assert_close(f_inner, reference, _tol(mat), "condensed rhs")

    K_inner, f_inner = cond(s.K, f_real)
    assert K_inner.edata.dtype == mat
    assert f_inner.dtype == mat, f"f_inner is {f_inner.dtype}, expected {mat}"
    _assert_close(f_inner, reference, _tol(mat), "f_inner")

    assert not cond.dirichlet_value.is_complex(), \
        f"stored Dirichlet values became {cond.dirichlet_value.dtype}"


class TestRealValuesStayReal:
    """Real Dirichlet values are stored as real values whatever they are
    combined with, so a complex operand in one call leaves no trace in the
    next one."""

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_after_complex_rhs_in_call(self, mat):
        """``cond(K, f_complex)`` with real values and a real matrix, then real
        operands only.

        Catches a fix that promotes the stored values (or a cached target
        dtype) to complex because the right-hand side of one ``__call__`` was
        complex. The complex result of that first call is pinned in
        ``TestCall``, not here.
        """
        s    = _System(mat)
        g    = _values(N_OUTER, mat, seed=203)
        cond = Condenser(s.mask, g)

        cond(s.K, _values(N_DOF, COMPLEX_OF[mat], seed=204))

        _assert_real_values_give_real_results(cond, s, g)

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_after_complex_rhs_in_condense_rhs(self, mat):
        """``cond(K, f_real); cond.condense_rhs(f_complex)``, then real
        operands only.

        Catches ``condense_rhs`` casting the stored values to the dtype of a
        complex ``rhs`` (after which ``recover`` of a real solution is complex
        or raises).
        """
        s    = _System(mat)
        g    = _values(N_OUTER, mat, seed=205)
        cond = Condenser(s.mask, g)

        cond(s.K, _values(N_DOF, mat, seed=206))
        cond.condense_rhs(_values(N_DOF, COMPLEX_OF[mat], seed=207))

        _assert_real_values_give_real_results(cond, s, g)

    @pytest.mark.parametrize("rhs_complex", (False, True), ids=("rhs-real", "rhs-complex"))
    @pytest.mark.parametrize("mat", COMPLEX_DTYPES, ids=NAME.get)
    def test_after_complex_matrix(self, mat, rhs_complex):
        """A complex matrix with real values: the stored values stay real, so
        ``recover`` of a real vector is real, while ``condense_rhs`` (complex
        ``K_io``) is complex and correct, before and after.

        Catches ``__call__`` casting the stored values to the dtype of a
        complex matrix.
        """
        s    = _System(mat)
        real = REAL_OF[mat]
        g    = _values(N_OUTER, real, seed=208)
        cond = Condenser(s.mask, g)

        cond(s.K, _values(N_DOF, mat if rhs_complex else real, seed=209))

        for stage in ("after __call__", "after condense_rhs and recover"):
            stored = cond.dirichlet_value
            assert not stored.is_complex(), f"{stage}: stored Dirichlet values became {stored.dtype}"
            _assert_close(stored, g, _tol(mat), "stored Dirichlet values")

            u_inner = _values(N_INNER, real, seed=210)
            u       = cond.recover(u_inner)
            assert u.dtype == real, f"{stage}: recovered solution is {u.dtype}, expected {real}"
            _assert_close(u[s.mask], g, _tol(mat), "boundary entries")
            _assert_close(u[~s.mask], u_inner, 0.0, "inner entries")

            f_real  = _values(N_DOF, real, seed=211)
            f_inner = cond.condense_rhs(f_real)
            assert f_inner.dtype == mat, f"{stage}: condensed rhs is {f_inner.dtype}, expected {mat}"
            _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, f_real), _tol(mat), "condensed rhs")


# --------------------------------------------------------------------------- #
# Autograd                                                                    #
# --------------------------------------------------------------------------- #

def _leaf(tensor):
    return tensor.detach().clone().requires_grad_(True)


def _dense_from_coo(values, row, col, n):
    """Dense matrix from unique COO entries, differentiable in ``values``."""
    return torch.zeros(n, n, dtype=values.dtype).index_put((row, col), values)


def _coupled_loss(out, seed):
    """Real scalar of a real or complex tensor in which every entry interacts
    with every other one, so a single wrong entry (a boundary value without
    its imaginary part, say) changes the gradient with respect to all inputs."""
    z = out.to(C128)
    w = _values(tuple(z.shape), C128, seed)
    s = (z * w).sum()
    return s.real ** 2 + s.imag ** 2 + (z.real ** 2 + z.imag ** 2).sum()


def _reference_recover(mask, boundary_values, u_inner):
    """Full solution from dense indexing, in complex128."""
    trailing    = tuple(u_inner.shape[1:])
    full        = torch.zeros((N_DOF,) + trailing, dtype=C128)
    full[~mask] = u_inner.to(C128)
    full[mask]  = _broadcast_boundary(boundary_values, trailing)
    return full


# name -> (matrix, Dirichlet values, rhs of __call__, rhs of condense_rhs);
# double precision throughout, ``u`` in ``recover`` is real.
AUTOGRAD_COMBOS = {
    "K-real_bc-complex_rhs-complex": (F64,  C128, C128, F64),
    "K-real_bc-complex_rhs-real":    (F64,  C128, F64,  F64),
    "K-real_bc-real_rhs-complex":    (F64,  F64,  C128, C128),
    "K-complex_bc-complex_rhs-real": (C128, C128, F64,  F64),
    "K-complex_bc-real_rhs-real":    (C128, F64,  F64,  F64),
}
ALL_REAL_AUTOGRAD_COMBO = (F64, F64, F64, F64)

# which inputs require grad
AUTOGRAD_LEAVES = {
    "matrix":                    ("values",),
    "dirichlet-boundary-vector": ("g",),
    "dirichlet-full-vector":     ("g",),
    "rhs":                       ("f_call", "f_cond"),
    "u":                         ("u",),
}


def _check_gradients(combo, leaf):
    """Gradient of one real scalar of all the outputs of ``__call__``,
    ``condense_rhs`` and ``recover`` with respect to the inputs named by
    ``leaf``, against the gradient of the same scalar computed through the
    dense reference formulas."""
    mat, bc, rhs_call, rhs_cond = combo
    s           = _System(mat)
    full_vector = leaf == "dirichlet-full-vector"
    g           = _values(N_OUTER, bc, seed=221)
    data = {
        "values": s.values,
        "g":      _full_vector(s.mask, g, seed=222) if full_vector else g,
        "f_call": _values(N_DOF, rhs_call, seed=223),
        "f_cond": _values(N_DOF, rhs_cond, seed=224),
        "u":      _values(N_INNER, F64, seed=225),
    }
    wanted = AUTOGRAD_LEAVES[leaf]

    def inputs():
        return {k: _leaf(v) if k in wanted else v.clone() for k, v in data.items()}

    # through the Condenser
    a    = inputs()
    K    = SparseMatrix(a["values"], s.row, s.col, (N_DOF, N_DOF))
    cond = Condenser(s.mask, a["g"])
    K_inner, f_inner = cond(K, a["f_call"])
    f_second         = cond.condense_rhs(a["f_cond"])
    u_full           = cond.recover(a["u"])
    loss = (_coupled_loss(_dense_from_coo(K_inner.edata, K_inner.row, K_inner.col, N_INNER), 231)
            + _coupled_loss(f_inner, 232)
            + _coupled_loss(f_second, 233)
            + _coupled_loss(u_full, 234))

    # through dense linear algebra
    r     = inputs()
    dense = _dense_from_coo(r["values"], s.row, s.col, N_DOF)
    g_ref = r["g"][s.mask] if full_vector else r["g"]
    reference = (_coupled_loss(dense[~s.mask][:, ~s.mask], 231)
                 + _coupled_loss(_reference_rhs(dense, s.mask, g_ref, r["f_call"]), 232)
                 + _coupled_loss(_reference_rhs(dense, s.mask, g_ref, r["f_cond"]), 233)
                 + _coupled_loss(_reference_recover(s.mask, g_ref, r["u"]), 234))

    _assert_close(loss, reference, 1e-10, "loss")
    assert loss.requires_grad, "the outputs are detached from the inputs"
    gradients  = torch.autograd.grad(loss, [a[k] for k in wanted], allow_unused=True)
    references = torch.autograd.grad(reference, [r[k] for k in wanted])
    for name, gradient, expected in zip(wanted, gradients, references):
        assert gradient is not None, f"no gradient reaches {name}"
        assert gradient.dtype == expected.dtype, f"gradient of {name} is {gradient.dtype}"
        assert expected.abs().max().item() > 1e-3          # the reference is not trivially zero
        _assert_close(gradient, expected, 1e-9, f"gradient with respect to {name}")


class TestAutograd:
    """No step of the complex path detaches: gradients reach the matrix
    values, the Dirichlet values, the right-hand sides and ``u``."""

    @pytest.mark.parametrize("leaf", list(AUTOGRAD_LEAVES))
    @pytest.mark.parametrize("combo", list(AUTOGRAD_COMBOS))
    def test_gradients_match_dense_reference(self, combo, leaf):
        """``requires_grad`` on one kind of input at a time (matrix values;
        Dirichlet values given as a boundary vector or as a full vector; both
        right-hand sides; ``u``), for the real / complex combinations of the
        complex path.

        Catches: a ``.detach()``, ``.data`` or re-allocation that cuts the
        graph when a dtype is promoted, a gradient that only sees the real
        part of a complex leaf, a cached ``K_io`` detached from the matrix
        values, and stored Dirichlet values detached from the tensor the user
        passed.
        """
        _check_gradients(AUTOGRAD_COMBOS[combo], leaf)

    def test_gradient_through_update_dirichlet(self):
        """Complex values that require grad, handed over with
        ``update_dirichlet`` after an all-real first call; the gradient of a
        loss of ``condense_rhs`` and ``recover`` reaches them.

        Catches ``update_dirichlet`` (or the later use of the values) storing
        a detached or truncated copy.
        """
        s      = _System(F64)
        f      = _values(N_DOF, F64, seed=241)
        u      = _values(N_INNER, F64, seed=242)
        g_data = _values(N_OUTER, C128, seed=243)

        cond = Condenser(s.mask, _values(N_OUTER, F64, seed=244))
        cond(s.K, f)
        g = _leaf(g_data)
        cond.update_dirichlet(g)
        loss = _coupled_loss(cond.condense_rhs(f), 245) + _coupled_loss(cond.recover(u), 246)

        g_ref     = _leaf(g_data)
        reference = (_coupled_loss(_reference_rhs(s.dense, s.mask, g_ref, f), 245)
                     + _coupled_loss(_reference_recover(s.mask, g_ref, u), 246))

        _assert_close(loss, reference, 1e-10, "loss")
        assert loss.requires_grad, "the outputs are detached from the Dirichlet values"
        (gradient,) = torch.autograd.grad(loss, [g], allow_unused=True)
        (expected,) = torch.autograd.grad(reference, [g_ref])
        assert gradient is not None, "no gradient reaches the Dirichlet values"
        assert gradient.dtype == C128
        _assert_close(gradient, expected, 1e-9, "gradient with respect to the Dirichlet values")

    @pytest.mark.parametrize("leaf", list(AUTOGRAD_LEAVES))
    def test_all_real_gradients_match_dense_reference(self, leaf):
        """The same check on all-real float64 input. It passes before the
        fix: the real path is differentiable in every input today, which is
        what entitles the complex path to be held to the same standard.

        Catches a fix that detaches something on the real path.
        """
        _check_gradients(ALL_REAL_AUTOGRAD_COMBO, leaf)


# --------------------------------------------------------------------------- #
# Trailing dimensions beyond one                                              #
# --------------------------------------------------------------------------- #

TRAILING = (2, 3)


class TestHigherTrailingDimensions:
    """``rhs`` of shape ``[n_dof, 2, 3]`` and ``u`` of shape
    ``[n_inner, 2, 3]``: the Dirichlet correction and the boundary values
    are broadcast over all trailing dimensions."""

    @pytest.mark.parametrize("rhs_complex", (False, True), ids=("rhs-real", "rhs-complex"))
    @pytest.mark.parametrize("bc_complex", (False, True), ids=("bc-real", "bc-complex"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_call(self, mat, bc_complex, rhs_complex):
        """Catches a correction term reshaped for at most one trailing
        dimension (or broadcast along the wrong axis) in ``__call__``."""
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, False), seed=251)
        rhs  = _values((N_DOF,) + TRAILING, _operand_dtype(mat, rhs_complex, False), seed=252)
        cond = Condenser(s.mask, g)

        _, f_inner = cond(s.K, rhs)

        expected = _expected_dtype(mat, g.dtype, rhs.dtype)
        assert f_inner.dtype == expected, f"f_inner is {f_inner.dtype}, expected {expected}"
        assert tuple(f_inner.shape) == (N_INNER,) + TRAILING
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs), _tol(mat), "f_inner")

    @pytest.mark.parametrize("rhs_complex", (False, True), ids=("rhs-real", "rhs-complex"))
    @pytest.mark.parametrize("bc_complex", (False, True), ids=("bc-real", "bc-complex"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_condense_rhs(self, mat, bc_complex, rhs_complex):
        """Catches the same defect in ``condense_rhs``."""
        s    = _System(mat)
        g    = _values(N_OUTER, _operand_dtype(mat, bc_complex, False), seed=253)
        rhs  = _values((N_DOF,) + TRAILING, _operand_dtype(mat, rhs_complex, False), seed=254)
        cond = _condenser_with_cached_block(s, g, "init")

        f_inner = cond.condense_rhs(rhs)

        _assert_condensed_rhs_dtype(f_inner, mat, g, rhs)
        assert tuple(f_inner.shape) == (N_INNER,) + TRAILING
        _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs), _tol(mat), "condensed rhs")

    @pytest.mark.parametrize("bc_complex", (False, True), ids=("bc-real", "bc-complex"))
    @pytest.mark.parametrize("u_complex", (False, True), ids=("u-real", "u-complex"))
    @pytest.mark.parametrize("mat", ALL_DTYPES, ids=NAME.get)
    def test_recover(self, mat, u_complex, bc_complex):
        """Catches boundary values that are not broadcast over two trailing
        dimensions of ``u`` once the result may be complex."""
        _check_recover(
            mat,
            COMPLEX_OF[mat] if u_complex else REAL_OF[mat],
            COMPLEX_OF[mat] if bc_complex else REAL_OF[mat],
            TRAILING,
        )


# --------------------------------------------------------------------------- #
# The layout of the condensed matrix                                          #
# --------------------------------------------------------------------------- #

class TestInnerLayout:
    """``layout_signature`` is sequence identity of the index tensors. Caches
    downstream of the condensed matrix (a solver, another ``Condenser``) rely
    on every ``K_inner`` of one condenser carrying the same index tensors,
    complex data or not."""

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_signature_is_the_one_of_the_real_path(self, mat):
        """One condenser, first all-real data, then complex values and a
        complex right-hand side (twice), then ``rhs=None``: one signature.

        Catches a complex path that rebuilds, clones or converts the index
        tensors of ``K_inner``.
        """
        s    = _System(mat)
        cond = Condenser(s.mask, _values(N_OUTER, mat, seed=261))

        K_real, _ = cond(s.K, _values(N_DOF, mat, seed=262))
        signature = K_real.layout_signature

        cond.update_dirichlet(_values(N_OUTER, COMPLEX_OF[mat], seed=263))
        f_complex    = _values(N_DOF, COMPLEX_OF[mat], seed=264)
        K_first, _   = cond(s.K, f_complex)
        K_second, _  = cond(s.K, f_complex)
        K_no_rhs, _  = cond(s.K)

        for name, K_inner in (("first", K_first), ("second", K_second), ("rhs=None", K_no_rhs)):
            assert K_inner.layout_signature == signature, \
                f"{name} complex call: the layout signature of K_inner changed"
            assert K_inner.has_same_layout(K_real)

    @pytest.mark.parametrize("mat", REAL_DTYPES, ids=NAME.get)
    def test_signature_is_stable_and_accepted_downstream(self, mat):
        """Complex values from the start: two calls give one signature, and a
        second condenser that cached the layout of the first ``K_inner``
        accepts the second one.

        Catches the practical consequence of a changed layout: the
        "layout of the matrix is changed" assertion of a downstream cache.
        """
        s    = _System(mat)
        cond = Condenser(s.mask, _values(N_OUTER, COMPLEX_OF[mat], seed=265))

        K_first, _  = cond(s.K, _values(N_DOF, COMPLEX_OF[mat], seed=266))
        K_second, _ = cond(s.K, _values(N_DOF, mat, seed=267))
        assert K_first.layout_signature == K_second.layout_signature

        inner_mask     = torch.zeros(N_INNER, dtype=torch.bool)
        inner_mask[:2] = True
        downstream     = Condenser(inner_mask)
        downstream(K_first, torch.zeros(N_INNER, dtype=mat))
        downstream(K_second, torch.zeros(N_INNER, dtype=mat))      # must not assert


# --------------------------------------------------------------------------- #
# No complex-to-real cast: the remaining combinations                         #
# --------------------------------------------------------------------------- #

# (matrix, Dirichlet values, rhs)
NO_DISCARD_CASES = [
    (F32, C64,  None),      # rhs=None with complex values
    (F64, C128, None),
    (F32, F32,  C64),       # real values with a complex rhs
    (F64, F64,  C128),
    (F32, C128, C128),      # complex128 data with a float32 matrix
    (F32, C128, None),
    (F32, F64,  C128),
    (F64, C64,  C64),       # complex64 data with a float64 matrix
    (F64, C64,  None),
    (F64, F32,  C64),
]


@pytest.mark.parametrize(
    "mat, bc, rhs", NO_DISCARD_CASES,
    ids=[f"K-{NAME[m]}_bc-{NAME[b]}_rhs-{NAME.get(r, 'none')}" for m, b, r in NO_DISCARD_CASES],
)
def test_no_imaginary_part_is_discarded_in_any_combination(mat, bc, rhs):
    """``rhs=None`` with complex values, real values with a complex ``rhs``,
    and data in the other precision than the real matrix: PyTorch's "Casting
    complex values to real discards the imaginary part" is never triggered by
    ``__call__``, ``condense_rhs`` or ``recover``.

    Catches a complex-to-real cast left on a path that the same-precision,
    both-complex case does not take (the zero right-hand side, a rhs-only
    promotion, a precision change done through a real dtype).
    """
    s      = _System(mat)
    f      = None if rhs is None else _values(N_DOF, rhs, seed=271)
    f_real = _values(N_DOF, mat, seed=272)
    cond   = Condenser(s.mask, _values(N_OUTER, bc, seed=273))

    with _warnings_as_errors(message=".*discards the imaginary part"):
        cond(s.K, f)
        cond.condense_rhs(f_real)
        if f is not None:
            cond.condense_rhs(f)
        cond.recover(_values(N_INNER, mat, seed=274))
        cond.recover(_values(N_INNER, COMPLEX_OF[mat], seed=275))
        cond(s.K, f)


# --------------------------------------------------------------------------- #
# Devices                                                                     #
# --------------------------------------------------------------------------- #

def _check_on_device(device, mat, data_complex, rhs_kind):
    """Matrix, mask and data on ``device``: ``__call__`` (with or without a
    right-hand side), ``condense_rhs`` and ``recover`` return tensors on that
    device that equal the CPU dense reference."""
    device = torch.device(device)
    s      = _System(mat)
    dtype  = COMPLEX_OF[mat] if data_complex else REAL_OF[mat]
    g      = _values(N_OUTER, dtype, seed=281)
    rhs    = None if rhs_kind == "none" else _values(N_DOF, dtype, seed=282)
    f_real = _values(N_DOF, REAL_OF[mat], seed=283)
    u_real = _values(N_INNER, REAL_OF[mat], seed=284)

    def on_device(tensor, what):
        assert tensor.device.type == device.type, f"{what} is on {tensor.device}, expected {device}"

    K    = SparseMatrix(s.values.to(device), s.row.to(device), s.col.to(device), (N_DOF, N_DOF))
    cond = Condenser(s.mask.to(device), g.to(device))

    K_inner, f_inner = cond(K, None if rhs is None else rhs.to(device))
    on_device(K_inner.edata, "K_inner")
    on_device(f_inner, "f_inner")
    assert K_inner.edata.dtype == mat
    assert torch.equal(K_inner.to_dense().cpu(), s.dense[~s.mask][:, ~s.mask])
    expected = _expected_dtype(mat, g.dtype, None if rhs is None else rhs.dtype)
    assert f_inner.dtype == expected, f"f_inner is {f_inner.dtype}, expected {expected}"
    _assert_close(f_inner, _reference_rhs(s.dense, s.mask, g, rhs), _tol(mat), "f_inner")

    f_second = cond.condense_rhs(f_real.to(device))
    on_device(f_second, "condensed rhs")
    expected = _expected_dtype(mat, g.dtype)
    assert f_second.dtype == expected, f"condensed rhs is {f_second.dtype}, expected {expected}"
    _assert_close(f_second, _reference_rhs(s.dense, s.mask, g, f_real), _tol(mat), "condensed rhs")

    u = cond.recover(u_real.to(device))
    on_device(u, "recovered solution")
    expected = COMPLEX_OF[mat] if data_complex else REAL_OF[mat]
    assert u.dtype == expected, f"recovered solution is {u.dtype}, expected {expected}"
    _assert_close(u[s.mask.to(device)], g, _tol(mat), "boundary entries")
    _assert_close(u[~s.mask.to(device)], u_real, 0.0, "inner entries")

    stored = cond.dirichlet_value
    on_device(stored, "stored Dirichlet values")
    assert stored.is_complex() == data_complex, f"stored Dirichlet values are {stored.dtype}"


DEVICE_CASES = [
    pytest.param(
        mat, data_complex, rhs_kind,
        id=f"K-{NAME[mat]}_data-{'complex' if data_complex else 'real'}_rhs-{rhs_kind}",
    )
    for mat in ALL_DTYPES
    for data_complex in (False, True)
    for rhs_kind in ("none", "vector")
]


class TestDevice:

    @pytest.mark.parametrize("mat, data_complex, rhs_kind", DEVICE_CASES)
    def test_cpu(self, mat, data_complex, rhs_kind):
        """The device check on the CPU, so that its body is exercised where
        there is no GPU.

        Catches, in one pass per combination, a wrong dtype or value of
        ``f_inner`` (also for ``rhs=None``), of ``condense_rhs`` and of
        ``recover``, and stored values whose complexness changed.
        """
        _check_on_device("cpu", mat, data_complex, rhs_kind)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("mat, data_complex, rhs_kind", DEVICE_CASES)
    def test_cuda(self, mat, data_complex, rhs_kind):
        """Matrix, mask and data on the GPU; results on the GPU and equal to
        the CPU dense reference.

        Catches a promotion that allocates on the CPU (the zero right-hand
        side of ``rhs=None``, a freshly built complex tensor) or moves the
        stored values off the device.
        """
        _check_on_device("cuda", mat, data_complex, rhs_kind)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
