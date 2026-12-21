"""Tests of the auxiliary-space preconditioners ``AMS`` and ``ADS``.

Hiptmair and Xu, Nodal auxiliary space preconditioning in H(curl) and H(div) spaces, SIAM J. Numer. Anal. 45
(2007); Kolev and Vassilevski, Parallel auxiliary space AMG for H(curl) problems, J. Comput. Math. 27 (2009), and
Parallel auxiliary space AMG solver for H(div) problems, SIAM J. Sci. Comput. 34 (2012).
"""
import importlib.util
import re
import warnings

import pytest
import torch

from tensormesh import Condenser
from tensormesh.mesh import structured_box
from tensormesh.space import ADS, AMS, FunctionSpace, SpaceAssembler, SpaceField
from tensormesh.space.auxiliary import AMGX_CONFIG, amg_solver, amgx_solver, direct_solver
from tensormesh.sparse import SparseMatrix

DT = torch.float64
needs_pyamg = pytest.mark.skipif(importlib.util.find_spec("pyamg") is None, reason="needs PyAMG")
needs_amgx = pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("torch_amgx") is None,
                                reason="needs CUDA and torch-amgx")


def relative(actual, expected):
    return float((actual - expected).abs().max() / expected.abs().max())


class CurlCurlMass(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, curlu, curlv, u, v, alpha, beta):
        return alpha * (curlu * curlv).sum() + beta * (u * v).sum()


class DivDivMass(SpaceAssembler):
    fields = [SpaceField(trial="u", test="v")]

    def forward(self, divu, divv, u, v, alpha, beta):
        return alpha * divu * divv + beta * (u * v).sum()


def system(mesh, family, k, alpha, beta):
    """The space and the matrix of the form on the DOFs off the boundary (essential conditions on all of it)."""
    space = FunctionSpace(mesh, family, k)
    form = CurlCurlMass if family == "N1curl" else DivDivMass
    n = mesh.entities.n_cell
    coefficients = {name: (value if isinstance(value, torch.Tensor) else torch.full((n,), value, dtype=DT))
                    for name, value in (("alpha", alpha), ("beta", beta))}
    K = form.from_spaces({"u": space})(element_data=coefficients)
    A, _ = Condenser(space.boundary_dofs())(K, torch.zeros(space.n_dofs, dtype=DT))
    return space, A


def iterations(preconditioner, b, rtol=1e-8):
    _, info = preconditioner.solve(b, rtol=rtol, return_info=True)
    assert info["converged"]
    return info["iterations"]


def rhs(n, seed=0):
    return torch.randn(n, dtype=DT, generator=torch.Generator().manual_seed(seed))


# catches: an AMS that is not a uniform preconditioner (a wrong gradient or vector correction, a missing
# component, a wrong restriction): with exact auxiliary solves the PCG iteration counts stay small and do not grow
# under refinement or a small beta, in 2-D and 3-D and at k = 1, 2
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("D", [2, 3])
def test_ams_iterations_with_exact_auxiliary_solves(D, k):
    counts = {}
    for cells in (3, 4) if D == 3 else (8, 16):
        mesh = structured_box((0,) * D, (1,) * D, cells=cells)
        for beta in (1.0, 1e-4):
            W, A = system(mesh, "N1curl", k, 1.0, beta)
            counts[cells, beta] = iterations(AMS(A, W, essential=True, solver="direct"), rhs(A.shape[0]))
    coarse, fine = sorted({c for c, _ in counts})
    for beta in (1.0, 1e-4):
        assert counts[fine, beta] <= 30 and counts[fine, beta] <= counts[coarse, beta] + 5, counts


# catches: an ADS that is not a uniform preconditioner (a wrong curl correction or inner AMS)
@pytest.mark.parametrize("k", [1, 2])
def test_ads_iterations_with_exact_auxiliary_solves(k):
    counts = {}
    for cells in (3, 4):
        mesh = structured_box((0, 0, 0), (1, 1, 1), cells=cells)
        for beta in (1.0, 1e-4):
            Q, A = system(mesh, "RT", k, 1.0, beta)
            counts[cells, beta] = iterations(ADS(A, Q, essential=True, solver="direct"), rhs(A.shape[0]))
    for beta in (1.0, 1e-4):
        assert counts[4, beta] <= 30 and counts[4, beta] <= counts[3, beta] + 5, counts


# catches: a cycle that is not symmetric positive definite (CG would then not be valid): z1 . B z2 = z2 . B z1 and
# z . B z > 0, for the multiplicative cycle with both smoothers
@pytest.mark.parametrize("smoother", ["l1_jacobi", "chebyshev"])
def test_cycles_are_symmetric_positive_definite(smoother):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    for family, cls in (("N1curl", AMS), ("RT", ADS)):
        space, A = system(mesh, family, 1, 1.0, 1e-2)
        B = cls(A, space, essential=True, solver="direct", smoother=smoother, sweeps=2)
        r1, r2 = rhs(A.shape[0], 1), rhs(A.shape[0], 2)
        assert abs(float(r1 @ B(r2) - r2 @ B(r1))) < 1e-12 * float(r1.norm() * B(r2).norm())
        assert float(r1 @ B(r1)) > 0


# catches: a solve that is not differentiable in the right-hand side and the matrix values, or whose adjoint is
# wrong: the gradients of a loss of x = A⁻¹ b against those of a dense solve
def test_solve_is_differentiable():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 0.5)
    values = A.values.detach().clone().requires_grad_(True)
    ams = AMS(SparseMatrix(values, A.row_indices, A.col_indices, shape=A.shape), W, essential=True, solver="direct")
    b = rhs(A.shape[0]).requires_grad_(True)
    x = ams.solve(b, rtol=1e-13)
    weights = rhs(A.shape[0], 3)
    grad_b, grad_v = torch.autograd.grad((weights * x).sum(), (b, values))
    dense = torch.zeros(A.shape, dtype=DT)
    dense_values = values.detach().clone().requires_grad_(True)
    dense = dense.index_put((A.row_indices, A.col_indices), dense_values, accumulate=True)
    b2 = b.detach().clone().requires_grad_(True)
    x2 = torch.linalg.solve(dense, b2)
    ref_b, ref_v = torch.autograd.grad((weights * x2).sum(), (b2, dense_values))
    assert relative(x.detach(), x2.detach()) < 1e-10
    assert relative(grad_b, ref_b) < 1e-10 and relative(grad_v, ref_v) < 1e-10


# catches: a solve that keeps multiplying with the values of A at the setup after they were changed in place (an
# optimizer step on a matrix of parameters): the preconditioner may be stale, the system must not
def test_solve_follows_in_place_changes_of_the_matrix():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    values = A.values.clone()
    matrix = SparseMatrix(values, A.row_indices, A.col_indices, shape=tuple(A.shape))
    ams = AMS(matrix, W, essential=True, solver="direct")
    b = rhs(A.shape[0])
    with torch.no_grad():
        values.mul_(2.0)
    x = ams.solve(b, rtol=1e-12)
    assert relative(x, torch.linalg.solve(matrix.to_dense(), b)) < 1e-8


# catches: a solve that converts A to CSR again although the preconditioner holds it unchanged (a second copy of A
# at every solve), or that keeps that copy after the values changed in place
def test_solve_reuses_the_matrix_of_the_setup(monkeypatch):
    import tensormesh.space.auxiliary as auxiliary

    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    values = A.values.clone()
    matrix = SparseMatrix(values, A.row_indices, A.col_indices, shape=tuple(A.shape))
    ams = AMS(matrix, W, essential=True, solver="direct")
    built, csr = [], auxiliary._csr
    monkeypatch.setattr(auxiliary, "_csr", lambda *args: built.append(1) or csr(*args))
    b = rhs(A.shape[0])
    x = ams.solve(b, rtol=1e-12)
    assert built == [] and relative(x, torch.linalg.solve(matrix.to_dense(), b)) < 1e-8
    with torch.no_grad():
        values.mul_(2.0)
    x = ams.solve(b, rtol=1e-12)
    assert built == [1] and relative(x, torch.linalg.solve(matrix.to_dense(), b)) < 1e-8


# catches: a pluggable auxiliary solver that is not called with the auxiliary matrices, or whose result is not used
def test_pluggable_auxiliary_solver():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1e-2)
    seen = []

    def solver(matrix):
        seen.append(tuple(matrix.shape))
        return direct_solver(matrix)

    ams = AMS(A, W, essential=True, solver=solver)
    n_free = int((~FunctionSpace(mesh, "Lagrange", 1).boundary_dofs()).sum())
    assert seen == [(n_free, n_free)] * 4                              # the gradient and three components
    assert iterations(ams, rhs(A.shape[0])) == iterations(AMS(A, W, essential=True, solver="direct"),
                                                         rhs(A.shape[0]))


# catches: a multiplicative cycle that sums the corrections of the components in one step instead of taking them in
# turn (more iterations, the most at coefficient jumps) or that is not a palindrome (not symmetric): the order in which
# one cycle applies the auxiliary solvers, numbered as they are built (AMS: G, Pi0, Pi1, Pi2; ADS: the three
# components of its inner AMS, then its own Pi0, Pi1, Pi2)
@pytest.mark.parametrize("cycle", ["multiplicative", "additive"])
def test_order_of_the_corrections(cycle):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    expected = {("N1curl", "multiplicative"): [0, 1, 2, 3, 2, 1, 0], ("N1curl", "additive"): [0, 1, 2, 3],
                ("RT", "multiplicative"): [0, 1, 2, 1, 0, 3, 4, 5, 4, 3, 0, 1, 2, 1, 0],
                ("RT", "additive"): [0, 1, 2, 3, 4, 5]}
    for family, cls in (("N1curl", AMS), ("RT", ADS)):
        space, A = system(mesh, family, 1, 1.0, 1e-2)
        calls, built = [], []

        def solver(matrix):
            index, solve = len(built), direct_solver(matrix)
            built.append(index)

            def apply(r):
                calls.append(index)
                return solve(r)
            return apply

        B = cls(A, space, essential=True, solver=solver, cycle=cycle)
        B(rhs(A.shape[0]))
        assert calls == expected[family, cycle], (family, calls)


# catches: algebraic multigrid auxiliary solvers that are not uniform (iteration counts that grow with the mesh)
@needs_pyamg
@pytest.mark.parametrize("family, cls", [("N1curl", AMS), ("RT", ADS)])
def test_algebraic_multigrid_auxiliary_solvers(family, cls):
    counts = []
    for cells in (4, 8):
        mesh = structured_box((0, 0, 0), (1, 1, 1), cells=cells)
        space, A = system(mesh, family, 1, 1.0, 1e-2)
        counts.append(iterations(cls(A, space, essential=True, solver=amg_solver()), rhs(A.shape[0])))
    assert counts[1] <= 30 and counts[1] <= counts[0] + 5, counts


# catches: a classical coarsening without the second pass of the Ruge–Stüben splitting by default (its counts grow
# under refinement on unstructured meshes), or a splitting given by the caller that the default overrides
@needs_pyamg
def test_amg_solver_takes_the_second_pass_by_default(monkeypatch):
    import pyamg

    seen = []
    for name in ("ruge_stuben_solver", "smoothed_aggregation_solver"):
        def capture(A, _build=getattr(pyamg, name), _name=name, **options):
            seen.append((_name, options.get("CF")))
            return _build(A, **options)

        monkeypatch.setattr(pyamg, name, capture)
    space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=2), "N1curl", 1, 1.0, 1.0)
    for factory, expected in ((amg_solver(), ("ruge_stuben_solver", ("RS", {"second_pass": True}))),
                              (amg_solver(CF="RS"), ("ruge_stuben_solver", "RS")),
                              (amg_solver("smoothed_aggregation"), ("smoothed_aggregation_solver", None))):
        seen.clear()
        AMS(A, space, essential=True, solver=factory)
        assert seen and all(entry == expected for entry in seen), seen


def full_basis(apply, n, device="cpu"):
    """The matrix of a linear map on vectors of length ``n``, column by column."""
    eye = torch.eye(n, dtype=DT, device=device)
    return torch.stack([apply(eye[i]) for i in range(n)], dim=1).cpu()


def check_symmetric_positive_definite(B, A, upper=1.0, symmetry=1e-12, tolerance=1e-10):
    """``B`` symmetric, and the spectrum of ``B A`` (that of ``Lᵀ B L``, ``A = L Lᵀ``) in ``(0, upper]``."""
    assert float((B - B.T).abs().max()) <= symmetry * float(B.abs().max())
    L = torch.linalg.cholesky(A)
    eigenvalues = torch.linalg.eigvalsh(L.T @ ((B + B.T) / 2) @ L)
    assert float(eigenvalues.min()) > 0 and float(eigenvalues.max()) <= upper + tolerance, \
        (float(eigenvalues.min()), float(eigenvalues.max()))
    return eigenvalues


# catches: an algebraic multigrid cycle that is not a symmetric positive definite map at high degree, so that
# conjugate gradients breaks down: point Jacobi of a fixed weight (torch-sla's PyAMG cycle, weight 2/3) diverges on
# the levels of the auxiliary matrices of degree 4, where λ_max(D⁻¹ A_l) exceeds 3 (its cycles of the components of
# Π have eigenvalues of B A_aux down to -0.31 here); the l1-Jacobi cycle keeps every B A_aux in (0, 1], with
# several levels (a small coarsest level), and so the whole cycle of AMS and ADS (at k = 3: the cost of a full basis)
@needs_pyamg
@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("family, cls", [("N1curl", AMS), ("RT", ADS)])
def test_amg_cycles_are_symmetric_positive_definite(family, cls, k):
    space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=2), family, k, 1.0, 1.0)
    B = cls(A, space, essential=True, solver=amg_solver(max_coarse=8))
    dense = A.to_dense()
    for name, (P, Pt, cycle) in B._corrections.items():
        if name == "C":
            continue
        assert len(cycle.sizes) >= 3, (name, cycle.sizes)
        Pd = P.to_dense()
        check_symmetric_positive_definite(full_basis(cycle, Pd.shape[1]), Pd.T @ dense @ Pd)
    if k == 3:
        check_symmetric_positive_definite(full_basis(B, A.shape[0]), dense, symmetry=1e-10, tolerance=1e-8)


# catches: an algebraic multigrid cycle that is not a fixed map (torch-sla's cycle solved the coarsest level by a
# least-squares solve in every cycle, whose result varies between calls with Intel MKL, and so did the iteration
# counts of a solve): the default CPU cycle applied twice to a vector, and two solves, agree to the last bit
@needs_pyamg
def test_amg_cycles_are_deterministic():
    space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=3), "N1curl", 2, 1.0, 1e-6)
    B = AMS(A, space, essential=True)
    assert B.auxiliary_solver == "amg"
    b = rhs(A.shape[0])
    assert torch.equal(B(b), B(b))
    (x1, info1), (x2, info2) = (B.solve(b, rtol=1e-10, return_info=True) for _ in range(2))
    assert torch.equal(x1, x2) and info1["residual_norms"] == info2["residual_norms"]


# catches: AmgX cycles (on the GPU) that are not symmetric positive definite maps for the auxiliary matrices of high
# degree, or AMS and ADS cycles with them that are not
@needs_amgx
@pytest.mark.parametrize("family, cls", [("N1curl", AMS), ("RT", ADS)])
def test_amgx_cycles_are_symmetric_positive_definite(family, cls):
    space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=2), family, 3, 1.0, 1.0)
    dense = A.to_dense()
    A = SparseMatrix(A.values.cuda(), A.row_indices.cuda(), A.col_indices.cuda(), shape=tuple(A.shape))
    B = cls(A, space, essential=True)
    assert B.auxiliary_solver == "amgx"
    for name, (P, Pt, cycle) in B._corrections.items():
        if name == "C":
            continue
        Pd = P.to_dense().cpu()
        check_symmetric_positive_definite(full_basis(cycle, Pd.shape[1], "cuda"), Pd.T @ dense @ Pd,
                                          symmetry=1e-10)
    check_symmetric_positive_definite(full_basis(B, A.shape[0], "cuda"), dense, symmetry=1e-10, tolerance=1e-8)


# catches: Galerkin products in column blocks (taken on a GPU when the product A P has many intermediate products)
# that differ from the whole product, miss a block or come unsorted
def test_galerkin_products_in_blocks(monkeypatch):
    from tensormesh.space import nodal_interpolation
    from tensormesh.space import auxiliary

    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=3)
    W, A = system(mesh, "N1curl", 2, 1.0, 1.0)
    P = auxiliary._columns(nodal_interpolation(FunctionSpace(mesh, "Lagrange", 2), W, essential=True), 1, 3)
    whole = auxiliary._galerkin(P, A)
    monkeypatch.setitem(auxiliary._GALERKIN_BUDGET, "cpu", 3000)
    blocked = auxiliary._galerkin(P, A)
    assert torch.equal(blocked.row_indices, whole.row_indices) and torch.equal(blocked.col_indices, whole.col_indices)
    assert relative(blocked.values, whole.values) < 1e-14


# catches: a Galerkin product that fails instead of splitting a block that runs out of memory or of cuSPARSE's
# resources (the setup of ADS for "RT" 2 on 2.6 million DOFs), that splits on other errors, that loses or
# misplaces the columns of the halves, whether the product was taken whole or in blocks, or that takes blocks
# on the CPU by default (each block sorts A and Pᵀ again)
@pytest.mark.parametrize("budget", [None, 30000])
def test_galerkin_products_split_blocks_out_of_resources(monkeypatch, budget):
    from tensormesh.space import auxiliary, nodal_interpolation

    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=3)
    W, A = system(mesh, "N1curl", 2, 1.0, 1.0)
    P = auxiliary._columns(nodal_interpolation(FunctionSpace(mesh, "Lagrange", 2), W, essential=True), 1, 3)
    whole = auxiliary._galerkin(P, A)
    if budget is not None:
        monkeypatch.setitem(auxiliary._GALERKIN_BUDGET, "cpu", budget)
    product, widths, limit = auxiliary._block_product, [], [P.shape[1]]

    def limited(Pt, M, block):
        widths.append(block.shape[1])
        if block.shape[1] > limit[0]:
            raise RuntimeError("CUDA error: insufficient resources when calling `cusparseSpGEMM_compute(...)`")
        return product(Pt, M, block)

    monkeypatch.setattr(auxiliary, "_block_product", limited)
    auxiliary._galerkin(P, A)
    assert (len(widths) > 1) == (budget is not None)
    limit[0], widths[:] = max(widths) // 3, []                  # the widest blocks of that run fail now
    split = auxiliary._galerkin(P, A)
    assert max(widths) > limit[0] and sum(width for width in widths if width <= limit[0]) == P.shape[1], widths
    assert torch.equal(split.row_indices, whole.row_indices) and torch.equal(split.col_indices, whole.col_indices)
    assert relative(split.values, whole.values) < 1e-14

    def broken(Pt, M, block):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(auxiliary, "_block_product", broken)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        auxiliary._galerkin(P, A)


# catches: "auto" resolving to a solver that is not installed, an AmgX configuration that drops the defaults
# or passes a malformed string on, an AmgX factory that accepts CPU matrices
def test_auxiliary_solver_choice():
    import json

    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    expected = "amg" if importlib.util.find_spec("pyamg") is not None else "direct"
    assert AMS(A, W, essential=True).auxiliary_solver == expected
    assert AMS(A, W, essential=True, vector="block").auxiliary_solver == "direct"
    config = json.loads(amgx_solver({"presweeps": 2, "postsweeps": 2}).config)
    assert config["config_version"] == 2
    assert config["solver"] == {**AMGX_CONFIG, "smoother": dict(AMGX_CONFIG["smoother"]), "presweeps": 2,
                                "postsweeps": 2}
    assert json.loads(amgx_solver().config)["solver"] == {**AMGX_CONFIG, "smoother": dict(AMGX_CONFIG["smoother"])}
    # the defaults are read-only, and a change passed to the factory does not reach them
    with pytest.raises(TypeError):
        AMGX_CONFIG["presweeps"] = 2
    with pytest.raises(TypeError):
        AMGX_CONFIG["smoother"]["solver"] = "JACOBI"
    config = json.loads(amgx_solver({"smoother": {"scope": "smoother", "solver": "MULTICOLOR_GS"}}).config)
    assert config["solver"]["smoother"]["solver"] == "MULTICOLOR_GS"
    assert AMGX_CONFIG["smoother"]["solver"] == "JACOBI_L1"
    text = '{"config_version": 2, "solver": {"solver": "AMG", "max_iters": 1}}'
    assert amgx_solver(text).config == text
    with pytest.raises(ValueError, match="config_version"):
        amgx_solver("solver=AMG")
    with pytest.raises(TypeError, match="config"):
        amgx_solver(3)
    with pytest.raises(ValueError, match="CUDA matrix"):
        AMS(A, W, essential=True, solver="amgx")


# catches: the AmgX cycle (on the GPU) as an auxiliary solver of AMS or ADS that is not symmetric or not uniform
@needs_amgx
@pytest.mark.parametrize("family, cls", [("N1curl", AMS), ("RT", ADS)])
def test_amgx_auxiliary_solver(family, cls):
    counts = []
    for cells in (4, 8):
        space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=cells), family, 1, 1.0, 1e-2)
        A = SparseMatrix(A.values.cuda(), A.row_indices.cuda(), A.col_indices.cuda(), shape=tuple(A.shape))
        counts.append(iterations(cls(A, space, essential=True, solver="amgx"), rhs(A.shape[0]).cuda()))
    assert counts[1] <= 30 and counts[1] <= counts[0] + 5, counts


def test_preconditioner_errors():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    with pytest.raises(ValueError, match="'N1curl'"):
        AMS(A, FunctionSpace(mesh, "RT", 1), essential=True)
    with pytest.raises(ValueError, match="pass the matrix on those DOFs"):
        AMS(A, W)
    with pytest.raises(ValueError, match="solver"):
        AMS(A, W, essential=True, solver="nonsense")
    with pytest.raises(ValueError, match="vector='block' needs"):
        AMS(A, W, essential=True, solver="amg", vector="block")
    with pytest.raises(ValueError, match="smoother"):
        AMS(A, W, essential=True, solver="direct", smoother="gauss_seidel")
    Q2, A2 = system(structured_box((0, 0), (1, 1), cells=2), "RT", 1, 1.0, 1.0)
    with pytest.raises(ValueError, match="3-D"):
        ADS(A2, Q2, essential=True)


def dense_gradients(A, b, weights):
    """The gradients of ``(weights * A⁻¹ b).sum()`` in ``b`` and the values of ``A`` by a dense solve."""
    values = A.values.detach().clone().requires_grad_(True)
    dense = torch.zeros(A.shape, dtype=DT).index_put((A.row_indices, A.col_indices), values, accumulate=True)
    b = b.detach().clone().requires_grad_(True)
    return torch.autograd.grad((weights * torch.linalg.solve(dense, b)).sum(), (b, values))


# catches: an adjoint solve to the absolute tolerance of the forward solve, which does not scale with ∂L/∂x: below
# atol it stopped before the first step (zero gradients), above it early; the gradients must be as accurate for a
# small as for a large ∂L/∂x, from a solve with atol > 0
def test_adjoint_solve_is_scale_invariant():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 0.5)
    values = A.values.detach().clone().requires_grad_(True)
    ams = AMS(SparseMatrix(values, A.row_indices, A.col_indices, shape=A.shape), W, essential=True, solver="direct")
    for scale in (1e-6, 1.0, 1e6):
        b = (1e8 * rhs(A.shape[0])).requires_grad_(True)            # rtol ||b|| > atol: an accurate x
        weights = scale * rhs(A.shape[0], 3)
        x, info = ams.solve(b, rtol=1e-12, atol=1e-4, return_info=True)
        grad_b, grad_v = torch.autograd.grad((weights * x).sum(), (b, values))
        ref_b, ref_v = dense_gradients(A, b, weights)
        assert info["adjoint_converged"] and info["adjoint_iterations"] > 0, info
        assert relative(grad_b, ref_b) < 1e-9 and relative(grad_v, ref_v) < 1e-9, scale


# catches: an adjoint solve that does not converge (or breaks down) without a word, while the forward solve warns:
# both warn, and the report says which
def test_adjoint_solve_reports_non_convergence():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 0.5)
    ams = AMS(A, W, essential=True, solver="direct", smoother="l1_jacobi", sweeps=1)
    b = rhs(A.shape[0]).requires_grad_(True)
    with pytest.warns(UserWarning, match="did not converge in 2 iterations"):
        x, info = ams.solve(b, rtol=1e-12, maxiter=2, return_info=True)
    with pytest.warns(UserWarning, match="adjoint conjugate gradients .* did not converge in 2 iterations"):
        x.sum().backward()
    assert not info["converged"] and not info["adjoint_converged"] and info["adjoint_iterations"] == 2
    assert info["breakdown"] is None and info["adjoint_breakdown"] is None


# catches: conjugate gradients that runs to maxiter on a breakdown (an indefinite matrix or preconditioner, values
# that are not finite) instead of stopping with the reason, or on a zero right-hand side from a nonzero start
def test_conjugate_gradients_breakdown_and_trivial_cases():
    from tensormesh.space.auxiliary import _pcg

    n = 6
    eye = torch.ones(n, dtype=DT)
    b = rhs(n)
    indefinite = torch.tensor([1.0, 2.0, 3.0, -1.0, 4.0, 5.0], dtype=DT)
    out = _pcg(lambda v: indefinite * v, b, lambda r: r, None, 1e-12, 0.0, 100)
    assert not out["converged"] and out["iterations"] < n and "pᵀ A p" in out["breakdown"]
    out = _pcg(lambda v: eye * v, b, lambda r: -r, None, 1e-12, 0.0, 100)
    assert not out["converged"] and out["iterations"] == 0 and "rᵀ z" in out["breakdown"]
    out = _pcg(lambda v: eye * v, b, lambda r: r * float("nan"), None, 1e-12, 0.0, 100)
    assert not out["converged"] and out["breakdown"] is not None
    out = _pcg(lambda v: eye * v, torch.zeros(n, dtype=DT), lambda r: r, rhs(n, 1), 0.0, 0.0, 100)
    assert out["converged"] and out["iterations"] == 0 and not bool(out["x"].any())
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    ams = AMS(A, W, essential=True, solver="direct")
    x, info = ams.solve(torch.zeros(A.shape[0], dtype=DT), x0=rhs(A.shape[0]), return_info=True)
    assert info["converged"] and info["iterations"] == 0 and not bool(x.any())
    # a preconditioner that is not positive definite: the solve stops at once and says so
    ams._smooth = lambda r, x=None: -r if x is None else x - r
    ams._steps = []
    with pytest.warns(UserWarning, match="broke down after 0 iterations: rᵀ z"):
        _, info = ams.solve(rhs(A.shape[0]), return_info=True)
    assert not info["converged"] and "preconditioner is not positive definite" in info["breakdown"]


# catches: complex vectors whose imaginary part is dropped without a word (the matrix must be real)
def test_complex_vectors_are_rejected():
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    W, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    ams = AMS(A, W, essential=True, solver="direct")
    z = rhs(A.shape[0]).to(torch.complex128) * (1 + 1j)
    with pytest.raises(TypeError, match="r must be real"):
        ams(z)
    with pytest.raises(TypeError, match="b must be real"):
        ams.solve(z)
    with pytest.raises(TypeError, match="x0 must be real"):
        ams.solve(rhs(A.shape[0]), x0=z)


# catches: matrices that are not positive definite going into the setup without a clear error: β = 0 (the gradient
# matrix of AMS and the curl matrix of ADS are then the round-off of their products, which an auxiliary solver
# takes for a matrix), a negative definite matrix, values that are not finite; and gradient=False, which takes the
# singular curl-curl matrix of β = 0 for consistent right-hand sides
@pytest.mark.parametrize("solver", ["direct", pytest.param("amg", marks=needs_pyamg)])
def test_matrices_that_are_not_positive_definite(solver):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=3)
    W, A = system(mesh, "N1curl", 1, 1.0, 0.0)
    with pytest.raises(ValueError, match=r"Gᵀ A G is not positive definite.*β = 0.*gradient=False"):
        AMS(A, W, essential=True, solver=solver)
    singular = AMS(A, W, essential=True, solver=solver, gradient=False)
    b = A @ rhs(A.shape[0])                                          # in the range of A
    x = singular.solve(b, rtol=1e-8)
    assert float((A @ x - b).norm()) <= 1e-7 * float(b.norm())
    Q, A_div = system(mesh, "RT", 1, 1.0, 0.0)
    # Cᵀ A C is the round-off of the products here, and how the assembly rounds depends on the machine: a diagonal
    # with zeros (the error), or a positive one (a warning, and conjugate gradients stops at the first step that is
    # not positive definite); test_auxiliary_matrix_round_off checks both with exact values
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            ads = ADS(A_div, Q, essential=True, solver=solver)
        except ValueError as error:
            assert re.search(r"Cᵀ A C is not positive definite.*β = 0", str(error)), error
            ads = None
    if ads is not None:
        messages = [str(w.message) for w in caught]
        assert any(re.search(r"Cᵀ A C is no larger than the round-off of its products.*β = 0", m)
                   for m in messages), messages
        with pytest.warns(UserWarning, match="broke down"):
            _, info = ads.solve(rhs(A_div.shape[0]), return_info=True)
        assert not info["converged"] and info["iterations"] < 10
    _, A_neg = system(mesh, "N1curl", 1, 1.0, -1000.0)
    with pytest.raises(ValueError, match="negative diagonal entries"):
        AMS(A_neg, W, essential=True, solver=solver)
    values = A_neg.values.clone()
    values[0] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        AMS(SparseMatrix(values, A_neg.row_indices, A_neg.col_indices, shape=tuple(A_neg.shape)), W,
            essential=True, solver=solver)


# catches: a check of the auxiliary matrices that takes the round-off of a product that vanishes in exact arithmetic
# for a positive definite matrix, or that flags one above the round-off (the values are exact in any order of the sums)
def test_auxiliary_matrix_round_off():
    from tensormesh.space.auxiliary import _auxiliary_matrix

    def matrix(rows):
        dense = torch.tensor(rows, dtype=DT)
        row, col = dense.nonzero(as_tuple=True)
        return SparseMatrix(dense[row, col], row, col, shape=tuple(dense.shape))

    eps = torch.finfo(DT).eps
    P = matrix([[1.0], [1.0]])
    # Pᵀ A P = 0: an error
    with pytest.raises(ValueError, match=r"Pᵀ A P is not positive definite: 1 of its 1 diagonal entries.*the cause"):
        _auxiliary_matrix(P, matrix([[1.0, -1.0], [-1.0, 1.0]]), "Pᵀ A P", "the cause")
    # Pᵀ A P = 2 eps, below the bound eps · max|P| · max(|P|ᵀ l1) = eps (4 + 2 eps): a warning
    with pytest.warns(UserWarning, match=r"Pᵀ A P is no larger than the round-off of its products.*the cause"):
        Q = _auxiliary_matrix(P, matrix([[1.0, -1.0], [-1.0, 1.0 + 2 * eps]]), "Pᵀ A P", "the cause")
    assert float(Q @ torch.ones(1, dtype=DT)) == 2 * eps
    # Pᵀ A P = 8 eps, above it: neither
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the auxiliary matrix")
        Q = _auxiliary_matrix(P, matrix([[1.0, -1.0], [-1.0, 1.0 + 8 * eps]]), "Pᵀ A P", "the cause")
    assert float(Q @ torch.ones(1, dtype=DT)) == 8 * eps


# catches: an empty matrix (every DOF on an essential facet) that fails in the setup (the power iteration of the
# smoother, the auxiliary solvers of empty spaces) instead of giving the empty map
def test_empty_matrix():
    import meshio
    import numpy as np

    from tensormesh import Mesh

    tet = Mesh(meshio.Mesh(points=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                           cells=[("tetra", np.array([[0, 1, 2, 3]]))]))
    empty = SparseMatrix(torch.zeros(0, dtype=DT), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                         shape=(0, 0))
    for family, cls in (("N1curl", AMS), ("RT", ADS)):
        B = cls(empty, FunctionSpace(tet, family, 1), essential=True)
        assert B(torch.zeros(0, dtype=DT)).shape == (0,)
        x, info = B.solve(torch.zeros(0, dtype=DT), return_info=True)
        assert x.shape == (0,) and info["converged"]


# catches: a direct solver that swallows every error of torch-sla's factorization (a singular matrix, lack of
# memory) and falls back to SciPy's SuperLU without a word: only a backend that is not available falls back, with
# a warning
def test_direct_solver_falls_back_only_where_a_backend_is_missing(monkeypatch):
    mesh = structured_box((0, 0, 0), (1, 1, 1), cells=2)
    _, A = system(mesh, "N1curl", 1, 1.0, 1.0)
    b = rhs(A.shape[0])
    expected = torch.linalg.solve(A.to_dense(), b)

    def missing(self, **kwargs):
        raise RuntimeError("cuDSS backend is not available. Install with: pip install nvidia-cudss-cu12")

    def failing(self, **kwargs):
        raise RuntimeError("the factorization failed: the matrix is singular")

    monkeypatch.setattr(SparseMatrix, "factorize", missing, raising=False)
    with pytest.warns(UserWarning, match="SciPy's SuperLU"):
        solve = direct_solver(A)
    assert relative(solve(b), expected) < 1e-12
    monkeypatch.setattr(SparseMatrix, "factorize", failing, raising=False)
    with pytest.raises(RuntimeError, match="singular"):
        direct_solver(A)


# catches: options that are not uniform preconditioners: one solver of the vector matrix (vector="block", whose
# counts with exact solves are level, also for ADS at a jump of α), and a cycle in single precision
@pytest.mark.parametrize("family, cls", [("N1curl", AMS), ("RT", ADS)])
def test_block_vector_and_single_precision(family, cls):
    counts = {}
    for cells in (3, 4):
        mesh = structured_box((0, 0, 0), (1, 1, 1), cells=cells)
        space, A = system(mesh, family, 2, 1.0, 1e-2)
        counts[cells] = iterations(cls(A, space, essential=True, solver="direct", vector="block"), rhs(A.shape[0]))
    assert counts[4] <= 20 and counts[4] <= counts[3] + 3, counts
    with pytest.raises(ValueError, match="vector='block' needs"):
        cls(A, space, essential=True, solver="amgx", vector="block")
    single = SparseMatrix(A.values.float(), A.row_indices, A.col_indices, shape=tuple(A.shape))
    B = cls(single, space, essential=True, solver="direct")
    x, info = B.solve(rhs(A.shape[0]).float(), rtol=1e-4, return_info=True)
    assert x.dtype == torch.float32 and B(rhs(A.shape[0])).dtype == torch.float32
    assert info["converged"] and info["iterations"] <= 20, info["iterations"]
