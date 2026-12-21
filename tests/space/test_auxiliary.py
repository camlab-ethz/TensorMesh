"""Tests of the auxiliary-space preconditioners ``AMS`` and ``ADS``.

Hiptmair and Xu, Nodal auxiliary space preconditioning in H(curl) and H(div) spaces, SIAM J. Numer. Anal. 45
(2007); Kolev and Vassilevski, Parallel auxiliary space AMG for H(curl) problems, J. Comput. Math. 27 (2009), and
Parallel auxiliary space AMG solver for H(div) problems, SIAM J. Sci. Comput. 34 (2012).
"""
import importlib.util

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
    from torch_sla.backends.pyamg_backend import PyAMGHierarchy

    build, seen = PyAMGHierarchy.from_scipy_csr.__func__, []

    def capture(cls, A, **options):
        seen.append(options.get("CF"))
        return build(cls, A, **options)

    monkeypatch.setattr(PyAMGHierarchy, "from_scipy_csr", classmethod(capture))
    space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=2), "N1curl", 1, 1.0, 1.0)
    for factory, expected in ((amg_solver(), ("RS", {"second_pass": True})), (amg_solver(CF="RS"), "RS"),
                              (amg_solver("smoothed_aggregation"), None)):
        seen.clear()
        AMS(A, space, essential=True, solver=factory)
        assert seen and all(splitting == expected for splitting in seen), seen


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
    assert config["solver"] == {**AMGX_CONFIG, "presweeps": 2, "postsweeps": 2}
    assert json.loads(amgx_solver().config)["solver"] == AMGX_CONFIG
    text = '{"config_version": 2, "solver": {"solver": "AMG", "max_iters": 1}}'
    assert amgx_solver(text).config == text
    with pytest.raises(ValueError, match="config_version"):
        amgx_solver("solver=AMG")
    with pytest.raises(TypeError, match="config"):
        amgx_solver(3)
    with pytest.raises(ValueError, match="CUDA matrix"):
        AMS(A, W, essential=True, solver="amgx")


# catches: the AmgX cycle (on the GPU) as an auxiliary solver that is not symmetric or not uniform
@needs_amgx
def test_amgx_auxiliary_solver():
    counts = []
    for cells in (4, 8):
        space, A = system(structured_box((0, 0, 0), (1, 1, 1), cells=cells), "N1curl", 1, 1.0, 1e-2)
        A = SparseMatrix(A.values.cuda(), A.row_indices.cuda(), A.col_indices.cuda(), shape=tuple(A.shape))
        counts.append(iterations(AMS(A, space, essential=True, solver="amgx"), rhs(A.shape[0]).cuda()))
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
