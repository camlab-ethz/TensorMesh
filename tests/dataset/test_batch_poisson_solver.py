"""``BatchPoissonSolver.assemble_rhs`` returns the right-hand side that ``solve`` uses.

``BatchPoissonSolver`` condenses its stiffness matrix once, in the
constructor, so ``solver.K`` is the inner block ``K_ii``, and it solves with
zero Dirichlet data. The right-hand side that ``solve`` builds for sources
``f`` is the load vector ``F = M f`` (``f`` interpolated from its nodal
values, ``M`` the mass matrix) restricted to the inner nodes, in the dtype of
``M f``; ``assemble_rhs`` returns exactly that. It used to call a source-term
assembler that the solver never creates (``AttributeError``) and then to hand
the condensed ``K`` back to the condenser, whose shape check rejects it
(``AssertionError``). The tests check

1. ``assemble_rhs`` of one source ``[n_points]``, a batch of one
   ``[1, n_points]`` and a batch ``[batch, n_points]``: equal to the
   right-hand side of ``solve``, in the dtype of ``M f``, for the class
   default (generated float64 mesh, default ``dtype``, float32 sources as in
   its docstring example), a float32 mesh with float32 and with float64
   sources, and float64 throughout; and close to ``F = M f`` built here from
   the exact P1 element mass matrices, on a 2-D and a 3-D mesh;
2. that ``solve`` returns the solution of ``K_ii u_i = F_i`` for the ``F_i``
   of ``assemble_rhs``, with zeros on the boundary;
3. both on CUDA, where ``M f`` sums with atomics, so that two evaluations
   agree to rounding instead of bit for bit;
4. that the solution for ``assemble_rhs`` converges to
   ``u = sin(pi x) sin(pi y)``, the solution of ``-laplace(u) = 2 pi^2 u`` on
   the unit square with zero Dirichlet data, at second order in L2
   (analytical reference).

The dtype of the results is pinned only for ``assemble_rhs`` (the dtype of
``M f``, which is that of the right-hand side of ``solve``). The dtype
handling of ``solve`` itself is left alone: on the CPU it raises for a
float32 mesh with float64 sources (SciPy's float32 LU rejects the float64
right-hand side), on CUDA it returns float32 there, so the ``solve`` tests
skip that configuration and compare values, not dtypes.

gmsh generates different meshes on different platforms, so nothing depends
on the exact mesh: the references are computed on the mesh at hand, the inner
nodes are the nodes off the boundary of the unit square or cube, and the
convergence order takes the mesh size from the number of cells.
"""
import math

import pytest
import torch

from tensormesh import Mesh
from tensormesh.dataset.equation import BatchPoissonSolver


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

F32, F64 = torch.float32, torch.float64
BATCH = 3
# Unit square: about 150 nodes, 100 inner; unit cube: about 700 nodes, 200 inner.
CHARA_LENGTH = {2: 0.1, 3: 0.125}
# Measured values in parentheses. assemble_rhs against the exact P1 load
# vector, by mesh dtype (5e-16; float32 assembly, about 1e-7).
RHS_RTOL = {F64: 1e-12, F32: 1e-5}
# Two evaluations of M f on CUDA, by dtype of the result (3e-16, 1.2e-7).
CUDA_RTOL = {F64: 1e-12, F32: 1e-5}
# solve against a float64 dense solve, by dtype of K (1e-15, 3e-7).
SOLVE_RTOL = {F64: 1e-10, F32: 1e-5}
# Manufactured solution: L2 error at chara_length 0.1 and order between 0.1 and
# 0.05, measured 5.6e-3 and 1.94 on one platform (meshes differ on others).
L2_ERROR_MAX = 1.5e-2
ORDER_MIN = 1.6

# Mesh dtype, ``dtype`` argument of the solver (None: not passed, the default
# float32), source dtype.
DTYPE_CONFIGS = {
    "default": (F64, None, F32),            # the class docstring example
    "f32-mesh-f64-sources": (F32, None, F64),
    "f32": (F32, F32, F32),
    "f64": (F64, F64, F64),
}
# solve raises on the CPU for a float32 mesh with float64 sources (see above).
SOLVE_CONFIGS = ["default", "f32", "f64"]
# Leading shape of the sources: one source, a batch of one, a batch.
SOURCE_SHAPES = {"one": (), "batch-of-one": (1,), "batch": (BATCH,)}


def _mesh(dim, chara_length=None, dtype=F64):
    """A fresh mesh of the unit square (P1 triangles) or the unit cube (P1 tetrahedra)."""
    chara_length = chara_length or CHARA_LENGTH[dim]
    if dim == 2:
        mesh = Mesh.gen_rectangle(chara_length=chara_length)
    else:
        mesh = Mesh.gen_cube(chara_length=chara_length)
    return mesh.float() if dtype == F32 else mesh


def _solver(config, device="cpu"):
    """A solver on the unit square for one of ``DTYPE_CONFIGS``."""
    mesh_dtype, solver_dtype, _ = DTYPE_CONFIGS[config]
    kwargs = {} if solver_dtype is None else {"dtype": solver_dtype}
    return BatchPoissonSolver(_mesh(2, dtype=mesh_dtype), device=device, **kwargs)


def _inner_nodes(points):
    """Nodes off the boundary of the unit square or cube, found from their coordinates."""
    points = points.detach().cpu()
    return ((points > 1e-9) & (points < 1 - 1e-9)).all(dim=1)


def _load_vector(mesh, f):
    """``F = M f`` with the exact P1 mass matrix, assembled cell by cell.

    On a simplex ``T`` of dimension ``d``, the integral of ``phi_i phi_j`` is
    ``|T| (1 + delta_ij) / ((d + 1) (d + 2))``, so the cell contributes
    ``|T| (f_i + sum_j f_j) / ((d + 1) (d + 2))`` to node ``i``. ``f`` has
    shape ``[n_points]`` or ``[n_points, batch]``; the result is float64 on
    the CPU.
    """
    cells = mesh.elements().detach().cpu()                       # [n_cells, d + 1]
    d = cells.shape[1] - 1
    x = mesh.points.detach().cpu().to(torch.float64)
    assert x.shape[1] == d, "the reference handles linear simplices only"
    volume = torch.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]]).abs() / math.factorial(d)
    f = f.detach().cpu().to(torch.float64)
    f_cell = f[cells]                                            # [n_cells, d + 1, ...]
    weight = (volume / ((d + 1) * (d + 2))).reshape(-1, *[1] * (f_cell.dim() - 1))
    contribution = weight * (f_cell + f_cell.sum(dim=1, keepdim=True))
    F = torch.zeros_like(f)
    F.index_add_(0, cells.reshape(-1), contribution.reshape(-1, *f.shape[1:]))
    return F


def _sources(n_points, seed, device="cpu"):
    """One source ``[n_points]`` and a batch ``[BATCH, n_points]``, float64."""
    gen = torch.Generator().manual_seed(seed)
    one = torch.randn(n_points, generator=gen, dtype=torch.float64)
    batch = torch.randn(BATCH, n_points, generator=gen, dtype=torch.float64)
    return one.to(device), batch.to(device)


def _source(n_points, lead, dtype, seed, device="cpu"):
    """Sources of shape ``[*lead, n_points]`` and the given dtype."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*lead, n_points, generator=gen, dtype=F64).to(dtype).to(device)


def _rhs_of_solve(solver, f, inner):
    """The right-hand side ``solve`` builds for ``f``: the inner rows of ``M f``."""
    rows = f.reshape(-1, f.shape[-1])                            # [batch, n_points]
    F = (solver.M_full @ rows.T)[inner.to(rows.device)].T      # [batch, n_inner]
    return F.reshape(*f.shape[:-1], F.shape[-1])


def _reference_rhs(solver, f, inner):
    """The exact P1 load vector at the inner nodes, float64, in the shape of ``assemble_rhs(f)``."""
    rows = f.reshape(-1, f.shape[-1])
    F = _load_vector(solver.mesh, rows.T)[inner].T
    return F.reshape(*f.shape[:-1], F.shape[-1])


def _assert_rhs(F, F_ref, rtol=RHS_RTOL[F64]):
    torch.testing.assert_close(F.cpu().to(F_ref.dtype), F_ref, rtol=rtol,
                               atol=rtol * F_ref.abs().max().item())


def _assert_solves(solver, u, F, inner):
    """``u`` solves ``K_ii u_i = F`` to the precision of ``K`` and is zero on the boundary."""
    rows = F.detach().cpu().double().reshape(-1, F.shape[-1])   # [batch, n_inner]
    u_ref = torch.linalg.solve(solver.K.to_dense().cpu().double(), rows.T).T.reshape(F.shape)
    u = u.detach().cpu()
    rtol = SOLVE_RTOL[solver.K.dtype]
    torch.testing.assert_close(u[..., inner].double(), u_ref, rtol=rtol,
                               atol=rtol * u_ref.abs().max().item())
    assert (u[..., ~inner] == 0).all()


@pytest.fixture(scope="module", params=[2, 3], ids=["2d", "3d"])
def solver(request):
    return BatchPoissonSolver(_mesh(request.param), device="cpu", dtype=torch.float64)


def test_assemble_rhs_one_source(solver):
    """One source ``[n_points]`` gives ``M f`` at the inner nodes, ``[n_inner]``."""
    f, _ = _sources(solver.n_points, seed=0)
    inner = _inner_nodes(solver.mesh.points)

    F = solver.assemble_rhs(f)

    assert F.shape == (int(inner.sum()),) == (solver.n_inner,)
    assert F.dtype == torch.float64
    _assert_rhs(F, _load_vector(solver.mesh, f)[inner])


def test_assemble_rhs_batch(solver):
    """A batch ``[batch, n_points]`` gives one row ``M f_b`` per source."""
    _, f = _sources(solver.n_points, seed=1)
    inner = _inner_nodes(solver.mesh.points)

    F = solver.assemble_rhs(f)

    assert F.shape == (BATCH, solver.n_inner)
    _assert_rhs(F, _load_vector(solver.mesh, f.T)[inner].T)
    # every row is the result for that source alone, also on later calls
    for b in range(BATCH):
        _assert_rhs(solver.assemble_rhs(f[b]), F[b])
    _assert_rhs(solver.assemble_rhs(f), F)


def test_solve_solves_for_the_assembled_rhs(solver):
    """``solve(f)`` solves ``K u_i = assemble_rhs(f)`` and is zero on the boundary."""
    _, f = _sources(solver.n_points, seed=2)
    inner = _inner_nodes(solver.mesh.points)

    u = solver.solve(f)

    assert u.shape == (BATCH, solver.n_points)
    _assert_solves(solver, u, solver.assemble_rhs(f), inner)


@pytest.mark.parametrize("shape", SOURCE_SHAPES)
@pytest.mark.parametrize("config", DTYPE_CONFIGS)
def test_assemble_rhs_is_the_rhs_of_solve(config, shape):
    """``assemble_rhs(f)`` is the right-hand side ``solve`` builds for ``f``, bit
    for bit and in the dtype of ``M f``, for every dtype configuration and for
    one source, a batch of one and a batch."""
    mesh_dtype, _, src_dtype = DTYPE_CONFIGS[config]
    solver = _solver(config)
    f = _source(solver.n_points, SOURCE_SHAPES[shape], src_dtype, seed=4)
    inner = _inner_nodes(solver.mesh.points)

    F = solver.assemble_rhs(f)

    assert F.shape == (*SOURCE_SHAPES[shape], solver.n_inner)
    assert F.dtype == torch.promote_types(mesh_dtype, src_dtype)
    torch.testing.assert_close(F, _rhs_of_solve(solver, f, inner), rtol=0, atol=0)
    _assert_rhs(F, _reference_rhs(solver, f, inner), rtol=RHS_RTOL[mesh_dtype])


@pytest.mark.parametrize("shape", SOURCE_SHAPES)
@pytest.mark.parametrize("config", SOLVE_CONFIGS)
def test_solve_solves_for_assemble_rhs(config, shape):
    """``solve(f)`` solves ``K u_i = assemble_rhs(f)`` and is zero on the boundary,
    for one source, a batch of one and a batch, in the shape of ``f``."""
    _, _, src_dtype = DTYPE_CONFIGS[config]
    solver = _solver(config)
    f = _source(solver.n_points, SOURCE_SHAPES[shape], src_dtype, seed=5)
    inner = _inner_nodes(solver.mesh.points)

    u = solver.solve(f)

    assert u.shape == f.shape
    _assert_solves(solver, u, solver.assemble_rhs(f), inner)


def test_manufactured_solution_converges_at_second_order():
    """``-laplace(u) = 2 pi^2 u`` on the unit square, ``u = sin(pi x) sin(pi y)``,
    zero Dirichlet data: the solution for the right-hand side of
    ``assemble_rhs`` converges to ``u`` at second order in L2."""
    errors, n_cells = [], []
    for chara_length in (0.1, 0.05):
        solver = BatchPoissonSolver(_mesh(2, chara_length), device="cpu", dtype=torch.float64)
        x, y = solver.mesh.points.T
        u = torch.sin(math.pi * x) * torch.sin(math.pi * y)

        F = solver.assemble_rhs(2 * math.pi ** 2 * u)
        u_h = solver.condenser.recover(torch.linalg.solve(solver.K.to_dense(), F))

        e = u_h - u
        errors.append(math.sqrt(float(e @ _load_vector(solver.mesh, e))))
        n_cells.append(solver.mesh.n_elements)

    # mesh size ~ n_cells ** (-1/2) in 2-D
    order = 2 * math.log(errors[0] / errors[1]) / math.log(n_cells[1] / n_cells[0])
    assert errors[0] < L2_ERROR_MAX, errors
    assert order > ORDER_MIN, (order, errors, n_cells)


@needs_cuda
@pytest.mark.parametrize("dim", [2, 3], ids=["2d", "3d"])
def test_assemble_rhs_cuda(dim):
    """On CUDA, ``assemble_rhs`` gives the same load vectors, on the device."""
    solver = BatchPoissonSolver(_mesh(dim), device="cuda", dtype=torch.float64)
    one, batch = _sources(solver.n_points, seed=3, device="cuda")
    inner = _inner_nodes(solver.mesh.points)

    F_one, F_batch = solver.assemble_rhs(one), solver.assemble_rhs(batch)

    assert F_one.device.type == F_batch.device.type == "cuda"
    assert F_one.shape == (solver.n_inner,) and F_batch.shape == (BATCH, solver.n_inner)
    _assert_rhs(F_one, _load_vector(solver.mesh, one)[inner])
    _assert_rhs(F_batch, _load_vector(solver.mesh, batch.T)[inner].T)


@needs_cuda
@pytest.mark.parametrize("config", DTYPE_CONFIGS)
def test_assemble_rhs_is_the_rhs_of_solve_cuda(config):
    """On CUDA, ``assemble_rhs(f)`` is the right-hand side of ``solve`` to rounding,
    in the dtype of ``M f``, on the device, for every source shape."""
    mesh_dtype, _, src_dtype = DTYPE_CONFIGS[config]
    solver = _solver(config, device="cuda")
    inner = _inner_nodes(solver.mesh.points)
    for lead in SOURCE_SHAPES.values():
        f = _source(solver.n_points, lead, src_dtype, seed=6, device="cuda")

        F = solver.assemble_rhs(f)

        assert F.device.type == "cuda" and F.shape == (*lead, solver.n_inner)
        assert F.dtype == torch.promote_types(mesh_dtype, src_dtype)
        rhs = _rhs_of_solve(solver, f, inner)
        rtol = CUDA_RTOL[F.dtype]
        torch.testing.assert_close(F, rhs, rtol=rtol, atol=rtol * rhs.abs().max().item())
        _assert_rhs(F, _reference_rhs(solver, f, inner), rtol=RHS_RTOL[mesh_dtype])


@needs_cuda
@pytest.mark.parametrize("config", SOLVE_CONFIGS)
def test_solve_solves_for_assemble_rhs_cuda(config):
    """On CUDA, ``solve(f)`` solves ``K u_i = assemble_rhs(f)``, for every source shape."""
    _, _, src_dtype = DTYPE_CONFIGS[config]
    solver = _solver(config, device="cuda")
    inner = _inner_nodes(solver.mesh.points)
    for lead in SOURCE_SHAPES.values():
        f = _source(solver.n_points, lead, src_dtype, seed=7, device="cuda")

        u = solver.solve(f)

        assert u.device.type == "cuda" and u.shape == f.shape
        _assert_solves(solver, u, solver.assemble_rhs(f), inner)
