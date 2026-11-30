"""State of ``SpaceAssembler``: devices, chunking beyond the matrix, warm caches and second
backwards, inference mode, casts and the points it reads (tests 15, 16, 17, 24 and 25 of section 5
of the assembler design, draft 3; sections 2.3 and 3).

Measured with torch 2.14.1 before these tests were written (job 4070038, measure_torch.py of the
verifier's mock directory): an index tensor created inside ``torch.inference_mode()`` is an
inference tensor whose ``_version`` raises, so ``layout_signature`` raises outside; one created
under ``inference_mode(False)`` is ordinary; a SparseMatrix built inside inference mode keeps the
ordinary index tensors it is given; a geometry tensor cached from points that require grad and
reused raises "Trying to backward through the graph a second time" at the second backward, while a
second graph built from stored leaf points (or from p = base + d, AddBackward saves nothing) works.

Expected values come from ``_reference.py`` (my geometry and bases at the points the assembler must
use) or from the same assembler on the CPU / unchunked. Skipped while ``from tensormesh.space import
SpaceAssembler`` raises ImportError; the CUDA tests also need a GPU.
"""
import pytest
import torch

from tensormesh import Mesh
from tensormesh.mesh import MeshEntities
from tensormesh.operator import Condenser

from . import _reference as R
from . import test_assembler as TA
from ._reference import DT, close

pytestmark = R.needs_assembler
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
TIGHT = dict(rtol=1e-12, atol=1e-12)


def FS(mesh, family, degree):
    return R.api("FunctionSpace")(mesh, family=family, degree=degree)


def n1_assembler(mesh, form=TA.chunk_form):
    V = FS(mesh, "N1curl", 1)
    return V, R.form_class([R.sfield("E", "F")], forward=form, forward_vector=TA.n1_vector).from_spaces({"E": V})


# ======================================================================================
# test 16: chunking beyond the matrix
# ======================================================================================
def vector_all(self, F, x, eps, J, rho, gradrho, w, divw, s):
    return (J * F).sum() + eps * (x * F).sum() + rho * F.sum() + (gradrho * F).sum() + (w * F).sum() * divw + s * F[0]


# catches (test 16): assemble_vector with a batch_size smaller than the mesh that drops the last
# chunk or does not slice element / quadrature / point / field data with the chunk; a field_data on a
# declared field not sliced; every channel at once, batch sizes that do not divide the cell count
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_chunked_vectors_and_channels(name):
    mesh = R.fixture(name)
    E, D = mesh.entities.n_cell, mesh.entities.dim
    V, W = R.space(name, "N1curl", 1), R.space(name, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=TA.chunk_form, forward_vector=vector_all).from_spaces({"E": V})
    Q = asm.n_quadrature
    gen = torch.Generator().manual_seed(161)
    data = dict(element_data={"eps": torch.randn(E, generator=gen, dtype=DT)},
                quadrature_data={"J": torch.randn(E, Q, D, generator=gen, dtype=DT)},
                point_data={"rho": torch.randn(mesh.n_points, generator=gen, dtype=DT)},
                field_data={"w": (W, torch.randn(W.n_dofs, generator=gen, dtype=DT))}, scalar_data={"s": 0.7})
    ref = asm.assemble_vector(**data)
    for bs in (1, 3, E // 2 + 1, E - 1, 2 * E):
        close(asm.assemble_vector(batch_size=bs, **data), ref, what="vector, batch_size %d of %d" % (bs, E), **TIGHT)
    # a declared field with components carrying field_data, chunked
    P = R.space(name, "Lagrange", 2)
    comp = R.form_class([R.sfield("u", "v", components=D)], forward=TA.comp_form).from_spaces({"u": P})
    wv = torch.randn(P.n_dofs, D, generator=gen, dtype=DT)
    A = torch.randn(D, D, generator=gen, dtype=DT)
    full = R.dense(comp(scalar_data={"A": A}, field_data={"w": ("u", wv)}))
    for bs in (1, 4, E - 1):
        close(R.dense(comp(scalar_data={"A": A}, field_data={"w": ("u", wv)}, batch_size=bs)), full,
              what="field_data on a declared field, batch_size %d" % bs, **TIGHT)


# catches (test 16): gradients with respect to data and points lost or different in the chunked
# path (chunk values detached, the in-place scatter breaking the graph, geometry of the whole mesh
# reused per chunk) -- against finite differences with batch sizes smaller than the mesh, and
# against the unchunked gradients
@pytest.mark.parametrize("name, batch_size", [("small-tri6c", 3), ("small-tet", 4), ("tri", 7)])
def test_chunked_gradients(name, batch_size):
    mesh = R.fresh(name)
    V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=TA.chunk_form, forward_vector=TA.n1_vector).from_spaces({"E": V})
    base = TA.gradient_base(mesh, asm, W, seed=162)
    if name != "tri":
        TA.gradient_check(asm, W, base, batch_size=batch_size, seed=163)
    keys = ["mu", "A", "eps", "J", "rho", "w", "points"]
    N = asm.layout.n_dofs
    weights = torch.randn(N, N, generator=torch.Generator().manual_seed(164), dtype=DT)
    grads = []
    for bs in (-1, batch_size):
        t = {k: v.detach().clone().requires_grad_(k in keys) for k, v in base.items()}
        K = asm(points=t["points"], scalar_data={"mu": t["mu"], "A": t["A"]}, element_data={"eps": t["eps"]},
                quadrature_data={"J": t["J"]}, point_data={"rho": t["rho"]}, field_data={"w": (W, t["w"])},
                batch_size=bs)
        grads.append(torch.autograd.grad(TA.functional(K, weights), [t[k] for k in keys]))
    for key, g0, g1 in zip(keys, *grads):
        close(g1, g0, what="gradient with respect to %s, chunked vs unchunked" % key, **TIGHT)


# ======================================================================================
# test 17: warm caches and second backwards
# ======================================================================================
# catches (test 17, 3 "Autograd"): geometry cached from points that require grad (the second
# backward then raises, measured), gradients that do not accumulate correctly over two calls with the
# same leaf points, or with p = base + d passed again; also through assemble_vector and through
# field_data on another space
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet"])
def test_a_second_backward_with_points_that_require_grad(name):
    mesh = R.fresh(name)
    V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=TA.chunk_form, forward_vector=TA.n1_vector).from_spaces({"E": V})
    d = TA.n1_data(mesh, asm.n_quadrature, seed=171)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(172), dtype=DT)
    N = asm.layout.n_dofs
    weights = torch.randn(N, N, generator=torch.Generator().manual_seed(173), dtype=DT)
    wvec = torch.randn(N, generator=torch.Generator().manual_seed(174), dtype=DT)

    def loss(points):
        K = TA.n1_call(asm, d, field_data={"w": (W, w)}, points=points)
        b = TA.n1_vector_call(asm, d, points=points)
        return TA.functional(K, weights) + (b * wvec).sum()
    once = mesh.points.detach().clone().requires_grad_(True)
    loss(once).backward()
    leaf = mesh.points.detach().clone().requires_grad_(True)
    loss(leaf).backward()
    loss(leaf).backward()                                     # a second backward, points passed again
    close(leaf.grad, 2 * once.grad, what="two backwards accumulate", **TIGHT)
    disp = torch.zeros_like(mesh.points, requires_grad=True)
    p = mesh.points.detach() + disp                           # AddBackward: nothing saved (measured)
    loss(p).backward()
    loss(p).backward()
    close(disp.grad, 2 * once.grad, what="p = base + d passed twice", **TIGHT)


# catches (test 17): a warm cache -- asm() followed by asm(points=moved) that serves the geometry of
# the first call, for the matrix, for assemble_vector and for field_data on another space (its own
# evaluator must follow the points too)
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_a_warm_cache_follows_the_moved_points(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=TA.n1_form, forward_vector=TA.n1_vector).from_spaces({"E": V})
    d = TA.n1_data(mesh, asm.n_quadrature, seed=175)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(176), dtype=DT)

    def wform(E, F, w):
        return (w * E).sum() * (w * F).sum()
    TA.n1_call(asm, d)
    TA.n1_vector_call(asm, d)
    asm(func=wform, field_data={"w": (W, w)})                 # every cache warm
    moved = mesh.points + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(177),
                                             dtype=DT)
    A_ref, b_ref = TA.ref_n1(mesh, V, 2, d, points=moved)
    close(R.dense(TA.n1_call(asm, d, points=moved)), A_ref, what="matrix after asm(points=moved)", **TIGHT)
    moved2 = moved + 0.01
    A_ref2, b_ref2 = TA.ref_n1(mesh, V, 2, d, points=moved2)
    close(TA.n1_vector_call(asm, d, points=moved2), b_ref2, what="vector after points=moved2", **TIGHT)
    moved3 = moved2 * 1.05
    Kw = R.dense(asm(points=moved3, func=wform, field_data={"w": (W, w)}))
    rule = R.library_rule(D, 2)
    tE, tW = R.tables(mesh, "N1curl", 1, rule, points=moved3), R.tables(mesh, "RT", 1, rule, points=moved3)
    wq = R.field_tables(tW["value"], w, W.cell_dofs)
    local = torch.einsum("eq,eqd,eqjd,eqk,eqik->eij", tE["JxW"], wq, tE["value"], wq, tE["value"])
    close(Kw, R.place(local, V.cell_dofs, V.cell_dofs, (V.n_dofs, V.n_dofs)),
          what="field_data on another space after points=", **TIGHT)


# ======================================================================================
# test 24: inference mode, state_dict
# ======================================================================================
def snapshot(asm):
    return {k: (v.detach().clone(), v.dtype, v.device) for k, v in asm.state_dict().items()}


def same_state(a, b):
    assert list(a) == list(b), "state_dict keys changed: %s vs %s" % (sorted(set(a) ^ set(b)), list(b)[:5])
    for k in a:
        assert a[k][1] == b[k][1] and a[k][2] == b[k][2] and torch.equal(a[k][0], b[k][0]), "state_dict[%s]" % k


# catches (test 24, section 3): index tensors created inside inference mode on the first call
# (layout_signature, a Condenser and later calls then fail outside: measured, their _version raises),
# geometry cached inside inference mode that breaks a backward outside, a state_dict changed by calls
# (index tensors must be non-persistent buffers; evaluators created for new field_data spaces are not
# part of it, amendment 3)
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_a_first_call_in_inference_mode(name):
    mesh = R.fresh(name)
    V, P = FS(mesh, "N1curl", 1), FS(mesh, "Lagrange", 1)
    asm = R.form_class([R.sfield("E", "F"), R.sfield("phi", "psi")], forward=TA.mixed_n1_p1,
                       forward_vector=lambda self, F, psi, s: s * (F.sum() + psi)).from_spaces({"E": V, "phi": P})
    before = snapshot(asm)
    with torch.inference_mode():
        K0 = asm(scalar_data={"k2": 1.0})
        b0 = asm.assemble_vector(scalar_data={"s": 1.0})
        K0b = asm(scalar_data={"k2": 1.0}, batch_size=3)
    sig = K0.layout_signature                                  # must not raise outside
    assert K0b.layout_signature == sig
    K1 = asm(scalar_data={"k2": 1.0})
    assert K1.layout_signature == sig
    close(R.dense(K1), R.dense(K0), **TIGHT)
    lay = asm.layout
    cond = Condenser(lay.boundary_mask("E") | lay.boundary_mask("phi"), torch.zeros(lay.n_dofs, dtype=DT))
    K_, b_ = cond(K1, b0.clone())
    cond(K0, b0.clone())
    s = torch.tensor(2.0, dtype=DT, requires_grad=True)
    points = mesh.points.detach().clone().requires_grad_(True)
    k2 = torch.tensor(1.5, dtype=DT, requires_grad=True)
    K2 = asm(points=points, scalar_data={"k2": k2})
    b2 = asm.assemble_vector(points=points, scalar_data={"s": s})
    (K2.values.sum() + b2.sum()).backward()
    assert points.grad is not None and k2.grad is not None and s.grad is not None
    asm.update_points(mesh.points)
    asm(scalar_data={"k2": 1.0}, batch_size=2)
    asm(func=lambda E, F: (E * F).sum())
    asm.assemble_vector(func=lambda psi: psi)
    asm(scalar_data={"k2": 1.0}, field_data={"w": ("phi", torch.zeros(P.n_dofs, dtype=DT))},
        func=lambda E, F, w, k2: (E * F).sum() * (1 + w))
    for W in (FS(mesh, "RT", 1), FS(mesh, "DG", 1)):                # new field_data spaces
        asm(field_data={"w": (W, torch.zeros(W.n_dofs, dtype=DT))},
            func=lambda E, F, w: (E * F).sum() * (1 + w.sum()))
    same_state(before, snapshot(asm))


# ======================================================================================
# test 25: state -- casts, update_points, in-place changes, the mesh untouched
# ======================================================================================
# catches (test 25): float32 geometry kept after asm.float(); asm.double() (the precision of the
# truncated points is all double() can give) not restored by update_points with float64 points;
# asm.x after update_points not the new geometry
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_float_double_update_points_restores_double_accuracy(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    V, asm = n1_assembler(mesh, form=TA.n1_form)
    d = TA.n1_data(mesh, asm.n_quadrature, seed=251)
    A_ref, _ = TA.ref_n1(mesh, V, 2, d)
    asm.float()
    K32 = TA.n1_call(asm, d)
    assert K32.values.dtype == torch.float32
    close(R.dense(K32), A_ref, rtol=1e-4, atol=1e-4, what="float32")
    asm.double()
    K = R.dense(TA.n1_call(asm, d))
    assert K.dtype == DT
    gap = float((K - A_ref).abs().max() / A_ref.abs().max())
    assert gap > 1e-12, "control: after float() and double() the points carry float32 precision (%.2e)" % gap
    points64 = mesh.points.detach().clone()
    asm.update_points(points64)
    close(R.dense(TA.n1_call(asm, d)), A_ref, what="double accuracy after update_points", **TIGHT)
    xi, w = R.library_rule(D, 2)
    x, J = R.Geometry(mesh).map(xi)
    close(asm.x, x, what="asm.x after update_points", **TIGHT)
    moved = points64 + 0.02
    asm.update_points(moved)
    close(asm.x, x + 0.02, what="asm.x after a second update_points", **TIGHT)
    close(asm.JxW, w * torch.linalg.det(J).abs(), what="asm.JxW (translation)", **TIGHT)


# catches (test 25, section 3): coordinates read from a copy of the assembler's own instead of the
# evaluators' points buffer (initialised with mesh.points itself), so that an in-place change of
# mesh.points is not seen by the matrix, point data, x or JxW
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_an_in_place_change_of_the_mesh_points_is_seen(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    V, asm = n1_assembler(mesh, form=TA.n1_form)
    d = TA.n1_data(mesh, asm.n_quadrature, seed=252)
    TA.n1_call(asm, d)
    _ = asm.x, asm.JxW
    with torch.no_grad():
        mesh.points.add_(0.02 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(253),
                                            dtype=DT))
    A_ref, b_ref = TA.ref_n1(mesh, V, 2, d)
    close(R.dense(TA.n1_call(asm, d)), A_ref, what="after an in-place change of mesh.points", **TIGHT)
    close(TA.n1_vector_call(asm, d), b_ref, what="vector after the in-place change", **TIGHT)
    xi, _ = R.library_rule(D, 2)
    close(asm.x, R.Geometry(mesh).map(xi)[0], what="asm.x after the in-place change", **TIGHT)


# catches (test 25, section 3): an assembler that holds the mesh or its entities as a submodule, so
# that asm.to(...) or a cast moves or casts them; the mesh points replaced or cast
@pytest.mark.parametrize("name", ["small-tri6c", "small-tet"])
def test_casts_and_moves_leave_the_mesh_untouched(name):
    mesh = R.fresh(name)
    V, asm = n1_assembler(mesh, form=TA.n1_form)
    d = TA.n1_data(mesh, asm.n_quadrature, seed=254)
    TA.n1_call(asm, d)
    assert not any(isinstance(m, (Mesh, MeshEntities)) for m in asm.modules()), \
        [type(m).__name__ for m in asm.modules()]
    ent = mesh.entities

    def snap():
        return [(n, b, b.data_ptr(), b.dtype, b.device) for n, b in ent.named_buffers()]
    before, points, ptr = snap(), mesh.points, mesh.points.data_ptr()
    for cast in (asm.float, asm.double, lambda: asm.to(torch.float32), lambda: asm.to(DT), lambda: asm.to("cpu"),
                 lambda: asm.to(torch.complex128), asm.double):
        cast()
        assert mesh.entities is ent
        after = snap()
        assert [a[0] for a in after] == [b[0] for b in before]
        assert all(a[1] is b[1] and a[2:] == b[2:] for a, b in zip(after, before)), "the entities were touched"
        assert mesh.points is points and mesh.points.dtype == DT and mesh.points.data_ptr() == ptr
    asm.update_points(mesh.points)
    A_ref, _ = TA.ref_n1(mesh, V, 2, d)
    close(R.dense(TA.n1_call(asm, d)), A_ref, what="after the casts", **TIGHT)


# catches (test 25, section 3): a field_data space first used after update_points, a cast or a
# second update_points evaluated at the mesh points (or in another dtype) instead of the assembler's
# current points and precision; update_points that updates only the evaluators of the fields the last
# integrand used
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_new_evaluators_follow_the_current_points(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    VE, VP = FS(mesh, "N1curl", 1), FS(mesh, "Lagrange", 1)
    asm = R.form_class([R.sfield("E", "F"), R.sfield("phi", "psi")], forward=TA.mixed_n1_p1).from_spaces(
        {"E": VE, "phi": VP})
    rule = R.library_rule(D, asm.quadrature_order)
    asm(func=lambda E, F: (E * F).sum())                     # only the E evaluator used
    moved = mesh.points + 0.03 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(255),
                                             dtype=DT)
    asm.update_points(moved)
    K = R.dense(asm(func=lambda phi, psi: phi * psi))
    t = R.tables(mesh, "Lagrange", 1, rule, points=moved)
    nE = VE.n_dofs
    M_ref = R.place(torch.einsum("eq,eqi,eqj->eij", t["JxW"], t["value"], t["value"]), VP.cell_dofs, VP.cell_dofs,
                    (VP.n_dofs, VP.n_dofs))
    close(K[nE:, nE:], M_ref, what="an evaluator not used before update_points", **TIGHT)
    W = FS(mesh, "RT", 1)
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(256), dtype=DT)

    def wform(E, F, w):
        return (w * E).sum() * (w * F).sum()

    def wref(points):
        tE, tW = R.tables(mesh, "N1curl", 1, rule, points=points), R.tables(mesh, "RT", 1, rule, points=points)
        wq = R.field_tables(tW["value"], w, W.cell_dofs)
        local = torch.einsum("eq,eqd,eqjd,eqk,eqik->eij", tE["JxW"], wq, tE["value"], wq, tE["value"])
        return R.place(local, VE.cell_dofs, VE.cell_dofs, (nE, nE))
    Kw = R.dense(asm(func=wform, field_data={"w": (W, w)}))       # W first used after update_points
    close(Kw[:nE, :nE], wref(moved), what="field_data space first used after update_points", **TIGHT)
    asm.float()
    W2 = FS(mesh, "RT", 1)
    Kf = asm(func=wform, field_data={"w": (W2, w)})                # first used after a cast
    assert Kf.values.dtype == torch.float32
    close(R.dense(Kf)[:nE, :nE], wref(moved), rtol=1e-4, atol=1e-4, what="field_data space first used after a cast")
    asm.double()
    moved2 = moved * 1.1
    asm.update_points(moved2)
    W3 = FS(mesh, "RT", 1)
    close(R.dense(asm(func=wform, field_data={"w": (W3, w)}))[:nE, :nE], wref(moved2),
          what="after a second update_points", **TIGHT)
    close(R.dense(asm(func=wform, field_data={"w": (W, w)}))[:nE, :nE], wref(moved2),
          what="an existing field_data evaluator after update_points", **TIGHT)


# ======================================================================================
# test 15: devices
# ======================================================================================
# catches (test 15): asm.to("cuda") that leaves index tensors, evaluators (also of field_data spaces)
# or layout tensors on the CPU, results that differ from the CPU ones, points and data on the CPU not
# moved to the assembler's device, the global CUDA random state changed by the probe; one Condenser per
# device: K_cpu = asm(); asm.to("cuda"); K_gpu = asm(); test 1 (vs ElementAssembler), test 4 (one
# solve), test 8 (complex) and test 11 (field_data) on the GPU
@needs_cuda
@pytest.mark.parametrize("name", ["tri6c", "tet"])
def test_cuda_runs(name):
    mesh = R.fresh(name)
    D = mesh.entities.dim
    order = R.facts(name)[1]
    # test 1 on the GPU
    VL = FS(mesh, "Lagrange", order)
    lag = R.form_class([R.sfield("u", "v")], forward=TA.sa_scalar).from_spaces({"u": VL}, quadrature_order=4)
    dl = TA.lagrange_data(mesh, lag.n_quadrature, seed=151)
    ea = TA.EAScalar.from_mesh(mesh, quadrature_order=4)
    K_ref = R.dense(ea(point_data={"rho": dl["rho"], "beta": dl["beta"]}, element_data={"eps": dl["eps"]},
                       quadrature_data={"J": dl["J"]}))
    lag.to("cuda")
    assert lag.device.type == "cuda"
    K = lag(scalar_data={"kappa": 1.25}, element_data={"eps": dl["eps"]}, quadrature_data={"J": dl["J"]},
            point_data={"rho": dl["rho"], "beta": dl["beta"]})
    assert K.values.device.type == "cuda" and K.row_indices.device.type == "cuda"
    close(R.dense(K), K_ref, what="test 1 on CUDA", **TIGHT)
    # one Condenser per device
    V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
    asm = R.form_class([R.sfield("E", "F")], forward=TA.maxwell, forward_vector=TA.maxwell_vector).from_spaces({"E": V})
    A = torch.randn(D, D, generator=torch.Generator().manual_seed(152), dtype=DT)
    sol = R.MaxwellSolution(D)
    E_, Q = mesh.entities.n_cell, asm.n_quadrature
    f_cpu = sol.f(asm.x.reshape(-1, D)).reshape(E_, Q, D)
    K_cpu = asm(scalar_data={"mu": 1.0, "k2": -1.0, "A": 0 * A})
    b_cpu = asm.assemble_vector(quadrature_data={"J": f_cpu})
    lay = asm.layout
    g_cpu = lay.cat({"E": V.interpolate(sol.E)})
    cond_cpu = Condenser(lay.boundary_mask("E"), g_cpu)
    Kc_, bc_ = cond_cpu(K_cpu, b_cpu)
    sig_cpu = K_cpu.layout_signature
    state = torch.cuda.get_rng_state()
    asm.to("cuda")
    assert asm.device.type == "cuda" and asm.x.device.type == "cuda" and asm.JxW.device.type == "cuda"
    K_gpu = asm(scalar_data={"mu": 1.0, "k2": -1.0, "A": 0 * A})
    # new integrands, so that their probes run on the GPU (the verdicts of the CPU calls are cached)
    asm(func=lambda E, F, curlE, curlF: (curlE * curlF).sum() + 2.0 * (E * F).sum())
    asm.assemble_vector(func=lambda F: 3.0 * F.sum())
    assert torch.equal(state, torch.cuda.get_rng_state()), "the probe changed the CUDA random state"
    assert K_gpu.values.device.type == "cuda" and K_gpu.layout_signature != sig_cpu
    assert asm(scalar_data={"mu": 1.0, "k2": -1.0, "A": 0 * A}).layout_signature == K_gpu.layout_signature
    b_gpu = asm.assemble_vector(quadrature_data={"J": f_cpu})       # data on the CPU: moved
    assert b_gpu.device.type == "cuda"
    lay = asm.layout
    mask = lay.boundary_mask("E")
    assert mask.device.type == "cuda" and lay.cat({"E": 1.0}).device.type == "cuda"
    cond_gpu = Condenser(mask, lay.cat({"E": V.interpolate(sol.E)}))
    Kg_, bg_ = cond_gpu(K_gpu, b_gpu)
    close(R.dense(Kg_), R.dense(Kc_), what="condensed matrices per device", **TIGHT)
    close(bg_, bc_, what="condensed vectors per device", **TIGHT)
    u_gpu = cond_gpu.recover(torch.linalg.solve(Kg_.to_dense(), bg_))
    u_cpu = cond_cpu.recover(Kc_.solve(bc_))
    close(u_gpu, u_cpu, rtol=1e-9, atol=1e-9, what="test 4 solution on CUDA")
    # test 8 on the GPU
    Kz = asm(scalar_data={"mu": 1.0, "k2": 1 / 3 + 1j / 7, "A": A})
    asm.to("cpu")
    close(R.dense(Kz), R.dense(asm(scalar_data={"mu": 1.0, "k2": 1 / 3 + 1j / 7, "A": A})),
          what="test 8 on CUDA", **TIGHT)
    asm.to("cuda")
    # test 11 on the GPU: a field_data space first used after the move
    w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(153), dtype=DT)
    Kw = asm(func=lambda E, F, w: (w * E).sum() * (w * F).sum(), field_data={"w": (W, w)})
    assert Kw.values.device.type == "cuda"
    evq = W.evaluator(quadrature_order=asm.quadrature_order)
    asm.to("cpu")
    Kq = asm(func=lambda E, F, wq: (wq * E).sum() * (wq * F).sum(), quadrature_data={"wq": evq.value(w)})
    close(R.dense(Kw), R.dense(Kq), what="test 11 on CUDA", **TIGHT)
    # points= on the CPU for a GPU assembler: moved to its device
    asm.to("cuda")
    moved = mesh.points + 0.01
    Km = asm(points=moved, scalar_data={"mu": 1.0, "k2": -1.0, "A": A})
    assert Km.values.device.type == "cuda" and asm.x.device.type == "cuda"


# catches (test 15): an assembler built on a GPU mesh that puts anything on the CPU or differs from
# the CPU assembler; the mesh and its spaces' index tensors unaffected
@needs_cuda
@pytest.mark.parametrize("name", ["tri6c", "tet10c"])
def test_an_assembler_built_on_a_gpu_mesh(name):
    cpu_mesh = R.fresh(name)
    gpu_mesh = R.fresh(name).cuda()
    out = []
    for mesh in (cpu_mesh, gpu_mesh):
        V, W = FS(mesh, "N1curl", 1), FS(mesh, "RT", 1)
        asm = R.form_class([R.sfield("E", "F")], forward=TA.chunk_form, forward_vector=TA.n1_vector).from_spaces(
            {"E": V})
        d = TA.n1_data(cpu_mesh, asm.n_quadrature, seed=154)
        w = torch.randn(W.n_dofs, generator=torch.Generator().manual_seed(155), dtype=DT)
        K = TA.n1_call(asm, d, field_data={"w": (W, w)})
        b = TA.n1_vector_call(asm, d, batch_size=5)
        out.append((K, b, asm))
    (Kc, bc, _), (Kg, bg, ag) = out
    assert ag.device.type == "cuda" and Kg.values.device.type == "cuda" and bg.device.type == "cuda"
    assert ag.layout.boundary_mask("E").device.type == "cuda"
    close(R.dense(Kg), R.dense(Kc), what="GPU mesh vs CPU mesh", **TIGHT)
    close(bg, bc, what="vector, GPU mesh", **TIGHT)
