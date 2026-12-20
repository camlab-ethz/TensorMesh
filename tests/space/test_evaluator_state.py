"""Evaluator state: cached geometry across in-place changes, casts and moves; partial basis
requests; the points buffer; the sharing rule of 3.1; devices.

Specification: section 3.4 of the foundation design as amended -- geometry is recomputed after
``update_points``, after an in-place modification of the points buffer (also for tensors
without a version counter, such as inference tensors) and after any cast or move of the module
(cached geometry and working tables are dropped then, never converted); the points buffer is
always a contiguous real tensor; ``u`` of another device is moved to the evaluator's -- and the
sharing rule of section 3.1 (a ``MeshEntities`` is a submodule of its mesh only). Every
expected value comes from ``_reference.py`` (my own geometry and mapped bases at the points
the evaluator holds).

The points buffer is initialised with the tensor ``mesh.points`` itself (ruling added to 3.4):
until ``update_points``, a cast or a move of either object the two alias, and an in-place change
of one is seen by the other. No test here assumes either a copy or sharing: expected values are
taken from the evaluator's buffer, and mesh-level references (``interpolate``, ``tabulate``)
after any in-place change, for the mesh as it is then.

Skipped as a whole while ``tensormesh.space`` does not exist; the CUDA tests also need a GPU.
"""
import pytest
import torch

from tensormesh import Mesh
from tensormesh.mesh import MeshEntities

from . import _reference as R
from ._reference import DT, api, close, needs_space

pytestmark = needs_space
space = R.space
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def deriv(ev, V, u):
    return getattr(ev, V.derivative)(u)


def touch(ev, V, u):
    """Read geometry, values, the derivative and the basis, so that an implementation that
    caches has cached all of them."""
    _ = ev.x, ev.JxW, ev.value(u), deriv(ev, V, u), ev.basis()


def check_against_points(ev, V, mesh, family, degree, u, what, order=None):
    """ev.x, ev.JxW, ev.basis(), ev.value(u) and the derivative belong to the evaluator's
    current points buffer (to float32 or float64 accuracy, after its dtype); ``order`` defaults
    to the default order of V.evaluator()."""
    if order is None:
        order = R.default_order(mesh.entities.dim, degree)
    pts = R.points_buffer(ev, mesh)
    assert not pts.is_complex(), "%s: the points buffer is complex" % what
    tol = dict(rtol=2e-4, atol=2e-5) if pts.dtype == torch.float32 else dict(rtol=1e-10, atol=1e-10)
    ref = R.reference_evaluation(mesh, family, degree, order, points=pts.detach().double())
    close(ev.x, ref["x"], what=what + ": x", **tol)
    close(ev.JxW, ref["JxW"], what=what + ": JxW", **tol)
    b = ev.basis()
    assert set(b) == set(ref["basis"])
    for key in ref["basis"]:
        close(b[key], ref["basis"][key], what=what + ": basis %s" % key, **tol)
    close(ev.value(u), R.contract(ref["basis"]["value"], u, V.cell_dofs), what=what + ": value", **tol)
    close(deriv(ev, V, u), R.contract(ref["basis"][V.derivative], u, V.cell_dofs), what=what + ": derivative", **tol)


def field(family, D):
    if family in ("N1curl", "RT"):
        return lambda x: torch.stack([torch.sin(x[:, 0]), x[:, 1] * x[:, 0]] + ([x[:, 2] ** 2] if D == 3 else []), -1)
    return lambda x: torch.sin(x[:, 0]) + x[:, 1]


# ======================================================================================
# cached geometry and casts
# ======================================================================================
CAST_CASES = [("small-tri6c", "N1curl", 1), ("small-tri6c", "Lagrange", 2), ("small-tet10c", "RT", 1),
              ("small-tet10c", "DG", 1), ("small-tet", "N1curl", 1)]
CASTS = {
    "none": lambda ev: None,
    "float": lambda ev: ev.float(),
    "double": lambda ev: ev.double(),
    "to-float32": lambda ev: ev.to(torch.float32),
    "complex128": lambda ev: ev.to(torch.complex128),
    "complex64": lambda ev: ev.to(torch.complex64),
}


# catches (3.4): a cast that converts cached geometry and working tables instead of dropping
# them -- after geometry, values, a derivative and the basis were read (cached) and the points
# were changed in place, .float() / .double() / .to(float32) / .to(complex128) / .to(complex64)
# must give x, JxW, values, derivative and basis of the new points (a converted cache keeps the
# old ones, and may be accepted as valid for the new buffer, whose version counter restarts);
# without a cast ("none"), an in-place change must be seen as well, also when it is made through
# mesh.points while the evaluator's buffer aliases it (ruling added to 3.4: the buffer is
# initialised with mesh.points itself). The expected values come from the evaluator's buffer as
# it is after the change and the cast, so the test assumes neither a copy nor sharing.
@pytest.mark.parametrize("name, family, degree", CAST_CASES)
@pytest.mark.parametrize("cast", list(CASTS))
@pytest.mark.parametrize("target", ["evaluator-points", "mesh-points"])
def test_casts_drop_the_cached_geometry(name, family, degree, cast, target):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    ev = V.evaluator()
    gen = torch.Generator().manual_seed(301)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    touch(ev, V, u)
    delta = 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    with torch.no_grad():
        (R.points_buffer(ev, mesh) if target == "evaluator-points" else mesh.points).add_(delta)
    CASTS[cast](ev)
    check_against_points(ev, V, mesh, family, degree, u, "%s changed in place, then %s" % (target, cast))


# catches (3.4): float32 geometry or tables cached and widened by .double() instead of being
# recomputed -- with points exactly representable in float32 (dyadic, |det J_K| = 1) no
# update_points is needed: JxW must be w_q in float64 (1/6 for the order-2 triangle rule), not
# the widened float32 value, and everything must agree with a float64-only evaluator
@pytest.mark.parametrize("name, family, degree", [("dyadic-tri", "N1curl", 1), ("dyadic-tri", "Lagrange", 1),
                                                  ("dyadic-tri", "RT", 1), ("dyadic-tet", "RT", 1),
                                                  ("dyadic-tet", "DG", 1), ("dyadic-tet", "N1curl", 1)])
def test_double_after_float_recomputes_the_geometry(name, family, degree):
    mesh = R.fixture(name)
    D = mesh.entities.dim
    V = space(name, family, degree)
    ev64, ev = V.evaluator(), V.evaluator()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(302), dtype=DT)
    ev.float()
    touch(ev, V, u.float())
    assert ev.JxW.dtype == torch.float32
    ev.double()
    pts = R.points_buffer(ev, mesh)
    assert pts.dtype == DT and torch.equal(pts, mesh.points.to(pts.device)), "the points are float32-exact"
    w, _ = R.cell_class(D).get_quadrature(2, DT)
    exact = dict(rtol=1e-14, atol=1e-15)
    close(ev.JxW, w.expand(mesh.entities.n_cell, -1), what="JxW = w_q |det J| = w_q in float64", **exact)
    close(ev.x, ev64.x, what="x", **exact)
    tight = dict(rtol=1e-13, atol=1e-13)
    close(ev.value(u), ev64.value(u), what="value", **tight)
    close(deriv(ev, V, u), deriv(ev64, V, u), what="derivative", **tight)
    b, b64 = ev.basis(), ev64.basis()
    for key in b64:
        close(b[key], b64[key], what="basis %s" % key, **tight)


# catches (3.4): an in-place change of points that carry no version counter (inference
# tensors) not seen because the cache is keyed on the version counter
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet", "Lagrange", 1)])
def test_in_place_changes_of_inference_points_are_seen(name, family, degree):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    gen = torch.Generator().manual_seed(303)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    delta = 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    with torch.inference_mode():
        ev = V.evaluator()
        ev.update_points(mesh.points.clone())
        touch(ev, V, u)
        buf = R.points_buffer(ev, mesh)
        assert buf.is_inference(), "control: the points buffer must be an inference tensor here"
        buf.add_(delta)
        check_against_points(ev, V, mesh, family, degree, u, "inference points changed in place")


# catches (3.4): a points buffer made complex by a complex cast, or kept non-contiguous after
# update_points with a non-contiguous tensor
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet10c", "Lagrange", 2)])
def test_the_points_buffer_stays_real_and_contiguous(name, family, degree):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    ev = V.evaluator()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(304), dtype=DT)
    touch(ev, V, u)
    for dtype, real in ((torch.complex128, DT), (torch.complex64, torch.float32)):
        ev.to(dtype)
        p = R.points_buffer(ev, mesh)
        assert p.dtype == real and p.is_contiguous(), (dtype, p.dtype, p.is_contiguous())
        check_against_points(ev, V, mesh, family, degree, u, "after .to(%s)" % dtype)
    ev.double()
    moved = mesh.points.detach() + 0.01 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(305),
                                                      dtype=DT)
    strided = moved.t().contiguous().t()
    assert not strided.is_contiguous()
    ev.update_points(strided)
    p = R.points_buffer(ev, mesh)
    assert p.is_contiguous() and p.dtype == DT
    close(p, moved, what="points after update_points with a non-contiguous tensor")
    check_against_points(ev, V, mesh, family, degree, u, "after update_points with a non-contiguous tensor")


# ======================================================================================
# partial basis requests
# ======================================================================================
# catches: basis(index) on a fresh evaluator that caches the geometry of the selected cells
# as the evaluator's geometry -- later value / derivative / x / JxW / basis() of all cells
# would use it (wrong values or shapes)
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "Lagrange", 2),
                                                  ("tri", "DG", 1), ("tet10c", "Lagrange", 2)])
@pytest.mark.parametrize("kind", ["slice", "step", "tensor"])
def test_a_partial_basis_first_does_not_become_the_geometry(name, family, degree, kind):
    mesh = R.fixture(name)
    V = space(name, family, degree)
    ev = V.evaluator()                                   # nothing evaluated yet
    sel = {"slice": slice(1, 4), "step": slice(None, None, 3), "tensor": torch.tensor([3, 0, 2, 3])}[kind]
    ref = R.reference_evaluation(mesh, family, degree, R.default_order(mesh.entities.dim, degree))
    part = ev.basis(sel)
    for key in ref["basis"]:
        close(part[key], ref["basis"][key][sel], what="basis(%s) %s" % (kind, key))
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(306), dtype=DT)
    close(ev.value(u), R.contract(ref["basis"]["value"], u, V.cell_dofs), what="value after a partial basis")
    close(deriv(ev, V, u), R.contract(ref["basis"][V.derivative], u, V.cell_dofs), what="derivative after a partial basis")
    close(ev.x, ref["x"], what="x after a partial basis")
    close(ev.JxW, ref["JxW"], what="JxW after a partial basis")
    full = ev.basis()
    for key in ref["basis"]:
        close(full[key], ref["basis"][key], what="basis() after a partial basis")
        close(ev.basis(sel)[key], ref["basis"][key][sel], what="basis(%s) again" % kind)


# ======================================================================================
# the sharing rule of 3.1
# ======================================================================================
# catches: an evaluator that registers the mesh or its MeshEntities as a submodule (moving or
# casting the evaluator would then move or cast them out from under the mesh), or whose casts
# reach the mesh's entities or points
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet", "Lagrange", 2), ("small-tri", "DG", 0)])
def test_evaluators_do_not_hold_the_mesh_or_its_entities(name, family, degree):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    ev = V.evaluator()
    assert not any(isinstance(m, (Mesh, MeshEntities)) for m in ev.modules()), \
        [type(m).__name__ for m in ev.modules()]
    ent = mesh.entities

    def snapshot():
        return [(n, b, b.data_ptr(), b.dtype, b.device) for n, b in ent.named_buffers()]
    before, points = snapshot(), mesh.points
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(307), dtype=DT)
    touch(ev, V, u)
    for cast in (lambda: ev.float(), lambda: ev.double(), lambda: ev.to(torch.complex128),
                 lambda: ev.to(torch.complex64), lambda: ev.to(DT)):
        cast()
        assert mesh.entities is ent
        after = snapshot()
        assert [a[0] for a in after] == [b[0] for b in before]
        assert all(a[1] is b[1] and a[2:] == b[2:] for a, b in zip(after, before)), "the entities were touched"
        assert mesh.points is points and mesh.points.dtype == DT
    check_against_points(ev, V, mesh, family, degree, u, "after the casts")


# ======================================================================================
# devices
# ======================================================================================
DEVICE_CASES = [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet10c", "Lagrange", 2), ("tri", "DG", 1)]


# catches (3.3, 3.4): a space built on a GPU mesh that moves its index tensors to the GPU (they
# stay on the CPU), interpolate / tabulate / evaluators not on the device of mesh.points, CPU
# reference points rejected, evaluators that break after .cpu() and back, u of another device
# rejected instead of moved to the evaluator's
@needs_cuda
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_a_space_built_on_a_gpu_mesh(name, family, degree):
    cpu = space(name, family, degree)
    mesh = R.fresh(name).cuda()
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    D = mesh.entities.dim
    assert V.cell_dofs.device.type == "cpu" and V.boundary_dofs().device.type == "cpu"
    assert all(V.entity_dofs(d).device.type == "cpu" for d in range(D + 1))
    f = field(family, D)
    u = V.interpolate(f)
    assert u.device.type == "cuda"
    close(u, cpu.interpolate(f), what="interpolate on CUDA")
    xi = R.random_ref_points(D, 3, seed=131)
    tab = V.tabulate(xi)
    assert all(t.device.type == "cuda" and t.dtype == DT for t in tab.values())
    ref_tab = cpu.tabulate(xi)
    for key in ref_tab:
        close(tab[key], ref_tab[key], what="tabulate on CUDA")
    ev, ev_cpu = V.evaluator(), cpu.evaluator()
    assert ev.x.device.type == "cuda"
    u_cpu = u.cpu()
    for out in (ev.value(u), ev.value(u_cpu)):
        assert out.device.type == "cuda"
        close(out, ev_cpu.value(u_cpu), what="value on CUDA")
    close(deriv(ev, V, u_cpu), deriv(ev_cpu, cpu, u_cpu), what="derivative on CUDA, u on the CPU")
    ev.cpu()
    assert ev.x.device.type == "cpu" and ev.value(u).device.type == "cpu"
    check_against_points(ev, V, mesh, family, degree, u_cpu, "after .cpu()")
    ev.cuda()
    check_against_points(ev, V, mesh, family, degree, u_cpu, "after .cpu() and .cuda()")


# catches (3.3, 3.4): a space whose mesh moves to the GPU after it was built -- index tensors
# moved along, interpolate / tabulate left on the CPU or disagreeing with the CPU values for the
# same points, an evaluator with cached geometry that keeps it through .cuda() after its points
# were changed in place, entities moved by the evaluator's moves, an evaluator built after the
# move that does not work.
# The evaluator's points buffer is initialised with mesh.points itself (ruling added to 3.4), so
# the in-place change below may also change the mesh; neither a copy nor sharing is assumed: the
# CPU references of interpolate / tabulate are taken after the change, for the mesh as it is then.
@needs_cuda
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_a_space_whose_mesh_moves_to_the_gpu(name, family, degree):
    mesh = R.fresh(name)
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    D = mesh.entities.dim
    f = field(family, D)
    xi = R.random_ref_points(D, 3, seed=132)
    gen = torch.Generator().manual_seed(308)
    u0 = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    ev = V.evaluator()
    touch(ev, V, u0)                                      # geometry cached on the CPU
    with torch.no_grad():
        R.points_buffer(ev, mesh).add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
    u_cpu, tab_cpu = V.interpolate(f), V.tabulate(xi)     # the mesh as it is now, on the CPU
    points_now = mesh.points.detach().clone()
    mesh.cuda()
    assert torch.equal(mesh.points.cpu(), points_now), "control: the move does not change the points"
    assert V.cell_dofs.device.type == "cpu" and V.boundary_dofs().device.type == "cpu"
    assert all(V.entity_dofs(d).device.type == "cpu" for d in range(D + 1))
    u = V.interpolate(f)
    assert u.device.type == "cuda"
    close(u, u_cpu, what="interpolate after the move (same points)")
    tab = V.tabulate(xi)
    ref_tab = R.reference_tabulate(mesh, family, degree, xi)
    for key in tab_cpu:
        assert tab[key].device.type == "cuda"
        close(tab[key], tab_cpu[key], what="tabulate after the move (same points)")
        close(tab[key], ref_tab[key], what="tabulate after the move, against the reference")
    ev.cuda()
    assert R.points_buffer(ev, mesh).device.type == "cuda"
    check_against_points(ev, V, mesh, family, degree, u_cpu, "cached, changed in place, then .cuda()")
    ent_devices = {b.device.type for b in mesh.entities.buffers()}
    ev.cpu()
    check_against_points(ev, V, mesh, family, degree, u, "then .cpu(), u on the GPU")
    assert {b.device.type for b in mesh.entities.buffers()} == ent_devices == {"cuda"}
    fresh = V.evaluator()
    assert fresh.x.device.type == "cuda"
    check_against_points(fresh, V, mesh, family, degree, u, "an evaluator built after the move")
