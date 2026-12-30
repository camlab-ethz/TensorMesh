"""TraceEvaluator state: cached geometry across in-place changes, casts and moves; the points
buffer (contiguous, real, aliasing mesh.points until update_points or a cast / move that returns
a new tensor); inference mode; precision round trips; partial basis requests; the sharing rule;
memory proportional to the trace's own facets; dtypes and devices of u.

The rules (the points buffer and its alias, no-op casts, non-contiguous mesh.points, the geometry
caching rules and inference mode, the cost of building a trace) hold for both evaluators, as does
the sharing rule. These are the state tests of
test_evaluator_state.py / test_evaluator.py repeated for TraceEvaluator; the rules that no
earlier test pins (the alias and its exceptions; inference mode with inference and with ordinary
points; tensors created from ordinary points stay ordinary) are checked for both evaluators.
Every expected value comes from ``_reference.py`` (my own facet geometry and mapped bases at the
points the evaluator holds), so no test assumes either a copy of the points or sharing except the
alias tests, which check the rule itself.

Skipped as a whole while tensormesh.space does not exist; every test that needs the trace skips
with "feature not implemented yet" while V.trace raises NotImplementedError; the CUDA tests also
need a GPU.
"""
import warnings

import pytest
import torch

from tensormesh import Mesh
from tensormesh.mesh import MeshEntities

from . import _reference as R
from ._reference import DT, api, close, needs_space
from .test_evaluator_state import CASTS
from .test_evaluator_state import check_against_points as check_cell_against_points

pytestmark = needs_space
trace = R.get_trace
shuffled = R.shuffled
SIDES = ("minus", "plus")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def deriv(obj, V, u, side=None):
    f = getattr(obj, V.derivative)
    return f(u) if side is None else f(u, side)


def sides_of(tr):
    return SIDES if bool(tr.is_interior.all()) else ("minus",)


def fresh_space(name, family, degree):
    """A fresh mesh and space: these tests change points in place and cast evaluators that
    alias mesh.points, which must never reach the cached fixtures."""
    mesh = R.fresh(name)
    return mesh, api("FunctionSpace")(mesh, family=family, degree=degree)


def touch(tr, V, u):
    """Read the geometry, and the values, derivatives and bases of every valid side, so that an
    implementation that caches has cached all of them."""
    _ = tr.x, tr.FxW, tr.normal, tr.orientation
    for side in sides_of(tr):
        _ = tr.value(u, side), deriv(tr, V, u, side), tr.basis(side)


def check_against_points(tr, V, mesh, family, degree, facets, u, what, order=None):
    """x, FxW, normal, orientation and, on every valid side, the basis, value(u) and derivative
    belong to the trace's current points buffer (to float32 or float64 accuracy, after its dtype);
    ``order`` defaults to the default order of V.trace(facets)."""
    if order is None:
        order = R.default_order(mesh.entities.dim, degree, facet=True)
    pts = R.points_buffer(tr, mesh)
    assert not pts.is_complex(), "%s: the points buffer is complex" % what
    tol = dict(rtol=2e-4, atol=2e-5) if pts.dtype == torch.float32 else dict(rtol=1e-10, atol=1e-10)
    p64 = pts.detach().cpu().double()
    ref = R.trace_geometry(mesh, facets, order, points=p64)
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), ref[attr], what="%s: %s" % (what, attr), **tol)
    for side in sides_of(tr):
        tab, cells = R.trace_basis(mesh, family, degree, facets, side, order, points=p64)
        b = tr.basis(side)
        assert set(b) == set(tab), (sorted(b), sorted(tab))
        for key in tab:
            close(b[key], tab[key], what="%s: basis %s, %s side" % (what, key, side), **tol)
        cd = V.cell_dofs[cells]
        close(tr.value(u, side), R.contract(tab["value"], u, cd), what="%s: value, %s side" % (what, side), **tol)
        close(deriv(tr, V, u, side), R.contract(tab[V.derivative], u, cd),
              what="%s: derivative, %s side" % (what, side), **tol)


# helpers for the tests that cover both evaluators ("trace": a TraceEvaluator over the given
# interior facets, both sides; "cell": the SpaceEvaluator of the space)
def build(kind, V, facets):
    return V.trace(facets) if kind == "trace" else V.evaluator()


def touch_any(kind, obj, V, u):
    if kind == "trace":
        touch(obj, V, u)
    else:
        _ = obj.x, obj.JxW, obj.value(u), deriv(obj, V, u), obj.basis()


def check_any(kind, obj, V, mesh, family, degree, facets, u, what):
    """Everything the evaluator returns belongs to its current points buffer."""
    if kind == "trace":
        check_against_points(obj, V, mesh, family, degree, facets, u, what)
    else:
        check_cell_against_points(obj, V, mesh, family, degree, u, what)


def expected_x(kind, mesh, family, degree, facets, points):
    """My x of either evaluator for the given points."""
    points = points.detach().cpu().double()
    D = mesh.entities.dim
    if kind == "trace":
        return R.trace_geometry(mesh, facets, R.default_order(D, degree, facet=True), points=points)["x"]
    return R.reference_evaluation(mesh, family, degree, R.default_order(D, degree), points=points)["x"]


def warm_up(kind, V, facets, u):
    """Evaluate a throwaway evaluator outside inference mode, so that what the space itself caches
    (its float64 tables) exists before an evaluator is used under inference mode: the
    tests that call this are about the tensors an evaluator creates from the points."""
    touch_any(kind, build(kind, V, facets), V, u)


# ======================================================================================
# cached geometry and casts
# ======================================================================================
CAST_CASES = [("small-tri6c", "N1curl", 1), ("small-tri6c", "Lagrange", 2), ("small-tet10c", "RT", 1),
              ("small-tet10c", "DG", 1), ("small-tet", "N1curl", 1)]


# catches: a cast that converts cached geometry and working tables instead of dropping them
# -- after the geometry, values, derivatives and bases were read (cached) and the points were
# changed in place, .float() / .double() / .to(float32) / .to(complex128) / .to(complex64) must
# give the x, FxW, normal, orientation, values, derivatives and bases of the new points (a
# converted cache keeps the old ones and may be taken as valid for the new buffer, whose version
# counter restarts); without a cast ("none") an in-place change must be seen as well, also when it
# is made through mesh.points while the trace's buffer aliases it
@pytest.mark.parametrize("name, family, degree", CAST_CASES)
@pytest.mark.parametrize("cast", list(CASTS))
@pytest.mark.parametrize("target", ["trace-points", "mesh-points"])
def test_trace_casts_drop_the_cached_geometry(name, family, degree, cast, target):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=401)
    tr = trace(V, facets)
    gen = torch.Generator().manual_seed(402)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    touch(tr, V, u)
    delta = 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    with torch.no_grad():
        (R.points_buffer(tr, mesh) if target == "trace-points" else mesh.points).add_(delta)
    CASTS[cast](tr)
    check_against_points(tr, V, mesh, family, degree, facets, u, "%s changed in place, then %s" % (target, cast))


# catches: float32 geometry or tables cached and widened by .double() instead of being
# recomputed -- with points exactly representable in float32 (dyadic) no update_points is needed:
# x, FxW and the normals (which involve square roots) must be the float64 values, not widened
# float32 ones, and everything must agree with a float64-only trace
@pytest.mark.parametrize("name, family, degree", [("dyadic-tri", "N1curl", 1), ("dyadic-tri", "Lagrange", 1),
                                                  ("dyadic-tri", "RT", 1), ("dyadic-tet", "RT", 1),
                                                  ("dyadic-tet", "DG", 1), ("dyadic-tet", "N1curl", 1)])
def test_trace_double_after_float_recomputes_the_geometry(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=403)
    tr64, tr = trace(V, facets), trace(V, facets)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(404), dtype=DT)
    tr.float()
    touch(tr, V, u.float())
    assert tr.FxW.dtype == torch.float32 and tr.orientation.dtype == torch.float32
    tr.double()
    pts = R.points_buffer(tr, mesh)
    assert pts.dtype == DT and torch.equal(pts, mesh.points.to(pts.device)), "control: the points are float32-exact"
    exact = dict(rtol=1e-14, atol=1e-15)
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), getattr(tr64, attr), what="%s recomputed in float64" % attr, **exact)
    tight = dict(rtol=1e-13, atol=1e-13)
    for side in SIDES:
        close(tr.value(u, side), tr64.value(u, side), what="value, %s" % side, **tight)
        close(deriv(tr, V, u, side), deriv(tr64, V, u, side), what="derivative, %s" % side, **tight)
        b, b64 = tr.basis(side), tr64.basis(side)
        for key in b64:
            close(b[key], b64[key], what="basis %s, %s" % (key, side), **tight)


PRECISION_CASES = [("small-tri6c", "N1curl", 1), ("small-tri6c", "RT", 1), ("small-tri6c", "Lagrange", 2),
                   ("small-tet10c", "N1curl", 1), ("small-tet10c", "RT", 1), ("small-tet10c", "DG", 2),
                   ("small-tet10c", "Lagrange", 1)]


# catches: reference tables kept as module buffers (or rebuilt from the
# points dtype) that a float32 round trip truncates, float32 geometry cached and widened: after
# tr.float() (everything read in float32: the results have the float32 dtype, the orientation
# too), tr.double() and tr.update_points(points64) everything agrees with a float64-only trace
@pytest.mark.parametrize("name, family, degree", PRECISION_CASES)
def test_trace_float_round_trip_keeps_float64_precision(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=405)
    tr64, tr = trace(V, facets), trace(V, facets)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(406), dtype=DT)
    tr.float()
    for attr in ("x", "FxW", "normal", "orientation"):
        assert getattr(tr, attr).dtype == torch.float32, attr
    for side in SIDES:
        assert tr.value(u.float(), side).dtype == torch.float32 and deriv(tr, V, u.float(), side).dtype == torch.float32
        assert all(t.dtype == torch.float32 for t in tr.basis(side).values())
    tr.double()
    tr.update_points(mesh.points.detach().clone())
    tight = dict(rtol=1e-13, atol=1e-13)
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), getattr(tr64, attr), what=attr, **tight)
    for side in SIDES:
        close(tr.value(u, side), tr64.value(u, side), what="value, %s" % side, **tight)
        close(deriv(tr, V, u, side), deriv(tr64, V, u, side), what="derivative, %s" % side, **tight)
        b, b64 = tr.basis(side), tr64.basis(side)
        for key in b64:
            close(b[key], b64[key], what="basis %s, %s" % (key, side), **tight)


# catches (_apply keeps geometry real): a complex cast that makes x,
# FxW, the normals or the orientation complex, or breaks the evaluation of complex u
@pytest.mark.parametrize("name, family, degree", PRECISION_CASES)
def test_trace_complex_cast_keeps_the_geometry_real(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=407)
    tr64, tr = trace(V, facets), trace(V, facets)
    tr.to(torch.complex128)
    for attr in ("x", "FxW", "normal", "orientation"):
        t = getattr(tr, attr)
        assert not t.is_complex() and t.dtype == DT, (attr, t.dtype)
        close(t, getattr(tr64, attr), what="%s after the complex cast" % attr)
    gen = torch.Generator().manual_seed(408)
    uc = torch.randn(V.n_dofs, generator=gen, dtype=DT) + 1j * torch.randn(V.n_dofs, generator=gen, dtype=DT)
    for side in SIDES:
        close(tr.value(uc, side), tr64.value(uc, side), what="complex value after the cast, %s" % side)
        close(deriv(tr, V, uc, side), deriv(tr64, V, uc, side), what="complex derivative after the cast, %s" % side)


# catches: u of another dtype not promoted with the trace's (float32 u on a float64 trace
# truncating the result, complex64 u giving complex64, float64 u on a float32 trace giving float32)
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet10c", "Lagrange", 2)])
def test_trace_dtype_of_u_is_promoted(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=409)
    tr = trace(V, facets)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(410), dtype=DT)
    u32 = u.float()
    for side in SIDES:
        for f in (lambda v: tr.value(v, side), lambda v: deriv(tr, V, v, side)):
            assert f(u32).dtype == DT
            close(f(u32), f(u32.double()), what="float32 u on a float64 trace")
            uc = (u + 1j * u.flip(0)).to(torch.complex64)
            assert f(uc).dtype == torch.complex128
            close(f(uc), f(uc.to(torch.complex128)), what="complex64 u on a float64 trace")
    tr32 = trace(V, facets)
    tr32.float()
    for side in SIDES:
        assert tr32.value(u, side).dtype == DT and deriv(tr32, V, u, side).dtype == DT
        assert tr32.value(u32, side).dtype == torch.float32
        close(tr32.value(u, side), tr.value(u, side), rtol=1e-4, atol=1e-4, what="float32 trace, float64 u")


# ======================================================================================
# inference mode
# ======================================================================================
# catches: an in-place change of points that carry no version counter (inference tensors,
# created inside inference mode) not seen by the trace because its cache is keyed on the version
# counter, or on the identity of the buffer: "inside", everything happens under inference mode;
# "cached-outside", the inference points are installed and everything is read (and possibly
# cached: writes are allowed there) outside inference mode, then the points are changed in place
# and read under inference mode (inference tensors can only be changed in place there), where a
# cache written before must not be taken for the new points. Ordinary points changed in place
# inside inference mode: test_ordinary_points_changed_in_place_inside_inference_mode
@pytest.mark.parametrize("when", ["inside", "cached-outside"])
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet", "Lagrange", 1)])
def test_trace_in_place_changes_of_inference_points_are_seen(when, name, family, degree):
    R.require_trace()                           # probe outside inference mode
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=411)
    gen = torch.Generator().manual_seed(412)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    delta = 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    with torch.inference_mode():
        points = mesh.points.clone()
        tr = V.trace(facets) if when == "inside" else None
        if when == "inside":
            tr.update_points(points)
            touch(tr, V, u)
    if when == "cached-outside":
        tr = V.trace(facets)
        tr.update_points(points)
        touch(tr, V, u)
    with torch.inference_mode():
        buf = R.points_buffer(tr, mesh)
        assert buf.is_inference(), "control: the points buffer must be an inference tensor here"
        buf.add_(delta)
        check_against_points(tr, V, mesh, family, degree, facets, u, "inference points changed in place (%s)" % when)


def _flat(t, n):
    """[n, Q, ...] -> [n, Q]: the sum over the value / derivative components."""
    return t.reshape(n, t.shape[1], -1).sum(-1)


def _loss(kind, obj, V, u, facets):
    """A loss through every result of either evaluator -- values, derivatives, bases (contracted
    with u), and the geometry x, JxW / FxW, normal and orientation, each multiplied by a quantity
    that depends on u -- so that backward with respect to u has to use all of them. ``facets``:
    those the trace was built on (both sides are used)."""
    if kind == "cell":
        E = V.cell_dofs.shape[0]
        val, der = _flat(obj.value(u), E), _flat(deriv(obj, V, u), E)
        b = obj.basis()
        coeff = u[V.cell_dofs.to(u.device)].to(b["value"].device)
        bval = _flat(torch.einsum("eqn...,en->eq...", b["value"], coeff), E)
        bder = _flat(torch.einsum("eqn...,en->eq...", b[V.derivative], coeff), E)
        return ((val * obj.JxW).sum() + (der ** 2).sum() + (val * obj.x[..., 0]).sum()
                + (bval * obj.JxW).sum() + (bder * obj.x[..., -1]).sum())
    total = 0
    facets = torch.as_tensor(facets).cpu()
    F = len(facets)
    for side in SIDES:
        cells = V.mesh.entities.facet_cells.cpu()[facets, R.SIDE_INDEX[side]]
        val, der = _flat(obj.value(u, side), F), _flat(deriv(obj, V, u, side), F)
        b = obj.basis(side)
        coeff = u[V.cell_dofs[cells].to(u.device)].to(b["value"].device)
        bval = _flat(torch.einsum("fqn...,fn->fq...", b["value"], coeff), F)
        bder = _flat(torch.einsum("fqn...,fn->fq...", b[V.derivative], coeff), F)
        total = total + ((val * obj.FxW).sum() + (der ** 2).sum() + (val * obj.normal[..., 0]).sum()
                         + (val * obj.x[..., 0]).sum() + (val * obj.orientation[:, None]).sum()
                         + (bval * obj.FxW).sum() + (bder * obj.x[..., -1]).sum())
    return total


# catches (the rule "under torch.inference_mode() nothing is written to the caches"): geometry or
# tables computed under inference mode and kept -- they are inference tensors, which autograd
# cannot save, so a later backward through results that use them fails (or differs from a fresh
# evaluator). Everything is read under inference mode (x, FxW / JxW, normal, orientation, values,
# derivatives, bases) and everything enters the loss differentiated afterwards. Checked for both
# evaluators (the statement is made for both).
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet", "Lagrange", 2)])
def test_nothing_is_cached_under_inference_mode(kind, name, family, degree):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=413)
    obj = build(kind, V, facets)
    u0 = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(414), dtype=DT)
    with torch.inference_mode():
        touch_any(kind, obj, V, u0)
    u = u0.clone().requires_grad_(True)
    _loss(kind, obj, V, u, facets).backward()
    u_fresh = u0.clone().requires_grad_(True)
    _loss(kind, build(kind, V, facets), V, u_fresh, facets).backward()
    close(u.grad, u_fresh.grad, what="gradient after evaluations under inference mode")


INFERENCE_CASES = [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1), ("small-tet", "Lagrange", 1)]


# catches (the rules "Inside torch.inference_mode() cached geometry is never served (in-place
# changes of ordinary tensors are not tracked there)"; "Geometry cached outside inference mode is
# not served for points that are then modified in place inside it: it is recomputed"): an
# evaluator that keys its cache on the version counter of ordinary points and serves it inside
# inference mode, or serves it again outside after such a change. On ordinary mesh.points (which
# the points buffer aliases) everything is read outside, so that geometry is cached; mesh.points
# is changed in place inside torch.inference_mode(); everything read again inside ("inside"), and
# inside and then outside ("then-outside", the evaluator was accessed inside in between), must
# belong to the changed points. Checked for both evaluators.
# Control, asserted and reported as a warning: what the version counter of an ordinary tensor does
# under an in-place change inside inference mode. It might not be incremented; run
# with torch 2.14.1 (CPU) it is (0 -> 1), so this torch tracks the change and a cache keyed on the
# version counter sees it; the test still pins the rule for an implementation that serves its
# cache inside inference mode without consulting the counter.
@pytest.mark.parametrize("read", ["inside", "then-outside"])
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", INFERENCE_CASES)
def test_ordinary_points_changed_in_place_inside_inference_mode(read, kind, name, family, degree):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=430)
    obj = build(kind, V, facets)
    gen = torch.Generator().manual_seed(431)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    delta = 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    touch_any(kind, obj, V, u)                                     # geometry cached, outside
    assert not mesh.points.is_inference() and not R.points_buffer(obj, mesh).is_inference(), \
        "control: ordinary points"
    before = mesh.points._version
    with torch.inference_mode():
        mesh.points.add_(delta)
        after = mesh.points._version
        check_any(kind, obj, V, mesh, family, degree, facets, u,
                  "mesh.points changed in place inside inference mode, read inside (version %d -> %d)"
                  % (before, after))
    if read == "then-outside":
        check_any(kind, obj, V, mesh, family, degree, facets, u,
                  "mesh.points changed in place inside inference mode, read inside, then outside")
    warnings.warn("version-counter control: an in-place change of an ordinary tensor inside "
                  "torch.inference_mode() took mesh.points._version from %d to %d (torch %s)"
                  % (before, after, torch.__version__))
    assert after == before + 1, ("control: the version counter of an ordinary tensor changed in place inside "
                                 "inference mode went from %d to %d (incremented by one with torch 2.14.1), "
                                 "torch %s" % (before, after, torch.__version__))


# catches (the rules "tensors the evaluator creates from ordinary points stay ordinary, so that the
# evaluator works with autograd afterwards"; "If mesh.points is not contiguous, the buffer is a
# contiguous copy"): an evaluator built inside torch.inference_mode() on non-contiguous ordinary
# mesh.points whose contiguous copy (or anything else it creates and keeps) is an inference tensor
# -- afterwards, outside, backward through the values, derivatives, bases, x, FxW / JxW, normal and
# orientation fails ("Inference tensors cannot be saved for backward") or differs from an
# evaluator built outside. Checked for both evaluators.
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", INFERENCE_CASES)
def test_built_inside_inference_mode_on_non_contiguous_points(kind, name, family, degree):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=432)
    u0 = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(433), dtype=DT)
    warm_up(kind, V, facets, u0)
    mesh.points = mesh.points.detach().T.contiguous().T
    assert not mesh.points.is_contiguous() and not mesh.points.is_inference(), "control: ordinary, non-contiguous"
    with torch.inference_mode():
        obj = build(kind, V, facets)
    buf = R.points_buffer(obj, mesh)
    assert buf.is_contiguous() and not buf.is_inference(), \
        "the contiguous copy of ordinary points made inside inference mode must be an ordinary tensor"
    u = u0.clone().requires_grad_(True)
    _loss(kind, obj, V, u, facets).backward()
    u_ref = u0.clone().requires_grad_(True)
    _loss(kind, build(kind, V, facets), V, u_ref, facets).backward()
    close(u.grad, u_ref.grad, what="gradient through an evaluator built inside inference mode")
    check_any(kind, obj, V, mesh, family, degree, facets, u0, "built inside inference mode")


# catches (as above): update_points inside torch.inference_mode() with ordinary points that
# need a copy (non-contiguous) turning the copy into an inference tensor, so that backward
# afterwards fails or differs from an evaluator updated outside. Checked for both evaluators.
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", INFERENCE_CASES)
def test_update_points_inside_inference_mode_with_non_contiguous_points(kind, name, family, degree):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=434)
    gen = torch.Generator().manual_seed(435)
    u0 = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    obj = build(kind, V, facets)
    touch_any(kind, obj, V, u0)
    p = (mesh.points.detach() + 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)).T.contiguous().T
    assert not p.is_contiguous() and not p.is_inference(), "control: ordinary, non-contiguous"
    with torch.inference_mode():
        obj.update_points(p)
    buf = R.points_buffer(obj, mesh)
    assert buf.is_contiguous() and not buf.is_inference(), \
        "the copy made by update_points inside inference mode from ordinary points must be ordinary"
    u = u0.clone().requires_grad_(True)
    _loss(kind, obj, V, u, facets).backward()
    ref = build(kind, V, facets)
    ref.update_points(p.contiguous())
    u_ref = u0.clone().requires_grad_(True)
    _loss(kind, ref, V, u_ref, facets).backward()
    close(u.grad, u_ref.grad, what="gradient after update_points inside inference mode")
    check_any(kind, obj, V, mesh, family, degree, facets, u0, "update_points inside inference mode")


# ======================================================================================
# the points buffer
# ======================================================================================
# catches: a points buffer made complex by a complex cast, or kept non-contiguous after
# update_points with a non-contiguous tensor (on a trace over interior and boundary facets mixed)
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet10c", "Lagrange", 2)])
def test_trace_points_buffer_stays_real_and_contiguous(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(torch.arange(mesh.entities.n_facet), seed=415)
    tr = trace(V, facets)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(416), dtype=DT)
    touch(tr, V, u)
    for dtype, real in ((torch.complex128, DT), (torch.complex64, torch.float32)):
        tr.to(dtype)
        p = R.points_buffer(tr, mesh)
        assert p.dtype == real and p.is_contiguous(), (dtype, p.dtype, p.is_contiguous())
        check_against_points(tr, V, mesh, family, degree, facets, u, "after .to(%s)" % dtype)
    tr.double()
    moved = mesh.points.detach() + 0.01 * torch.randn(mesh.points.shape, generator=torch.Generator().manual_seed(417),
                                                      dtype=DT)
    strided = moved.t().contiguous().t()
    assert not strided.is_contiguous()
    tr.update_points(strided)
    p = R.points_buffer(tr, mesh)
    assert p.is_contiguous() and p.dtype == DT
    close(p, moved, what="points after update_points with a non-contiguous tensor")
    check_against_points(tr, V, mesh, family, degree, facets, u, "after update_points with a non-contiguous tensor")


# catches (the rule "the points buffer is initialised with the tensor mesh.points itself,
# without a copy: until update_points, a cast or a move of either object, the two alias, and an
# in-place change of one is seen by the other"): a copy of the points (an in-place change of
# mesh.points not seen, or one of the buffer not seen by the mesh), update_points that writes
# into mesh.points, an alias that survives update_points or a cast. Read behaviourally (shared
# storage, changes seen both ways), not as object identity. Checked for both evaluators.
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_the_points_buffer_aliases_mesh_points_until_update_points_or_a_cast(kind, name, family):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, 1)
    facets = shuffled(mesh.entities.interior_facets, seed=418)
    gen = torch.Generator().manual_seed(419)

    def build():
        return V.trace(facets) if kind == "trace" else V.evaluator()

    def expected_x(points):
        points = points.detach().cpu().double()
        if kind == "trace":
            return R.trace_geometry(mesh, facets, 2, points=points)["x"]
        return R.reference_evaluation(mesh, family, 1, 2, points=points)["x"]

    def nudge():
        return 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    obj = build()
    buf = R.points_buffer(obj, mesh)
    assert buf.data_ptr() == mesh.points.data_ptr() and buf.stride() == mesh.points.stride() \
        and buf.dtype == mesh.points.dtype, "the points buffer must be mesh.points itself, not a copy"
    _ = obj.x
    with torch.no_grad():
        mesh.points.add_(nudge())
    close(obj.x, expected_x(mesh.points), what="an in-place change of mesh.points is seen by the evaluator")
    with torch.no_grad():
        R.points_buffer(obj, mesh).add_(nudge())
    assert torch.equal(mesh.points, R.points_buffer(obj, mesh)), "an in-place change of the buffer is seen by the mesh"
    close(obj.x, expected_x(mesh.points), what="after an in-place change of the buffer")
    new = mesh.points.detach().clone() + nudge()
    before = mesh.points.detach().clone()
    obj.update_points(new)
    assert torch.equal(mesh.points, before), "update_points must not write into mesh.points"
    with torch.no_grad():
        mesh.points.add_(nudge())
    close(obj.x, expected_x(new), what="after update_points the evaluator no longer follows mesh.points")
    other = build()
    _ = other.x
    old = mesh.points.detach().clone()
    other.float()
    assert mesh.points.dtype == DT and torch.equal(mesh.points, old), "a cast of the evaluator reached mesh.points"
    with torch.no_grad():
        mesh.points.add_(nudge())
    close(other.x, expected_x(old), rtol=2e-4, atol=2e-5, what="after .float() the evaluator no longer follows mesh.points")


# catches (the rule "a cast or move of either object that actually returns a new tensor (a
# no-op cast keeps the alias)"): an evaluator whose no-op casts or moves -- .double() and
# .to(float64) of a float64 evaluator, .to(its own device), and the same no-op casts of the mesh --
# copy the points buffer: after each, the buffer still shares storage with mesh.points and in-place
# changes are seen both ways, with results that follow them. Checked for both evaluators.
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_a_no_op_cast_keeps_the_alias(kind, name, family):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, 1)
    facets = shuffled(mesh.entities.interior_facets, seed=436)
    gen = torch.Generator().manual_seed(437)
    obj = build(kind, V, facets)
    _ = obj.x
    device = mesh.points.device
    for what, cast in (("evaluator.double()", lambda: obj.double()), ("evaluator.to(float64)", lambda: obj.to(DT)),
                       ("evaluator.to(its device)", lambda: obj.to(device)), ("mesh.double()", lambda: mesh.double()),
                       ("mesh.to(its device)", lambda: mesh.to(device))):
        ptr = mesh.points.data_ptr()
        cast()
        assert mesh.points.data_ptr() == ptr, "control: %s gave mesh.points a new tensor" % what
        buf = R.points_buffer(obj, mesh)
        assert buf.data_ptr() == mesh.points.data_ptr() and buf.dtype == DT, "%s broke the alias" % what
        with torch.no_grad():
            mesh.points.add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
        close(obj.x, expected_x(kind, mesh, family, 1, facets, mesh.points),
              what="after %s, an in-place change of mesh.points is seen" % what)
        with torch.no_grad():
            R.points_buffer(obj, mesh).add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
        assert torch.equal(mesh.points, R.points_buffer(obj, mesh)), "after %s, the mesh no longer sees the buffer" % what


# catches (the rule "If mesh.points is not contiguous, the buffer is a contiguous copy and
# there is no alias"): a non-contiguous points buffer (kept as mesh.points itself), or a copy that
# still follows mesh.points or writes into it. Checked for both evaluators.
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_non_contiguous_mesh_points_give_a_contiguous_copy_without_alias(kind, name, family):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, 1)
    facets = shuffled(mesh.entities.interior_facets, seed=438)
    gen = torch.Generator().manual_seed(439)
    mesh.points = mesh.points.detach().T.contiguous().T
    assert not mesh.points.is_contiguous(), "control: non-contiguous mesh.points"
    obj = build(kind, V, facets)
    buf = R.points_buffer(obj, mesh)
    assert buf.is_contiguous() and buf.dtype == DT, "the points buffer must be contiguous"
    assert torch.equal(buf, mesh.points) and buf.data_ptr() != mesh.points.data_ptr(), "the buffer must be a copy"
    old = mesh.points.detach().clone()
    close(obj.x, expected_x(kind, mesh, family, 1, facets, old), what="x of the copied points")
    with torch.no_grad():
        mesh.points.add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
    changed = mesh.points.detach().clone()
    close(obj.x, expected_x(kind, mesh, family, 1, facets, old), what="no alias: an in-place change of mesh.points is not seen")
    with torch.no_grad():
        R.points_buffer(obj, mesh).add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
    assert torch.equal(mesh.points, changed), "no alias: an in-place change of the buffer reached mesh.points"
    check_any(kind, obj, V, mesh, family, 1, facets,
              torch.randn(V.n_dofs, generator=gen, dtype=DT), "after in-place changes of the copy")


class _Run(torch.nn.Module):
    """A module holding an evaluator whose forward runs a function: what torch.func.functional_call calls."""

    def __init__(self, obj):
        super().__init__()
        self.obj = obj

    def forward(self, fn):
        return fn()


# catches: cached geometry served for another tensor in the points buffer whose version counter
# equals the recorded one (a cache keyed on the version counter alone) -- torch.func.functional_call
# swaps the buffer for other points, a new tensor at the version of the points held, and back:
# inside the call the geometry cached before must not be served, and after it the geometry computed
# inside the call must not be served for the points held again (also when nothing was cached
# before the call). Checked for both evaluators.
@pytest.mark.parametrize("cached_before", [True, False])
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family", [("small-tri6c", "N1curl"), ("small-tet10c", "RT"), ("small-tet", "Lagrange")])
def test_a_points_buffer_swapped_by_functional_call_gets_its_own_geometry(cached_before, kind, name, family):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, 1)
    facets = shuffled(mesh.entities.interior_facets, seed=440)
    gen = torch.Generator().manual_seed(441)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    obj = build(kind, V, facets)
    held = R.points_buffer(obj, mesh)
    other = held.detach() + 0.01 * torch.randn(held.shape, generator=gen, dtype=DT)
    with torch.no_grad():
        while other._version < held._version:
            other.add_(0.0)
    assert other._version == held._version, "control: the swapped tensor has the version of the points held"
    what = "cached before the call" if cached_before else "nothing cached before the call"
    if cached_before:
        touch_any(kind, obj, V, u)
    torch.func.functional_call(_Run(obj), {"obj.points": other}, (
        lambda: check_any(kind, obj, V, mesh, family, 1, facets, u, "inside functional_call, %s" % what),))
    assert R.points_buffer(obj, mesh) is held, "control: functional_call puts the points held back"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after functional_call, %s" % what)


# ======================================================================================
# partial basis requests, the sharing rule
# ======================================================================================
# catches: tr.basis(side, index) on a fresh trace that caches the geometry or tables of the
# selected positions as the trace's own -- later values, derivatives, x, FxW, normals and full
# bases of all positions (both sides) would use them
@pytest.mark.parametrize("name, family, degree", [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet", "Lagrange", 2),
                                                  ("tri", "DG", 1), ("tet10c", "Lagrange", 2)])
@pytest.mark.parametrize("kind", ["slice", "step", "tensor"])
def test_trace_partial_basis_first_does_not_become_the_geometry(name, family, degree, kind):
    mesh = R.fixture(name)
    V = R.space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=420)
    tr = trace(V, facets)                                # nothing evaluated yet
    sel = {"slice": slice(1, 4), "step": slice(None, None, 3), "tensor": torch.tensor([3, 0, 2, 3])}[kind]
    order = R.default_order(mesh.entities.dim, degree, facet=True)
    refs = {side: R.trace_basis(mesh, family, degree, facets, side, order) for side in SIDES}
    part = tr.basis("plus", sel)
    for key, val in refs["plus"][0].items():
        close(part[key], val[sel], what="basis('plus', %s) %s" % (kind, key))
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(421), dtype=DT)
    geo = R.trace_geometry(mesh, facets, order)
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), geo[attr], what="%s after a partial basis" % attr)
    for side in SIDES:
        tab, cells = refs[side]
        cd = V.cell_dofs[cells]
        close(tr.value(u, side), R.contract(tab["value"], u, cd), what="value after a partial basis, %s" % side)
        close(deriv(tr, V, u, side), R.contract(tab[V.derivative], u, cd), what="derivative after a partial basis, %s" % side)
        full = tr.basis(side)
        for key in tab:
            close(full[key], tab[key], what="basis(%r) after a partial basis" % side)
            close(tr.basis(side, sel)[key], tab[key][sel], what="basis(%r, %s) again" % (side, kind))


# catches: a trace that registers the mesh or its MeshEntities as a submodule
# (moving or casting the trace would then move or cast them out from under the mesh), or whose
# casts reach the mesh's entities or points (the points buffer aliases mesh.points)
@pytest.mark.parametrize("name, family, degree", [("small-tri6c", "N1curl", 1), ("small-tet10c", "RT", 1),
                                                  ("small-tet", "Lagrange", 2), ("small-tri", "DG", 0)])
def test_traces_do_not_hold_the_mesh_or_its_entities(name, family, degree):
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(torch.arange(mesh.entities.n_facet), seed=422)
    tr = trace(V, facets)
    assert not any(isinstance(m, (Mesh, MeshEntities)) for m in tr.modules()), [type(m).__name__ for m in tr.modules()]
    ent = mesh.entities

    def snapshot():
        return [(n, b, b.data_ptr(), b.dtype, b.device) for n, b in ent.named_buffers()]
    before, points, values = snapshot(), mesh.points, mesh.points.detach().clone()
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(423), dtype=DT)
    touch(tr, V, u)
    for cast in (lambda: tr.float(), lambda: tr.double(), lambda: tr.to(torch.complex128),
                 lambda: tr.to(torch.complex64), lambda: tr.to(DT)):
        cast()
        assert mesh.entities is ent
        after = snapshot()
        assert [a[0] for a in after] == [b[0] for b in before]
        assert all(a[1] is b[1] and a[2:] == b[2:] for a, b in zip(after, before)), "the entities were touched"
        assert mesh.points is points and mesh.points.dtype == DT and torch.equal(mesh.points, values), \
            "a cast of the trace reached mesh.points"
    check_against_points(tr, V, mesh, family, degree, facets, u, "after the casts")


# ======================================================================================
# memory proportional to the trace's own facets
# ======================================================================================
def _storages(value, enter_objects, depth=0, seen=None, out=None):
    """{storage data pointer: bytes} of the tensors reachable from ``value``: through nn.Module
    attributes (buffers, parameters, submodules and plain attributes), dicts, lists, tuples and
    sets; other objects are entered only with ``enter_objects`` (used for the exclusion sets: the
    mesh and the space)."""
    seen = set() if seen is None else seen
    out = {} if out is None else out
    if depth > 8 or id(value) in seen:
        return out
    seen.add(id(value))
    if torch.is_tensor(value):
        try:
            storage = value.untyped_storage()
            out[storage.data_ptr()] = max(out.get(storage.data_ptr(), 0), storage.nbytes())
        except (RuntimeError, NotImplementedError):  # tensors without a plain storage
            pass
    elif isinstance(value, dict):
        for v in list(value.values()):
            _storages(v, enter_objects, depth + 1, seen, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in list(value):
            _storages(v, enter_objects, depth + 1, seen, out)
    elif isinstance(value, torch.nn.Module) or (enter_objects and hasattr(value, "__dict__")):
        for v in list(vars(value).values()):
            _storages(v, enter_objects, depth + 1, seen, out)
    return out


_MEMORY_MESHES = {}


def _memory_mesh(D, size):
    """Straight grid meshes: small (24 triangles / 48 tetrahedra) and large (3456 / 3072 cells)."""
    if (D, size) not in _MEMORY_MESHES:
        n = {(2, "small"): (4, 3), (2, "large"): (48, 36), (3, "small"): (2,), (3, "large"): (8,)}[D, size]
        _MEMORY_MESHES[D, size] = R.grid_mesh(D, 1, seed=440, n=n)
    return _MEMORY_MESHES[D, size]


# catches (the rule "Building a trace costs time and memory proportional to its own facets,
# not to the mesh"), loosely: a trace that keeps per-mesh copies (facet_cells, facet_embed or cell
# DOFs of every facet / cell, the connectivity, the geometry of every cell). For 6 boundary facets
# the memory of the tensors the trace holds -- buffers, parameters and tensor attributes, also in
# dicts, lists and tuples, with its caches filled; storage shared with the mesh or the space (the
# points alias, references) not counted -- on a mesh with 60 to 140 times the cells may exceed the
# value on the small mesh by at most a factor 2 plus 32 KiB (a copy of the facet cells of the large
# mesh alone is 83 KiB in 2-D and 104 KiB in 3-D). Not covered: transient allocations while the
# trace is built, and tensors kept inside other helper objects.
@pytest.mark.parametrize("D", [2, 3])
@pytest.mark.parametrize("family", ["N1curl", "RT", "Lagrange", "DG"])
def test_a_trace_holds_memory_proportional_to_its_facets(D, family):
    R.require_trace()
    held, n_cells = [], []
    for size in ("small", "large"):
        mesh = _memory_mesh(D, size)
        V = api("FunctionSpace")(mesh, family=family, degree=1)
        tr = V.trace(mesh.entities.boundary_facets.cpu()[:6])
        touch(tr, V, torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(441), dtype=DT))
        excluded = _storages(mesh, True)
        excluded.update(_storages(V, True))
        excluded.update(_storages(V.cell_dofs, True))
        own = _storages(tr, False)
        held.append(sum(b for p, b in own.items() if p not in excluded))
        n_cells.append(mesh.entities.n_cell)
    assert n_cells[1] >= 60 * n_cells[0], "control: the large mesh has far more cells"
    assert held[1] <= 2 * held[0] + 32768, \
        "a trace over 6 facets holds %d bytes on a mesh of %d cells but %d bytes on one of %d cells" \
        % (held[0], n_cells[0], held[1], n_cells[1])


# ======================================================================================
# devices
# ======================================================================================
DEVICE_CASES = [("tri6c", "N1curl", 1), ("tet10c", "RT", 1), ("tet10c", "Lagrange", 2), ("tri", "DG", 1)]


# catches: a trace on a GPU mesh whose results are not on the GPU or differ from the CPU
# trace, u on the CPU rejected instead of moved to the trace's device, a trace that breaks after
# .cpu() and back
@needs_cuda
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_a_trace_on_a_gpu_mesh(name, family, degree):
    R.require_trace()
    cpu = R.space(name, family, degree)
    mesh = R.fresh(name).cuda()
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    facets = shuffled(mesh.entities.interior_facets.cpu(), seed=424)
    tr, tr_cpu = V.trace(facets), cpu.trace(facets)
    assert tr.x.device.type == "cuda"
    for attr in ("x", "FxW", "normal", "orientation"):
        assert getattr(tr, attr).device.type == "cuda", attr
        close(getattr(tr, attr), getattr(tr_cpu, attr), what="%s on CUDA" % attr)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(425), dtype=DT)
    for side in SIDES:
        for uu in (u, u.cuda()):
            out = tr.value(uu, side)
            assert out.device.type == "cuda"
            close(out, tr_cpu.value(u, side), what="value on CUDA, %s" % side)
        close(deriv(tr, V, u, side), deriv(tr_cpu, cpu, u, side), what="derivative on CUDA, u on the CPU, %s" % side)
        b, b_cpu = tr.basis(side), tr_cpu.basis(side)
        for key in b_cpu:
            assert b[key].device.type == "cuda"
            close(b[key], b_cpu[key], what="basis %s on CUDA, %s" % (key, side))
    tr.cpu()
    assert tr.x.device.type == "cpu" and tr.value(u, "minus").device.type == "cpu"
    check_against_points(tr, V, mesh, family, degree, facets, u, "after .cpu()")
    tr.cuda()
    check_against_points(tr, V, mesh, family, degree, facets, u, "after .cpu() and .cuda()")


# catches: facet ids given as a CUDA tensor (the entities of a GPU mesh live there) rejected
# or misread; tr.basis(side, index) with a non-None index on the GPU (an index tensor on the CPU or
# on the GPU, a slice) that fails or selects other rows; tr.cells / tr.cell_dofs not on the
# evaluator's device or not those of the given facets
@needs_cuda
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_cuda_facet_ids_and_indices(name, family, degree):
    R.require_trace()
    mesh = R.fresh(name).cuda()
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    facets = mesh.entities.interior_facets
    assert facets.device.type == "cuda", "control: the entities of a GPU mesh are on the GPU"
    tr, tr_cpu = V.trace(facets), R.space(name, family, degree).trace(facets.cpu())
    assert torch.equal(tr.facets.cpu(), facets.cpu())
    for attr in ("x", "FxW", "normal", "orientation"):
        close(getattr(tr, attr), getattr(tr_cpu, attr), what="%s, facet ids on CUDA" % attr)
    F = len(facets)
    for side in SIDES:
        full = tr_cpu.basis(side)
        for index in (torch.tensor([3, 0, 3, F - 1]), torch.tensor([3, 0, 3, F - 1], device="cuda"), slice(1, 5)):
            rows = index.cpu() if torch.is_tensor(index) else index
            part = tr.basis(side, index)
            for key in full:
                assert part[key].device.type == "cuda"
                close(part[key], full[key][rows], what="basis(%r, %s) %s on CUDA" % (side, index, key))
        cells, cd = tr.cells(side), tr.cell_dofs(side)
        assert cells.device.type == "cuda" and cd.device.type == "cuda", "tr.cells / tr.cell_dofs off the evaluator's device"
        expected = mesh.entities.facet_cells.cpu()[facets.cpu(), R.SIDE_INDEX[side]]
        assert torch.equal(cells.cpu(), expected) and torch.equal(cd.cpu(), V.cell_dofs[expected])


# catches (the rule "tensors the evaluator creates from ordinary points stay ordinary"): update_points
# inside torch.inference_mode() with ordinary points on another device (the CPU, for an evaluator
# on the GPU) whose moved copy is an inference tensor -- backward afterwards fails or differs from
# an evaluator updated outside; the moved points not on the evaluator's device. Reading: like u,
# points of another device are moved to the evaluator's. Checked for both evaluators.
@needs_cuda
@pytest.mark.parametrize("kind", ["trace", "cell"])
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_update_points_from_another_device_inside_inference_mode(kind, name, family, degree):
    if kind == "trace":
        R.require_trace()
    mesh = R.fresh(name).cuda()
    V = api("FunctionSpace")(mesh, family=family, degree=degree)
    facets = mesh.entities.interior_facets
    gen = torch.Generator().manual_seed(428)
    u0 = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    obj = build(kind, V, facets)
    touch_any(kind, obj, V, u0)
    p = mesh.points.detach().cpu() + 0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT)
    with torch.inference_mode():
        obj.update_points(p)
    buf = R.points_buffer(obj, mesh)
    assert buf.device.type == "cuda" and not buf.is_inference(), \
        "points of another device given inside inference mode: %s, inference %s" % (buf.device, buf.is_inference())
    u = u0.clone().requires_grad_(True)
    _loss(kind, obj, V, u, facets).backward()
    ref = build(kind, V, facets)
    ref.update_points(p.cuda())
    u_ref = u0.clone().requires_grad_(True)
    _loss(kind, ref, V, u_ref, facets).backward()
    close(u.grad, u_ref.grad, what="gradient after update_points from another device inside inference mode")
    check_any(kind, obj, V, mesh, family, degree, facets.cpu(), u0, "update_points from the CPU inside inference mode")


# catches: a trace with cached geometry that keeps it through .cuda() after its points
# were changed in place, the mesh's entities moved by the trace's moves, a trace built after the
# mesh moved that does not work on the GPU
@needs_cuda
@pytest.mark.parametrize("name, family, degree", DEVICE_CASES)
def test_a_trace_whose_mesh_moves_to_the_gpu(name, family, degree):
    R.require_trace()
    mesh, V = fresh_space(name, family, degree)
    facets = shuffled(mesh.entities.interior_facets, seed=426)
    tr = V.trace(facets)
    gen = torch.Generator().manual_seed(427)
    u = torch.randn(V.n_dofs, generator=gen, dtype=DT)
    touch(tr, V, u)                                       # geometry cached on the CPU
    with torch.no_grad():
        R.points_buffer(tr, mesh).add_(0.01 * torch.randn(mesh.points.shape, generator=gen, dtype=DT))
    mesh.cuda()
    tr.cuda()
    assert R.points_buffer(tr, mesh).device.type == "cuda"
    check_against_points(tr, V, mesh, family, degree, facets, u, "cached, changed in place, then .cuda()")
    ent_devices = {b.device.type for b in mesh.entities.buffers()}
    tr.cpu()
    check_against_points(tr, V, mesh, family, degree, facets, u.cuda(), "then .cpu(), u on the GPU")
    assert {b.device.type for b in mesh.entities.buffers()} == ent_devices == {"cuda"}
    fresh = V.trace(facets)
    assert fresh.x.device.type == "cuda"
    check_against_points(fresh, V, mesh, family, degree, facets, u, "a trace built after the move")
