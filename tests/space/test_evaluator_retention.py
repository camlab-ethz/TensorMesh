"""What both evaluators retain between reads, and what they build again.

Working tables are built once and kept while the dtype and device stay the same, also by an
evaluator read only inside :mod:`torch.func` transforms: there they are built with the transforms
disabled, from plain reference tables, and kept; where that cannot be done (no such switch or no
probe of torch.func in torch, or reference tables a transform could wrap) they are built inside
every read and not kept, as before (the one-build checks assume the switch and both probes). Either
way the values are those of tables built
outside any transform, and casts and moves rebuild them. A read begins no memo for points that
carry a graph (a ``grad_fn``), nor for points whose graph torch refuses to read: a call that gives
them, without grad, leaves neither them nor their graph behind; ``update_points`` begins one for
the points it installs (those a registration hook gives it), which are cached, also after an
in-place change of them, until an assignment, a deletion or a registration replaces them (which
frees them at once), a call reads geometry of other points or of another connectivity, or the module
is loaded or moved; a leaf is still cached. An assignment or a registration of the points does what
``nn.Module`` does (the persistence an ``nn.Buffer`` asks for; a subclass that overrides
``register_buffer`` sees them). Nothing dual is kept where inference mode or a transform hides the
tangent. ``update_points`` with the points
held keeps the geometry of the tensors held and drops a memo of another connectivity that a call
left.

Exact values: on the unit square of 2 x 2 cells (8 triangles), "Lagrange" 1, the cell evaluator
has the sums (JxW, x) = (s^2, 24 s) at s times its points and the trace of the 8 boundary facets
(FxW, x) = (4 s, 16 s).
"""
import weakref

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
from torch.nn.modules.module import register_module_buffer_registration_hook

import tensormesh.space.evaluate as evaluate_module
import tensormesh.space.trace as trace_module

from ._reference import DT
from .test_evaluator_memo import (_building, _counting, _exact, _fast_build, _kept_tensors, _measure, _square, _sums,
                                  _wrapped)
from .test_evaluator_swaps import KINDS, _alive, _Call

#: the transforms over the points given to functional_call, or over the DOF vector at the points held ("-u")
OPS = ["grad", "jacrev", "jvp", "jacfwd", "hessian", "grad-u", "vmap-u"]
#: those that wrap what is computed inside them (vmap leaves tensors that do not depend on its inputs plain)
WRAPPING = {"grad", "jacrev", "jvp", "jacfwd", "hessian", "grad-u"}


def _dofs(obj, dtype=DT):
    return torch.rand(obj.space.n_dofs, generator=torch.Generator().manual_seed(150), dtype=DT).to(dtype)


def _pair(obj, u):
    """Two scalars: one of the geometry and of the values and gradients of ``u`` (with the normals on a trace),
    and the measure."""
    side = ("minus",) if hasattr(obj, "facets") else ()
    value, grad = obj.value(u, *side), obj.grad(u, *side)
    first = ((value * value + (grad * grad).sum(-1)) * _measure(obj)).sum() + obj.x.sum()
    if side:
        first = first + (obj.normal * grad).sum()
    return torch.stack([first, _measure(obj).sum()])


def _transformed(op, obj, run, u):
    """``op`` of :func:`_pair` over the points 2 p given to ``functional_call`` of ``run`` (p the points held),
    or over ``u`` at the points held."""
    p = obj.points.detach()

    def at(q):
        return torch.func.functional_call(run, {"obj.points": q}, (lambda: _pair(obj, u),))

    if op == "grad":
        return torch.func.grad(lambda q: at(q)[0])(2 * p)
    if op == "jacrev":
        return torch.func.jacrev(at)(2 * p)
    if op == "jvp":
        return torch.stack(torch.func.jvp(at, (2 * p,), (p,)))
    if op == "jacfwd":
        return torch.func.jacfwd(at)(2 * p)
    if op == "hessian":
        return torch.func.hessian(lambda q: at(q)[0])(2 * p)
    if op == "grad-u":
        return torch.func.grad(lambda v: _pair(obj, v)[0])(u)
    return torch.func.vmap(lambda v: _pair(obj, v))(torch.stack([u, 2 * u]))


def _of(obj, builds):
    return sum(b is obj for b in builds)


# ======================================================================================
# working tables under transforms
# ======================================================================================
# catches: working tables built again at every read of an evaluator read only inside transforms
# (8 builds per call of the cell evaluator here, 10 of the trace), values that differ from those of tables built
# outside any transform, and a table of a transform kept -- three calls of each transform on a cold
# evaluator build its tables once; the results equal, bit for bit, those of an evaluator read once
# before (whose tables were built outside the transforms) and those of tables built inside every
# read (the switch that disables the transforms removed); nothing wrapped is kept; a plain read
# afterwards builds nothing.
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_cold_evaluator_builds_its_tables_once_under_transforms(op, kind, monkeypatch):
    obj, warm, inside = _square(kind), _square(kind), _square(kind)
    _sums(warm)
    u = _dofs(obj)
    builds = _building(monkeypatch, type(obj))
    for call in (1, 2, 3):
        got = _transformed(op, obj, _Call(obj), u)
        assert not any(_wrapped(t) for t in _kept_tensors(obj)), "a wrapped tensor was kept by call %d" % call
        assert not _fast_build() or _of(obj, builds) == 1, "built %d times by call %d (once, then kept)" % (
            _of(obj, builds), call)
        assert torch.equal(got, _transformed(op, warm, _Call(warm), u)), "call %d: not the values of %s" % (call, op)
        with monkeypatch.context() as patch:
            patch.setattr(evaluate_module, "_DISABLE", None)
            assert torch.equal(got, _transformed(op, inside, _Call(inside), u)), "call %d: not the values of before"
    assert _of(warm, builds) == 0, "control: tables built outside the transforms are kept"
    assert _of(inside, builds) >= (3 if op in WRAPPING else 1), "control: built inside every read, not kept"
    assert _sums(obj) == pytest.approx(_exact(kind)), "the plain read after the calls"
    assert not _fast_build() or _of(obj, builds) == 1, "the plain read after the calls built the tables"


# catches: tables kept from inside a transform that a cast or a move converts or keeps (stale dtype),
# or that are not rebuilt -- after the transforms of a cold evaluator, .float(), .to("cpu") and
# .double() each drop them, and the next transform builds them once, in the new dtype, with the
# values of an evaluator cast the same way and read once before; the unit square is exact in
# float32, so back in float64 the first result comes again, bit for bit.
@pytest.mark.parametrize("kind", KINDS)
def test_casts_and_moves_after_tables_built_under_a_transform(kind, monkeypatch):
    obj, twin = _square(kind), _square(kind)
    u = _dofs(obj)
    builds = _building(monkeypatch, type(obj))
    first = _transformed("grad", obj, _Call(obj), u)
    steps = [("float", lambda m: m.float(), torch.float32), ("move", lambda m: m.to("cpu"), torch.float32),
             ("double", lambda m: m.double(), DT)]
    for step, (what, cast, dtype) in enumerate(steps, start=2):
        cast(obj)
        assert not obj._work, "%s kept working tables" % what
        cast(twin)
        _sums(twin)
        for call in (1, 2):
            got = _transformed("grad", obj, _Call(obj), u.to(dtype))
            if _fast_build():
                assert _of(obj, builds) == step, "after %s, call %d: built %d times" % (what, call, _of(obj, builds))
                assert list(obj._work) == [(dtype, obj.points.device)], "after %s: the tables kept" % what
            assert not any(_wrapped(t) for t in _kept_tensors(obj)), "after %s: a wrapped tensor was kept" % what
            assert got.dtype == dtype and torch.equal(got, _transformed("grad", twin, _Call(twin), u.to(dtype))), \
                "after %s, call %d: not the values of an evaluator cast the same way" % (what, call)
    assert torch.equal(got, first), "back in float64: not the first result"


# catches: tables of another dtype that a call gives points of, built under a transform and then
# kept beside or instead of the right ones -- float32 points given to an evaluator of float64 points
# build float32 tables once, which become its one set; its own read builds float64 tables again.
@pytest.mark.parametrize("kind", KINDS)
def test_points_of_another_dtype_given_to_calls_under_a_transform(kind, monkeypatch):
    obj = _square(kind)
    _sums(obj)
    builds = _building(monkeypatch, type(obj))
    run, u = _Call(obj), _dofs(obj, torch.float32)
    q = 2 * obj.points.detach().float()

    def call():
        return torch.func.grad(lambda z: torch.func.functional_call(run, {"obj.points": z},
                                                                   (lambda: _pair(obj, u)[0],)))(q)

    got = call()
    assert torch.equal(call(), got), "the second call"
    assert not _fast_build() or _of(obj, builds) == 1, "float32 tables built once"
    assert not _fast_build() or list(obj._work) == [(torch.float32, obj.points.device)], "the float32 tables kept"
    assert not any(map(_wrapped, _kept_tensors(obj))), "a wrapped tensor was kept"
    twin = _square(kind).float()
    twin.update_points(q)
    _sums(twin)
    assert torch.equal(got, torch.func.grad(lambda z: torch.func.functional_call(
        _Call(twin), {"obj.points": z}, (lambda: _pair(twin, u)[0],)))(q)), "not the gradient at float32 points"
    assert _sums(obj) == pytest.approx(_exact(kind)), "its own read"
    assert not _fast_build() or _of(obj, builds) == 2, "its own read: float64 tables, built once"
    assert list(obj._work) == [(DT, obj.points.device)]


# catches: the transforms disabled for tables that a transform could wrap (their derivatives would
# be lost), or where torch has no switch to disable them -- then the tables are built inside every
# read and not kept (as before), with the same values; the switch is never used for reference tables
# that require grad.
@pytest.mark.parametrize("case", ["no-switch", "tables-that-require-grad"])
@pytest.mark.parametrize("kind", KINDS)
def test_tables_built_inside_the_transform_where_it_cannot_be_disabled(case, kind, monkeypatch):
    obj, warm = _square(kind), _square(kind)
    _sums(warm)
    u = _dofs(obj)
    if case == "no-switch":
        monkeypatch.setattr(evaluate_module, "_DISABLE", None)
    else:
        obj._canonical = {**obj._canonical, "w": obj._canonical["w"].clone().requires_grad_()}
    disabled, original = [], evaluate_module._outside_transforms
    monkeypatch.setattr(evaluate_module, "_outside_transforms", lambda build: disabled.append(1) or original(build))
    builds = _building(monkeypatch, type(obj))
    for call in (1, 2, 3):
        got = _transformed("grad", obj, _Call(obj), u)
        assert torch.equal(got.detach(), _transformed("grad", warm, _Call(warm), u)), "call %d: the values" % call
        assert not obj._work and not any(_wrapped(t) for t in _kept_tensors(obj)), "call %d kept tables" % call
    assert not disabled, "the transforms were disabled"
    assert _of(obj, builds) >= 3, "built inside every call"


# catches: values or kept tensors that differ where torch has no switch to disable the transforms
# (the one-build checks of the tests above assume one) -- with the switch removed, three calls of each
# transform on a cold evaluator give, bit for bit, the results of an evaluator read once before and
# keep nothing wrapped; a transform that wraps the tables builds them inside every call.
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("kind", KINDS)
def test_transforms_of_a_cold_evaluator_where_they_cannot_be_disabled(op, kind, monkeypatch):
    obj, warm = _square(kind), _square(kind)
    _sums(warm)
    u = _dofs(obj)
    monkeypatch.setattr(evaluate_module, "_DISABLE", None)
    builds = _building(monkeypatch, type(obj))
    for call in (1, 2, 3):
        got = _transformed(op, obj, _Call(obj), u)
        assert torch.equal(got, _transformed(op, warm, _Call(warm), u)), "call %d: not the values of %s" % (call, op)
        assert not any(_wrapped(t) for t in _kept_tensors(obj)), "a wrapped tensor was kept by call %d" % call
    assert _of(obj, builds) >= (3 if op in WRAPPING else 1), "built inside every call"
    assert _sums(obj) == pytest.approx(_exact(kind)), "the plain read after the calls"


# ======================================================================================
# the switch that disables the transforms
# ======================================================================================
# catches: a switch left on after the build (on torch 2.0 it is a guard that holds while the object
# lives): every later transform would lose its derivatives -- the guard is released when the build
# returns and when it raises.
def test_the_guard_of_torch_2_0_holds_for_the_build_only(monkeypatch):
    events = []

    class Guard:                                     # no context manager: off while the object lives
        def __init__(self):
            events.append("off")

        def __del__(self):
            events.append("on")

    monkeypatch.setattr(evaluate_module, "_DISABLE", Guard)
    assert evaluate_module._outside_transforms(lambda: events.append("build") or 7) == 7
    assert events == ["off", "build", "on"]
    del events[:]
    with pytest.raises(KeyError):
        evaluate_module._outside_transforms(lambda: events.append("build") or {}["missing"])
    assert events == ["off", "build", "on"], "the guard outlived a build that raised"


# catches: a switch of this torch that leaves tensors made from plain ones wrapped, or that stays on
# after the build (also after one that raised) -- inside a grad, what the build makes is plain, what
# is made outside it is wrapped, and the derivative of the transform is right.
@pytest.mark.skipif(evaluate_module._DISABLE is None, reason="this torch cannot disable the transforms")
def test_the_switch_of_this_torch():
    plain = torch.ones(2, dtype=DT)

    def f(z):
        made = evaluate_module._outside_transforms(lambda: plain * 2)
        assert not _wrapped(made), "made with the transforms disabled, from plain tensors: plain"
        assert _wrapped(plain * 2), "control: made inside the grad, wrapped"
        with pytest.raises(KeyError):
            evaluate_module._outside_transforms(lambda: {}["missing"])
        return (z * z * made).sum()

    assert float(torch.func.grad(f)(torch.tensor(3.0, dtype=DT))) == 24.0
    assert float(torch.func.grad(lambda z: (z * z).sum())(torch.tensor(3.0, dtype=DT))) == 6.0


# ======================================================================================
# points with a graph
# ======================================================================================
def _points_with_a_graph(points, scale):
    """``scale`` times ``points``, through a graph from a leaf that saves a 512 KB activation: the points, the
    leaf and weak references to the points, the leaf and the activation."""
    leaf = torch.tensor(float(scale), dtype=DT, requires_grad=True)
    heavy = leaf * torch.ones(256, 256, dtype=DT)
    q = (leaf + 0.0 * (heavy ** 3).mean()) * points.detach()               # pow saves heavy for its backward
    assert q.grad_fn is not None
    return q, leaf, [weakref.ref(q), weakref.ref(leaf), weakref.ref(heavy)]


# catches: a memo labelled with points that carry a graph, which kept them and their graph alive
# after the call that gave them, until the next geometry read -- calls without grad given such
# points read their geometry, computed at each call, and after the caller drops them nothing of
# theirs is alive; the evaluator reads its own points afterwards.
@pytest.mark.parametrize("kind", KINDS)
def test_points_with_a_graph_given_to_calls_without_grad_are_not_held(kind, monkeypatch):
    obj = _square(kind)
    _sums(obj)
    run = _Call(obj)
    q, leaf, refs = _points_with_a_graph(obj.points, 2.0)
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    with torch.no_grad():
        for call in (1, 2):
            assert torch.func.functional_call(run, {"obj.points": q}, (lambda: _sums(obj),)) == \
                pytest.approx(_exact(kind, 2.0)), "call %d" % call
            counts.append(len(builds))
    assert counts[1] == 2 * counts[0] > 0, "the geometry is computed at each call"
    assert obj._memo is evaluate_module._UNBOUND, "a memo after the calls"
    del q, leaf
    assert _alive(refs) == 0, "the evaluator kept the points of the call, or their graph"
    assert _sums(obj) == pytest.approx(_exact(kind)), "its own points after the calls"


# catches: a rule that also stops caching leaves -- a leaf that requires grad (a parameter) or a
# plain tensor given to calls without grad is computed once and served to the second call.
@pytest.mark.parametrize("leaf", ["parameter", "plain"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_leaf_given_to_calls_without_grad_is_cached(leaf, kind, monkeypatch):
    obj = _square(kind)
    run = _Call(obj)
    z = 2 * obj.points.detach()
    if leaf == "parameter":
        z = nn.Parameter(z)
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    with torch.no_grad():
        for call in (1, 2):
            assert torch.func.functional_call(run, {"obj.points": z}, (lambda: _sums(obj),)) == \
                pytest.approx(_exact(kind, 2.0)), "call %d" % call
            counts.append(len(builds))
    assert counts[1] == counts[0] > 0, "built by the first call, served to the second"
    assert obj._memo.points is z, "control: the memo of the call (kept until the next geometry read)"


# catches: points held with a graph read without a memo (computed at every read without grad: a
# law holding such points took 3.6 times as long for its right-hand side), and a memo of theirs that
# keeps anything once the evaluator lets go of them -- given to update_points, they are computed once
# and served to the reads without grad; with grad the reads reach the leaf and the memo stays for
# the reads without grad; after update_points with other points nothing of theirs is alive.
@pytest.mark.parametrize("kind", KINDS)
def test_points_held_with_a_graph_are_cached_from_update_points(kind, monkeypatch):
    obj = _square(kind)
    q, leaf, refs = _points_with_a_graph(obj.points, 1.5)
    obj.update_points(q)
    assert obj.points is q and obj._memo.points is q, "update_points began no memo for the points it was given"
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    with torch.no_grad():
        for read in (1, 2):
            assert _sums(obj) == pytest.approx(_exact(kind, 1.5)), "read %d without grad" % read
            counts.append(len(builds))
    assert counts[1] == counts[0] > 0, "computed once, then served"
    _measure(obj).sum().backward()
    assert float(leaf.grad) == pytest.approx(3.0 if kind == "cell" else 4.0), "d measure / d scale with grad"
    before = len(builds)
    with torch.no_grad():
        assert _sums(obj) == pytest.approx(_exact(kind, 1.5)) and len(builds) == before, "served after the grad"
    obj.update_points(q.detach().clone())
    del q, leaf
    assert _alive(refs) == 0, "the points with their graph are kept after update_points with other points"


# catches: a read that begins a memo for points with a graph, which would keep the points of a call
# and their graph -- after a call without grad given other such points, or only another
# connectivity tensor, and after a load or a move of the module, the points held (with a graph) are
# computed at every read without grad, nothing of the points of the call is alive, and update_points
# given the points held caches them again.
@pytest.mark.parametrize("change", ["call", "connectivity", "load", "move"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_held_with_a_graph_after_a_call_a_load_or_a_move(change, kind, monkeypatch):
    obj = _square(kind)
    other, other_leaf, refs = _points_with_a_graph(obj.points, 2.0)
    q = _points_with_a_graph(obj.points, 1.5)[0]
    obj.update_points(q)
    index = obj._GEOMETRY_INDEX
    given = getattr(obj, index).flip(0).contiguous() if kind == "cell" else getattr(obj, index).clone()
    with torch.no_grad():
        _sums(obj)
        if change == "call":
            assert torch.func.functional_call(_Call(obj), {"obj.points": other}, (lambda: _sums(obj),)) == \
                pytest.approx(_exact(kind, 2.0)), "the call"
        elif change == "connectivity":
            assert torch.func.functional_call(_Call(obj), {"obj." + index: given}, (lambda: _sums(obj),)) == \
                pytest.approx(_exact(kind, 1.5)), "the call"
    if change == "load":
        obj.load_state_dict({name: value.detach().clone() for name, value in obj.state_dict().items()})
    elif change == "move":
        obj.to("cpu")
    del other, other_leaf
    assert _alive(refs) == 0, "the points of the call, or their graph, are kept"
    assert obj.points is q and q.grad_fn is not None, "control: the points held, with their graph"
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    with torch.no_grad():
        for read in (1, 2):
            assert _sums(obj) == pytest.approx(_exact(kind, 1.5)), "read %d after the %s" % (read, change)
            counts.append(len(builds))
        assert counts[1] == 2 * counts[0] > 0 and not obj._cached_geometry(), "computed at every read"
        obj.update_points(obj.points)
        assert _sums(obj) == pytest.approx(_exact(kind, 1.5)) and _sums(obj) == pytest.approx(_exact(kind, 1.5))
    assert len(builds) == 3 * counts[0] and obj._cached_geometry(), "after update_points: computed once, then served"


# catches: points held with a graph that are computed at every read after an in-place change of them
# -- the read after the change, without grad, with grad or under inference mode, begins the memo of
# the points held again at their new version; the reads without grad compute their geometry once and
# are then served, and the memo keeps the points held and geometry without a graph only.
@pytest.mark.parametrize("first", ["no_grad", "grad", "inference"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_held_with_a_graph_after_an_in_place_change(first, kind, monkeypatch):
    obj = _square(kind)
    q, leaf, _ = _points_with_a_graph(obj.points, 1.5)
    obj.update_points(q)
    with torch.no_grad():
        _sums(obj)
        q.mul_(2.0)
    stale = [weakref.ref(t) for value in obj._memo.values.values() for t in (value if isinstance(value, tuple)
                                                                             else (value,))]
    assert stale and _alive(stale) == len(stale), "control: the memo keeps the geometry of the old version"
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    if first == "grad":
        _measure(obj).sum().backward()                    # at the scale 3 of the points changed, along the leaf
        assert float(leaf.grad) == pytest.approx(6.0 if kind == "cell" else 4.0), "d measure / d scale with grad"
        assert _alive(stale) == 0, "the read with grad left the geometry of the old version alive"
    elif first == "inference":
        with torch.inference_mode():
            assert _sums(obj) == pytest.approx(_exact(kind, 3.0)), "the read under inference mode"
    before = len(builds)
    with torch.no_grad():
        for read in (1, 2):
            assert _sums(obj) == pytest.approx(_exact(kind, 3.0)), "read %d after the change" % read
            counts.append(len(builds) - before)
    assert counts[1] == counts[0] > 0 and obj._cached_geometry(), "computed once after the change, then served"
    assert obj._memo.points is q and obj._current(obj._memo), "the memo of the tensors held"
    assert _alive(stale) == 0, "the geometry of the old version is kept"
    assert not any(t.requires_grad for t in _kept_tensors(obj) if t is not q), "the memo keeps a graph"


# catches: a memo begun by a read for points without a graph, begun again once they gained one in
# place, which would keep them and their graph after the call that gave them -- the call computes
# their geometry and leaves no memo, and after the caller drops them nothing of theirs is alive.
@pytest.mark.parametrize("kind", KINDS)
def test_points_of_a_call_that_gained_a_graph_in_place_are_not_held(kind, monkeypatch):
    obj = _square(kind)
    run = _Call(obj)
    p = 2 * obj.points.detach()
    with torch.no_grad():
        assert torch.func.functional_call(run, {"obj.points": p}, (lambda: _sums(obj),)) == \
            pytest.approx(_exact(kind, 2.0)), "the first call"
    assert obj._memo.points is p and not getattr(obj._memo, "given", False), "control: the memo of the first call"
    leaf = torch.tensor(1.0, dtype=DT, requires_grad=True)
    heavy = leaf * torch.ones(256, 256, dtype=DT)
    p.mul_(leaf + 0.0 * (heavy ** 3).mean())                                  # p gains a graph, in place
    assert p.grad_fn is not None
    refs = [weakref.ref(p), weakref.ref(leaf), weakref.ref(heavy)]
    with torch.no_grad():
        assert torch.func.functional_call(run, {"obj.points": p}, (lambda: _sums(obj),)) == \
            pytest.approx(_exact(kind, 2.0)), "the second call"
    assert obj._memo is evaluate_module._UNBOUND, "a memo after the call given points with a graph"
    del p, leaf, heavy
    assert _alive(refs) == 0, "the evaluator kept the points of the call, or their graph"


# catches: a read or update_points that raises for points whose graph torch refuses to read (a view
# made without grad of a base that requires grad, once the base was changed in place), and a memo
# kept for them -- within one no_grad block, held, given to calls or given to update_points after
# the change, they are read before and after the change with the measure of the points then,
# computed at every read after the change, and no memo names them.
@pytest.mark.parametrize("how", ["held", "call", "update-after"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_whose_graph_torch_refuses_to_read(how, kind, monkeypatch):
    obj = _square(kind)
    run = _Call(obj)
    base = obj.points.detach().clone().requires_grad_()
    builds, counts = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module), []
    with torch.no_grad():
        view = base.view_as(base)

        def sums():
            if how == "call":
                return torch.func.functional_call(run, {"obj.points": view}, (lambda: _sums(obj),))
            return _sums(obj)

        if how == "held":
            obj.update_points(view)
        assert sums() == pytest.approx(_exact(kind)), "before the change"
        base.mul_(2.0)
        with pytest.raises(RuntimeError, match="view"):
            view.grad_fn                                  # control: torch refuses to tell
        if how == "update-after":
            obj.update_points(view)
        before = len(builds)
        for read in (1, 2):
            assert sums() == pytest.approx(_exact(kind, 2.0)), "read %d after the change" % read
            counts.append(len(builds) - before)
    assert counts[1] == 2 * counts[0] > 0, "computed at every read"
    assert obj._memo.points is not view, "a memo of the view"
    assert (obj.points is view) == (how != "call"), "the points held"


# catches: points with a graph given to update_points and then replaced by an assignment or a
# registration (register_buffer), or deleted, which the memo update_points began kept alive with
# their graph until the next geometry read (also with no read in between), and served to a later call
# given them, which left them behind -- after the replacement (or the deletion) nothing of theirs is
# alive once the caller drops them, whatever read them before (nothing, a read with grad, under
# inference mode or without grad), also after a call without grad given them; the module reads its
# own points afterwards.
@pytest.mark.parametrize("before", ["nothing", "grad", "inference", "no_grad"])
@pytest.mark.parametrize("how", ["assignment", "deletion", "registration", "assignment-and-call",
                                 "registration-and-call"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_given_to_update_points_and_replaced_are_not_held(how, before, kind):
    obj = _square(kind)
    own = obj.points
    q, leaf, refs = _points_with_a_graph(own, 2.0)
    obj.update_points(q)
    if before == "grad":
        _measure(obj).sum().backward()
    elif before == "inference":
        with torch.inference_mode():
            assert _sums(obj) == pytest.approx(_exact(kind, 2.0))
    elif before == "no_grad":
        with torch.no_grad():
            assert _sums(obj) == pytest.approx(_exact(kind, 2.0))
    if how == "deletion":
        del obj.points
    elif how.startswith("registration"):
        obj.register_buffer("points", own)
    else:
        obj.points = own
    if how.endswith("-and-call"):
        with torch.no_grad():
            assert torch.func.functional_call(_Call(obj), {"obj.points": q}, (lambda: _sums(obj),)) == \
                pytest.approx(_exact(kind, 2.0)), "the call"
    del q, leaf
    assert _alive(refs) == 0, "the points given to update_points, or their graph, are kept"
    if how == "deletion":
        obj.update_points(own)
    assert _sums(obj) == pytest.approx(_exact(kind)), "its own points"


# catches: update_points labelling the points it was given rather than those a buffer registration
# hook installed instead, which kept the points given and their graph alive until the next geometry
# read -- with a hook that installs a detached copy, nothing of the points given is alive once the
# caller drops them and the reads give the geometry of the copy; with a hook that installs other
# points with a graph, the memo is begun for those and serves the reads without grad.
@pytest.mark.parametrize("installs", ["a-detached-copy", "other-points-with-a-graph"])
@pytest.mark.parametrize("kind", KINDS)
def test_update_points_caches_what_a_registration_hook_installs(installs, kind):
    obj = _square(kind)
    q, leaf, refs = _points_with_a_graph(obj.points, 2.0)
    other = _points_with_a_graph(obj.points, 3.0)[0] if installs != "a-detached-copy" else None

    def hook(module, name, tensor):
        if module is obj and name == "points":
            return tensor.detach().clone() if other is None else other

    with register_module_buffer_registration_hook(hook):
        obj.update_points(q)
    held = obj.points
    assert held is not q and (other is None or held is other), "control: the hook installed other points"
    del q, leaf
    assert _alive(refs) == 0, "the points given to update_points, or their graph, are kept"
    if other is not None:
        assert obj._memo.points is held and obj._memo.given, "no memo begun for the points installed"
    with torch.no_grad():
        assert _sums(obj) == pytest.approx(_exact(kind, 2.0 if other is None else 3.0)), "the points installed"
        first = _measure(obj)
        assert _measure(obj) is first, "the reads without grad are not served from the memo"


# catches: an assignment of an nn.Buffer to ``points`` that kept the persistence the points had instead of
# the one the Buffer asks for, as nn.Module gives it: temporary points went into the checkpoint, whose strict
# load changed the geometry of another evaluator, and points asked to be saved were left out of it. Both
# transitions, through a checkpoint: the points saved, a strict load, the geometry after it.
@pytest.mark.skipif(not hasattr(nn, "Buffer"), reason="nn.Buffer is new in torch 2.5")
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_points_assigned_as_a_buffer_have_the_persistence_it_asks_for(persistent, kind):
    def make(scale):
        obj = _square(kind)
        obj.register_buffer("points", obj.points, persistent=not persistent)      # the other persistence first
        obj.points = nn.Buffer(scale * obj.points, persistent=persistent)
        return obj

    source, target = make(2.0), make(1.0)
    state = source.state_dict()
    assert ("points" in state) == persistent, "the points saved"
    target.load_state_dict(state, strict=True)
    assert _sums(source) == pytest.approx(_exact(kind, 2.0)), "control: the points assigned"
    assert _sums(target) == pytest.approx(_exact(kind, 2.0 if persistent else 1.0)), "the geometry after the load"


# catches: update_points, and so the constructor, registering the points past the register_buffer of the
# evaluator's class, so that a subclass that overrides it no longer saw them.
@pytest.mark.parametrize("kind", KINDS)
def test_a_subclass_sees_the_points_update_points_registers(kind):
    base, seen = _square(kind), []

    class Tracking(type(base)):
        def register_buffer(self, name, tensor, persistent=True):
            if name == "points":
                seen.append(tensor)
            super().register_buffer(name, tensor, persistent)

    obj = Tracking(base.space, *((base.facets,) if kind == "trace" else ()))
    q = 2.0 * obj.points
    obj.update_points(q)
    assert len(seen) == 2 and seen[1] is q, "the registrations of the constructor and of update_points"
    assert _sums(obj) == pytest.approx(_exact(kind, 2.0))


# catches: a release of the memo at the swaps of functional_call, which write the buffer itself --
# points with a graph held stay served from their memo across calls without grad given them, or
# given other points that no geometry read reaches: nothing is computed again.
@pytest.mark.parametrize("given", ["the-points-held", "other-points-unread"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_swaps_of_functional_call_keep_the_memo_of_the_points_held(given, kind, monkeypatch):
    obj = _square(kind)
    run = _Call(obj)
    q = _points_with_a_graph(obj.points, 1.5)[0]
    obj.update_points(q)
    with torch.no_grad():
        _sums(obj)
    memo = obj._memo
    builds = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module)
    with torch.no_grad():
        for call in (1, 2):
            if given == "the-points-held":
                assert torch.func.functional_call(run, {"obj.points": q}, (lambda: _sums(obj),)) == \
                    pytest.approx(_exact(kind, 1.5)), "call %d" % call
            else:
                torch.func.functional_call(run, {"obj.points": 2 * q.detach()}, (lambda: obj.points.shape,))
        assert _sums(obj) == pytest.approx(_exact(kind, 1.5)), "the read after the calls"
    assert not builds and obj._memo is memo, "the memo of the points held was released by the calls"


# ======================================================================================
# dual tensors
# ======================================================================================
# catches: a memo or working tables kept for dual tensors whose tangent inference mode or a transform
# hid from the check (a live tangent after the read, inside the dual level) -- update_points given a
# dual under inference mode, or inside a grad over a call given it, and a read inside a grad over a
# call given a dual leaf, begin no memo for it, and once the caller drops it (the call over) nothing
# of it is alive; a grad over reference tables that are dual keeps no working table, and its
# gradient carries the tangent of the tables.
@pytest.mark.parametrize("where", ["update-points-under-inference-mode", "update-points-inside-a-grad",
                                   "a-call-inside-a-grad", "dual-reference-tables-inside-a-grad"])
@pytest.mark.parametrize("kind", KINDS)
def test_nothing_dual_is_kept_where_inference_mode_or_a_transform_hides_it(where, kind):
    obj = _square(kind)
    p = obj.points.detach().clone().requires_grad_()
    scale = torch.tensor(1.0, dtype=DT)
    with fwAD.dual_level():
        if where == "dual-reference-tables-inside-a-grad":
            w = obj._canonical["w"]
            obj._canonical = {**obj._canonical, "w": fwAD.make_dual(w, w)}
            got = torch.func.grad(lambda z: z * z * _measure(obj).sum())(scale)
            assert float(fwAD.unpack_dual(got).primal) == pytest.approx(2 * _exact(kind)[0]), "the gradient"
            assert float(fwAD.unpack_dual(got).tangent) == pytest.approx(2 * _exact(kind)[0]), "its tangent"
            assert not obj._work and not any(map(_wrapped, _kept_tensors(obj))), "dual tables kept"
            return
        q = fwAD.make_dual(2 * p, p) if where != "a-call-inside-a-grad" else fwAD.make_dual(2 * p.detach(), p.detach())
        refs = [weakref.ref(q)]
        if where == "a-call-inside-a-grad":
            got = torch.func.grad(lambda z: torch.func.functional_call(
                _Call(obj), {"obj.points": q}, (lambda: z * z * _measure(obj).sum(),)))(scale)
            assert float(fwAD.unpack_dual(got).primal) == pytest.approx(2 * _exact(kind, 2.0)[0]), "the gradient"
        elif where == "update-points-under-inference-mode":
            with torch.inference_mode():
                obj.update_points(q)
            assert obj.points is q, "control: the points held"
        else:
            torch.func.grad(lambda z: torch.func.functional_call(
                _Call(obj), {"obj.points": q}, (lambda: obj.update_points(obj.points) or z * z,)))(scale)
        assert not any(map(_wrapped, _kept_tensors(obj))), "a dual tensor is kept"
        obj.update_points(p.detach())
        q = None                                          # the caller drops it (the lambdas above close over q)
        assert _alive(refs) == 0, "the dual is kept"
        assert _sums(obj) == pytest.approx(_exact(kind)), "the points given after it"


# ======================================================================================
# update_points with the tensors held
# ======================================================================================
# catches: update_points with the points held that drops their geometry -- the memo of the tensors
# held stays and serves the next read.
@pytest.mark.parametrize("kind", KINDS)
def test_update_points_with_the_tensors_held_keeps_their_geometry(kind, monkeypatch):
    obj = _square(kind)
    _sums(obj)
    memo = obj._memo
    builds = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module)
    obj.update_points(obj.points)
    assert obj._memo is memo and obj._cached_geometry(), "the memo of the tensors held was dropped"
    assert _sums(obj) == pytest.approx(_exact(kind)) and not builds, "the read after update_points built"


# catches: update_points with the points held that keeps a memo labelled with the connectivity a call
# gave (with the points held), which the module's own reads cannot be served and which keeps that
# connectivity tensor alive -- update_points drops it, frees the connectivity of the call, and the
# next read computes the geometry of the module's own connectivity once.
@pytest.mark.parametrize("kind", KINDS)
def test_update_points_drops_the_geometry_of_another_connectivity(kind, monkeypatch):
    obj = _square(kind)
    _sums(obj)
    index = obj._GEOMETRY_INDEX
    given = getattr(obj, index).flip(0).contiguous() if kind == "cell" else getattr(obj, index).clone()
    refs = [weakref.ref(given)]
    with torch.no_grad():
        assert torch.func.functional_call(_Call(obj), {"obj." + index: given}, (lambda: _sums(obj),)) == \
            pytest.approx(_exact(kind))
    assert obj._memo.index is given and obj._memo.points is obj.points, "control: the memo the call left"
    obj.update_points(obj.points)
    assert obj._memo is evaluate_module._UNBOUND, "update_points kept the memo of another connectivity"
    del given
    assert _alive(refs) == 0, "the connectivity of the call is kept"
    builds = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module)
    assert _sums(obj) == pytest.approx(_exact(kind)), "the read after update_points"
    count = len(builds)
    assert count > 0 and obj._cached_geometry(), "its own geometry, computed"
    assert _sums(obj) == pytest.approx(_exact(kind)) and len(builds) == count, "then served"
