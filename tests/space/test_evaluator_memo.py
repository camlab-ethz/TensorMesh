"""The geometry cache of both evaluators: one memo, apart from the module state.

An evaluator keeps the geometry it computed in one memo labelled with the points tensor it was
computed from (compared with ``is``), its version counter and the connectivity buffer
(``elements`` of a cell evaluator, ``facets`` of a trace), never among its buffers, and keeps a
result only if the label still holds once it is computed and the result carries no graph. These
tests cover what only that gives: no use changes the named buffers of an evaluator; a dictionary
collected in any state serves strict calls, also in the three orders that failed on #146;
``stack_module_state`` and ``vmap``; another connectivity with the same points; a read during
which another thread swaps other points in (the memo of a read is labelled with the points it
began with; this is no isolation of calls, which must be serialized); points that begin to
require grad during a read; nothing a :mod:`torch.func` transform wraps, and no dual tensor, is
kept; copies, replicas and pickles of versions that cached geometry in buffers; a warm read
builds nothing.

Exact values: on the unit square of 2 x 2 cells (8 triangles), "Lagrange" 1, the cell evaluator
has the sums (JxW, x) = (s^2, 24 s) at s times its points and the trace of the 8 boundary facets
(FxW, x) = (4 s, 16 s). Elsewhere every expected value comes from ``_reference.py``.
"""
import copy
import functools
import inspect
import pickle
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch import nn
from torch.overrides import TorchFunctionMode

import tensormesh.space.evaluate as evaluate_module
import tensormesh.space.trace as trace_module
from tensormesh.mesh import structured_box
from tensormesh.space import FunctionSpace

from . import _reference as R
from ._reference import DT, close
from .test_evaluator_swaps import (CASES, KINDS, _alive, _Call, _dense, _facet_mass_assembler, _mass_assembler, _other,
                                   _read, _setup)
from .test_trace_state import check_any, touch_any, warm_up


def _unit_square():
    return structured_box((0.0, 0.0), (1.0, 1.0), cells=(2, 2))


def _square(kind):
    """The cell evaluator of the unit square (2 x 2 cells), or the trace of its 8 boundary facets."""
    mesh = _unit_square()
    V = FunctionSpace(mesh, "Lagrange", 1)
    return V.trace(mesh.entities.boundary_facets) if kind == "trace" else V.evaluator()


def _measure(obj):
    return obj.FxW if hasattr(obj, "facets") else obj.JxW


def _sums(obj):
    """(sum of the measure, sum of x) of the points held."""
    return float(_measure(obj).sum()), float(obj.x.sum())


def _exact(kind, s=1.0):
    return (4 * s, 16 * s) if kind == "trace" else (s * s, 24 * s)


def _names(module):
    return sorted(name for name, _ in module.named_buffers())


def _kept_tensors(obj):
    """Every tensor the evaluator keeps apart from its module state: the memo (label and values), the tables."""
    memo = obj._memo
    out = [memo.points, memo.index]
    for value in memo.values.values():
        out.extend(value if isinstance(value, tuple) else (value,))
    out.extend(t for work in obj._work.values() for t in work.values())
    return [t for t in out if t is not None]


#: the private probe of torch.func for wrapped tensors, which a torch may lack (the evaluators allow for that)
_IS_WRAPPED = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)


def _wrapped(t):
    """Whether ``t`` is wrapped by a torch.func transform (where torch can tell) or a dual tensor (of the
    current dual level)."""
    return (_IS_WRAPPED is not None and _IS_WRAPPED(t)) or fwAD.unpack_dual(t).tangent is not None


def _counting(monkeypatch, module):
    """The list that grows by one at each build of map geometry (a call of ``geometry`` in ``module``)."""
    builds, original = [], module.geometry
    monkeypatch.setattr(module, "geometry", lambda *args, **kwargs: builds.append(1) or original(*args, **kwargs))
    return builds


def _building(monkeypatch, cls):
    """The list that grows by the evaluator at each build of its working tables (``_make_working`` of ``cls``)."""
    builds, original = [], cls._make_working
    monkeypatch.setattr(cls, "_make_working", lambda self, *args: builds.append(self) or original(self, *args))
    return builds


def _fast_build():
    """Whether an evaluator read only inside transforms builds its working tables once here: that takes the switch
    that disables the transforms and both probes of torch.func (any of which a test may remove). The one-build
    checks assume it; the values and lifetimes do not."""
    return None not in (evaluate_module._DISABLE, evaluate_module._WRAPPED, evaluate_module._ACTIVE)


# ======================================================================================
# the named buffers
# ======================================================================================
# catches: a use that adds a buffer to the module or removes one -- functional_call(..., strict=True)
# given the names collected before fails ("Missing key(s)", "Unexpected key(s)"), stack_module_state
# raises KeyError for modules read in different ways, and what functional_call writes back changes.
# Checked after every kind of read, an in-place edit, inference mode, grad, calls (also one that
# raises) and update_points, and inside the calls.
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, family", CASES)
def test_no_use_changes_the_named_buffers(kind, name, family):
    mesh, V, facets, u, obj = _setup(kind, name, family, 600)
    run = _Call(obj)
    names, inside = _names(run), []
    held = R.points_buffer(obj, mesh)
    other = _other(held)

    def body():
        inside.append(_names(run))
        touch_any(kind, obj, V, u)
        inside.append(_names(run))

    def raises():
        _read(kind, obj, u, "measure")
        raise ValueError("raised inside the call")

    steps = {
        "x": lambda: _read(kind, obj, u, "x"),
        "measure": lambda: _read(kind, obj, u, "measure"),
        "value": lambda: _read(kind, obj, u, "value"),
        "everything": lambda: touch_any(kind, obj, V, u),
        "in-place edit": lambda: (held.mul_(1.25), touch_any(kind, obj, V, u)),
        "inference": lambda: _inference(lambda: touch_any(kind, obj, V, u)),
        "with grad": lambda: _with_grad(held, lambda: _read(kind, obj, u, "measure").sum().backward()),
        "call with other points": lambda: torch.func.functional_call(run, {"obj.points": other}, (body,)),
        "strict call": lambda: torch.func.functional_call(run, {**dict(run.named_buffers()), "obj.points": other},
                                                          (body,), strict=True),
        "update_points": lambda: (obj.update_points(other.clone()), touch_any(kind, obj, V, u)),
    }
    for step, use in steps.items():
        use()
        assert _names(run) == names, "the named buffers changed: %s" % step
    with pytest.raises(ValueError, match="raised inside the call"):
        torch.func.functional_call(run, {"obj.points": other}, (raises,))
    assert _names(run) == names, "the named buffers changed: a call that raises"
    assert inside and all(n == names for n in inside), "the named buffers changed inside a call"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the uses")


def _inference(fn):
    with torch.inference_mode():
        fn()


def _with_grad(points, fn):
    points.requires_grad_()
    try:
        fn()
    finally:
        points.requires_grad_(False)


# catches: the same for the evaluators of an assembler (cells or facets), which share its points: their
# names stay as they are from the fresh assembler on, through ordinary and inference passes, strict
# calls with other points and update_points. Not so the assembler's own names: its first assembly
# registers index buffers of the assembler (``_pair_*``, built on first use), so that a dictionary
# collected before it serves one strict call only -- a limit of the assembler, which this checks as it
# is (nothing else is added). The names taken after the first assembly stay as they are.
@pytest.mark.parametrize("facet", [False, True], ids=["cells", "facets"])
def test_no_pass_changes_the_named_buffers_of_the_evaluators_of_an_assembler(facet):
    mesh = R.fresh(CASES[0][0])
    V = FunctionSpace(mesh, family=CASES[0][1], degree=1)
    asm = (_facet_mass_assembler if facet else _mass_assembler)(V)
    fresh, evaluators = _names(asm), _evaluator_names(asm)
    before = _dense(asm())
    names = _names(asm)
    added = sorted(set(names) - set(fresh))
    assert set(fresh) <= set(names) and all(n.startswith("_pair_") for n in added), \
        "the first assembly registered more than the pair buffers of the assembler: %s" % added

    def unchanged(step):
        assert _evaluator_names(asm) == evaluators, "the named buffers of an evaluator changed: %s" % step
        assert _names(asm) == names, "the named buffers changed after the first assembly: %s" % step

    unchanged("the first assembly")
    held = R.points_buffer(asm, mesh)
    key = next(n for n, b in asm.named_buffers() if b is held)
    other = _other(held)
    with torch.inference_mode():
        asm()
    unchanged("an inference pass")
    for call in (1, 2):
        torch.func.functional_call(asm, {**dict(asm.named_buffers()), key: other}, (), strict=True)
        unchanged("strict call %d" % call)
    close(_dense(asm()), before, what="the matrix after the calls")
    asm.update_points(other.clone())
    asm()
    unchanged("update_points and a pass")


def _evaluator_names(module):
    """The named buffers of the evaluators in ``module``, under their names in ``module``."""
    return sorted("%s.%s" % (prefix, name) for prefix, sub in module.named_modules()
                  if isinstance(sub, evaluate_module.EvaluatorBase) for name, _ in sub.named_buffers())


# ======================================================================================
# dictionaries of named buffers given to calls
# ======================================================================================
# catches: a dictionary that serves one strict call only, or serves the geometry kept for the points
# held -- collected cold, after a partial read, after a read under inference mode (which keeps
# nothing) and warm, with other points, it must serve two strict calls with the geometry of the
# points given, and the reads after each call must see the points held.
@pytest.mark.parametrize("state", ["cold", "partial", "inference", "warm"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_dictionary_collected_in_any_state_serves_two_strict_calls(state, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 610)
    run = _Call(obj)
    if state == "partial":
        _read(kind, obj, u, "x")
    elif state == "inference":
        warm_up(kind, V, facets, u)
        _inference(lambda: touch_any(kind, obj, V, u))
        assert not obj._memo.values, "control: nothing kept under inference mode"
    elif state == "warm":
        touch_any(kind, obj, V, u)
    given = {**dict(run.named_buffers()), "obj.points": _other(R.points_buffer(obj, mesh))}
    for call in (1, 2):
        inside = functools.partial(check_any, kind, obj, V, mesh, family, 1, facets, u, "inside call %d" % call)
        torch.func.functional_call(run, given, (inside,), strict=True)
        check_any(kind, obj, V, mesh, family, 1, facets, u, "after call %d" % call)


# catches: modules that stack_module_state cannot stack (KeyError: a name one of them lacks) because
# they were read in different ways -- warm, partly read and cold, in both orders; a vmap over the
# stacked states reads x of each module's points, a vmap of the measure raises (data-dependent
# control flow, cached or not), and each module reads its own geometry afterwards, keeping nothing
# the vmap wrapped.
@pytest.mark.parametrize("order", ["warm-partial-cold", "cold-partial-warm"])
@pytest.mark.parametrize("kind", KINDS)
def test_stack_module_state_over_evaluators_in_any_state(order, kind):
    runs = [_Call(_square(kind)) for _ in range(3)]
    scales = (1.0, 2.0, 3.0)
    for scale, run, state in zip(scales, runs, order.split("-")):
        run.obj.update_points(scale * run.obj.points)
        if state == "warm":
            _sums(run.obj)
        elif state == "partial":
            _ = run.obj.x
    params, buffers = torch.func.stack_module_state(runs)
    assert not params and sorted(buffers) == _names(runs[0]), "control: all buffers stacked"
    base = runs[0]

    def vmapped(read):
        return torch.func.vmap(lambda b: torch.func.functional_call(base, b, (lambda: read(base.obj).sum(),),
                                                                    strict=True))(buffers)

    close(vmapped(lambda e: e.x), torch.tensor([_exact(kind, s)[1] for s in scales], dtype=DT), what="x stacked")
    with pytest.raises(RuntimeError, match="vmap"):
        vmapped(_measure)
    for scale, run in zip(scales, runs):
        assert _sums(run.obj) == pytest.approx(_exact(kind, scale)), "the module at %g after the vmaps" % scale
        assert not any(_wrapped(t) for t in _kept_tensors(run.obj)), "a wrapped tensor was kept"


# catches: geometry served for another connectivity with the same points tensor (a label without the
# connectivity), or computed again at each call -- a call given the cells in reverse order reads the
# geometry of that order, a second call with the same dictionary is served what the first kept, and
# the evaluator reads its own order afterwards.
@pytest.mark.parametrize("given", ["all", "elements"])
@pytest.mark.parametrize("state", ["cold", "warm"])
def test_another_connectivity_with_the_same_points(given, state, monkeypatch):
    obj, twin = _square("cell"), _square("cell")
    gen = torch.Generator().manual_seed(620)
    obj.update_points(obj.points + 0.05 * torch.rand(obj.points.shape, generator=gen, dtype=obj.dtype))
    twin.update_points(obj.points.clone())
    x, w = twin.x, twin.JxW
    run = _Call(obj)
    if state == "warm":
        _ = obj.x, obj.JxW
    builds = _counting(monkeypatch, evaluate_module)
    elements = obj.elements.flip(0).contiguous()
    tensors = {**dict(run.named_buffers()), "obj.elements": elements} if given == "all" else {"obj.elements": elements}
    for call in (1, 2):
        xi, wi = torch.func.functional_call(run, tensors, (lambda: (obj.x, obj.JxW),), strict=given == "all")
        close(xi, x.flip(0), what="x of the reversed cells, call %d" % call)
        close(wi, w.flip(0), what="JxW of the reversed cells, call %d" % call)
        assert len(builds) == 1, "built %d times by call %d (once, then served)" % (len(builds), call)
    close(obj.x, x, what="x after the calls")
    close(obj.JxW, w, what="JxW after the calls")
    assert len(builds) == 2, "control: the evaluator's own order is built again once"


# catches: the geometry of a trace given every buffer of a trace of other facets kept for its own
# facets -- after the call, in all cache states of both, the trace reads the geometry of its own
# facets. (Inside the call only the buffers are exchanged, not the facet groups the trace keeps in
# Python; what it reads there is not checked.)
@pytest.mark.parametrize("own, peer", [("warm", "warm"), ("warm", "cold"), ("cold", "warm"), ("cold", "cold")])
@pytest.mark.parametrize("strict", [True, False])
def test_the_buffers_of_a_trace_of_other_facets(own, peer, strict):
    mesh = _unit_square()
    space = FunctionSpace(mesh, "Lagrange", 1)
    facets = mesh.entities.boundary_facets
    a, b = space.trace(facets[:4]), space.trace(facets[4:])
    expected = _sums(space.trace(facets[:4]))
    for state, tr in ((own, a), (peer, b)):
        if state == "warm":
            _sums(tr)
    given = dict(_Call(b).named_buffers())
    for call in (1, 2):
        torch.func.functional_call(_Call(a), given, (lambda: _sums(a),), strict=strict)
        assert _sums(a) == pytest.approx(expected), "the trace's own geometry after call %d" % call


# The three orders that failed on the head of #146 (3ba86b3), as they were found; x.sum() is 24 s for
# the cell evaluator and 16 s for the trace at s times the points.
# catches (order "postedit"): a dictionary cloned after an in-place edit of warm points (read again
# as they are, or given to update_points after a strict call with a clone of the same values) that a
# second strict call, after another edit and update_points, no longer serves ("Unexpected key(s)":
# geometry names among the cloned ones). Each call reads the points of the dictionary, each read
# between the calls the points held.
@pytest.mark.parametrize("route", ["read", "update"])
@pytest.mark.parametrize("kind", KINDS)
def test_order_postedit(route, kind):
    obj = _square(kind)
    run, points = _Call(obj), obj.points
    _sums(obj)
    if route == "update":
        same = torch.func.functional_call(run, {**dict(run.named_buffers()), "obj.points": points.clone()},
                                          (lambda: _sums(obj),), strict=True)
        assert same == pytest.approx(_exact(kind)), "a strict call with a clone of the points"
    points.mul_(2.0)
    if route == "update":
        obj.update_points(points)
    seen = [float(obj.x.sum())]
    given = {name: b.clone() for name, b in run.named_buffers()}

    def call():
        return float(torch.func.functional_call(run, given, (functools.partial(_x_total, obj),), strict=True))

    seen += [call(), float(obj.x.sum())]
    points.mul_(1.5)
    obj.update_points(points)
    seen += [float(obj.x.sum()), call(), float(obj.x.sum())]
    x = _exact(kind)[1]
    assert seen == pytest.approx([2 * x, 2 * x, 2 * x, 3 * x, 2 * x, 3 * x])


# catches (order "strict_edit"): a dictionary cloned after a read of x and given to a strict call, then
# again after a read of the measure and an in-place edit, which the second call no longer serves
# ("Missing key(s)": names the measure added). Each call reads the points of the dictionary.
@pytest.mark.parametrize("kind", KINDS)
def test_order_strict_edit(kind):
    obj = _square(kind)
    run = _Call(obj)
    _ = obj.x
    given = {name: b.clone() for name, b in run.named_buffers()}

    def call():
        return float(torch.func.functional_call(run, given, (functools.partial(_x_total, obj),), strict=True))

    seen = [call()]
    _ = _measure(obj)
    obj.points.mul_(2.0)
    seen += [float(obj.x.sum()), call(), float(obj.x.sum())]
    x = _exact(kind)[1]
    assert seen == pytest.approx([x, 2 * x, x, 2 * x])


# catches (order "crossfresh"): two evaluators, one read in full and one that read x only, both edited
# in place and read again, which stack_module_state cannot stack (KeyError: a name one of them lacks)
# and which a strict call with the other's named buffers fails ("Unexpected key(s)", "Missing key(s)").
@pytest.mark.parametrize("kind", KINDS)
def test_order_crossfresh(kind):
    a, b = _Call(_square(kind)), _Call(_square(kind))
    _sums(a.obj)
    _ = b.obj.x
    for run in (a, b):
        run.obj.points.mul_(2.0)
        _ = run.obj.x
    params, buffers = torch.func.stack_module_state([a, b])
    assert not params and sorted(buffers) == _names(a) == _names(b), "control: all buffers stacked"
    for source, target in ((a, b), (b, a)):
        got = torch.func.functional_call(target, dict(source.named_buffers()),
                                         (functools.partial(_x_total, target.obj),), strict=True)
        assert float(got) == pytest.approx(_exact(kind, 2.0)[1]), "a strict call with the other's buffers"


def _x_total(obj):
    return obj.x.sum()


# ======================================================================================
# when a result is kept
# ======================================================================================
# catches: a read that began before another thread swapped other points in (functional_call) and
# whose result is then served under the points of the call, as by a cache keyed on the version counter
# alone (dev: 24 inside the call instead of 48, cell evaluator). The read stops at a barrier after its
# first einsum until the call has begun; it returns the x of the points it began with, and the call and
# a second call with the same points read their own: the read computes from the points of its lookup
# and writes only into the memo of that lookup, labelled with them. This is no isolation of calls,
# which must be serialized.
@pytest.mark.parametrize("kind", KINDS)
def test_a_read_overlapping_a_call_of_another_thread(kind):
    obj = _square(kind)
    run, new = _Call(obj), 2 * obj.points
    incoming, swapped, stored = threading.Event(), threading.Event(), threading.Event()

    class Barrier(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func is torch.einsum and not incoming.is_set():
                incoming.set()
                assert swapped.wait(10), "the call did not begin"
            return out

    def read():
        with Barrier():
            out = obj.x.sum()
        stored.set()
        return float(out)

    def body():
        swapped.set()
        assert stored.wait(10), "the read did not end"
        return float(obj.x.sum())

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(read)
        assert incoming.wait(10), "control: the read reached its barrier"
        inside = torch.func.functional_call(run, {"obj.points": new}, (body,))
        assert first.result() == pytest.approx(_exact(kind)[1]), "the read of the points it began with"
    assert inside == pytest.approx(_exact(kind, 2)[1]), "x inside the call, after the overlapping read"
    again = torch.func.functional_call(run, {"obj.points": new}, (lambda: float(obj.x.sum()),))
    assert again == pytest.approx(_exact(kind, 2)[1]), "x inside a second call"
    assert _sums(obj) == pytest.approx(_exact(kind)), "after the calls"


# catches: a result kept although the points changed while it was computed (here in place, as a
# hook or another thread may), or a group kept in part when its computation raises -- the read
# returns what it computed, keeps nothing, and the next read computes from the points as they are.
@pytest.mark.parametrize("kind", KINDS)
def test_a_result_is_kept_only_if_its_label_holds_once_computed(kind, monkeypatch):
    obj = _square(kind)
    module = trace_module if kind == "trace" else evaluate_module
    original = module.geometry

    def changing(*args, **kwargs):
        with torch.no_grad():
            obj.points.add_(0.0)                    # the same values, a new version
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "geometry", changing)
    assert float(_measure(obj).sum()) == pytest.approx(_exact(kind)[0])
    assert not obj._memo.values, "kept although the points changed during the computation"

    def failing(*args, **kwargs):
        raise RuntimeError("raised by the build")

    monkeypatch.setattr(module, "geometry", failing)
    with pytest.raises(RuntimeError, match="raised by the build"):
        _measure(obj)
    assert not obj._memo.values, "a build that raised kept something"
    monkeypatch.setattr(module, "geometry", original)
    if kind == "trace":                            # the frame raises once the map geometry (a whole group) is kept
        frame_of = trace_module.TraceEvaluator._frame_of
        monkeypatch.setattr(trace_module.TraceEvaluator, "_frame_of", lambda *args: failing())
        with pytest.raises(RuntimeError, match="raised by the build"):
            _ = obj.FxW
        assert set(obj._memo.values) <= {"minus"}, "a part of the frame was kept"
        monkeypatch.setattr(trace_module.TraceEvaluator, "_frame_of", frame_of)
    assert _sums(obj) == pytest.approx(_exact(kind)), "the next reads"
    assert obj._cached_geometry(), "control: kept by the next reads"


def _a_mode_sees_indexing():
    """Whether a TorchFunctionMode is called for ``Tensor.__getitem__`` with a tensor index, as in
    ``points[elements]`` (torch 2.0.1 does not call it)."""
    names, points, index = [], torch.zeros(2, 1, dtype=DT), torch.tensor([0])

    class Log(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            names.append(getattr(func, "__name__", ""))
            return func(*args, **(kwargs or {}))

    with Log():
        _ = points[index]
    return "__getitem__" in names


# catches: a result that carries a graph kept for the reads without grad -- the points begin to require
# grad during the read (here at their first indexing, under a TorchFunctionMode: the same tensor at the
# same version), once the lookup found nothing to bypass. Nothing that carries a graph is kept: a read
# without grad afterwards gets a tensor without one, and a backward through a later read works.
@pytest.mark.parametrize("name", ["x", "measure"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_that_begin_to_require_grad_during_a_read(name, kind):
    if not _a_mode_sees_indexing():
        pytest.skip("this torch does not call a TorchFunctionMode for Tensor.__getitem__")
    obj = _square(kind)
    points, version = obj.points, obj.points._version

    def read():
        return obj.x if name == "x" else _measure(obj)

    class Flip(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", "") == "__getitem__" and args and args[0] is points:
                points.requires_grad_()
            return func(*args, **(kwargs or {}))

    with Flip():
        built = read()
    assert points.requires_grad and built.requires_grad and points._version == version, "control: a graph"
    built.sum().backward()
    kept = [t for value in obj._memo.values.values() for t in (value if isinstance(value, tuple) else (value,))]
    assert not any(t.requires_grad for t in kept), "a result that carries a graph was kept"
    with torch.no_grad():
        assert read().grad_fn is None, "the read without grad was served a graph"
    points.requires_grad_(False)
    scale = torch.tensor(1.0, dtype=DT, requires_grad=True)
    (scale * read().sum()).backward()
    assert float(scale.grad) == pytest.approx(_exact(kind)[1 if name == "x" else 0]), "a backward afterwards"


# catches: a warm read that computes again or returns another tensor -- once read, x and the measure
# (and the frame of a trace) are the tensors kept, and map geometry was built once for all of them.
@pytest.mark.parametrize("kind", KINDS)
def test_a_warm_read_returns_the_kept_tensor_and_builds_nothing(kind, monkeypatch):
    obj = _square(kind)
    builds = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module)
    names = ("x", "FxW", "normal", "orientation") if kind == "trace" else ("x", "JxW")
    first = {name: getattr(obj, name) for name in names}
    assert len(builds) == 1, "control: one build of map geometry for all of them"
    for _ in range(3):
        for name, value in first.items():
            assert getattr(obj, name) is value, "%s computed again" % name
    assert len(builds) == 1, "a warm read built map geometry"


# catches: a read with grad that leaves a memo it cannot serve -- one of the points held at an older
# version (after an in-place edit), or one labelled with a connectivity tensor that a call was given.
# Neither is served again, but the memo would keep its tensors, and the connectivity of the call,
# until the next read without grad. A memo of the tensors held now is left for the reads without grad.
@pytest.mark.parametrize("change", ["edit", "connectivity"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_read_with_grad_releases_a_memo_it_cannot_serve(change, kind, monkeypatch):
    obj = _square(kind)
    points = obj.points.requires_grad_()
    with torch.no_grad():
        _sums(obj)
    _measure(obj).sum().backward()
    assert obj._cached_geometry(), "control: a read with grad leaves the memo of the tensors held"
    scale = 2.0 if change == "edit" else 1.0
    if change == "edit":
        with torch.no_grad():
            points.mul_(scale)
        refs = [weakref.ref(t) for value in obj._memo.values.values()
                for t in (value if isinstance(value, tuple) else (value,))]
    else:
        index = obj._GEOMETRY_INDEX
        given = getattr(obj, index).clone()
        refs = [weakref.ref(given)]
        with torch.no_grad():
            torch.func.functional_call(_Call(obj), {"obj." + index: given}, (lambda: _sums(obj),))
        del given
    assert _alive(refs) == len(refs) > 0, "control: the memo keeps what it was computed from"
    measure = _measure(obj)
    assert float(measure.detach().sum()) == pytest.approx(_exact(kind, scale)[0]), "the read with grad"
    assert obj._memo is evaluate_module._UNBOUND, "a read with grad left a memo it cannot serve"
    assert _alive(refs) == 0, "a read with grad left the tensors of a memo it cannot serve alive"
    measure.sum().backward()
    assert points.grad is not None, "control: the read with grad reaches the points"
    builds = _counting(monkeypatch, trace_module if kind == "trace" else evaluate_module)
    with torch.no_grad():
        assert _sums(obj) == pytest.approx(_exact(kind, scale)), "the reads without grad"
        assert _sums(obj) == pytest.approx(_exact(kind, scale))
    assert len(builds) == 1, "the reads without grad built %d times (once, then served)" % len(builds)


# ======================================================================================
# transforms
# ======================================================================================
ROWS = [(op, given) for op in ("grad", "jacrev", "jvp", "vmap-x", "vmap-measure", "dual")
        for given in ("points", "all")] + [("fixed-vmap", None), ("fixed-grad", None)]


def _transform(op, given, obj, run=None, tensors=None):
    """``op`` over the points (2 p along p, or a batch 2 p, 3 p) given to ``functional_call`` of ``run`` in
    the dictionary ``tensors`` (the points alone, or all buffers, strict), whose points entry each call sets
    and restores afterwards; or over a scalar at the points held ("fixed", which gives functional_call
    nothing)."""
    p = obj.points.detach()

    def at(q, what=("measure", "x")):
        def body():
            return torch.stack([_measure(obj).sum() if w == "measure" else obj.x.sum() for w in what])

        held = tensors["obj.points"]
        tensors["obj.points"] = q
        try:
            return torch.func.functional_call(run, tensors, (body,), strict=given == "all")
        finally:
            tensors["obj.points"] = held

    if op == "grad":
        return (torch.func.grad(lambda q: at(q).sum())(2 * p) * p).sum()
    if op == "jacrev":
        return (torch.func.jacrev(at)(2 * p) * p).sum((1, 2))
    if op == "jvp":
        return torch.func.jvp(at, (2 * p,), (p,))[1]
    if op.startswith("vmap"):
        return torch.func.vmap(lambda q: at(q, (op[5:],))[0])(torch.stack([2 * p, 3 * p]))
    if op == "fixed-vmap":
        return torch.func.vmap(lambda z: z * _measure(obj).sum())(torch.tensor([1.0, 2.0], dtype=p.dtype))
    if op == "fixed-grad":
        return torch.func.grad(lambda z: z * sum(_sums_of(obj)))(torch.tensor(1.0, dtype=p.dtype))
    with fwAD.dual_level():                         # dual tangents exist inside the level only: look there
        tangent = fwAD.unpack_dual(at(fwAD.make_dual(2 * p, p))).tangent
        assert not any(_wrapped(t) for t in _kept_tensors(obj)), "a dual tensor was kept"
        return tangent


def _sums_of(obj):
    return _measure(obj).sum(), obj.x.sum()


def _expected_transform(op, kind):
    m, x = _exact(kind)                              # at s p: the measure s^2 m (cells) or s m (facets), x s x
    d = 4 * m if kind == "cell" else m               # d/ds of the measure at s = 2
    return {"grad": [d + x], "jacrev": [d, x], "jvp": [d, x], "dual": [d, x], "vmap-x": [2 * x, 3 * x],
            "fixed-vmap": [m, 2 * m], "fixed-grad": [m + x]}.get(op)


# catches: a tensor of a torch.func transform kept in the memo or the working tables (also for plain
# points: a grad over a scalar wraps everything computed inside it), so that a later read raises
# ("escaped") or serves values of the transform, and a dual tensor kept; geometry kept for the
# points held served inside a transform over other points; and working tables built again at every
# read inside a transform (a cold evaluator builds them once, in its first run, where torch can
# disable the transforms and has both probes). Each transform runs twice, cold and warm, and is followed by two plain
# reads, a backward and a third read. Both runs of a transform over the points use one wrapper
# module and one dictionary, collected before the first run: the points alone, or all buffers
# (strict: a name that a run added or removed fails the second); each call puts its points into the
# dictionary and restores the entry afterwards. A transform over a scalar uses none.
@pytest.mark.parametrize("op, given", ROWS, ids=["%s-%s" % row if row[1] else row[0] for row in ROWS])
@pytest.mark.parametrize("state", ["cold", "warm"])
@pytest.mark.parametrize("kind", KINDS)
def test_transforms_keep_nothing_they_wrap(op, given, state, kind, monkeypatch):
    obj = _square(kind)
    if state == "warm":
        _sums(obj)
    tables = _building(monkeypatch, type(obj))
    expected = _expected_transform(op, kind)
    run = _Call(obj)
    tensors = dict(run.named_buffers()) if given == "all" else {"obj.points": obj.points}
    collected = dict(tensors)
    for attempt in (1, 2):
        if expected is None:                         # vmap of the measure: data-dependent control flow
            with pytest.raises(RuntimeError, match="vmap"):
                _transform(op, given, obj, run, tensors)
        else:
            close(torch.atleast_1d(_transform(op, given, obj, run, tensors)), torch.tensor(expected, dtype=DT),
                  what="%s, attempt %d" % (op, attempt))
        assert not any(_wrapped(t) for t in _kept_tensors(obj)), "a wrapped tensor was kept by %s" % op
        assert tensors.keys() == collected.keys() and all(tensors[k] is t for k, t in collected.items()), \
            "control: the dictionary holds what was collected before the first run"
        assert not _fast_build() or len(tables) == (state == "cold"), \
            "working tables built %d times by run %d" % (len(tables), attempt)      # counts that assume the switch
    for read in (1, 2):
        assert _sums(obj) == pytest.approx(_exact(kind)), "plain read %d after %s" % (read, op)
    points = obj.points
    points.requires_grad_()
    _measure(obj).sum().backward()
    points.requires_grad_(False)
    # the measure is homogeneous of degree D (cells) or 1 (facets) in the points: grad . p = degree * measure
    assert float((points.grad * points).sum()) == pytest.approx((2 if kind == "cell" else 1) * _exact(kind)[0])
    assert _sums(obj) == pytest.approx(_exact(kind)) and obj._cached_geometry(), "the reads after the backward"
    assert not _fast_build() or len(tables) == (state == "cold"), \
        "the reads after the runs built working tables again"


# catches: keeping results where torch cannot tell wrapped tensors -- without the probe of wrapped
# tensors, results are kept only while no transform is active; without that probe too, never. The
# values are right either way.
@pytest.mark.parametrize("probes", ["active-only", "none"])
@pytest.mark.parametrize("kind", KINDS)
def test_without_the_probe_of_wrapped_tensors(probes, kind, monkeypatch):
    monkeypatch.setattr(evaluate_module, "_WRAPPED", None)
    if probes == "none":
        monkeypatch.setattr(evaluate_module, "_ACTIVE", None)
    kept = evaluate_module._ACTIVE is not None                    # "active-only" on a torch without that probe: none
    obj = _square(kind)
    assert _sums(obj) == pytest.approx(_exact(kind))
    assert bool(obj._cached_geometry()) == kept, "kept outside transforms"
    assert bool(obj._work) == kept, "tables kept outside transforms"
    fresh = _square(kind)
    close(torch.atleast_1d(_transform("fixed-grad", None, fresh)),
          torch.tensor(_expected_transform("fixed-grad", kind), dtype=DT), what="grad over a scalar")
    assert not fresh._memo.values and not fresh._work, "kept inside a transform"
    for _ in range(2):
        assert _sums(fresh) == pytest.approx(_exact(kind)), "the plain reads after the transform"


# ======================================================================================
# copies, replicas, pickles and loads
# ======================================================================================
# catches: a shallow copy that shares the buffer dictionary (update_points on the copy reached the
# original) or the memo of the original -- the copy starts cold, and each reads its own points.
@pytest.mark.parametrize("kind", KINDS)
def test_a_shallow_copy_has_buffers_of_its_own(kind):
    obj = _square(kind)
    x = obj.x
    twin = copy.copy(obj)
    assert twin._buffers is not obj._buffers and twin.points is obj.points, "control: the points are shared"
    assert not twin._memo.values and not twin._work, "the copy starts cold"
    twin.update_points(2 * twin.points)
    assert _sums(twin) == pytest.approx(_exact(kind, 2.0))
    assert obj.x is x and _sums(obj) == pytest.approx(_exact(kind)), "the original changed"


# catches: a DataParallel replica that shares a cache container with its module (replicas run in
# threads and hold other points) -- the replica starts cold, keeps what it reads in its own memo, and
# the module is served what it kept before.
@pytest.mark.parametrize("kind", KINDS)
def test_a_replica_shares_no_cache_with_its_module(kind):
    obj = _square(kind)
    kept = {"x": obj.x, "measure": _measure(obj)}
    replica = obj._replicate_for_data_parallel()
    assert replica._memo is not obj._memo and not replica._memo.values, "the replica shares the memo"
    assert replica._work is not obj._work and not replica._work, "the replica shares the tables"
    replica._buffers["points"] = 2 * obj.points     # a replica on another device holds a copy of the points
    assert _sums(replica) == pytest.approx(_exact(kind, 2.0))
    assert obj.x is kept["x"] and _measure(obj) is kept["measure"], "the module's memo changed"
    assert _sums(obj) == pytest.approx(_exact(kind))


# catches: the state of a module pickled by a version that cached geometry in non-persistent buffers
# (``_geo_*``) and recorded the version of the points (``_points_version``): served stale (the
# unpickled points start at another version), left among the named buffers (a strict call or a
# stack with modules of this version fails), or failing to load. Here the buffers hold zeros.
@pytest.mark.parametrize("kind", KINDS)
def test_a_module_pickled_with_geometry_buffers(kind):
    obj = _square(kind)
    names = _names(obj)
    state = obj.__getstate__()
    assert "_memo" not in state and state["_points_version"] is None, "control: the state of this version"
    old = ("x", "FxW", "normal", "orientation", "minus_Jt", "minus_K", "minus_det") if kind == "trace" \
        else ("x", "JxW", "Jt", "K", "det")
    state["_buffers"] = {**state["_buffers"], **{"_geo_" + n: torch.zeros(1, dtype=DT) for n in old}}
    state["_non_persistent_buffers_set"] = set(state["_non_persistent_buffers_set"]) | {"_geo_" + n for n in old}
    state["_points_version"] = obj.points._version
    loaded = type(obj).__new__(type(obj))
    loaded.__setstate__(pickle.loads(pickle.dumps(state)))     # what unpickling does with that state
    assert _names(loaded) == names and "_points_version" not in vars(loaded)
    assert _sums(loaded) == pytest.approx(_exact(kind))
    loaded.points.mul_(2.0)
    assert _sums(loaded) == pytest.approx(_exact(kind, 2.0))
    again = pickle.loads(pickle.dumps(loaded))
    assert _names(again) == names and _sums(again) == pytest.approx(_exact(kind, 2.0))


# catches: Module methods used where torch 2.0 has none or another signature -- its Module._apply
# takes no recurse, and Module has no __getstate__ of its own: casts, copies and pickles work, and a
# copy leaves the original's memo and tables alone.
@pytest.mark.parametrize("kind", KINDS)
def test_casts_and_copies_with_the_module_methods_of_torch_2_0(kind, monkeypatch):
    obj = _square(kind)
    _sums(obj.float()), _sums(obj.double())        # the tables of the space in both dtypes, built before the patch
    original = nn.Module._apply

    def apply(self, fn):                           # the signature of torch 2.0
        return original(self, fn)

    monkeypatch.setattr(nn.Module, "_apply", apply)
    monkeypatch.delattr(nn.Module, "__getstate__", raising=False)
    obj.float()
    assert obj.dtype == torch.float32 and _sums(obj) == pytest.approx(_exact(kind), rel=1e-6)
    obj.double()
    assert obj.dtype == DT and _sums(obj) == pytest.approx(_exact(kind))
    kept = obj._cached_geometry()
    twin = copy.copy(obj)
    assert twin._buffers is not obj._buffers and not twin._memo.values
    assert obj._cached_geometry() == kept and obj._work, "the copy emptied the original"
    assert _sums(pickle.loads(pickle.dumps(obj))) == pytest.approx(_exact(kind))


# catches: geometry of the points held before a load that changed them and then failed (an unexpected
# key, with strict=True): torch has loaded every tensor it could, runs the post hooks and raises; the
# next pass must use the points loaded.
@pytest.mark.parametrize("assign", [False, True])
def test_a_load_that_fails_after_loading_the_points(assign):
    if assign and "assign" not in inspect.signature(nn.Module.load_state_dict).parameters:
        pytest.skip("load_state_dict(assign=True) needs torch 2.1")
    name, family = CASES[0]
    mesh = R.fresh(name)
    V = FunctionSpace(mesh, family=family, degree=1)
    asm = _mass_assembler(V)
    _ = asm()
    other = _other(R.points_buffer(asm, mesh))
    state = {key: other.clone() if key.endswith("points") else value for key, value in asm.state_dict().items()}
    state["unexpected"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        asm.load_state_dict(state, **({"assign": True} if assign else {}))
    assert torch.equal(R.points_buffer(asm, mesh), other), "control: the points were loaded"
    reference = _mass_assembler(V)
    reference.update_points(other.clone())
    close(_dense(asm()), _dense(reference()), what="the matrix after the failed load")


# catches: geometry read once by a fresh evaluator (as a check at construction does) served inside its
# first call with other points, given all named buffers (strict) or the points alone.
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_one_read_before_the_first_call_with_other_points(strict, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 630)
    run = _Call(obj)
    names = _names(run)
    _ = obj.normal if kind == "trace" else obj.JxW
    assert _names(run) == names, "control: the read changed no name"
    other = _other(R.points_buffer(obj, mesh))
    given = {**dict(run.named_buffers()), "obj.points": other} if strict else {"obj.points": other}
    torch.func.functional_call(run, given, (
        lambda: check_any(kind, obj, V, mesh, family, 1, facets, u, "inside the first call"),), strict=strict)
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the call")
