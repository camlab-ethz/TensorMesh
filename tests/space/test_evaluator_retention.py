"""What both evaluators retain between reads, and what they build again.

Working tables are built once per dtype and device, also by an evaluator read only inside
:mod:`torch.func` transforms: there they are built with the transforms disabled, from plain
reference tables, and kept; where that cannot be done (no such switch in torch, or reference
tables a transform could wrap) they are built inside every read and not kept, as before. Either
way the values are those of tables built outside any transform, and casts and moves rebuild
them.

Exact values: on the unit square of 2 x 2 cells (8 triangles), "Lagrange" 1, the cell evaluator
has the sums (JxW, x) = (s^2, 24 s) at s times its points and the trace of the 8 boundary facets
(FxW, x) = (4 s, 16 s).
"""
import pytest
import torch

import tensormesh.space.evaluate as evaluate_module

from ._reference import DT
from .test_evaluator_memo import _building, _exact, _kept_tensors, _measure, _square, _sums, _wrapped
from .test_evaluator_swaps import KINDS, _Call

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
        assert _of(obj, builds) == 1, "built %d times by call %d (once, then kept)" % (_of(obj, builds), call)
        assert torch.equal(got, _transformed(op, warm, _Call(warm), u)), "call %d: not the values of %s" % (call, op)
        with monkeypatch.context() as patch:
            patch.setattr(evaluate_module, "_DISABLE", None)
            assert torch.equal(got, _transformed(op, inside, _Call(inside), u)), "call %d: not the values of before"
    assert _of(warm, builds) == 0, "control: tables built outside the transforms are kept"
    assert _of(inside, builds) >= (3 if op in WRAPPING else 1), "control: built inside every read, not kept"
    assert _sums(obj) == pytest.approx(_exact(kind)) and _of(obj, builds) == 1, "the plain read after the calls"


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
            assert _of(obj, builds) == step, "after %s, call %d: built %d times in all" % (what, call, _of(obj, builds))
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
    assert torch.equal(call(), got) and _of(obj, builds) == 1, "float32 tables built once"
    assert list(obj._work) == [(torch.float32, obj.points.device)] and not any(map(_wrapped, _kept_tensors(obj)))
    twin = _square(kind).float()
    twin.update_points(q)
    _sums(twin)
    assert torch.equal(got, torch.func.grad(lambda z: torch.func.functional_call(
        _Call(twin), {"obj.points": z}, (lambda: _pair(twin, u)[0],)))(q)), "not the gradient at float32 points"
    assert _sums(obj) == pytest.approx(_exact(kind)) and _of(obj, builds) == 2, "its own read: float64 tables"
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
