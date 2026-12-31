"""Cached geometry of both evaluators when PyTorch swaps their buffers.

``torch.func.functional_call`` swaps in whatever named buffers it is given and puts the originals
back after the call. The cached geometry is not among them: an evaluator keeps it apart from its
module state, for the points tensor it was computed from. Whatever a call swaps, an evaluator
serves only geometry of the points it holds at that moment (inside the call, in a later call and
after the call) and never fails. A load under
``torch.__future__.set_swap_module_params_on_conversion(True)`` swaps the loaded data into the
points tensor held (``torch.utils.swap_tensors``, which refuses a tensor that has a weak
reference). Points assigned as a parameter are cached like points in a buffer. No read and no
call changes the named buffers of an evaluator, so a call writes a tensor back for every buffer it
was given and one dictionary can be given to several strict calls, of an evaluator, or of an
assembler once it has assembled (its first assembly registers index buffers of its own). What a
call leaves in the evaluator (its points and their geometry) lives until the next geometry read,
update_points, a load or a cast, and no longer.

Every expected value comes from ``_reference.py`` (my own geometry and bases at the points the
evaluator holds), for the cell and the trace evaluator.
"""
import gc
import weakref

import pytest
import torch

from . import _reference as R
from ._reference import DT, api, close, needs_space
from .test_trace_state import build, check_any, fresh_space, touch_any

pytestmark = needs_space
CASES = [("small-tri6c", "N1curl"), ("small-tet", "Lagrange")]
KINDS = ["cell", "trace"]


class _Call(torch.nn.Module):
    """A module holding an evaluator (as ``obj``) whose forward runs a function: what functional_call calls."""

    def __init__(self, obj):
        super().__init__()
        self.obj = obj

    def forward(self, fn):
        return fn()


def _setup(kind, name, family, seed):
    if kind == "trace":
        R.require_trace()
    mesh, V = fresh_space(name, family, 1)
    facets = R.shuffled(mesh.entities.interior_facets, seed=seed)
    u = torch.randn(V.n_dofs, generator=torch.Generator().manual_seed(seed + 1), dtype=DT)
    return mesh, V, facets, u, build(kind, V, facets)


def _other(points):
    """Other points: ``points`` stretched by different factors along the axes (a uniform scaling leaves
    some quantities unchanged, such as the mass matrix of N1curl in 2D)."""
    factors = torch.tensor([2.0, 1.5, 1.25][:points.shape[-1]], dtype=points.dtype, device=points.device)
    return points.detach() * factors


def _read(kind, obj, u, what):
    """``what`` of the evaluator: "x", "measure" (JxW or FxW) or "value" (of u; the minus side of a trace)."""
    if what == "x":
        return obj.x
    if what == "measure":
        return obj.FxW if kind == "trace" else obj.JxW
    return obj.value(u, "minus") if kind == "trace" else obj.value(u)


def _expected(kind, what, mesh, V, family, facets, u, points):
    """My ``what`` (see :func:`_read`) at ``points``."""
    p64 = points.detach().cpu().double()
    D = mesh.entities.dim
    if kind == "trace":
        order = R.default_order(D, 1, facet=True)
        if what == "value":
            tab, cells = R.trace_basis(mesh, family, 1, facets, "minus", order, points=p64)
            return R.contract(tab["value"], u, V.cell_dofs[cells])
        return R.trace_geometry(mesh, facets, order, points=p64)["FxW" if what == "measure" else "x"]
    ref = R.reference_evaluation(mesh, family, 1, R.default_order(D, 1), points=p64)
    if what == "value":
        return R.contract(ref["basis"]["value"], u, V.cell_dofs)
    return ref["JxW" if what == "measure" else "x"]


# catches: geometry cached before a call served inside it, or that of the first call inside the second
# -- given all named buffers (collected afresh for each call), functional_call swaps the points in and
# back with every other buffer, and no read happens between the two calls; a read adds no buffer.
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, family", CASES)
def test_all_buffers_swapped_by_functional_call_twice(strict, kind, name, family):
    mesh, V, facets, u, obj = _setup(kind, name, family, 450)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    other = _other(held)
    empty = set(dict(run.named_buffers()))
    touch_any(kind, obj, V, u)
    assert obj._cached_geometry(), "control: the read cached geometry"
    for call in (1, 2):
        given = {**dict(run.named_buffers()), "obj.points": other}
        assert set(given) == empty, "control: the read added no buffer, the call is given all of them"
        torch.func.functional_call(run, given, (
            lambda: check_any(kind, obj, V, mesh, family, 1, facets, u, "inside call %d" % call),), strict=strict)
        assert R.points_buffer(obj, mesh) is held, "control: functional_call puts the points held back"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after both calls")


# catches: geometry read in parts inside a call (x, the measure or values alone, of the call's points)
# combined with the geometry kept for the points held, inside the call or after it; and a read inside
# the call that changes the buffers the call puts back by assignment.
@pytest.mark.parametrize("what", ["x", "measure", "value"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, family", CASES)
def test_a_partial_read_inside_functional_call(what, kind, name, family):
    mesh, V, facets, u, obj = _setup(kind, name, family, 460)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    other = _other(held)
    touch_any(kind, obj, V, u)
    for call in (1, 2):
        given = {**dict(run.named_buffers()), "obj.points": other}
        inside = torch.func.functional_call(run, given, (lambda: _read(kind, obj, u, what),))
        close(inside, _expected(kind, what, mesh, V, family, facets, u, other),
              what="%s read alone inside call %d" % (what, call))
        check_any(kind, obj, V, mesh, family, 1, facets, u, "after call %d, which read only %s" % (call, what))


@pytest.fixture
def swap_on_conversion():
    """``torch.__future__.set_swap_module_params_on_conversion(True)`` for the test, the flag as before after it.

    Skips the test where the running torch has no such flag (the getter or the setter is missing).
    """
    get = getattr(torch.__future__, "get_swap_module_params_on_conversion", None)
    set_flag = getattr(torch.__future__, "set_swap_module_params_on_conversion", None)
    if get is None or set_flag is None:
        pytest.skip("this torch has no swap_module_params_on_conversion flag")
    before = get()
    set_flag(True)
    yield
    set_flag(before)


# catches: a weak reference on the points tensor (torch.utils.swap_tensors refuses it, so a load
# under swap_module_params_on_conversion raises even before any geometry was read); and, once the
# swap goes through, geometry served for the loaded points -- the swap keeps the points tensor
# held and gives it the loaded data, at the version counter of the loaded tensor, which can
# equal the one the geometry was cached at.
@pytest.mark.parametrize("cached_before", [True, False])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, family", CASES)
def test_a_load_that_swaps_the_points(swap_on_conversion, cached_before, assign, kind, name, family):
    mesh, V, facets, u, obj = _setup(kind, name, family, 470)
    held = R.points_buffer(obj, mesh)
    if cached_before:
        touch_any(kind, obj, V, u)
    loaded = _other(held)
    obj.load_state_dict({"points": loaded}, assign=assign)
    assert R.points_buffer(obj, mesh) is held, "control: the load swapped the data into the points tensor held"
    close(held, loaded, what="control: the points hold the loaded data")
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after a load that swapped the points")


# catches: a read of the version counter of points that a load made an inference tensor, which has
# none -- under inference mode, a load with assign=True swaps the data of an inference tensor into the
# points tensor held, here shared with a warm peer (update_points with that tensor). The peer computes
# from the points loaded, as the evaluator that loaded them does, and keeps nothing.
@pytest.mark.parametrize("kind", KINDS)
def test_a_peer_of_points_that_a_load_makes_an_inference_tensor(swap_on_conversion, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 480)
    peer = build(kind, V, facets)
    peer.update_points(R.points_buffer(obj, mesh))
    touch_any(kind, peer, V, u)
    with torch.inference_mode():
        obj.load_state_dict({"points": _other(R.points_buffer(obj, mesh)).clone()}, assign=True)
    held = R.points_buffer(peer, mesh)
    assert held is R.points_buffer(obj, mesh) and held.is_inference(), "control: the peer holds the loaded tensor"
    for evaluator in (peer, obj):
        check_any(kind, evaluator, V, mesh, family, 1, facets, u, "after the load")
    assert not peer._memo.values, "geometry kept for an inference tensor"


# catches: a cache that looks for the points among the buffers only -- assigning a parameter moves
# the points out of the buffers, and then nothing is ever served from the cache under no_grad (a
# cost, not an error); and geometry served for the parameter that is not its own.
@pytest.mark.parametrize("kind", KINDS)
def test_points_assigned_as_a_parameter_are_cached(kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 480)
    touch_any(kind, obj, V, u)
    p = torch.nn.Parameter(_other(mesh.points).clone())
    obj.points = p
    assert obj.points is p and "points" in dict(obj.named_parameters()), "control: the points are a parameter"
    with torch.no_grad():
        first = {what: _read(kind, obj, u, what) for what in ("x", "measure")}
        for what, value in first.items():
            close(value, _expected(kind, what, mesh, V, family, facets, u, p), what="%s of the parameter" % what)
            assert _read(kind, obj, u, what) is value, "%s is computed again for unchanged parameter points" % what
    a, b = obj.x, obj.x                              # grad mode on, points that require grad: no cache
    assert a is not b and a.requires_grad and b.requires_grad


# catches: a cache that keeps the points given to a call alive past the next read of the points held
# (the cache holds its points strongly, so that read must let them go).
@pytest.mark.parametrize("all_buffers", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_points_given_to_functional_call_are_released(all_buffers, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 490)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    touch_any(kind, obj, V, u)
    other = _other(held)
    alive = weakref.ref(other)
    given = {**dict(run.named_buffers()), "obj.points": other} if all_buffers else {"obj.points": other}
    torch.func.functional_call(run, given, (lambda: touch_any(kind, obj, V, u),))
    del given, other
    # the reads inside the call cached geometry of its points; the next read finds that they are not
    # the points held and lets them go
    _ = _read(kind, obj, u, "x")
    gc.collect()
    assert alive() is None, "the points given to the call are still alive"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the call")


def _alive(refs):
    gc.collect()
    return sum(ref() is not None for ref in refs)


# catches: a cache that keeps points whose autograd graph holds their own geometry -- each step reads
# the measure under no_grad and makes the next points a differentiable function of it (written into
# the points tensor, or as new points); a cache that let go of earlier points only once their
# geometry was freed would keep every earlier step's points, measure and leaf alive.
@pytest.mark.parametrize("in_place", [True, False], ids=["written-into-the-points", "new-points"])
@pytest.mark.parametrize("kind", KINDS)
def test_points_made_from_their_own_geometry_are_released(in_place, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 500)
    start = R.points_buffer(obj, mesh).detach().clone()
    leaves, points, measures = [], [], []
    for _ in range(20):
        if in_place:
            p = start.clone()
            obj.update_points(p)
        with torch.no_grad():
            w = _read(kind, obj, u, "measure")
        a = torch.ones_like(w, requires_grad=True)
        scaled = start * ((a * w).sum() / w.sum())
        if in_place:
            p.copy_(scaled)
        else:
            p = scaled
            obj.update_points(p)
        leaves.append(weakref.ref(a))
        points.append(weakref.ref(p))
        measures.append(weakref.ref(w))
        del a, w, p, scaled
    # the last step's points are held, and with them its graph (its leaf and measure)
    assert [_alive(refs) for refs in (leaves, points, measures)] == [1, 1, 1], "earlier steps are still alive"
    obj.update_points(start)
    assert [_alive(refs) for refs in (leaves, points, measures)] == [0, 0, 0], "steps alive after other points"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the steps")


# catches: a cache of more than one earlier points tensor -- a call given the points alone caches the
# geometry it reads, and a second call given other points (with all named buffers) and reading other
# geometry caches its own: a cache of both would keep both points tensors alive, though nothing
# computed from them is held outside the module.
@pytest.mark.parametrize("kind", KINDS)
def test_two_partial_calls_keep_at_most_one_earlier_points_tensor(kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 510)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    touch_any(kind, obj, V, u)
    first, second = _other(held), 1.5 * _other(held)
    refs = [weakref.ref(first), weakref.ref(second)]
    torch.func.functional_call(run, {"obj.points": first}, (lambda: _read(kind, obj, u, "x").sum(),))
    given = {**dict(run.named_buffers()), "obj.points": second}
    torch.func.functional_call(run, given, (lambda: _read(kind, obj, u, "measure").sum(),))
    del first, second, given
    assert _alive(refs) <= 1, "the cache keeps the points of both calls alive"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the calls")
    assert _alive(refs) == 0, "points of a call alive after a read of the points held"


# catches: a read that computes geometry without the cache (points that require grad, grad mode on)
# and leaves the cache of other points alone -- a call under no_grad cached geometry of points made
# from a leaf that requires grad, and the cache keeps those points, their graph and the leaf alive
# while every later read is made with grad mode on.
@pytest.mark.parametrize("kind", KINDS)
def test_a_read_with_grad_drops_the_cache_of_other_points(kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 520)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    held.requires_grad_()
    leaf = _other(held).requires_grad_()
    given = 1.0 * leaf
    refs = [weakref.ref(given), weakref.ref(leaf)]
    with torch.no_grad():
        torch.func.functional_call(run, {"obj.points": given}, (lambda: touch_any(kind, obj, V, u),))
    del given, leaf
    _read(kind, obj, u, "measure").sum().backward()
    assert held.grad is not None, "control: the read with grad mode on reaches the points held"
    assert _alive(refs) == 0, "the points of the call under no_grad and their graph are still alive"


# catches: a read inside a call that empties or removes buffers it was given -- functional_call writes
# what the module holds at the end of the call back into the dictionary it was given, so the caller
# would get None for those buffers, a dictionary it can neither clone nor give to another call.
@pytest.mark.parametrize("what", ["x", "measure", "value"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_call_gives_back_a_tensor_for_every_buffer_it_was_given(what, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 530)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    touch_any(kind, obj, V, u)
    for points in (held.clone(), _other(held)):
        given = {**dict(run.named_buffers()), "obj.points": points}
        names = set(given)
        torch.func.functional_call(run, given, (lambda: _read(kind, obj, u, what),), strict=True)
        assert set(given) == names, "control: the call wrote back the names it was given"
        not_tensors = sorted(n for n, value in given.items() if not isinstance(value, torch.Tensor))
        assert not not_tensors, "the call gave back no tensor for %s" % not_tensors
        assert set(dict(run.named_buffers())) == names, "a buffer left the module during the call"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the calls")


BETWEEN = ["nothing", "full read", "partial read", "inference pass", "read with grad", "call that raises",
           "update_points with the points held"]


def _between(step, kind, obj, V, u, mesh, other):
    """One use of the evaluator between two calls (see :data:`BETWEEN`)."""
    held = R.points_buffer(obj, mesh)
    if step == "full read":
        touch_any(kind, obj, V, u)
    elif step == "partial read":
        _read(kind, obj, u, "x")
    elif step == "inference pass":                  # reads the cache, stores nothing
        with torch.inference_mode():
            touch_any(kind, obj, V, u)
    elif step == "read with grad":                  # points that require grad, grad mode on: no cache
        held.requires_grad_()
        _read(kind, obj, u, "measure").sum().backward()
        held.requires_grad_(False)
    elif step == "call that raises":                # given other points alone, reads, then raises

        def body():
            _read(kind, obj, u, "measure")
            raise ValueError("raised inside the call")

        with pytest.raises(ValueError, match="raised inside the call"):
            torch.func.functional_call(_Call(obj), {"obj.points": 1.5 * other}, (body,))
    elif step == "update_points with the points held":
        obj.update_points(held)
    else:
        assert step == "nothing", step


# catches: a use between two calls that changes the named buffers -- functional_call(..., strict=True)
# given the same dictionary of named buffers again fails if a name left named_buffers() ("Unexpected
# key(s)") or joined it ("Missing key(s)"): no read that finds all it needs or not, under inference
# mode or not, with grad or not, no call that raises and no update_points with the points held may
# do either, and each call and the reads after them see the points held at the time.
@pytest.mark.parametrize("between", BETWEEN)
@pytest.mark.parametrize("kind", KINDS)
def test_one_dictionary_given_to_two_strict_calls(between, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 540)
    run = _Call(obj)
    other = _other(R.points_buffer(obj, mesh))
    touch_any(kind, obj, V, u)
    given = {**dict(run.named_buffers()), "obj.points": other}
    names = set(given)
    for call in (1, 2):
        torch.func.functional_call(run, given, (
            lambda: check_any(kind, obj, V, mesh, family, 1, facets, u, "inside call %d" % call),), strict=True)
        assert set(dict(run.named_buffers())) == names, "a buffer left the module during call %d" % call
        if call == 1:
            _between(between, kind, obj, V, u, mesh, other)
            assert set(dict(run.named_buffers())) == names, "a buffer left the module: %s" % between
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after both calls")


# catches: a stated lifetime that is not the true one -- a call given other points alone caches their
# geometry (here x) in the evaluator, which then holds the call's points and what it computed from them
# until the next geometry read (with grad or not), update_points, a load (also one that an exception
# interrupts after the points are loaded: torch then runs no post hook) or a cast, and no longer.
@pytest.mark.parametrize("release", ["read without grad", "read with grad", "update_points", "load",
                                     "interrupted load", "cast"])
@pytest.mark.parametrize("kind", KINDS)
def test_what_a_call_leaves_lives_until_the_next_geometry_read(release, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 550)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    touch_any(kind, obj, V, u)
    other = _other(held)
    computed = torch.func.functional_call(run, {"obj.points": other}, (lambda: obj.x,))
    refs = [weakref.ref(other), weakref.ref(computed)]
    del other, computed
    assert _alive(refs) == 2, "control: the call's points and the x computed from them are kept (the bound)"
    assert R.points_buffer(obj, mesh) is held and not obj._cached_geometry(), "control: none of it is served"
    if release == "read without grad":
        _read(kind, obj, u, "measure")
    elif release == "read with grad":               # points that require grad, grad mode on: no cache
        held.requires_grad_()
        _read(kind, obj, u, "measure").sum().backward()
        held.requires_grad_(False)
    elif release == "update_points":
        obj.update_points(held)
    elif release == "load":
        obj.load_state_dict(obj.state_dict())
    elif release == "interrupted load":             # a hook of a child raises once the points are loaded
        obj.child = torch.nn.Identity()
        obj.child._register_load_state_dict_pre_hook(_interrupt)
        with pytest.raises(ValueError, match="interrupted"):
            obj.load_state_dict(obj.state_dict())
        del obj.child
    else:
        obj.double()
    assert _alive(refs) == 0, "the call's points or x are alive after %s" % release
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after %s" % release)


def _interrupt(*args):
    raise ValueError("a load interrupted by the hook of a child")


def _mass_assembler(V):
    """An assembler of the mass matrix of ``V`` (its geometry comes from its evaluators)."""
    SpaceAssembler, SpaceField = api("SpaceAssembler"), api("SpaceField")

    class Mass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]

        def forward(self, u, v):
            return torch.sum(u * v)

    return Mass.from_spaces({"u": V})


def _facet_mass_assembler(V):
    """An assembler of the mass matrix of ``V`` on the boundary facets (its geometry comes from a trace)."""
    SpaceFacetAssembler, SpaceField = api("SpaceFacetAssembler"), api("SpaceField")

    class FacetMass(SpaceFacetAssembler):
        fields = [SpaceField(trial="u", test="v")]

        def forward(self, u, v):
            return torch.sum(u * v)

    return FacetMass.from_spaces({"u": V})


def _dense(K):
    return torch.sparse_coo_tensor(torch.stack([K.row_indices, K.col_indices]), K.values, K.shape).to_dense()


# catches: an assembled matrix built on geometry of other points -- an assembler reads its geometry
# through its evaluators, so the rules above must hold there too: functional_call given all named
# buffers of the assembler (twice), and a load that swaps the points.
@pytest.mark.parametrize("name, family", CASES)
def test_an_assembler_under_functional_call(name, family):
    mesh, V = fresh_space(name, family, 1)
    asm = _mass_assembler(V)
    held = R.points_buffer(asm, mesh)
    key = next(n for n, b in asm.named_buffers() if b is held)
    other = _other(held)
    reference = _mass_assembler(V)
    reference.update_points(other.clone())
    expected, before = _dense(reference()), _dense(asm())
    for call in (1, 2):
        given = {**dict(asm.named_buffers()), key: other}
        close(_dense(torch.func.functional_call(asm, given, (), strict=True)), expected,
              what="mass matrix inside call %d" % call)
    close(_dense(asm()), before, what="mass matrix after both calls")


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("name, family", CASES)
def test_an_assembler_whose_points_a_load_swaps(swap_on_conversion, assign, name, family):
    mesh, V = fresh_space(name, family, 1)
    asm = _mass_assembler(V)
    _ = asm()                                        # geometry cached at the points held
    state = {key: _other(value) if key.endswith("points") else value for key, value in asm.state_dict().items()}
    reference = _mass_assembler(V)
    reference.update_points(_other(R.points_buffer(asm, mesh)))
    asm.load_state_dict(state, assign=assign)
    close(_dense(asm()), _dense(reference()), what="mass matrix after a load that swapped the points")


# catches: buffers emptied or added under an assembler (cell or facet) given the same dictionary of its
# named buffers in two strict calls with a pass of the assembler in between, also under inference mode
# (which reads the geometry without storing it): the second call fails ("Unexpected key(s)",
# "Missing key(s)"). The dictionary is collected after the first assembly, which registers the
# assembler's own pair buffers (a dictionary collected before it serves one strict call only).
@pytest.mark.parametrize("inference", [False, True], ids=["ordinary-pass", "inference-pass"])
@pytest.mark.parametrize("facet", [False, True], ids=["cells", "facets"])
@pytest.mark.parametrize("name, family", CASES)
def test_one_dictionary_given_to_two_strict_calls_of_an_assembler(inference, facet, name, family):
    mesh, V = fresh_space(name, family, 1)
    make = _facet_mass_assembler if facet else _mass_assembler
    asm = make(V)
    held = R.points_buffer(asm, mesh)
    key = next(n for n, b in asm.named_buffers() if b is held)
    other = _other(held)
    reference = make(V)
    reference.update_points(other.clone())
    expected, before = _dense(reference()), _dense(asm())
    given = {**{n: b.clone() for n, b in asm.named_buffers()}, key: other}
    for call in (1, 2):
        close(_dense(torch.func.functional_call(asm, given, (), strict=True)), expected,
              what="matrix inside call %d" % call)
        with torch.inference_mode(inference):
            close(_dense(asm()), before, what="matrix after call %d" % call)
