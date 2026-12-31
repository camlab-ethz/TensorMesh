"""Cached geometry of both evaluators when PyTorch swaps their buffers.

``torch.func.functional_call`` swaps in whatever named buffers it is given, the cached geometry
buffers independently of the points buffer, and puts the originals back after the call; given
all named buffers, it swaps the geometry cached before the call in and back together with the
points. Whatever it swaps, an evaluator serves only geometry of the points it holds at that
moment (inside the call, in a later call and after the call) and never fails. A load under
``torch.__future__.set_swap_module_params_on_conversion(True)`` swaps the loaded data into the
points tensor held (``torch.utils.swap_tensors``, which refuses a tensor that has a weak
reference). Points assigned as a parameter are cached like points in a buffer, and points given
to a call are not kept alive once the geometry computed from them is gone.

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


# catches: geometry cached before a call served inside the next one -- given all named buffers
# (collected afresh for each call), functional_call swaps the cached geometry in and back together
# with the points, while a record of the points the cache belongs to kept apart from the geometry
# buffers still names the points of the first call when the second one begins (no read in between).
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, family", CASES)
def test_all_buffers_swapped_by_functional_call_twice(strict, kind, name, family):
    mesh, V, facets, u, obj = _setup(kind, name, family, 450)
    run = _Call(obj)
    held = R.points_buffer(obj, mesh)
    other = _other(held)
    touch_any(kind, obj, V, u)
    for call in (1, 2):
        given = {**dict(run.named_buffers()), "obj.points": other}
        assert any(key.startswith("obj._geo") for key in given), "control: the cached geometry is among the buffers"
        torch.func.functional_call(run, given, (
            lambda: check_any(kind, obj, V, mesh, family, 1, facets, u, "inside call %d" % call),), strict=strict)
        assert R.points_buffer(obj, mesh) is held, "control: functional_call puts the points held back"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after both calls")


# catches: invalidation that removes a geometry buffer from the module while functional_call has
# it swapped in -- the call puts the original back by assignment, which then makes it an ordinary
# attribute, and the next store of that buffer fails ("attribute ... already exists"); and
# geometry read in parts (Jacobians, inverses and determinants) of which only one is checked.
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
    before = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    yield
    torch.__future__.set_swap_module_params_on_conversion(before)


# catches: a weak reference on the points tensor (torch.utils.swap_tensors refuses it, so a load
# under swap_module_params_on_conversion raises even before any geometry was read); and, once the
# swap goes through, geometry served for the loaded points -- the swap keeps the points tensor
# held and gives it the loaded data, at the version counter of the loaded tensor, which can
# equal the one the geometry was cached at.
@pytest.mark.parametrize("cached_before", [True, False])
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_load_that_swaps_the_points(swap_on_conversion, cached_before, assign, kind):
    name, family = CASES[0]
    mesh, V, facets, u, obj = _setup(kind, name, family, 470)
    held = R.points_buffer(obj, mesh)
    if cached_before:
        touch_any(kind, obj, V, u)
    loaded = _other(held)
    obj.load_state_dict({"points": loaded}, assign=assign)
    assert R.points_buffer(obj, mesh) is held, "control: the load swapped the data into the points tensor held"
    close(held, loaded, what="control: the points hold the loaded data")
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after a load that swapped the points")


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


# catches: a record of the points that cached geometry belongs to which keeps the points given to
# a call alive once nothing computed from them is left (a strong reference kept apart from the
# geometry, or never dropped).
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
    # given all buffers, the call puts the geometry cached before back and the geometry computed
    # inside goes with the dictionary; given the points only, the geometry computed inside stays in
    # the module until the next read finds that it is not of the points held
    _ = _read(kind, obj, u, "x")
    gc.collect()
    assert alive() is None, "the points given to the call are still alive"
    check_any(kind, obj, V, mesh, family, 1, facets, u, "after the call")


def _mass_assembler(V):
    """An assembler of the mass matrix of ``V`` (its geometry comes from its evaluators)."""
    SpaceAssembler, SpaceField = api("SpaceAssembler"), api("SpaceField")

    class Mass(SpaceAssembler):
        fields = [SpaceField(trial="u", test="v")]

        def forward(self, u, v):
            return torch.sum(u * v)

    return Mass.from_spaces({"u": V})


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
def test_an_assembler_whose_points_a_load_swaps(swap_on_conversion, assign):
    name, family = CASES[0]
    mesh, V = fresh_space(name, family, 1)
    asm = _mass_assembler(V)
    _ = asm()                                        # geometry cached at the points held
    state = {key: _other(value) if key.endswith("points") else value for key, value in asm.state_dict().items()}
    reference = _mass_assembler(V)
    reference.update_points(_other(R.points_buffer(asm, mesh)))
    asm.load_state_dict(state, assign=assign)
    close(_dense(asm()), _dense(reference()), what="mass matrix after a load that swapped the points")
